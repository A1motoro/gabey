"""Incrementally download and extract training-only shards against frozen validation.

Raw data and processed chunks live in an explicit data root, outside the checkout.
Each fully CRC-verified shard has a receipt; interruption recovery preserves all
previous chunks and never changes the validation file or the extraction rules.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from pbs.data.womd import read_scenarios, scenario_message_class  # noqa: E402
from pbs.prediction.training_data import load_training_dataset, save_training_dataset  # noqa: E402
from scripts.extract_waymo_npz import reserved_scene_ids, scene_samples, scene_split  # noqa: E402


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(pending, path)


def worker_samples(payload, stride, per_scene):
    import scripts.extract_waymo_npz as extraction
    from scripts.waymo_lane_cache import reference_path_cached

    extraction.reference_path = reference_path_cached
    scene = scenario_message_class().FromString(payload)
    counts = Counter()
    rows = list(scene_samples(scene, stride=stride, per_scene=per_scene, counts=counts))
    return rows, dict(counts)


def process_shard(path, executor, *, workers, excluded, seen, seed, stride, per_scene):
    rows, counts, scene_ids, pending = [], Counter(), set(), deque()
    records = 0

    def collect_one():
        batch, reasons = pending.popleft().result()
        rows.extend(batch)
        counts.update(reasons)

    for scene in read_scenarios(path):
        records += 1
        scene_id = scene.scenario_id
        if scene_id in seen or scene_id in scene_ids:
            counts["duplicate_scene"] += 1
            continue
        scene_ids.add(scene_id)
        if scene_id in excluded:
            counts["frozen_eval_scene_excluded"] += 1
            continue
        if scene_split(scene_id, seed) != "train":
            counts["hash_validation_scene_excluded"] += 1
            continue
        if executor is None:
            batch, reasons = worker_samples(scene.SerializeToString(), stride, per_scene)
            rows.extend(batch)
            counts.update(reasons)
        else:
            pending.append(
                executor.submit(worker_samples, scene.SerializeToString(), stride, per_scene)
            )
            if len(pending) >= workers * 2:
                collect_one()
        if records % 100 == 0:
            print(f"[EXTRACT] {path.name} records={records} samples_so_far={len(rows)}", flush=True)
    while pending:
        collect_one()
    return rows, dict(counts), sorted(scene_ids), records


def commit_receipt(root, receipt, manifest):
    """Recover a committed receipt if interruption occurred between file and manifest updates."""
    if receipt.get("config") != manifest["config"]:
        raise ValueError("Receipt belongs to different extraction rules or validation")
    if Path(receipt["chunk"]).name != receipt["chunk"]:
        raise ValueError("Receipt chunk must be a filename inside the training directory")
    final = root / "train" / receipt["chunk"]
    pending = root / "pending" / receipt["chunk"]
    if final.is_file():
        if sha256_file(final) != receipt["sha256"]:
            raise ValueError(f"Existing chunk changed: {final}")
    elif pending.is_file():
        if sha256_file(pending) != receipt["sha256"]:
            raise ValueError(f"Pending chunk hash mismatch: {pending}")
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(pending, final)
    else:
        raise FileNotFoundError(f"Receipt has no completed chunk: {receipt['chunk']}")
    if receipt["raw_shard"] not in {row["raw_shard"] for row in manifest["shards"]}:
        manifest["shards"].append(receipt)
        manifest["shards"].sort(key=lambda row: row["raw_shard"])
    manifest["n_train"] = sum(row["samples"] for row in manifest["shards"])
    manifest["n_train_scenes"] = len(
        {scene_id for row in manifest["shards"] for scene_id in row["train_scene_ids"]}
    )
    atomic_json(root / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fixed-val", type=Path, required=True)
    parser.add_argument("--target-train", type=int, default=100000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--download-workers", type=int, default=16)
    parser.add_argument("--batch-shards", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--per-scene", type=int, default=256)
    parser.add_argument("--max-raw-gb", type=float, default=70)
    parser.add_argument("--existing-only", action="store_true")
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="Download the next batch while processing ready shards",
    )
    parser.add_argument(
        "--wait-for-download",
        action="store_true",
        help="Wait for an already running download batch before starting another",
    )
    args = parser.parse_args()
    if (
        min(
            args.target_train,
            args.workers,
            args.download_workers,
            args.batch_shards,
            args.stride,
            args.per_scene,
        )
        < 1
    ):
        parser.error("Counts, stride and target must be positive")
    root = args.data_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    val = load_training_dataset(args.fixed_val)
    if "scenario_id" not in val:
        parser.error("Frozen validation requires scenario_id provenance")
    config = {
        "seed": args.seed,
        "stride": args.stride,
        "per_scene": args.per_scene,
        "validation_sha256": sha256_file(args.fixed_val),
        "extractor_sha256": sha256_file(ROOT / "scripts/extract_waymo_npz.py"),
    }
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["config"] != config:
            raise ValueError("Extraction rules or frozen validation changed; use a new data root")
    else:
        manifest = {
            "dataset": "WOMD v1.2 official training, same-flow near-SDC vehicle windows",
            "config": config,
            "fixed_validation": str(args.fixed_val.resolve()),
            "n_val": len(val["hist_traj"]),
            "n_train": 0,
            "shards": [],
            "target_scope": "Unchanged from extract_waymo_npz.py; 10 history -> 40 future frames",
        }
        atomic_json(manifest_path, manifest)
    excluded = reserved_scene_ids() | set(val["scenario_id"].tolist())
    for receipt_path in sorted((root / "receipts").glob("*.json")):
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        commit_receipt(root, receipt, manifest)
    known_chunks = {row["chunk"] for row in manifest["shards"]}
    if {p.name for p in (root / "train").glob("*.npz")} - known_chunks:
        raise ValueError("Untracked NPZ files in training pool; refusing to include unknown data")
    seen = {scene_id for row in manifest["shards"] for scene_id in row["scene_ids"]}
    raw = root / "raw/training"
    raw.mkdir(parents=True, exist_ok=True)
    executor = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    prefetch_process = None
    prefetch_log = None

    def download_command(first, count):
        return [
            sys.executable,
            str(ROOT / "waymo/womd_dl.py"),
            "--split",
            "training",
            "--total",
            "1000",
            "--first",
            str(first),
            "--count",
            str(count),
            "--out",
            str(raw),
            "--workers",
            str(args.download_workers),
        ]

    try:
        while manifest["n_train"] < args.target_train:
            if prefetch_process is not None and prefetch_process.poll() is not None:
                returncode = prefetch_process.returncode
                prefetch_log.close()
                prefetch_process = None
                prefetch_log = None
                if returncode:
                    raise RuntimeError(
                        "Prefetch download failed; completed chunks remain resumable"
                    )
            processed = {row["raw_shard"] for row in manifest["shards"]}
            available = [
                p
                for p in sorted(raw.glob("training.tfrecord-*"))
                if not p.name.endswith(".part") and p.name not in processed
            ]
            if not available:
                if prefetch_process is not None:
                    print("[WAIT] Waiting for prefetched shards", flush=True)
                    prefetch_process.wait()
                    continue
                if args.wait_for_download and any(raw.glob("*.part")):
                    print("[WAIT] Existing download batch still has partial files", flush=True)
                    time.sleep(10)
                    continue
                if args.existing_only:
                    break
                first = next(
                    (
                        i
                        for i in range(1000)
                        if f"training.tfrecord-{i:05d}-of-01000" not in processed
                    ),
                    1000,
                )
                if first >= 1000:
                    raise RuntimeError(
                        "All official shards processed before reaching requested target"
                    )
                used = sum(p.stat().st_size for p in raw.glob("training.tfrecord-*"))
                if used / 1e9 >= args.max_raw_gb:
                    raise RuntimeError("Configured raw-storage budget reached")
                if shutil.disk_usage(root).free < max(10e9, args.batch_shards * 1e9):
                    raise RuntimeError("Insufficient disk space for another download batch")
                average_samples = manifest["n_train"] / max(1, len(manifest["shards"]))
                remaining = args.target_train - manifest["n_train"]
                batch_count = min(
                    args.batch_shards,
                    math.ceil(remaining / max(1, average_samples)) + 1,
                    1000 - first,
                )
                command = download_command(first, batch_count)
                print(f"[DOWNLOAD] first={first} count={batch_count}", flush=True)
                subprocess.run(command, cwd=ROOT, check=True)
                continue
            if args.prefetch and not args.existing_only and prefetch_process is None:
                average_samples = manifest["n_train"] / max(1, len(manifest["shards"]))
                remaining_after_ready = (
                    args.target_train - manifest["n_train"] - average_samples * len(available)
                )
                if remaining_after_ready > 0:
                    covered = processed | {path.name for path in available}
                    first = next(
                        (
                            i
                            for i in range(1000)
                            if f"training.tfrecord-{i:05d}-of-01000" not in covered
                        ),
                        1000,
                    )
                    count = min(
                        args.batch_shards,
                        math.ceil(remaining_after_ready / max(1, average_samples)) + 1,
                        1000 - first,
                    )
                    used = sum(path.stat().st_size for path in raw.glob("training.tfrecord-*"))
                    if (
                        count > 0
                        and used + count * 1e9 < args.max_raw_gb * 1e9
                        and shutil.disk_usage(root).free > max(10e9, count * 1e9)
                    ):
                        logs = root / "download_logs"
                        logs.mkdir(parents=True, exist_ok=True)
                        prefetch_log = (logs / f"batch-{first:05d}.log").open("a", encoding="utf-8")
                        prefetch_process = subprocess.Popen(
                            download_command(first, count),
                            cwd=ROOT,
                            stdout=prefetch_log,
                            stderr=subprocess.STDOUT,
                        )
                        print(f"[PREFETCH] first={first} count={count}", flush=True)
            for path in available:
                if manifest["n_train"] >= args.target_train:
                    break
                extraction_start = time.perf_counter()
                rows, counts, scene_ids, records = process_shard(
                    path,
                    executor,
                    workers=args.workers,
                    excluded=excluded,
                    seen=seen,
                    seed=args.seed,
                    stride=args.stride,
                    per_scene=args.per_scene,
                )
                if not rows:
                    raise RuntimeError(
                        f"No valid training samples in {path}; inspect filters before proceeding"
                    )
                dataset = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
                if set(dataset["scenario_id"]) & excluded:
                    raise ValueError("Frozen evaluation scene entered the training pool")
                if len(set(dataset["sample_id"])) != len(rows):
                    raise ValueError("Duplicate samples within a processed shard")
                shard_number = int(path.name.split("-")[1])
                chunk = f"part-{shard_number:05d}.npz"
                staged = root / "pending" / chunk
                save_training_dataset(staged, dataset)
                receipt = {
                    "config": config,
                    "raw_shard": path.name,
                    "raw_bytes": path.stat().st_size,
                    "raw_sha256": sha256_file(path),
                    "crc32c_verified": True,
                    "records": records,
                    "samples": len(rows),
                    "chunk": chunk,
                    "sha256": sha256_file(staged),
                    "scene_ids": scene_ids,
                    "counts": counts,
                    "train_scene_ids": sorted(set(dataset["scenario_id"].tolist())),
                    "extract_time_s": time.perf_counter() - extraction_start,
                }
                atomic_json(root / "receipts" / f"shard-{shard_number:05d}.json", receipt)
                commit_receipt(root, receipt, manifest)
                seen.update(scene_ids)
                print(
                    f"[POOL] train={manifest['n_train']} target={args.target_train} "
                    f"shards={len(manifest['shards'])}",
                    flush=True,
                )
    finally:
        if prefetch_process is not None and prefetch_process.poll() is None:
            prefetch_process.terminate()
            try:
                prefetch_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                prefetch_process.kill()
                prefetch_process.wait()
        if prefetch_log is not None:
            prefetch_log.close()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    print(
        json.dumps(
            {
                "n_train": manifest["n_train"],
                "target": args.target_train,
                "target_reached": manifest["n_train"] >= args.target_train,
                "train_path": str(root / "train"),
                "fixed_validation": str(args.fixed_val.resolve()),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
