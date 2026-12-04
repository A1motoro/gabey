"""Prepare nested real-data subsets, train h256 seeds, and plot sample scaling.

Every run uses the same validation file and separate weights/log directories.
This runner never replaces the repository's bundled baseline weights.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from pbs.prediction.training_data import (  # noqa: E402
    assert_disjoint_scenes,
    load_training_dataset,
    save_training_dataset,
)


def nested_indices(
    n: int, sizes: list[int], seed: int, *, prefix: bool = False
) -> dict[int, np.ndarray]:
    if not sizes or min(sizes) < 1 or max(sizes) > n:
        raise ValueError(
            f"Requested sizes {sizes} must be positive and <= available training samples ({n})"
        )
    permutation = np.arange(n) if prefix else np.random.default_rng(seed).permutation(n)
    return {size: permutation[:size].copy() for size in sorted(set(sizes))}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_manifest(path, manifest):
    temporary = path.with_suffix(".json.part")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def execute_runs(manifest, path, env, *, jobs=1, resume=False):
    pending, active = deque(manifest["runs"]), []
    try:
        while pending or active:
            while pending and len(active) < jobs:
                run = pending.popleft()
                directory = Path(run["directory"])
                if resume and run["status"] == "complete":
                    print(f"[SKIP] n={run['n']} seed={run['seed']} complete", flush=True)
                    continue
                command = list(run["command"])
                command[0] = sys.executable
                if resume:
                    for option in ("--checkpoint-each-epoch", "--resume-training"):
                        if option not in command:
                            command.append(option)
                directory.mkdir(parents=True, exist_ok=True)
                log = (directory / "console.log").open("a" if resume else "w", encoding="utf-8")
                process = subprocess.Popen(
                    command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                )
                active.append((process, log, run))
                run["status"] = "running"
                save_manifest(path, manifest)
                print(f"[RUN] n={run['n']} seed={run['seed']}", flush=True)
            for process, log, run in list(active):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                active.remove((process, log, run))
                run["returncode"] = code
                run["status"] = "complete" if code == 0 else "failed"
                save_manifest(path, manifest)
                if code:
                    raise RuntimeError(
                        f"Training failed; inspect {Path(run['directory']) / 'console.log'}"
                    )
                print(f"[DONE] n={run['n']} seed={run['seed']}", flush=True)
            if active:
                time.sleep(0.5)
    finally:
        for process, log, _ in active:
            if process.poll() is None:
                process.terminate()
                process.wait()
            log.close()


def resume_runs(args):
    """Resume immutable prepared subsets, allowing the source pool to grow meanwhile."""
    path = args.output_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = dict(
        models=args.models,
        epochs_warmup=args.epochs_warmup,
        epochs_nll=args.epochs_nll,
        batch_size=args.batch_size,
        batching=args.batching,
        seeds=sorted(set(args.seeds)),
        subset_seed=args.subset_seed,
    )
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Resume protocol does not match the saved scaling experiment")
    subset_mode = "prepared_prefix" if args.prefix_subsets else "random_permutation"
    if manifest.get("subset_mode", "random_permutation") != subset_mode:
        raise ValueError("Resume subset ordering does not match the saved experiment")
    if sorted(row["n"] for row in manifest["subsets"]) != sorted(set(args.sizes)):
        raise ValueError("Resume sizes do not match prepared subsets")
    val_path = (args.output_dir / "datasets/validation.npz").resolve()
    if file_sha256(val_path) != manifest["validation_sha256"]:
        raise ValueError("Saved validation file changed")
    old_val, new_val = load_training_dataset(val_path), load_training_dataset(args.val_npz)
    if set(old_val) != set(new_val) or any(
        not np.array_equal(old_val[key], new_val[key]) for key in old_val
    ):
        raise ValueError("Validation source changed since preparation")
    for subset in manifest["subsets"]:
        expected_path = (args.output_dir / f"datasets/train_n{subset['n']}.npz").resolve()
        if (
            Path(subset["file"]).resolve() != expected_path
            or file_sha256(expected_path) != subset["sha256"]
        ):
            raise ValueError("Prepared training subset changed")
    if args.prepare_only:
        print(f"Verified saved preparation: {path}")
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    for run in manifest["runs"]:
        directory = (args.output_dir / f"n{run['n']}_seed{run['seed']}").resolve()
        if Path(run["directory"]).resolve() != directory:
            raise ValueError("Run directory changed")
        if run["status"] == "complete":
            if not (directory / "logs/verification_summary.csv").is_file():
                raise ValueError("Completed run is missing its verification results")
            print(f"[SKIP] n={run['n']} seed={run['seed']} complete", flush=True)
            continue
        command = list(run["command"])
        if Path(command[1]).resolve() != ROOT / "experiments/train_waymo_neural.py":
            raise ValueError("Unexpected training executable in saved manifest")
        command[0] = sys.executable
        for option, target in (
            ("--models-dir", directory / "models"),
            ("--log-dir", directory / "logs"),
            ("--fig-dir", directory / "figures"),
            ("--export-best-to", directory / "weights"),
        ):
            if Path(command[command.index(option) + 1]).resolve() != target:
                raise ValueError("Saved output path changed")
        if "--checkpoint-each-epoch" not in command:
            command.append("--checkpoint-each-epoch")
        if "--resume-training" not in command:
            command.append("--resume-training")
        run["command"] = command
    execute_runs(manifest, path, env, jobs=args.jobs, resume=True)
    summarize(manifest, args.output_dir)
    print(f"Resumed experiment complete: {args.output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-npz", type=Path, required=True)
    parser.add_argument("--val-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/logs/waymo_scaling")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--subset-seed", type=int, default=2026)
    parser.add_argument(
        "--prefix-subsets",
        action="store_true",
        help="Preserve exported largest-subset order and reuse its exact smaller prefixes",
    )
    parser.add_argument("--models", choices=("lane", "traj", "both"), default="lane")
    parser.add_argument("--epochs-warmup", type=int, default=25)
    parser.add_argument("--epochs-nll", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--batching", choices=("dataloader", "indexed"), default="dataloader")
    parser.add_argument("--val-batch-size", type=int, default=1024)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--checkpoint-each-epoch", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    if args.resume:
        resume_runs(args)
        return
    train, val = load_training_dataset(args.train_npz), load_training_dataset(args.val_npz)
    assert_disjoint_scenes(train, val)
    if "sample_id" not in train or len(set(train["sample_id"])) != len(train["sample_id"]):
        parser.error("Training pool must have unique sample_id provenance")
    indices = nested_indices(
        len(train["hist_traj"]), args.sizes, args.subset_seed, prefix=args.prefix_subsets
    )
    if args.output_dir.exists():
        parser.error(f"Output directory already exists; choose a new path: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    val_path = (args.output_dir / "datasets/validation.npz").resolve()
    save_training_dataset(val_path, val)
    val_hash = hashlib.sha256(val_path.read_bytes()).hexdigest()
    manifest = {
        "train_source": str(args.train_npz.resolve()),
        "val_source": str(args.val_npz.resolve()),
        "n_available_train": len(train["hist_traj"]),
        "n_val": len(val["hist_traj"]),
        "validation_sha256": val_hash,
        "subset_seed": args.subset_seed,
        "subset_mode": "prepared_prefix" if args.prefix_subsets else "random_permutation",
        "seeds": sorted(set(args.seeds)),
        "hidden_dim": 256,
        "models": args.models,
        "epochs_warmup": args.epochs_warmup,
        "epochs_nll": args.epochs_nll,
        "batch_size": args.batch_size,
        "batching": args.batching,
        "samples_are_overlapping_windows": True,
        "subsets": [],
        "runs": [],
    }
    for size, idx in indices.items():
        subset = {key: array[idx] for key, array in train.items()}
        path = (args.output_dir / f"datasets/train_n{size}.npz").resolve()
        save_training_dataset(path, subset)
        manifest["subsets"].append(
            {
                "n": size,
                "scene_count": len(set(subset["scenario_id"])),
                "file": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        for seed in sorted(set(args.seeds)):
            run = (args.output_dir / f"n{size}_seed{seed}").resolve()
            command = [
                sys.executable,
                str(ROOT / "experiments/train_waymo_neural.py"),
                "--train-npz",
                str(path),
                "--val-npz",
                str(val_path),
                "--require-real-data",
                "--hidden-dims",
                "256",
                "--models",
                args.models,
                "--device",
                args.device,
                "--seed",
                str(seed),
                "--epochs-warmup",
                str(args.epochs_warmup),
                "--epochs-nll",
                str(args.epochs_nll),
                "--batch-size",
                str(args.batch_size),
                "--batching",
                args.batching,
                "--val-batch-size",
                str(args.val_batch_size),
                "--bench-iters",
                "300",
                "--models-dir",
                str(run / "models"),
                "--log-dir",
                str(run / "logs"),
                "--fig-dir",
                str(run / "figures"),
                "--export-best-to",
                str(run / "weights"),
            ]
            if args.checkpoint_each_epoch:
                command.append("--checkpoint-each-epoch")
            manifest["runs"].append(
                {
                    "n": size,
                    "seed": seed,
                    "directory": str(run),
                    "command": command,
                    "status": "prepared",
                }
            )
    manifest_path = args.output_dir / "manifest.json"

    def persist_manifest():
        save_manifest(manifest_path, manifest)

    persist_manifest()
    if args.prepare_only:
        print(f"Prepared nested subsets and {len(manifest['runs'])} commands: {manifest_path}")
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    execute_runs(manifest, manifest_path, env, jobs=args.jobs)
    summarize(manifest, args.output_dir)
    print(f"Completed {len(manifest['runs'])} runs: {args.output_dir}", flush=True)


def summarize(manifest: dict, output_dir: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    rows = []
    for run in manifest["runs"]:
        csv_path = Path(run["directory"]) / "logs/verification_summary.csv"
        frame = pd.read_csv(csv_path)
        frame["n_train"], frame["seed"] = run["n"], run["seed"]
        rows.append(frame)
    frame = pd.concat(rows, ignore_index=True)
    frame.to_csv(output_dir / "scaling_runs.csv", index=False)
    metrics = ["val_ade_4s", "val_fde_4s", "val_nll", "cov_1sigma_lat"]
    grouped = frame.groupby(["variant", "n_train"])[metrics].agg(["mean", "std", "count"]).fillna(0)
    grouped.to_csv(output_dir / "scaling_summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    labels = ["4 s ADE [m]", "4 s FDE [m]", "Gaussian NLL [nats]", "Lateral 1-sigma coverage"]
    for ax, metric, label in zip(axes.flat, metrics, labels, strict=True):
        for variant in frame.variant.unique():
            block = grouped.loc[variant]
            ax.errorbar(
                block.index,
                block[(metric, "mean")],
                yerr=block[(metric, "std")],
                marker="o",
                capsize=3,
                label=variant,
            )
        ax.set(xscale="log", xlabel="Training windows (N)", ylabel=label)
        ax.grid(alpha=0.25)
        ax.legend()
    axes[1, 1].axhline(0.6827, color="gray", linestyle="--")
    fig.suptitle("Fixed h256: real-data sample scaling (mean +/- seed std)")
    fig.tight_layout()
    fig.savefig(output_dir / "scaling_curve.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
