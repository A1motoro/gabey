"""Idea2: ten independent h256 members, bootstrap + distinct augmentation seeds.

Run with --device cuda on the persistent GPU volume. No implicit data fallback.
The existing two-stage trainer and exact PhysicsAnchoredResMLP are reused.
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np
import torch
from train_waymo_neural import (
    _augment_batch,
    _cv_exp01_ade_2s,
    build_synthetic_corpus,
    load_npz_dataset,
    train_and_verify_one,
)

from pbs.prediction.ensemble import pack_ensemble


def fingerprint(data):
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(data[key]).tobytes())
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--train-npz", type=Path)
    p.add_argument("--val-npz", type=Path)
    p.add_argument("--members", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--epochs-warmup", type=int, default=25)
    p.add_argument("--epochs-nll", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--init-members", type=Path, help="Use matching schema-1 member NPZs to start")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/idea2")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if not 1 <= args.members <= 20 or min(args.epochs_warmup, args.epochs_nll) < 1:
        p.error("Require 1..20 members and both training stages >= 1 epoch")
    if not math.isfinite(args.lr) or args.lr <= 0:
        p.error("--lr must be positive and finite")
    initial_paths = []
    if args.init_members is not None:
        if args.init_members.resolve() == (args.out / "members").resolve():
            p.error("Initial member weights and the new output must use different directories")
        initial_paths = [args.init_members / f"member_{i:02d}.npz" for i in range(args.members)]
        for path in initial_paths:
            if not path.is_file():
                p.error(f"Missing initial member weights: {path}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing silent CPU fallback")
    torch.set_num_threads(1)
    if args.synthetic:
        if args.train_npz or args.val_npz:
            p.error("Choose --synthetic or explicit train/validation files")
        train, val = build_synthetic_corpus(seed=args.seed)
        source = "scenario_split_synthetic_80_20"
    elif args.train_npz and args.val_npz:
        train, val = load_npz_dataset(args.train_npz), load_npz_dataset(args.val_npz)
        source = "explicit_npz_external_split"
    else:
        p.error("Specify --synthetic or both --train-npz and --val-npz")
    config = {
        "members": args.members,
        "seed": args.seed,
        "device": args.device,
        "epochs_warmup": args.epochs_warmup,
        "epochs_nll": args.epochs_nll,
        "batch_size": args.batch_size,
        "data_source": source,
        "train_sha256": fingerprint(train),
        "val_sha256": fingerprint(val),
        "n_train": len(train["hist_traj"]),
        "n_val": len(val["hist_traj"]),
        "architecture": "PhysicsAnchoredResMLP(D=80,h256,blocks=2,H=40,dt=0.1)",
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
    }
    if args.lr != 1e-3:
        config["lr"] = args.lr
    if initial_paths:
        config["initial_member_sha256"] = [
            hashlib.sha256(path.read_bytes()).hexdigest() for path in initial_paths
        ]
        config["batching"] = "indexed"
    config_path = args.out / "training_config.json"
    if config_path.exists() and not args.resume:
        raise ValueError("Output already contains a run; use --resume or a new --out")
    if args.resume and config_path.exists():
        previous = json.loads(config_path.read_text())
        if previous != config:
            raise ValueError("Resume config/data differs from prior run")
    # Reject an incompatible restart before replacing validation evidence.
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "validation.npz", **val, traj_normalized=np.int32(1))
    config_path.write_text(json.dumps(config, indent=2), encoding="utf8")
    print(json.dumps(config), flush=True)
    cv_ade = _cv_exp01_ade_2s()
    paths, rows = [], []
    for i in range(args.members):
        seed = args.seed + 1009 * (i + 1)
        path = args.out / "members" / f"member_{i:02d}.npz"
        log = path.with_suffix(".json")
        if args.resume and path.exists() and log.exists():
            row = json.loads(log.read_text())
            if row["seed"] != seed:
                raise ValueError("Resume seed mismatch")
        else:
            rng = np.random.default_rng(seed)
            indices = rng.integers(len(train["hist_traj"]), size=len(train["hist_traj"]))
            boot = {k: v[indices].copy() for k, v in train.items()}
            # Each member gets 1/2/3 independent frame-consistent noise/mirror
            # passes, in addition to the original on-the-fly augmentation.
            torch.manual_seed(seed)
            tensors = [torch.from_numpy(boot[k]) for k in ("hist_traj", "lane_ctx", "future_xy")]
            for _ in range(1 + i % 3):
                tensors = list(_augment_batch(*tensors))
            boot = dict(
                zip(
                    ("hist_traj", "lane_ctx", "future_xy"),
                    [t.numpy() for t in tensors],
                    strict=True,
                )
            )
            print(f"START member={i} seed={seed}", flush=True)
            row = train_and_verify_one(
                boot,
                val,
                use_lane=True,
                hidden_dim=256,
                output_path=path,
                epochs_warmup=args.epochs_warmup,
                epochs_nll=args.epochs_nll,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=seed,
                device=args.device,
                data_source=source,
                bench_iters=200,
                cv_synth_ade_2s=cv_ade,
                batching=config.get("batching", "dataloader"),
                initial_weights=initial_paths[i] if initial_paths else None,
            )
            row.update(
                seed=seed,
                bootstrap_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
                augmentation_passes=1 + i % 3,
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            log.write_text(json.dumps(row, indent=2), encoding="utf8")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["checkpoint_sha256"]:
            raise ValueError("Member checksum mismatch")
        paths.append(path)
        rows.append(row)
        print(json.dumps(row), flush=True)
    pack_ensemble(paths, args.out / "deep_ensemble_h256.npz")
    (args.out / "members_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
