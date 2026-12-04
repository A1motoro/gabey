# ruff: noqa: E402
"""Build a balanced Waymo + LiDAR pool for the merged 10-member ensemble.

The larger source in each split is subsampled without replacement so the
training pool, and the checkpoint-selection pool, are half clean Waymo and
half LiDAR. Original validation files are not rewritten; score those
separately with ``experiments/eval_merged_open_loop.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from train_waymo_neural import load_npz_dataset

KEYS = ("hist_traj", "lane_ctx", "future_xy")
MIN_WAYMO_TRAIN = 100_000


def balance_pair(
    left: dict[str, np.ndarray], right: dict[str, np.ndarray], rng: np.random.Generator
) -> tuple[dict[str, np.ndarray], int]:
    """Return a shuffled pool with ``min(len(left), len(right))`` rows from each source."""
    n_left = int(len(left["hist_traj"]))
    n_right = int(len(right["hist_traj"]))
    n = min(n_left, n_right)
    if n < 1:
        raise ValueError("both sources must contain at least one window")
    parts = []
    for data, n_src in ((left, n_left), (right, n_right)):
        idx = rng.choice(n_src, size=n, replace=False)
        parts.append({key: np.ascontiguousarray(data[key][idx]) for key in KEYS})
    order = rng.permutation(2 * n)
    merged = {key: np.concatenate([parts[0][key], parts[1][key]], axis=0)[order] for key in KEYS}
    return merged, n


def save_contract_npz(path: Path, data: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, traj_normalized=np.int32(1), **{key: data[key] for key in KEYS})


def build_merged_datasets(
    waymo_train: dict[str, np.ndarray],
    waymo_val: dict[str, np.ndarray],
    lidar_train: dict[str, np.ndarray],
    lidar_val: dict[str, np.ndarray],
    *,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    train, n_train = balance_pair(waymo_train, lidar_train, rng)
    val, n_val = balance_pair(waymo_val, lidar_val, rng)
    return {
        "train": train,
        "val": val,
        "per_source_train": n_train,
        "per_source_val": n_val,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waymo-train", type=Path, required=True)
    parser.add_argument("--waymo-val", type=Path, required=True)
    parser.add_argument("--lidar-train", type=Path, required=True)
    parser.add_argument("--lidar-val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument(
        "--allow-small",
        action="store_true",
        help=f"Allow a Waymo train file smaller than {MIN_WAYMO_TRAIN} windows",
    )
    args = parser.parse_args()

    waymo_train = load_npz_dataset(args.waymo_train)
    waymo_val = load_npz_dataset(args.waymo_val)
    lidar_train = load_npz_dataset(args.lidar_train)
    lidar_val = load_npz_dataset(args.lidar_val)
    n_waymo = len(waymo_train["hist_traj"])
    if n_waymo < MIN_WAYMO_TRAIN and not args.allow_small:
        raise SystemExit(
            f"Waymo train has {n_waymo} windows. The merged run expects the "
            f"million-window file (>= {MIN_WAYMO_TRAIN}). "
            "Pass --allow-small only for a smoke test."
        )

    built = build_merged_datasets(waymo_train, waymo_val, lidar_train, lidar_val, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    save_contract_npz(args.out / "train.npz", built["train"])
    save_contract_npz(args.out / "val.npz", built["val"])
    manifest = {
        "seed": int(args.seed),
        "waymo_train": str(args.waymo_train),
        "waymo_val": str(args.waymo_val),
        "lidar_train": str(args.lidar_train),
        "lidar_val": str(args.lidar_val),
        "waymo_train_count": n_waymo,
        "waymo_val_count": len(waymo_val["hist_traj"]),
        "lidar_train_count": len(lidar_train["hist_traj"]),
        "lidar_val_count": len(lidar_val["hist_traj"]),
        "per_source_train": built["per_source_train"],
        "per_source_val": built["per_source_val"],
        "train_count": len(built["train"]["hist_traj"]),
        "val_count": len(built["val"]["hist_traj"]),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
