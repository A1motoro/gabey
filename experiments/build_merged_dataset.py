# ruff: noqa: E402
"""Build Waymo + LiDAR pools for the merged 10-member ensemble.

By default each pool is balanced. An explicit Waymo training count retains
all LiDAR training windows and changes only the training mix. Sampling is
without replacement. Score the original validation files with
``experiments/eval_merged_open_loop.py``.
"""

from __future__ import annotations

import argparse
import hashlib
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
    return sample_pair(left, right, n, n, rng), n


def sample_pair(
    left: dict[str, np.ndarray],
    right: dict[str, np.ndarray],
    n_left: int,
    n_right: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    a, b, order = sample_indices(
        len(left["hist_traj"]), len(right["hist_traj"]), n_left, n_right, rng
    )
    return {key: np.concatenate((left[key][a], right[key][b]), axis=0)[order] for key in KEYS}


def sample_indices(n_src_left, n_src_right, n_left, n_right, rng):
    for count, source_count in ((n_left, n_src_left), (n_right, n_src_right)):
        if not 1 <= count <= source_count:
            raise ValueError(f"requested {count} windows from a source with {source_count} windows")
    return (
        rng.choice(n_src_left, size=n_left, replace=False),
        rng.choice(n_src_right, size=n_right, replace=False),
        rng.permutation(n_left + n_right),
    )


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
    waymo_train_count: int | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    if waymo_train_count is None:
        train, n_lidar = balance_pair(waymo_train, lidar_train, rng)
        waymo_train_count = n_lidar
    else:
        n_lidar = len(lidar_train["hist_traj"])
        train = sample_pair(waymo_train, lidar_train, waymo_train_count, n_lidar, rng)
        # Keep the selection pool identical across explicit training mixes and the
        # balanced baseline. Replay only the baseline sampling, without copying arrays.
        rng = np.random.default_rng(seed)
        n_waymo = len(waymo_train["hist_traj"])
        n_balance = min(n_waymo, n_lidar)
        sample_indices(n_waymo, n_lidar, n_balance, n_balance, rng)
    val, n_val = balance_pair(waymo_val, lidar_val, rng)
    return {
        "train": train,
        "val": val,
        "per_source_train": n_lidar if n_lidar == waymo_train_count else None,
        "sampled_waymo_train": waymo_train_count,
        "sampled_lidar_train": n_lidar,
        "per_source_val": n_val,
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waymo-train", type=Path, required=True)
    parser.add_argument("--waymo-val", type=Path, required=True)
    parser.add_argument("--lidar-train", type=Path, required=True)
    parser.add_argument("--lidar-val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument(
        "--reuse", action="store_true", help="Check inputs for a saved training pool"
    )
    parser.add_argument(
        "--waymo-train-count",
        type=int,
        help="Sample this many Waymo training windows and retain all LiDAR training windows",
    )
    parser.add_argument(
        "--allow-small",
        action="store_true",
        help=f"Allow a Waymo train file smaller than {MIN_WAYMO_TRAIN} windows",
    )
    args = parser.parse_args()

    inputs = {
        "waymo_train": args.waymo_train,
        "waymo_val": args.waymo_val,
        "lidar_train": args.lidar_train,
        "lidar_val": args.lidar_val,
    }
    manifest_path = args.out / "manifest.json"
    input_hashes = {name: file_sha256(path) for name, path in inputs.items()}
    if args.reuse:
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        if (manifest["seed"], manifest.get("requested_waymo_train")) != (
            args.seed,
            args.waymo_train_count,
        ):
            raise SystemExit("Resume dataset sampling differs from the saved pool")
        if "input_sha256" in manifest:
            if manifest["input_sha256"] != input_hashes:
                raise SystemExit("Resume input hashes differ from the saved pool")
        elif any(Path(manifest[name]).resolve() != path.resolve() for name, path in inputs.items()):
            raise SystemExit("Resume inputs for this legacy pool must use the original paths")
        if not all((args.out / name).is_file() for name in ("train.npz", "val.npz")):
            raise SystemExit("Saved training pool is missing train.npz or val.npz")
        print(f"Reusing training pool {args.out}", flush=True)
        return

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

    if args.waymo_train_count is not None and not 1 <= args.waymo_train_count <= n_waymo:
        parser.error(f"--waymo-train-count must be between 1 and {n_waymo}")
    built = build_merged_datasets(
        waymo_train,
        waymo_val,
        lidar_train,
        lidar_val,
        seed=args.seed,
        waymo_train_count=args.waymo_train_count,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    save_contract_npz(args.out / "train.npz", built["train"])
    save_contract_npz(args.out / "val.npz", built["val"])
    manifest = {
        "seed": int(args.seed),
        **{name: str(path) for name, path in inputs.items()},
        "input_sha256": input_hashes,
        "requested_waymo_train": args.waymo_train_count,
        "waymo_train_count": n_waymo,
        "waymo_val_count": len(waymo_val["hist_traj"]),
        "lidar_train_count": len(lidar_train["hist_traj"]),
        "lidar_val_count": len(lidar_val["hist_traj"]),
        "per_source_train": built["per_source_train"],
        "sampled_waymo_train": built["sampled_waymo_train"],
        "sampled_lidar_train": built["sampled_lidar_train"],
        "per_source_val": built["per_source_val"],
        "train_count": len(built["train"]["hist_traj"]),
        "val_count": len(built["val"]["hist_traj"]),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
