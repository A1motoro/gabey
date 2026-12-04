"""Train the LiDAR-robust PhysicsAnchoredResMLP (h256) on perception-aware data (Plan 3).

Reuses the exact architecture, two-stage training protocol (Stage 1 time-weighted
Smooth L1 + Stage 2 heteroscedastic Gaussian NLL), and 5-dimensional verification
from ``experiments/train_waymo_neural.py`` without altering default clean weights.

Supports ``--noise-prob`` (default ``0.3`` matching ``train_waymo_neural.py``;
set ``--noise-prob 0.0`` for Run 3 to disable the secondary synthetic Gaussian
augmentation while preserving all physical 2D LiDAR noise/artifacts in the
dataset and the 50% left-right mirror flip).

Exports ``waymo_nn_lidar.npz`` (< 1.2 MB) which plugs directly into
``NeuralPredictor(weights_path=...)`` with zero runtime PyTorch dependency.
"""

from __future__ import annotations

# Direct-script execution needs ROOT/src and ROOT/experiments on sys.path.
# ruff: noqa: E402

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import torch

import train_waymo_neural as twn
from pbs.prediction.features import HISTORY_STEPS, TRAJ_POS_SCALE, TRAJ_VEL_SCALE

DEFAULT_TRAIN_NPZ = ROOT / "data/lidar_train.npz"
DEFAULT_VAL_NPZ = ROOT / "data/lidar_val.npz"
DEFAULT_OUTPUT = ROOT / "src/pbs/prediction/weights/waymo_nn_lidar.npz"
DEFAULT_LOG_DIR = ROOT / "outputs/logs/lidar_robust_nn"


def _make_augment_fn(noise_prob: float):
    """Build batch augmentation with configurable secondary Gaussian noise probability.

    Always preserves the 50% left-right mirror flip across +x.
    When ``noise_prob == 0.0``, skips only the secondary synthetic Gaussian
    jitter so physical 2D LiDAR artifacts in the dataset are learned without
    artificial variance inflation.
    """
    p_noise = float(noise_prob)
    if not (0.0 <= p_noise <= 1.0):
        raise ValueError(f"noise_prob must be in [0.0, 1.0], got {noise_prob}")

    def _augment(
        bx_traj: torch.Tensor, bx_lane: torch.Tensor | None, by: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        traj = bx_traj.clone()
        lane = None if bx_lane is None else bx_lane.clone()
        y = by.clone()
        bsz = traj.shape[0]
        dev = traj.device

        # 1. 50% left-right mirror flip across +x axis (always kept)
        flip = torch.rand(bsz, device=dev) < 0.5
        if flip.any():
            traj[flip, :, 1] = -traj[flip, :, 1]
            traj[flip, :, 3] = -traj[flip, :, 3]
            traj[flip, :, 5] = -traj[flip, :, 5]
            y[flip, :, 1] = -y[flip, :, 1]
            if lane is not None:
                lane[flip, 0] = -lane[flip, 0]
                lane[flip, 2] = -lane[flip, 2]
                lane[flip, 4] = -lane[flip, 4]
                lane[flip, 7::2] = -lane[flip, 7::2]

        # 2. Optional secondary physically consistent synthetic Gaussian noise
        if p_noise > 0.0:
            noisy = torch.rand(bsz, device=dev) < p_noise
            if noisy.any():
                n_cnt = int(noisy.sum().item())
                eps_pos = torch.randn(n_cnt, HISTORY_STEPS, 2, device=dev) * 0.08
                eps0 = eps_pos[:, -1:, :]
                dtheta0 = torch.randn(n_cnt, 1, device=dev) * 0.02

                past_xy_m = traj[noisy, :-1, 0:2] * TRAJ_POS_SCALE + (eps_pos[:, :-1, :] - eps0)
                traj[noisy, :-1, 0:2] = twn._rotate_2d_torch(past_xy_m, -dtheta0) / TRAJ_POS_SCALE
                traj[noisy, -1, 0:2] = 0.0

                y[noisy] = twn._rotate_2d_torch(y[noisy] - eps0, -dtheta0)

                traj[noisy, :-1, 2:4] += (
                    torch.randn(n_cnt, HISTORY_STEPS - 1, 2, device=dev) * (0.15 / TRAJ_VEL_SCALE)
                )
                traj[noisy, -1, 2] += torch.randn(n_cnt, device=dev) * (0.15 / TRAJ_VEL_SCALE)
                traj[noisy, -1, 3] = 0.0
                traj[noisy, -1, 4] = 1.0
                traj[noisy, -1, 5] = 0.0

                if lane is not None:
                    lane[noisy, 0] += eps0[:, 0, 1] / 3.5
                    lane[noisy, 1] += torch.randn(n_cnt, device=dev) * (0.15 / 20.0)
                    lane[noisy, 2] += torch.randn(n_cnt, device=dev) * (0.15 / 5.0)
                    c0 = torch.cos(-dtheta0[:, 0])
                    s0 = torch.sin(-dtheta0[:, 0])
                    old_c, old_s = lane[noisy, 3].clone(), lane[noisy, 4].clone()
                    lane[noisy, 3] = old_c * c0 + old_s * s0
                    lane[noisy, 4] = old_s * c0 - old_c * s0
                    look = lane[noisy, 6:].view(n_cnt, -1, 2) * 40.0 - eps0
                    lane[noisy, 6:] = (twn._rotate_2d_torch(look, -dtheta0) / 40.0).reshape(
                        n_cnt, -1
                    )

        return traj, lane, y

    return _augment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-npz", type=Path, default=DEFAULT_TRAIN_NPZ)
    parser.add_argument("--val-npz", type=Path, default=DEFAULT_VAL_NPZ)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs-warmup", type=int, default=25)
    parser.add_argument("--epochs-nll", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--noise-prob",
        type=float,
        default=0.3,
        help="Probability of secondary synthetic Gaussian noise in training loop (0.0 disables it)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--bench-iters", type=int, default=1000)
    args = parser.parse_args()

    if not args.train_npz.is_file() or not args.val_npz.is_file():
        raise FileNotFoundError(
            f"LiDAR dataset not found ({args.train_npz} / {args.val_npz}). "
            "Run `python experiments/generate_lidar_dataset.py` first."
        )

    device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    train_data = twn.load_npz_dataset(args.train_npz)
    val_data = twn.load_npz_dataset(args.val_npz)
    cv_synth_ade_2s = twn._cv_exp01_ade_2s()

    orig_augment = twn._augment_batch
    twn._augment_batch = _make_augment_fn(args.noise_prob)
    try:
        row = twn.train_and_verify_one(
            train_data,
            val_data,
            use_lane=True,
            hidden_dim=args.hidden_dim,
            output_path=args.output,
            epochs_warmup=args.epochs_warmup,
            epochs_nll=args.epochs_nll,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            device=device,
            data_source=f"lidar_npz:{args.train_npz.name}:noise{args.noise_prob:g}",
            bench_iters=args.bench_iters,
            cv_synth_ade_2s=cv_synth_ade_2s,
        )
    finally:
        twn._augment_batch = orig_augment

    row["noise_prob"] = float(args.noise_prob)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.log_dir / "train_summary.json"
    summary_path.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(row, indent=2, ensure_ascii=False))
    print(f"[SAVED] LiDAR-robust checkpoint -> {args.output}")


if __name__ == "__main__":
    main()
