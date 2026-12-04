# ruff: noqa: E402
"""Open-loop gates for the merged ensemble on the original validation files.

Checkpoint selection inside training uses the balanced pool. This script
scores the untouched Waymo fixed validation set and the untouched LiDAR
validation set. The Waymo gate is ADE4 within 5% of PR 28's 1.1758 m.
LiDAR closed-loop phantom braking is ``exp10`` with ``--ensemble-weights``,
not this ADE.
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

from pbs.prediction.ensemble import EnsemblePredictor, decompose_uncertainty
from pbs.prediction.neural import gaussian_nll_2d

WAYMO_ADE4_REFERENCE = 1.1758
WAYMO_ADE4_LIMIT = WAYMO_ADE4_REFERENCE * 1.05


def displacement_metrics(mean: np.ndarray, std: np.ndarray, future: np.ndarray) -> dict[str, float]:
    err = np.linalg.norm(np.asarray(mean) - np.asarray(future), axis=-1)
    return {
        "n": int(len(future)),
        "ade_2s": float(err[:, :20].mean()),
        "ade_4s": float(err.mean()),
        "nll": float(gaussian_nll_2d(mean, std, future).mean()),
    }


def predict_split(predictor: EnsemblePredictor, data: dict[str, np.ndarray], batch: int = 4096):
    means, stds = [], []
    hist, lane = data["hist_traj"], data["lane_ctx"]
    for start in range(0, len(hist), batch):
        stop = start + batch
        mu, sd = predictor.forward_batch(hist[start:stop], lane[start:stop])
        means.append(mu)
        stds.append(sd)
    return np.concatenate(means), np.concatenate(stds)


def uncertainty_identity_gap(predictor: EnsemblePredictor, data: dict[str, np.ndarray]) -> float:
    n = min(256, len(data["hist_traj"]))
    hist = data["hist_traj"][:n]
    lane = data["lane_ctx"][:n]
    _, std = predictor.forward_batch(hist, lane)
    mean, aleatoric, epistemic = decompose_uncertainty(
        predictor._member_means, predictor._member_stds
    )
    del mean
    return float(np.max(np.abs(np.hypot(aleatoric, epistemic) - std)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--waymo-val", type=Path, required=True)
    parser.add_argument("--lidar-val", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    predictor = EnsemblePredictor(args.weights, use_lane=True, name="merged_ensemble")
    report = {"weights": str(args.weights), "member_count": int(predictor.member_count)}
    gaps = []
    for name, path in (("waymo", args.waymo_val), ("lidar", args.lidar_val)):
        data = load_npz_dataset(path)
        mean, std = predict_split(predictor, data)
        metrics = displacement_metrics(mean, std, data["future_xy"])
        metrics["identity_gap"] = uncertainty_identity_gap(predictor, data)
        gaps.append(metrics["identity_gap"])
        report[name] = metrics
    report["waymo_ade4_limit"] = WAYMO_ADE4_LIMIT
    report["waymo_ade4_gate"] = bool(report["waymo"]["ade_4s"] <= WAYMO_ADE4_LIMIT)
    report["identity_gate"] = bool(max(gaps) <= 1e-6)
    text = json.dumps(report, indent=2)
    print(text, flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf8")
    if not report["identity_gate"]:
        raise SystemExit("ensemble variance identity failed")


if __name__ == "__main__":
    main()
