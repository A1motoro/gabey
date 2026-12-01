"""Verify final GPU model and experiment artifacts against idea2 requirements."""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from pbs.prediction import EnsemblePredictor


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(run):
    run = Path(run)
    config = json.loads((run / "training_config.json").read_text())
    require(config["device"] == "cuda" and bool(config["gpu"]), "Actual GPU training required")
    require(config["members"] == 10, "Exactly ten independent members required")
    require(
        config["epochs_warmup"] >= 25 and config["epochs_nll"] >= 35,
        "Both full training stages required",
    )
    rows = json.loads((run / "members_summary.json").read_text())
    require(len(rows) == 10, "Missing member training evidence")
    require(len({r["bootstrap_sha256"] for r in rows}) == 10, "Bootstrap draws must be distinct")
    model = EnsemblePredictor(run / "deep_ensemble_h256.npz")
    require(
        model.member_count == 10 and model.hidden_dim == 256 and model.n_res_blocks == 2,
        "Final ensemble must contain ten unchanged h256 networks",
    )
    with np.load(run / "deep_ensemble_h256.npz", allow_pickle=False) as z:
        bundle = {k: z[k] for k in z.files}
    for i, row in enumerate(rows):
        require(row["seed"] == config["seed"] + 1009 * (i + 1), "Member seed mismatch")
        require(
            config["epochs_warmup"]
            < row["best_epoch"]
            <= config["epochs_warmup"] + config["epochs_nll"],
            "Best epoch outside NLL stage",
        )
        require(
            np.isfinite(row["numpy_parity_max_diff"]) and row["numpy_parity_max_diff"] <= 1e-3,
            "Member failed PyTorch/NumPy parity",
        )
        member_path = run / "members" / f"member_{i:02d}.npz"
        require(
            hashlib.sha256(member_path.read_bytes()).hexdigest() == row["checkpoint_sha256"],
            "Checkpoint checksum mismatch",
        )
        with np.load(member_path, allow_pickle=False) as z:
            metadata = json.loads(str(z["metadata_json"]))
            require(
                metadata["seed"] == row["seed"] and metadata["hidden_dim"] == 256,
                "Member checkpoint metadata mismatch",
            )
            for key in z.files:
                require(
                    np.array_equal(z[key], bundle[f"member_{i}__{key}"]), "Bundle/member mismatch"
                )
    with np.load(run / "validation.npz", allow_pickle=False) as z:
        data = {k: z[k] for k in ("hist_traj", "lane_ctx", "future_xy")}
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(data[key]).tobytes())
    require(digest.hexdigest() == config["val_sha256"], "Validation evidence changed")
    hist, lane = data["hist_traj"][:8], data["lane_ctx"][:8]
    mean, a, e = model.forward_components(hist, lane)
    pairs = [m.forward_batch(hist, lane) for m in model.members]
    member_mu = np.stack([p[0] for p in pairs])
    member_std = np.stack([p[1] for p in pairs])
    np.testing.assert_allclose(mean, member_mu.mean(axis=0), atol=1e-4)
    np.testing.assert_allclose(a**2, np.mean(member_std**2, axis=0), atol=1e-4)
    np.testing.assert_allclose(
        e**2, np.mean((member_mu - member_mu.mean(axis=0)) ** 2, axis=0), atol=1e-4
    )
    _, total = model.forward_batch(hist, lane)
    np.testing.assert_allclose(total**2, a**2 + e**2, atol=1e-8)
    require("torch" not in sys.modules, "Online inference must not import PyTorch")
    exp = run / "experiment"
    summary = json.loads((exp / "summary.json").read_text())
    require(
        summary["complete"] and not summary["smoke_only"] and summary["members"] == 10,
        "Final experiment incomplete or smoke-only",
    )
    scenes = [f"ood_cut_in_g{gap}_r{rel}" for gap in (8, 12, 20, 30) for rel in (6, 9, 12)]
    scenes += ["normal_cut_in", "occluded_cut_in", "adjacent_partial_occlusion", "normal_cruise"]
    variants = (
        "cv",
        "single_ua",
        "ensemble_mean",
        "ensemble_alea",
        "ensemble_epi",
        "ensemble_total",
    )
    expected = set()
    for scene in scenes:
        modes = ["truth", "short2", "short3", "gaussian"]
        if scene in ("normal_cut_in", "occluded_cut_in", "adjacent_partial_occlusion"):
            modes.append("lidar")
        expected.update((scene, mode, variant) for mode in modes for variant in variants)
    closed = pd.read_csv(exp / "closed_loop.csv")
    actual = list(closed[["scenario", "observation", "model"]].itertuples(index=False, name=None))
    require(
        len(actual) == len(expected) and set(actual) == expected,
        "Closed-loop grid incomplete or contains duplicate cells",
    )
    require(summary["n_closed_loop_runs"] == len(expected), "Summary/grid mismatch")
    timeline = pd.read_csv(exp / "decision_timelines.csv")
    require(len(timeline) == len(expected) * 80, "Missing executed decision timeline rows")
    val = pd.read_csv(exp / "validation.csv")
    require(set(val.members) == {1, 3, 5, 10}, "Missing ensemble-size calibration ablations")
    require(
        np.isfinite(val.select_dtypes(include="number")).all().all(), "Invalid validation metrics"
    )
    require(len(pd.read_csv(exp / "individual_members.csv")) == 10, "Missing per-member scores")
    transfer = pd.read_csv(exp / "waymo_transfer.csv")
    require(
        len(transfer) > 0 and summary["n_waymo_slices"] == len(transfer),
        "Missing frozen Waymo transfer evidence",
    )
    require((exp / "uncertainty.png").is_file(), "Missing experiment figure")
    result = {
        "verified": True,
        "gpu": config["gpu"],
        "members": 10,
        "closed_loop_runs": len(expected),
        "waymo_slices": len(transfer),
        "latency": summary["latency"],
    }
    (run / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/idea2")
    print(json.dumps(verify(parser.parse_args().run), indent=2))
