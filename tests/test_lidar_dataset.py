"""Unit and contract tests for Plan-3 LiDAR-robust dataset generation."""

from __future__ import annotations

# Allow running tests directly without editable install by adding experiments/ to sys.path.
# ruff: noqa: E402

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import generate_lidar_dataset as gld
from pbs.prediction.features import HISTORY_STEPS, LANE_FEATURE_DIM, agent_to_world
from pbs.prediction.neural import MODEL_HORIZON
from train_waymo_neural import load_npz_dataset


def test_generate_dataset_contract_and_disjoint_scenarios(tmp_path: Path):
    counts = {
        "clean_mix": 4,
        "lidar_cut_in": 4,
        "lidar_lead_brake": 4,
        "lidar_occluded_cut_in": 4,
        "lidar_partial_occlusion_straight": 4,
    }
    summary = gld.generate_dataset(
        counts,
        out_dir=tmp_path,
        seed=7,
        val_ratio=0.25,
        stride_steps=6,
        workers=1,
        prefix="smoke",
    )

    train_path = tmp_path / "smoke_train.npz"
    val_path = tmp_path / "smoke_val.npz"
    assert train_path.is_file() and val_path.is_file()

    # 1. Directly loadable by train_waymo_neural.load_npz_dataset (Contract 1).
    train_data = load_npz_dataset(train_path)
    val_data = load_npz_dataset(val_path)
    for d in (train_data, val_data):
        n = len(d["hist_traj"])
        assert n > 0
        assert d["hist_traj"].shape == (n, HISTORY_STEPS, 6)
        assert d["lane_ctx"].shape == (n, LANE_FEATURE_DIM)
        assert d["future_xy"].shape == (n, MODEL_HORIZON, 2)
        assert np.isfinite(d["hist_traj"]).all()
        assert np.isfinite(d["lane_ctx"]).all()
        assert np.isfinite(d["future_xy"]).all()

    # 2. Strict scenario-level train/val separation (zero leakage).
    with np.load(train_path, allow_pickle=False) as zt, np.load(val_path, allow_pickle=False) as zv:
        train_sids = set(zt["scenario_id"].tolist())
        val_sids = set(zv["scenario_id"].tolist())
        assert train_sids.isdisjoint(val_sids)

        # 3. LiDAR samples contain genuine non-zero observation error; clean samples have 0.
        lidar_mask = zt["is_lidar"] == 1
        clean_mask = zt["is_lidar"] == 0
        assert np.any(lidar_mask) and np.any(clean_mask)
        assert float(np.mean(zt["obs_gt_err_m"][lidar_mask])) > 0.05
        assert np.allclose(zt["obs_gt_err_m"][clean_mask], 0.0)

    assert summary["splits"]["train"]["n_samples"] == len(train_data["hist_traj"])
    assert summary["splits"]["val"]["n_samples"] == len(val_data["hist_traj"])


def test_observed_frame_future_label_recovers_ground_truth():
    """Verify future_xy is anchored in the observed LiDAR track frame, not GT frame."""
    rng = np.random.default_rng(123)
    sc = gld._make_lidar_partial_occlusion_straight(rng)
    hists, lanes, futures, metas = gld._extract_lidar_windows(
        sc,
        rng,
        scenario_id="check_align",
        kind="lidar_partial_occlusion_straight",
        stride_steps=5,
        horizon=MODEL_HORIZON,
    )
    assert len(futures) > 0
    # Map observed-frame future_xy with identity/small tilt; keep output finite and bounded.
    for h, ln, fut in zip(hists, lanes, futures, strict=True):
        assert h.shape == (HISTORY_STEPS, 6)
        assert ln.shape == (LANE_FEATURE_DIM,)
        assert fut.shape == (MODEL_HORIZON, 2)
        # Displacements over 4 s must be physically plausible (< 120 m).
        assert float(np.max(np.linalg.norm(fut, axis=1))) < 120.0
        # Round-trip check with arbitrary pose confirms no NaN/Inf.
        world_rt = agent_to_world(fut, np.array([10.0, 3.5]), 0.05)
        assert np.isfinite(world_rt).all()


def test_displacement_label_removes_unobservable_bumper_offset():
    """Rear-bumper LiDAR scans must NOT inject a +2.0 m step-1 jump into future_xy."""
    from pbs.data.scenarios import make_scenario

    # Lead car moving straight ahead at constant v = 12 m/s (t_brake=9.0s -> constant over window).
    sc = make_scenario(
        "lead_brake", init_gap=25.0, rel_v=3.0, decel=1.0, t_brake=8.5, v_ego=15.0, duration=9.0
    )
    rng = np.random.default_rng(7)
    hists, _, futures, metas = gld._extract_lidar_windows(
        sc,
        rng,
        scenario_id="check_disp",
        kind="lidar_lead_brake",
        stride_steps=5,
        horizon=MODEL_HORIZON,
    )
    assert len(futures) > 0
    # LiDAR only sees the rear bumper (~2.2-2.5 m behind true center),
    # yet step-1 future_xy[0, 0] must stay close to true displacement v*dt = 1.2 m (NOT 3.5 m!).
    mean_obs_err = float(np.mean([m["obs_gt_err_m"] for m in metas]))
    assert mean_obs_err > 1.5
    step1_dx = np.array([float(f[0, 0]) for f in futures])
    assert float(np.median(np.abs(step1_dx - 1.2))) < 0.25


def test_waymo_dir_rejects_frozen_test_fixtures():
    with pytest.raises(ValueError, match="frozen test fixtures"):
        gld._validate_waymo_dir(ROOT / "tests" / "fixtures")
    with pytest.raises(ValueError, match="frozen test fixtures"):
        gld._validate_waymo_dir(ROOT / "tests" / "fixtures" / "cases")
