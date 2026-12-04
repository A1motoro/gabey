"""Self-contained unit tests for highD and WOMD-LiDAR real-data adapters."""

from __future__ import annotations

# Allow running tests directly without editable install by adding experiments/ to sys.path.
# ruff: noqa: E402

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import generate_lidar_dataset as gld
from pbs.data.highd import discover_recordings, extract_recording_scenarios
from pbs.data.womd_lidar import frozen_test_scenario_ids
from pbs.perception import Lidar2DSensor, PerceptionPipeline
from pbs.prediction import NeuralPredictor
from pbs.prediction.features import HISTORY_STEPS, LANE_FEATURE_DIM
from pbs.prediction.neural import MODEL_HORIZON
from pbs.risk.assessors import PredictiveAssessor
from pbs.sim.policy import StagedBrakingPolicy
from pbs.sim.simulator import run_sim


def _write_synthetic_highd_recording(out_dir: Path, rec_id: str) -> None:
    """Create a minimal valid 25 Hz highD recording triplet with both driving directions."""
    fps = 25
    n_frames = 181  # 7.2 s
    frames = np.arange(1, n_frames + 1, dtype=int)
    t = (frames - 1) / float(fps)

    # Upper markings: [8.51, 12.59, 16.43] -> centers 10.55, 14.51 (width ~3.96 m)
    # Lower markings: [21.00, 24.96, 28.80] -> centers 22.98, 26.88 (width ~3.90 m)
    pd.DataFrame(
        [
            {
                "id": int(rec_id),
                "frameRate": fps,
                "locationId": 1,
                "speedLimit": -1.0,
                "month": "09.2017",
                "weekDay": "Tue",
                "startTime": "08:38",
                "duration": 10.0,
                "totalDrivenDistance": 1000.0,
                "totalDrivenTime": 50.0,
                "numVehicles": 5,
                "numCars": 4,
                "numTrucks": 1,
                "upperLaneMarkings": "8.51;12.59;16.43",
                "lowerLaneMarkings": "21.00;24.96;28.80",
            }
        ]
    ).to_csv(out_dir / f"{rec_id}_recordingMeta.csv", index=False)

    # Vehicle definitions (center trajectories -> converted to highD top-left corner x, y):
    # Dir 2 (moving +x):
    #   id=1: ego Car in lower outer lane (cy=26.88), v=+20 m/s
    #   id=2: cutter Car 20 m ahead in left lane (cy=22.98 -> +y left), +0.4 m/s (+y_img)
    #   id=3: Truck 45 m ahead in ego lane (length=16.0, width=2.5), v=+18 m/s
    # Dir 1 (moving -x):
    #   id=4: ego Car in upper outer lane (cy=10.55), v=-20 m/s
    #   id=5: cutter Car 20 m ahead (-x) in left lane (cy=14.51 -> +y left), -0.4 m/s (-y_img)
    z0 = np.zeros_like(t)
    c20 = np.full_like(t, 20.0)
    cm20 = np.full_like(t, -20.0)
    specs = [
        # (id, length, width, cls, dir, num_lc, cx(t), cy(t), vx_raw, vy_raw)
        (1, 4.8, 2.0, "Car", 2, 0, 50.0 + 20.0 * t, np.full_like(t, 26.88), c20, z0),
        (2, 4.6, 2.0, "Car", 2, 1, 70.0 + 20.0 * t, 22.98 + 0.4 * t, c20, np.full_like(t, 0.4)),
        (3, 16.0, 2.5, "Truck", 2, 0, 95.0 + 18.0 * t, np.full_like(t, 26.88), c20 - 2.0, z0),
        (4, 4.8, 2.0, "Car", 1, 0, 350.0 - 20.0 * t, np.full_like(t, 10.55), cm20, z0),
        (5, 4.6, 2.0, "Car", 1, 1, 330.0 - 20.0 * t, 14.51 - 0.4 * t, cm20, np.full_like(t, -0.4)),
    ]

    meta_rows = []
    track_rows = []
    for tid, length, width, cls, direction, num_lc, cx, cy, vxr, vyr in specs:
        meta_rows.append(
            {
                "id": tid,
                "width": length,
                "height": width,
                "initialFrame": 1,
                "finalFrame": n_frames,
                "numFrames": n_frames,
                "class": cls,
                "drivingDirection": direction,
                "traveledDistance": float(abs(cx[-1] - cx[0])),
                "minXVelocity": float(np.min(np.abs(vxr))),
                "maxXVelocity": float(np.max(np.abs(vxr))),
                "meanXVelocity": float(np.mean(vxr)),
                "minDHW": -1.0,
                "minTHW": -1.0,
                "minTTC": -1.0,
                "numLaneChanges": num_lc,
            }
        )
        # Convert center -> highD top-left corner
        x_tl = cx - 0.5 * length
        y_tl = cy - 0.5 * width
        for f, xv, yv, vx, vy in zip(frames, x_tl, y_tl, vxr, vyr, strict=True):
            track_rows.append(
                {
                    "frame": int(f),
                    "id": tid,
                    "x": float(xv),
                    "y": float(yv),
                    "width": length,
                    "height": width,
                    "xVelocity": float(vx),
                    "yVelocity": float(vy),
                }
            )

    pd.DataFrame(meta_rows).to_csv(out_dir / f"{rec_id}_tracksMeta.csv", index=False)
    pd.DataFrame(track_rows).to_csv(out_dir / f"{rec_id}_tracks.csv", index=False)


def test_highd_right_handed_coordinates_and_truck_sizes(tmp_path: Path):
    _write_synthetic_highd_recording(tmp_path, "01")
    assert discover_recordings(tmp_path) == ["01"]

    scenarios = extract_recording_scenarios(tmp_path, "01", max_scenarios=10, duration=7.0, seed=0)
    assert len(scenarios) == 2

    by_dir = {sc.params["driving_direction"]: sc for sc in scenarios}
    assert set(by_dir.keys()) == {1, 2}

    # Check BOTH driving directions produce identical right-handed geometry:
    # cutter starts 20 m ahead (+x), ~3.9 m to ego's LEFT (+y), moving right (-y) at -0.4 m/s!
    for direction, sc in by_dir.items():
        assert sc.ego_start == (0.0, 0.0, 0.0, 20.0)
        assert sc.dt == 0.1
        assert sc.params["has_lane_change_neighbor"] is True
        cutter_id = f"highd_01_v{2 if direction == 2 else 5}"
        cutter = next(ag for ag in sc.agents if ag.agent_id == cutter_id)
        assert len(cutter.t) == 71
        assert np.isclose(cutter.t[-1], 7.0)
        assert np.isclose(cutter.x[0], 20.0, atol=1e-4)
        assert cutter.y[0] > 3.5  # driver's left is +y in both directions!
        assert cutter.y[-1] < cutter.y[0] - 2.5  # moving rightward toward ego's lane
        assert cutter.heading[0] < 0.0  # steering rightward (-y)
        assert np.isclose(cutter.v[0], np.hypot(20.0, 0.4), atol=1e-4)

    # Verify truck dimensions (16.0 m x 2.5 m) are preserved in agent_sizes!
    sc_dir2 = by_dir[2]
    assert sc_dir2.params["has_truck"] is True
    assert sc_dir2.params["agent_sizes"]["highd_01_v3"] == (16.0, 2.5)

    # Verify highD Scenario runs end-to-end in PerceptionPipeline + shipped LiDAR weights.
    lidar_weights = ROOT / "src/pbs/prediction/weights/waymo_nn_lidar.npz"
    pipe = PerceptionPipeline(sensor=Lidar2DSensor(n_beams=360, range_noise_std=0.02, seed=1))
    assessor = PredictiveAssessor(
        NeuralPredictor(weights_path=lidar_weights, use_lane=True),
        uncertainty_scale=0.0,
    )
    log = run_sim(
        sc_dir2, assessor, StagedBrakingPolicy(), duration=6.0, horizon=30, perception_model=pipe
    )
    assert len(log.t) > 10


def test_generate_dataset_highd_strict_recording_split(tmp_path: Path):
    hd_dir = tmp_path / "highd"
    hd_dir.mkdir()
    _write_synthetic_highd_recording(hd_dir, "01")
    _write_synthetic_highd_recording(hd_dir, "02")

    out_dir = tmp_path / "out"
    summary = gld.generate_dataset(
        {},
        out_dir=out_dir,
        seed=42,
        val_ratio=0.5,
        stride_steps=5,
        workers=1,
        highd_dir=hd_dir,
        highd_per_rec=4,
        prefix="hd_only",
    )

    assert summary["highd"]["n_recordings"] == 2
    assert set(summary["highd"]["train_recordings"]).isdisjoint(
        set(summary["highd"]["val_recordings"])
    )

    with np.load(out_dir / "hd_only_train.npz", allow_pickle=False) as zt, np.load(
        out_dir / "hd_only_val.npz", allow_pickle=False
    ) as zv:
        for z in (zt, zv):
            n = len(z["hist_traj"])
            assert n > 0
            assert z["hist_traj"].shape == (n, HISTORY_STEPS, 6)
            assert z["lane_ctx"].shape == (n, LANE_FEATURE_DIM)
            assert z["future_xy"].shape == (n, MODEL_HORIZON, 2)
            assert np.isfinite(z["hist_traj"]).all()
            assert np.isfinite(z["lane_ctx"]).all()
            assert np.isfinite(z["future_xy"]).all()
            assert np.all(z["is_lidar"] == 1)
            assert float(np.mean(z["obs_gt_err_m"])) > 0.05

        train_recs = {sid.split("_")[1] for sid in zt["scenario_id"].tolist()}
        val_recs = {sid.split("_")[1] for sid in zv["scenario_id"].tolist()}
        assert train_recs.isdisjoint(val_recs)


def test_womd_frozen_test_blacklist_contains_all_fixtures():
    blocked = frozen_test_scenario_ids()
    assert len(blocked) >= 12
    assert "6e86a639df5d4fa1" in blocked
    assert "b51cfccc51400468" in blocked
    assert "368ae7945c8202ec" in blocked
