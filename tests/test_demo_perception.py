"""The comparison must replay each panel's own sensors and the forecasts it used."""

import numpy as np
import pytest

from pbs.data.perception_scenarios import adjacent_partial_occlusion, occluded_cut_in
from pbs.demo.service import simulate
from pbs.perception import PerceptionPipeline
from pbs.prediction.neural import NeuralPredictor
from pbs.risk.assessors import PredictiveAssessor
from pbs.sim.policy import StagedBrakingPolicy
from pbs.sim.simulator import run_sim


@pytest.mark.parametrize("fixture", [occluded_cut_in, adjacent_partial_occlusion])
@pytest.mark.parametrize("latency", [0.0, 0.2])
def test_same_nn_different_inputs_match_direct_pr24(fixture, latency):
    options = dict(
        scene_id=fixture.__name__,
        left_system="nn_ua",
        right_system="nn_ua",
        vehicle_width=2.0,
        policy="staged",
    )
    # The PR fixtures start at t=0; delayed original-trajectory input requires prehistory.
    source = "lidar" if latency else "trajectory"
    panels = simulate(
        {**options, "left_input": source, "right_input": "lidar"}, latency=latency
    )["panels"]
    left, right = panels["left"], panels["right"]
    if not latency:
        baseline = simulate(options)["systems"]["nn_ua"]
        for key in ("trace", "ttc", "action", "first_collision_t", "summary"):
            assert left[key] == baseline[key]

    history_outputs = []

    class Predictor(NeuralPredictor):
        def predict(self, history, horizon, dt):
            forecast = super().predict(history, horizon, dt)
            history_outputs.append((history, forecast))
            return forecast

    pipeline = PerceptionPipeline(record_frames=True)
    log = run_sim(
        fixture(),
        PredictiveAssessor(Predictor(use_lane=True), uncertainty_scale=1.0),
        StagedBrakingPolicy(),
        duration=8,
        vehicle_width=2,
        horizon=30,
        perception_model=pipeline,
        latency=latency,
    )
    assert right["action"] == log.action
    assert right["first_collision_t"] == log.first_collision_t
    assert right["ttc"] == [x if np.isfinite(x) else None for x in log.ttc]
    assert right["summary"]["brake_onset_t"] == next(
        (t for t, a in zip(log.t, log.action, strict=True) if "brake" in a), None
    )
    assert right["scans"][0]["detections"] and not right["scans"][0]["tracks"]
    for frame, scan in zip(pipeline.frames, right["scans"], strict=True):
        assert scan["t"] == frame.t
        assert scan["ego_heading"] == frame.ego_heading
        np.testing.assert_allclose(scan["ego_xy"], frame.ego_xy)
        np.testing.assert_allclose(scan["points"], frame.points.tolist())
        assert [t["id"] for t in scan["tracks"]] == [t.history.agent_id for t in frame.tracks]
    for (history, forecast), frame in zip(history_outputs, right["trace"], strict=True):
        assert frame["agent_id"] == history.agent_id
        assert frame["observed"]["t"] == history.t.tolist()
        assert frame["t"] - history.t[-1] == pytest.approx(latency)
        np.testing.assert_allclose(frame["predicted"], forecast)
    assert right["trace"] and right["trace"][0]["t"] >= 0.1 + latency - 1e-9
    if not latency:
        assert not np.allclose(left["x"], right["x"])
    for panel in panels.values():
        np.testing.assert_allclose(
            [s["ego_xy"] for s in panel["scans"]], np.column_stack((panel["x"], panel["y"]))
        )


def test_reference_scans_match_lidar_while_ego_poses_match_on_turn():
    options = dict(
        scene_id="waymo_turn",
        left_system="nn_ua",
        right_system="nn_ua",
        vehicle_width=2,
        policy="staged",
        left_input="trajectory",
        right_input="lidar",
    )
    panels = simulate(options)["panels"]
    for a, b in zip(panels["left"]["scans"], panels["right"]["scans"], strict=True):
        if a["ego_xy"] == b["ego_xy"]:
            assert a == b


def test_oracle_allows_reference_scan_and_rejects_lidar():
    options = dict(scene_id="waymo_close", left_system="oracle", right_system="nn_ua")
    result = simulate({**options, "left_input": "trajectory", "right_input": "lidar"})
    assert result["panels"]["left"]["scans"]
    with pytest.raises(ValueError, match="Oracle"):
        simulate({**options, "left_input": "lidar"})
