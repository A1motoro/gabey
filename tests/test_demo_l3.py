import json

import numpy as np
import pytest

from pbs.demo.assessors import make_demo_assessor
from pbs.demo.scene import PRESETS, SyntheticCutInAdapter, WaymoJsonAdapter
from pbs.demo.service import get_config, simulate
from pbs.prediction import ConstantVelocityPredictor
from pbs.risk import PredictiveAssessor
from pbs.systems import SYSTEMS


@pytest.mark.parametrize(
    "scene_id,expected_end",
    [
        ("synthetic", 10),
        ("waymo_close", 3),
        ("waymo_merge", 3),
        ("waymo_turn", 4),
    ],
)
def test_oracle_and_staged_comparison_has_future_truth_and_matched_noise(scene_id, expected_end):
    result = simulate(
        dict(
            scene_id=scene_id,
            left_system="ca",
            right_system="oracle",
            policy="staged",
            vehicle_width=2,
            noise_level="medium",
        )
    )
    json.dumps(result, allow_nan=False)
    assert result["comparison"] == ["ca", "oracle"]
    assert result["t"][-1] == expected_end
    assert min(a["t"][-1] for a in result["agents"]) >= expected_end + 3
    assert (result["fixed"]["jerk_soft"], result["fixed"]["jerk_hard"]) == (5, 20)
    left, right = result["systems"].values()
    for a, b in zip(left["trace"], right["trace"], strict=True):
        assert a["observed"] == b["observed"]
        assert len(b["predicted"]) == 30
        assert a["predicted_std"] is None
    for side in (left, right):
        n = side["executed_steps"]
        jerk = np.abs(np.diff(side["a"][:n], prepend=0)) / result["fixed"]["dt"]
        limits = np.where(np.array(side["action"][:n]) == "hard_brake", 20, 5)
        assert np.all(jerk <= limits + 1e-9)
        assert side["comfort"]["peak_jerk"][-1] == side["summary"]["peak_jerk"]
        assert side["comfort"]["max_decel"][-1] == side["summary"]["max_decel"]
        onset = side["summary"]["brake_onset_t"]
        if onset is not None:
            assert side["action"][round(onset / 0.1)] in {"soft_brake", "hard_brake"}


def test_turn_uses_measured_markings_curve_and_multiple_agents():
    scene = WaymoJsonAdapter("waymo_turn").load({})
    assert scene.road_lines and scene.ego_reference is not None
    assert len(scene.scenario.agents) == 3
    assert np.ptp(scene.scenario.ego_path[:41, 1]) > 3
    assert all(scene.ego_reference.agent_id != a.agent_id for a in scene.scenario.agents)


@pytest.mark.parametrize(
    "scene_id,preset,approach",
    [
        *(("synthetic", p, 1) for p in PRESETS),
        ("waymo_close", None, -1),
        ("waymo_merge", None, 1),
    ],
)
def test_straight_road_covers_the_target_footprint_throughout_replay(scene_id, preset, approach):
    if preset is None:
        scene = WaymoJsonAdapter(scene_id).load({})
    else:
        scene = SyntheticCutInAdapter().load(PRESETS[preset]["params"])
    lower, divider, upper = sorted(line[0][1] for line in scene.road_lines)
    target = scene.scenario.agents[0]
    times = np.arange(round(scene.duration * 100) + 1) / 100
    y = np.interp(times, target.t, target.y)
    yaw = np.interp(times, target.t, target.heading)
    assert (y[0] - divider) * approach > 0
    assert (scene.scenario.ego_start[1] - divider) * approach < 0
    # Lateral extent of the rotated 5 m car with the wider of the two UI widths.
    half_span = 2.5 * np.abs(np.sin(yaw)) + 1.25 * np.abs(np.cos(yaw))
    assert np.all(y - half_span >= lower)
    assert np.all(y + half_span <= upper)


def test_builtin_nn_ua_runs_on_turn_with_browser_defaults():
    config = get_config()
    assert config["systems"]["nn_ua"] == "NN-UA"
    assert config["ui_defaults"]["right_system"] == "nn_ua"
    assert make_demo_assessor("nn_ua").assessor.uncertainty_scale == 1.0
    result = simulate({**config["ui_defaults"], "scene_id": "waymo_turn"})
    assert result["comparison"] == ["reactive", "nn_ua"]
    frames = result["systems"]["nn_ua"]["trace"]
    assert {f["agent_id"] for f in frames} == {a["agent_id"] for a in result["agents"]}
    assert all(f["predicted_std"] for f in frames)


def test_nn_ua_displays_the_inflated_target_boxes_beside_nn_lane():
    result = simulate({"scene_id": "waymo_turn", "left_system": "nn", "right_system": "nn_ua"})
    assert all(not f["forecast_boxes"] for f in result["systems"]["nn"]["trace"])
    fixed = result["fixed"]
    for frame in result["systems"]["nn_ua"]["trace"]:
        assert [box["step"] for box in frame["forecast_boxes"]] == [10, 20, 30]
        for box in frame["forecast_boxes"]:
            i = box["step"] - 1
            lon, lat = frame["predicted_std"][i]
            assert box["length"] == pytest.approx(fixed["vehicle_length_m"] + 2 * min(lon, 1.5))
            assert box["width"] == pytest.approx(fixed["vehicle_width_m"] + 2 * min(lat, 1.5))
            assert np.isfinite(box["heading"])


def test_registered_predictor_can_publish_per_agent_uncertainty(monkeypatch):
    class WithStd(ConstantVelocityPredictor):
        def predict(self, history, horizon, dt):
            self.latest_std = np.tile([0.5, 0.15], (horizon, 1))
            return super().predict(history, horizon, dt)

    monkeypatch.setitem(SYSTEMS, "test_nn", lambda: PredictiveAssessor(WithStd()))
    assert "test_nn" in get_config()["systems"]
    result = simulate({"left_system": "test_nn", "right_system": "test_nn"})
    assert result["comparison"] == ["test_nn", "test_nn"]
    frames = result["systems"]["test_nn"]["trace"]
    assert all(f["predicted_std"] == [[0.5, 0.15]] * 30 for f in frames)


@pytest.mark.parametrize(
    "bad",
    [
        {"scene_id": "../other"},
        {"left_system": "unregistered"},
        {"noise_level": "high"},
        {"vehicle_width": True},
        {"policy": "other"},
        {"scene_id": "waymo_turn", "gap_d": 20},
    ],
)
def test_invalid_comparison_settings(bad):
    with pytest.raises(ValueError):
        simulate(bad)
