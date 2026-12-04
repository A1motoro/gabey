"""Demo replay must use the unchanged front simulation and the PR #23 follower."""

from dataclasses import replace

import numpy as np
import pytest

from pbs.demo import service
from pbs.demo.follower import follower_config, follower_replay
from pbs.demo.scene import SyntheticCutInAdapter
from pbs.eval.rear_end import FollowerConfig, simulate_following_vehicle


@pytest.mark.parametrize(
    "scene,settings,rear_settings,outcomes",
    [
        ("waymo_close", {"noise_level": "medium"}, {}, (["rear"], [])),
        ("synthetic", {"gap_d": 5, "rel_v": 1}, {"init_rear_gap": 24}, (["front"], [])),
        ("waymo_turn", {}, {"init_rear_gap": 24, "reaction_time": 0.2}, ([], [])),
    ],
)
def test_replay_matches_pr23_and_preserves_front_run(
    monkeypatch, scene, settings, rear_settings, outcomes
):
    params = {**service.get_config()["ui_defaults"], "scene_id": scene, **settings}
    baseline = service.simulate(params)
    logs = []
    run_sim = service.run_sim

    def capture(*args, **kwargs):
        log = run_sim(*args, **kwargs)
        logs.append(log)
        return log

    monkeypatch.setattr(service, "run_sim", capture)
    result = service.simulate({**params, "follower": rear_settings})
    cfg = FollowerConfig(**{"init_rear_gap": 9.5, "reaction_time": 1.1, **rear_settings})
    for name, log, outcome in zip(result["comparison"], logs, outcomes, strict=True):
        side = result["systems"][name]
        original = baseline["systems"][name]
        for key in ("ttc", "action", "x", "y", "first_collision_t"):
            assert side[key] == original[key]
        assert side["summary"]["brake_onset_t"] == original["summary"]["brake_onset_t"]
        replay = side["follower"]
        direct = simulate_following_vehicle(log, cfg)
        assert replay["contact_kinds"] == outcome
        assert replay["first_rear_collision_t"] == direct.first_rear_collision_t
        contact = min(
            (v for v in (log.first_collision_t, direct.first_rear_collision_t) if v is not None),
            default=None,
        )
        assert replay["contact_t"] == contact
        assert replay["t"][-1] == (direct.t[-1] if contact is None else contact)
        np.testing.assert_allclose(
            replay["bumper_gap"], np.interp(replay["t"], direct.t, direct.bumper_gap), atol=1e-10
        )
        if scene == "waymo_turn":
            # The mapped approach bends before the recorded ego start.
            assert replay["x"][0] < -20 and replay["y"][0] > 10
            # Inside each road segment the car must point along its displacement.
            heading = np.asarray(replay["heading"])
            delta = np.diff(np.column_stack((replay["x"], replay["y"])), axis=0)
            mask = (np.diff(heading) == 0) & (np.linalg.norm(delta, axis=1) > 1e-6)
            assert np.ptp(heading) > 0.1
            np.testing.assert_allclose(
                np.arctan2(delta[mask, 1], delta[mask, 0]), heading[:-1][mask], atol=1e-7
            )
        else:
            np.testing.assert_allclose(replay["x"], np.interp(replay["t"], direct.t, direct.rear_s))
            np.testing.assert_allclose(replay["y"], 0)
        if outcome == ["rear"]:
            assert replay["bumper_gap"][-1] == 0
            assert side["summary"]["metrics_until_t"] == contact


def test_simultaneous_bumper_contacts_at_front_cutoff(monkeypatch):
    # Use the exact terminal gap of a truncated run to hit both bumpers at once.
    run_sim = service.run_sim
    captured = []

    def capture(*args, **kwargs):
        log = run_sim(*args, **kwargs)
        captured.append(log)
        return log

    monkeypatch.setattr(service, "run_sim", capture)
    service.simulate({"left_system": "reactive", "right_system": "reactive"})
    log = replace(captured[0], collision=True, first_collision_t=3.5)
    cfg = FollowerConfig(init_rear_gap=12, reaction_time=1.8)
    direct = simulate_following_vehicle(log, cfg)
    cfg = replace(cfg, init_rear_gap=cfg.init_rear_gap - direct.bumper_gap[-1])
    replay = follower_replay(log, cfg, SyntheticCutInAdapter().load({}))
    assert replay["contact_kinds"] == ["front", "rear"]
    assert replay["bumper_gap"][-1] == 0


@pytest.mark.parametrize(
    "bad",
    [
        False,
        [],
        {"unknown": 1},
        {"init_rear_gap": True},
        {"init_rear_gap": 3.9},
        {"init_rear_gap": 24.1},
        {"reaction_time": 0.19},
        {"reaction_time": 1.81},
        {"reaction_time": float("nan")},
    ],
)
def test_invalid_follower_settings(bad):
    with pytest.raises(ValueError):
        follower_config(bad)
