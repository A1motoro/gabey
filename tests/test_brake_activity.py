"""Episode statistics distinguish repeated braking from prolonged braking."""

import numpy as np
import pytest

from pbs.data.scenarios import make_scenario
from pbs.eval.metrics import brake_activity, evaluate
from pbs.sim.policy import StagedBrakingPolicy, is_braking_action
from pbs.sim.simulator import run_sim
from pbs.systems import make_system
from pbs.types import SimLog


def make_log(actions, terminal="brake"):
    n = len(actions) + 1
    return SimLog(
        t=np.arange(n, dtype=float) * 0.1,
        ego_x=np.zeros(n),
        ego_y=np.zeros(n),
        ego_v=np.zeros(n),
        ego_a=np.zeros(n),
        action=[*actions, terminal],
        ttc=np.full(n, np.inf),
        min_dist=10.0,
        collision=False,
        executed_steps=len(actions),
    )


def test_continuous_brake_is_one_event_not_one_per_frame():
    stats = brake_activity(make_log(["cruise", "brake", "brake", "brake", "cruise"]))
    assert stats["total_count"] == 1
    assert stats["total_duration_s"] == pytest.approx(0.3)
    assert stats["count"] == [0, 1, 1, 1, 1, 1]
    assert stats["duration_s"] == pytest.approx([0, 0, 0.1, 0.2, 0.3, 0.3])
    assert stats["episodes"][0]["release_t"] == pytest.approx(0.4)


def test_release_then_rebrake_counts_another_event():
    stats = brake_activity(make_log(["brake", "cruise", "brake", "cruise"]))
    assert stats["total_count"] == 2
    assert stats["total_duration_s"] == pytest.approx(0.2)
    assert [e["start_t"] for e in stats["episodes"]] == pytest.approx([0, 0.2])
    assert [e["release_t"] for e in stats["episodes"]] == pytest.approx([0.1, 0.3])


def test_end_is_not_a_release_and_copied_terminal_action_is_not_executed():
    stats = brake_activity(make_log(["cruise", "brake", "brake"]))
    assert stats["total_count"] == 1
    assert stats["episodes"][0]["release_t"] is None
    assert stats["episodes"][0]["end_t"] == pytest.approx(0.3)
    assert stats["total_duration_s"] == pytest.approx(0.2)
    assert stats["duration_s"][-1] == pytest.approx(0.2)


@pytest.mark.parametrize("actions", [[], ["cruise"] * 5])
def test_never_brakes_despite_unexecuted_terminal_brake(actions):
    stats = brake_activity(make_log(actions))
    assert stats["total_count"] == 0
    assert stats["total_duration_s"] == 0
    assert stats["episodes"] == []


def test_longer_hold_changes_duration_not_count():
    shorter = brake_activity(make_log(["brake", "cruise", "cruise"]))
    longer = brake_activity(make_log(["brake", "brake", "cruise"]))
    assert shorter["total_count"] == longer["total_count"] == 1
    assert longer["total_duration_s"] == pytest.approx(shorter["total_duration_s"] + 0.1)
    assert longer["episodes"][0]["release_t"] == pytest.approx(0.2)


def test_legacy_logs_count_all_rows_as_executed():
    log = make_log(["brake", "cruise"], terminal="brake")
    log.executed_steps = None
    stats = brake_activity(log)
    assert stats["total_count"] == 2
    assert stats["total_duration_s"] == pytest.approx(0.2)
    assert stats["episodes"][-1]["release_t"] is None


def test_staged_escalation_is_one_episode_and_releases_on_recover_or_coast_zero():
    actions = [
        "cruise",
        "soft_brake",
        "hard_brake",
        "soft_brake",
        "recover",
        "hard_brake",
        "coast_zero",
    ]
    log = make_log(actions, terminal="hard_brake")
    stats = brake_activity(log)
    assert stats["total_count"] == 2
    assert stats["total_duration_s"] == pytest.approx(0.4)
    assert [e["start_t"] for e in stats["episodes"]] == pytest.approx([0.1, 0.5])
    assert [e["release_t"] for e in stats["episodes"]] == pytest.approx([0.4, 0.6])
    assert [e["duration_s"] for e in stats["episodes"]] == pytest.approx([0.3, 0.1])


@pytest.mark.parametrize("non_braking", [["recover"] * 4, ["coast_zero"] * 4])
def test_recover_and_coast_zero_never_count_as_braking(non_braking):
    log = make_log(non_braking, terminal="soft_brake")
    stats = brake_activity(log)
    res = evaluate(log, benign=True)
    assert stats["total_count"] == 0
    assert stats["total_duration_s"] == 0.0
    assert res["brake_onset_t"] is None
    assert not res["false_brake"]


@pytest.mark.parametrize("first_brake", ["soft_brake", "hard_brake"])
def test_evaluate_handles_staged_actions_decision_window_and_contact_cutoff(first_brake):
    log = make_log(["cruise", "recover", first_brake, "hard_brake"], terminal="hard_brake")
    res = evaluate(log, benign=True)
    assert res["brake_onset_t"] == pytest.approx(0.2)
    assert res["false_brake"]
    assert evaluate(log, benign=True, decision_end=0.3)["false_brake"]
    late = evaluate(log, benign=True, decision_end=0.2)
    assert late["brake_onset_t"] == pytest.approx(0.2)
    assert not late["false_brake"]

    log.collision = True
    log.first_collision_t = 0.15
    after_contact = evaluate(log, benign=True)
    assert after_contact["brake_onset_t"] is None
    assert not after_contact["false_brake"]


def test_closed_loop_staged_policy_log_is_scored_by_evaluate_and_brake_activity():
    scenario = make_scenario("lead_brake", init_gap=20.0, rel_v=5.0, decel=6.0, t_brake=0.5)
    log = run_sim(scenario, make_system("cv"), StagedBrakingPolicy(), duration=6.0)
    executed = log.action[: log.executed_steps]
    assert "soft_brake" in executed and "hard_brake" in executed
    expected_idx = next((i for i, a in enumerate(executed) if is_braking_action(a)), None)
    assert expected_idx is not None
    stats = brake_activity(log)
    res = evaluate(log, benign=True)
    assert stats["total_count"] >= 1
    assert stats["total_duration_s"] > 0.0
    assert res["brake_onset_t"] == pytest.approx(float(log.t[expected_idx]))
    assert res["false_brake"]
