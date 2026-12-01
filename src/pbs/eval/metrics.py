"""M4 — metrics. Owner: D (ADE/FDE shared with P)."""

import numpy as np

from pbs.sim.policy import is_braking_action
from pbs.types import SimLog


def ade(pred: np.ndarray, gt: np.ndarray) -> float:
    """Average displacement error over (H, 2) arrays."""
    return float(np.linalg.norm(pred - gt, axis=1).mean())


def fde(pred: np.ndarray, gt: np.ndarray) -> float:
    """Final displacement error."""
    return float(np.linalg.norm(pred[-1] - gt[-1]))


def brake_activity(log: SimLog) -> dict:
    """Count BRAKE-command episodes, not BRAKE frames or physical pedal movements.

    Series at t[k] include the decision starting at t[k], but duration includes
    elapsed intervals only. The terminal display action is never executed.
    A final active episode has release_t=None: simulation end is not a release.
    Legacy logs without executed_steps treat every action as executed, matching evaluate.
    """
    end = log.executed_steps if log.executed_steps is not None else len(log.t)
    count, elapsed, start = 0, 0.0, None
    counts, durations, episodes = [], [], []
    dt = float(log.t[-1] - log.t[-2]) if len(log.t) > 1 else 0.0
    for k, t in enumerate(log.t):
        if k and k - 1 < end and is_braking_action(log.action[k - 1]):
            elapsed += float(t - log.t[k - 1])
        if k < end:
            if is_braking_action(log.action[k]) and start is None:
                start = float(t)
                count += 1
            elif not is_braking_action(log.action[k]) and start is not None:
                episodes.append(
                    {
                        "start_t": start,
                        "release_t": float(t),
                        "end_t": float(t),
                        "duration_s": float(t) - start,
                    }
                )
                start = None
        counts.append(count)
        durations.append(elapsed)
    if start is not None:
        finish = float(log.t[end]) if end < len(log.t) else float(log.t[-1]) + dt
        episodes.append(
            {"start_t": start, "release_t": None, "end_t": finish, "duration_s": finish - start}
        )
    return {
        "count": counts,
        "duration_s": durations,
        "episodes": episodes,
        "total_count": count,
        "total_duration_s": float(sum(e["duration_s"] for e in episodes)),
    }


def evaluate(log: SimLog, benign: bool, decision_end: float | None = None) -> dict:
    """benign: from pbs.eval.counterfactual.is_benign(scenario), computed once per scenario.

    ``decision_end``: only a brake commanded before this time counts as a false brake.
    ``brake_onset_t`` is the first brake of the whole run either way.
    """
    end = log.executed_steps if log.executed_steps is not None else len(log.t)
    contact = log.first_collision_t
    onset = next(
        (
            ti
            for ti, a in zip(log.t[:end], log.action[:end], strict=True)
            if is_braking_action(a) and (contact is None or ti < contact - 1e-9)
        ),
        None,
    )
    braked = onset is not None and (decision_end is None or onset < decision_end - 1e-9)
    min_dist_until_contact = (
        log.min_dist_until_contact if log.min_dist_until_contact is not None else log.min_dist
    )
    return {
        "collision": log.collision,
        "first_collision_t": contact,
        "min_dist": log.min_dist,
        "min_dist_until_contact": min_dist_until_contact,
        "brake_onset_t": onset,
        "false_brake": benign and braked,
        "benign": benign,
    }
