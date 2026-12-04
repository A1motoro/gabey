"""Project PR #23's longitudinal follower log onto the road for replay."""

import numpy as np

from pbs.eval.rear_end import FollowerConfig, simulate_following_vehicle
from pbs.utils import _cum_arclength, path_point


def follower_config(settings):
    if settings is None:
        return None
    limits = {"init_rear_gap": (4, 24), "reaction_time": (0.2, 1.8)}
    if not isinstance(settings, dict) or settings.keys() - limits.keys():
        raise ValueError("Expected follower settings: init_rear_gap and reaction_time.")
    values = {"init_rear_gap": 9.5, "reaction_time": 1.1, **settings}
    for key, (low, high) in limits.items():
        value = values[key]
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"follower.{key} must be a number between {low} and {high}.")
    return FollowerConfig(**values)


def follower_replay(log, config, scene):
    rear = simulate_following_vehicle(log, config)
    contacts = {"front": log.first_collision_t, "rear": rear.first_rear_collision_t}
    # PR #23 truncates at front contact. At an exact tie there is no next
    # sample with negative clearance, so identify the touching rear bumper here.
    if (
        contacts["front"] is not None
        and contacts["rear"] is None
        and len(rear.t) > 1
        and abs(rear.bumper_gap[-1]) <= 1e-10
        and rear.bumper_gap[-2] > 0
        and rear.rear_v[-1] > rear.ego_v[-1]
    ):
        contacts["rear"] = contacts["front"]
    contact = min((t for t in contacts.values() if t is not None), default=None)
    end = rear.t[-1] if contact is None else contact
    times = np.append(rear.t[rear.t < end], end)
    rear_s = np.interp(times, rear.t, rear.rear_s)
    gaps = np.maximum(0, np.interp(times, rear.t, rear.bumper_gap))

    path = scene.scenario.ego_path
    approach = scene.rear_approach
    if approach is not None:
        path = np.vstack((approach, path))
    cum = _cum_arclength(path)
    origin = cum[len(approach)] if approach is not None else 0.0
    arc = origin + rear_s
    xy = path_point(path, arc, cum=cum)
    segments = np.diff(path, axis=0)
    xy += np.minimum(arc, 0)[:, None] * segments[0] / cum[1]
    indices = np.clip(np.searchsorted(cum, arc, side="right") - 1, 0, len(segments) - 1)
    heading = np.unwrap(np.arctan2(segments[indices, 1], segments[indices, 0]))
    kinds = [kind for kind, t in contacts.items() if t is not None and abs(t - end) <= 1e-8]
    if "rear" in kinds:
        gaps[-1] = 0.0
    return {
        "t": times.tolist(),
        "x": xy[:, 0].tolist(),
        "y": xy[:, 1].tolist(),
        "heading": heading.tolist(),
        "bumper_gap": gaps.tolist(),
        "a": np.interp(times, rear.t, rear.rear_a).tolist(),
        "contact_t": contact,
        "contact_kinds": kinds,
        "first_rear_collision_t": contacts["rear"],
    }
