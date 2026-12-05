"""Equivalent directed-lane matching with segment geometry cached per scene."""

import numpy as np

from pbs.prediction.features import _project_onto_path

_last_lanes = None
_segments = None


def reference_path_cached(lanes, position, heading):
    global _last_lanes, _segments
    if lanes is not _last_lanes:
        starts, vectors, ids = [], [], []
        for lane_id, (path, _) in lanes.items():
            starts.append(path[:-1])
            vectors.append(np.diff(path, axis=0))
            ids.append(np.full(len(path) - 1, lane_id, dtype=np.int64))
        if not starts:
            raise ValueError("no_observed_sdc_lane")
        starts, vectors, ids = np.concatenate(starts), np.concatenate(vectors), np.concatenate(ids)
        lengths = np.linalg.norm(vectors, axis=1)
        _last_lanes, _segments = lanes, (starts, vectors, ids, lengths, vectors / lengths[:, None])
    starts, vectors, ids, lengths, tangents = _segments
    direction = np.array([np.cos(heading), np.sin(heading)])
    fractions = np.clip(np.sum((position - starts) * vectors, axis=1) / lengths**2, 0, 1)
    distances = np.linalg.norm(position - (starts + fractions[:, None] * vectors), axis=1)
    angles = np.arccos(np.clip(tangents @ direction, -1, 1))
    eligible = (distances <= 8.0) & (angles <= np.pi / 4)
    if not eligible.any():
        raise ValueError("no_observed_sdc_lane")
    scores = np.where(eligible, distances + 4.0 * angles, np.inf)
    lane_id = int(np.min(ids[scores == scores.min()]))
    path = lanes[lane_id][0].copy()
    visited, current = {lane_id}, lane_id
    for _ in range(12):
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        s0 = _project_onto_path(path, position)[0]
        if length - s0 >= 65.0:
            break
        tangent = path[-1] - path[-2]
        tangent /= np.linalg.norm(tangent)
        exits = []
        for successor in lanes[current][1]:
            if successor not in lanes or successor in visited:
                continue
            next_path = lanes[successor][0]
            gap = float(np.linalg.norm(next_path[0] - path[-1]))
            if gap > 5.0:
                continue
            next_tangent = next_path[1] - next_path[0]
            next_tangent /= np.linalg.norm(next_tangent)
            angle = float(np.arccos(np.clip(tangent @ next_tangent, -1, 1)))
            exits.append((angle, gap, int(successor)))
        if not exits:
            break
        _, _, current = min(exits)
        visited.add(current)
        next_path = lanes[current][0]
        if np.linalg.norm(path[-1] - next_path[0]) <= 1e-6:
            next_path = next_path[1:]
        path = np.concatenate((path, next_path))
    return path, lane_id
