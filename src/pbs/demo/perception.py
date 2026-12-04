"""Capture the scanner output in world coordinates for synchronized road replay."""

import numpy as np

from pbs.perception import LidarBody, PerceptionPipeline
from pbs.sim.collision import PEDESTRIAN_RADIUS, VEHICLE_LENGTH
from pbs.utils import state_at


def reference_scans(scenario, log, headings, width):
    """Observe the actual driven ego path without feeding tracks to the assessor."""
    pipeline = PerceptionPipeline(record_frames=True)
    angles = [np.unwrap(a.heading) for a in scenario.agents]
    for t, x, y, heading in zip(log.t, log.ego_x, log.ego_y, headings, strict=True):
        bodies = [
            LidarBody(
                center=state_at(a, t),
                heading=float(np.interp(t, a.t, angle)),
                length=VEHICLE_LENGTH,
                width=width,
                radius=PEDESTRIAN_RADIUS if a.agent_type == "pedestrian" else None,
            )
            for a, angle in zip(scenario.agents, angles, strict=True)
        ]
        pipeline.observe(
            t_now=t, ego_xy=np.array([x, y]), ego_heading=heading, current_agent_states=bodies
        )
    return pipeline.frames


def scan_payload(frame):
    return {
        "t": frame.t,
        "ego_xy": frame.ego_xy.tolist(),
        "ego_heading": frame.ego_heading,
        "points": frame.points.tolist(),
        "detections": [
            {
                "center": box.center.tolist(),
                "heading": box.heading,
                "length": box.length,
                "width": box.width,
            }
            for box in frame.detections
        ],
        "tracks": [
            {
                "id": track.history.agent_id,
                "observed": track.observed,
                "observed_history": track.observed_history.tolist(),
                "trail": np.column_stack((track.history.x, track.history.y)).tolist(),
                "heading": float(track.history.heading[-1]),
            }
            for track in frame.tracks
        ],
    }
