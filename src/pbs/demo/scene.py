"""Data adapters keep dataset conventions out of the simulator and renderer."""

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

from pbs.data.perception_scenarios import adjacent_partial_occlusion, occluded_cut_in
from pbs.data.scenarios import make_scenario
from pbs.types import Scenario, Trajectory

DEFAULTS = dict(gap_d=20.0, rel_v=5.0, cut_in_t=0.5, lc_T=3.0)
RANGES = dict(gap_d=(5.0, 60.0), rel_v=(-2.0, 8.0), cut_in_t=(0.5, 3.0), lc_T=(3.0, 5.0))
PRESETS = {
    "standard": {"label": "Standard cut-in", "params": DEFAULTS},
    "faster": {"label": "Faster cutter · benign", "params": {**DEFAULTS, "rel_v": -2.0}},
    "tight_slow": {
        "label": "5 m gap · slow merge",
        "params": {**DEFAULTS, "gap_d": 5, "rel_v": 1, "lc_T": 5},
    },
    "tight_fast": {
        "label": "5 m gap · faster merge",
        "params": {**DEFAULTS, "gap_d": 5, "rel_v": 1, "lc_T": 3},
    },
}


@dataclass
class DemoScene:
    """Normalized world coordinates [m], seconds, radians; ego remains simulated.

    Dataset adapters must normalize time/units/coordinates, validate IDs and
    missing samples, and record those transformations in source. Agent recordings
    must cover the full simulation. A measured track is reference, not truth.
    Road lines are optional world-coordinate polylines; absent lines are schematic.
    """

    scenario: Scenario
    source: dict = field(default_factory=dict)
    road_lines: list[np.ndarray] | None = None
    ego_reference: Trajectory | None = None
    duration: float = 10.0
    rear_approach: np.ndarray | None = None


class SceneAdapter(Protocol):
    def load(self, config: dict) -> DemoScene: ...


def resolve_config(config: dict) -> dict:
    if not isinstance(config, dict):
        raise ValueError("Parameters must be a JSON object.")
    unknown = config.keys() - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown parameter: {sorted(unknown)[0]}")
    result = DEFAULTS.copy()
    for key, value in config.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{key} must be a number.")
        lo, hi = RANGES[key]
        if not np.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"{key} must be between {lo:g} and {hi:g}.")
        result[key] = float(value)
    return result


class SyntheticCutInAdapter:
    def load(self, config: dict) -> DemoScene:
        params = resolve_config(config)
        scenario = make_scenario("cut_in", **params, duration=14.0, v_ego=15.0)
        length = scenario.ego_path[-1, 0]
        lines = [np.array([[-1000.0, y], [length + 1000.0, y]]) for y in (-1.75, 1.75, 5.25)]
        return DemoScene(
            scenario=scenario,
            source={
                "kind": "synthetic",
                "label": "Synthetic cut-in",
                "reference_kind": "synthetic truth",
                "road_kind": "generated straight road",
                "transforms": {"time_origin_s": 0, "units": "m, s, rad", "frame": "world +x"},
            },
            road_lines=lines,
        )


@lru_cache(maxsize=1)
def waymo_catalog():
    directory = Path(__file__).with_name("scenes") / "waymo"
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    }


def _schematic_lanes(scenario: Scenario, duration: float) -> list[np.ndarray]:
    """Draw parallel lanes occupied during replay in the straight ego-aligned frame."""
    width = scenario.lane_width
    first = last = 0  # Always include the ego lane.
    for agent in scenario.agents:
        offsets = agent.y[(agent.t >= 0) & (agent.t <= duration)]
        if offsets.size:
            indices = np.floor(offsets / width + 0.5).astype(int)
            first = min(first, int(indices.min()))
            last = max(last, int(indices.max()))
    edges = (np.arange(first, last + 2) - 0.5) * width
    return [np.array([[-1000.0, y], [1000.0, y]]) for y in edges]


PERCEPTION_CASES = {
    "occluded_cut_in": ("LiDAR · Occluded cut-in", occluded_cut_in),
    "adjacent_partial_occlusion": (
        "LiDAR · Partially occluded adjacent vehicle",
        adjacent_partial_occlusion,
    ),
}


class PerceptionSceneAdapter:
    def __init__(self, scene_id):
        self.label, self.make_scenario = PERCEPTION_CASES[scene_id]

    def load(self, config):
        # Reserve three seconds of future for Oracle; replay the original eight seconds.
        scenario = self.make_scenario(duration=11.0)
        return DemoScene(
            scenario, {"kind": "perception", "label": self.label, "road_kind": "schematic lanes"},
            _schematic_lanes(scenario, 8.0), duration=8.0,
        )


class WaymoJsonAdapter:
    """Load an offline scene by catalog ID, with recorded actors and separate ego reference."""

    def __init__(self, scene_id: str):
        self.scene_id = scene_id

    def load(self, config: dict) -> DemoScene:
        clip = waymo_catalog()[self.scene_id]

        def trajectory(row):
            arrays = {
                key: np.asarray(row[key], dtype=float) for key in ("t", "x", "y", "v", "heading")
            }
            return Trajectory(
                **arrays, agent_id=row["agent_id"], agent_type=row.get("agent_type", "vehicle")
            )

        scenario = Scenario(
            tuple(clip["ego_start"]),
            np.asarray(clip["ego_path"]),
            [trajectory(a) for a in clip["agents"]],
            dt=clip["dt"],
            lane_width=clip["lane_width"],
            kind="waymo",
            params={"scene_id": self.scene_id, "duration": clip["duration"]},
        )
        road_lines = clip["road_lines"]
        if road_lines is None and clip["source"]["road_kind"] == "schematic lanes":
            road_lines = _schematic_lanes(scenario, clip["duration"])
        reference = trajectory(clip["ego_reference"])
        approach = None
        if "rear_approach_xy" in clip:
            # Mapped upstream lane centers followed by the recorded pre-anchor ego path.
            history = np.column_stack((reference.x, reference.y))[reference.t < 0]
            approach = np.vstack((clip["rear_approach_xy"], history))
        return DemoScene(
            scenario,
            {**clip["source"], "label": clip["label"], "kind": "waymo"},
            road_lines,
            reference,
            clip["duration"],
            rear_approach=approach,
        )
