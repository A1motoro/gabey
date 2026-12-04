"""WOMD v1.2 raw TFRecord -> multi-vehicle 2D LiDAR Scenario adapter.

Reuses ``pbs.data.womd`` (no TensorFlow required; raw TFRecord reading lazily
requires ``protobuf`` and ``google-crc32c``) and enforces an automatic blacklist
against all frozen test ``scenario_id`` entries in ``tests/fixtures/`` to prevent
data leakage into Plan-3 training sets.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from pbs.data.womd import (
    DT,
    VEHICLE,
    local_xy,
    read_scenarios,
    sdc_index,
    shard_paths,
    track_arrays,
)
from pbs.types import Scenario, Trajectory

DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parents[3] / "tests" / "fixtures"
# Fallback vehicle geometry when WOMD bounding boxes are missing (kept local to M1).
DEFAULT_VEHICLE_LENGTH = 5.0
DEFAULT_VEHICLE_WIDTH = 2.5


def frozen_test_scenario_ids(fixtures_dir: str | Path = DEFAULT_FIXTURES_DIR) -> frozenset[str]:
    """Collect all frozen WOMD test ``scenario_id`` strings from fixture manifests."""
    root = Path(fixtures_dir)
    blocked: set[str] = set()
    for name in ("womd_manifest.json", "womd_cases_manifest.json"):
        manifest = root / name
        if not manifest.is_file():
            continue
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for entry in data.get("selected", []):
            for key in ("scenario_id", "clip"):
                val = entry.get(key)
                if val:
                    blocked.add(str(val))
    return frozenset(blocked)


def _build_clean_ego_path(ego_local: np.ndarray, *, extend_m: float = 120.0) -> np.ndarray | None:
    """Build a non-degenerate polyline from SDC trajectory with tangent end extension."""
    pts = [ego_local[0]]
    for pt in ego_local[1:]:
        if float(np.linalg.norm(pt - pts[-1])) >= 0.5:
            pts.append(pt)
    if len(pts) < 2:
        return None
    arr = np.asarray(pts, dtype=float)
    tail = arr[-1] - arr[-2]
    norm = float(np.linalg.norm(tail))
    if norm <= 1e-6:
        return None
    arr = np.vstack((arr, arr[-1] + (tail / norm) * float(extend_m)))
    return arr


def _median_size(track, valid: np.ndarray) -> tuple[float, float]:
    lengths = [
        float(s.length) for s, ok in zip(track.states, valid, strict=True) if ok and s.length > 0.5
    ]
    widths = [
        float(s.width) for s, ok in zip(track.states, valid, strict=True) if ok and s.width > 0.5
    ]
    length = float(np.median(lengths)) if lengths else DEFAULT_VEHICLE_LENGTH
    width = float(np.median(widths)) if widths else DEFAULT_VEHICLE_WIDTH
    return float(np.clip(length, 2.0, 22.0)), float(np.clip(width, 1.2, 4.0))


def scenario_from_womd_proto(
    scene,
    *,
    min_frames: int = 60,
    max_agents: int = 16,
    max_range: float = 80.0,
    min_ego_speed: float = 2.0,
) -> Scenario | None:
    """Convert one official WOMD Scenario protobuf into a multi-vehicle ``Scenario``.

    Returns ``None`` if timestamps are non-uniform, SDC is stationary/invalid,
    or no valid surrounding vehicles are present within ``max_range``.
    """
    times = np.asarray(scene.timestamps_seconds, dtype=float)
    if times.ndim != 1 or len(times) < min_frames or not np.isfinite(times).all():
        return None
    if not np.allclose(np.diff(times), DT, rtol=0, atol=2e-3):
        return None

    try:
        ego_idx = sdc_index(scene)
    except ValueError:
        return None

    ego_xy, ego_yaw, ego_vel, ego_valid = track_arrays(scene.tracks[ego_idx])
    if len(ego_xy) != len(times) or not ego_valid.all():
        return None
    ego_speed = np.linalg.norm(ego_vel, axis=1)
    if not np.isfinite(ego_speed).all() or float(np.mean(ego_speed)) < min_ego_speed:
        return None

    origin = ego_xy[0].copy()
    yaw0 = float(ego_yaw[0])
    ego_local = local_xy(ego_xy, origin, yaw0)
    ego_path = _build_clean_ego_path(ego_local)
    if ego_path is None:
        return None

    t_grid = np.arange(len(times), dtype=float) * DT
    scored: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]] = []
    for idx, tr in enumerate(scene.tracks):
        if idx == ego_idx or tr.object_type != VEHICLE:
            continue
        xy, yaw, vel, valid = track_arrays(tr)
        if len(xy) != len(times) or not valid.all():
            continue
        ag_local = local_xy(xy, origin, yaw0)
        dists = np.linalg.norm(ag_local - ego_local, axis=1)
        min_d = float(np.min(dists))
        if min_d > max_range:
            continue
        speed = np.linalg.norm(vel, axis=1)
        # Rotate world velocity into the fixed SE(2) local frame.
        c, s = float(np.cos(yaw0)), float(np.sin(yaw0))
        vx_loc = vel[:, 0] * c + vel[:, 1] * s
        vy_loc = -vel[:, 0] * s + vel[:, 1] * c
        hdg_loc = np.where(speed >= 0.5, np.arctan2(vy_loc, vx_loc), yaw - yaw0)
        hdg_loc = np.arctan2(np.sin(hdg_loc), np.cos(hdg_loc))
        if not (
            np.isfinite(ag_local).all()
            and np.isfinite(speed).all()
            and np.isfinite(hdg_loc).all()
        ):
            continue
        scored.append((min_d, int(tr.id), ag_local, speed, hdg_loc, _median_size(tr, valid)))

    if not scored:
        return None

    scored.sort(key=lambda item: item[0])
    agents: list[Trajectory] = []
    agent_sizes: dict[str, tuple[float, float]] = {}
    sid = str(scene.scenario_id)
    for _, tr_id, ag_local, speed, hdg_loc, size_lw in scored[:max_agents]:
        aid = f"womd_{sid}_t{tr_id}"
        agents.append(
            Trajectory(
                t=t_grid.copy(),
                x=ag_local[:, 0].copy(),
                y=ag_local[:, 1].copy(),
                v=speed.copy(),
                heading=hdg_loc.copy(),
                agent_type="vehicle",
                agent_id=aid,
            )
        )
        agent_sizes[aid] = size_lw

    return Scenario(
        ego_start=(0.0, 0.0, 0.0, float(ego_speed[0])),
        ego_path=ego_path,
        agents=agents,
        dt=DT,
        kind="womd_tfrecord_lidar",
        lane_width=3.5,
        params={
            "womd_scenario_id": sid,
            "duration": float(t_grid[-1]),
            "agent_sizes": agent_sizes,
        },
    )


def iter_womd_lidar_scenarios(
    path: str | Path,
    *,
    limit: int | None = None,
    exclude_ids: Iterable[str] | None = None,
    verify_crc: bool = True,
    min_ego_speed: float = 2.0,
    balance_shards: bool = True,
) -> Iterator[Scenario]:
    """Stream non-blacklisted multi-vehicle WOMD scenarios from TFRecord shard(s).

    When ``limit`` is set and multiple shards exist with ``balance_shards=True``,
    each shard receives an even quota ``ceil(remaining / remaining_shards)`` so
    every downloaded shard contributes evenly rather than saturating the first few.
    """
    blocked = set(frozen_test_scenario_ids())
    if exclude_ids is not None:
        blocked.update(str(x) for x in exclude_ids)

    shards = shard_paths(path)
    emitted = 0
    for idx, shard in enumerate(shards):
        if limit is not None and emitted >= limit:
            return
        if limit is not None and balance_shards and len(shards) > 1:
            remaining = limit - emitted
            rem_shards = len(shards) - idx
            shard_cap: int | None = max(1, math.ceil(remaining / rem_shards))
        else:
            shard_cap = None if limit is None else (limit - emitted)

        shard_emitted = 0
        for scene in read_scenarios(shard, limit=None, verify_crc=verify_crc):
            sid = str(scene.scenario_id)
            if sid in blocked:
                continue
            sc = scenario_from_womd_proto(scene, min_ego_speed=min_ego_speed)
            if sc is None:
                continue
            sc.params["womd_shard"] = shard.name
            yield sc
            emitted += 1
            shard_emitted += 1
            if limit is not None and emitted >= limit:
                return
            if shard_cap is not None and shard_emitted >= shard_cap:
                break


__all__ = [
    "frozen_test_scenario_ids",
    "iter_womd_lidar_scenarios",
    "scenario_from_womd_proto",
]
