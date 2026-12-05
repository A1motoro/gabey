"""Generate perception-aware 2D LiDAR training/validation datasets for NN-LiDAR (Plan 3).

Runs parameterized multi-vehicle scenarios (plus highD / optional Waymo clips)
through ``pbs.perception.PerceptionPipeline`` (ray casting -> clustering ->
L-Shape fitting -> Kalman tracking) and pairs each confirmed LiDAR track history
with the ground-truth future **relative displacement** rotated into the observed
last-frame heading ``R(-heading_obs[-1]) @ (gt_future - gt_now)``.

Why observed-heading relative displacement labels?
At runtime ``NeuralPredictor.predict`` maps local predictions back to world
coordinates via ``agent_to_world(mean_local, xy_obs[-1], heading_obs[-1])``.
Supervising ``R(-heading_obs[-1]) @ (gt_future - gt_now)`` cleanly removes the
unobservable +/-2.0 m rear/front-bumper-to-center offset (which depends on ego's
relative longitudinal position, absent from the 80-dim input), while fully
correcting asymmetric L-Shape heading tilt, fake KF lateral velocity, and
Kalman braking lag without changing the locked ``h256`` 80-dim contract.

Outputs standard Contract-1 ``.npz`` files (``hist_traj``, ``lane_ctx``,
``future_xy``, ``traj_normalized=1``) directly consumable by
``experiments/train_waymo_neural.py`` and ``experiments/train_lidar_neural.py``.
"""

from __future__ import annotations

# Direct-script execution needs ROOT/src on sys.path before package imports.
# ruff: noqa: E402

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from pbs.data.highd import discover_recordings as discover_highd_recordings
from pbs.data.highd import extract_recording_scenarios as extract_highd_scenarios
from pbs.data.scenarios import make_scenario, quintic_lateral, quintic_lateral_vel
from pbs.data.womd import load_clip
from pbs.perception import Lidar2DSensor, MultiObjectKalmanTracker, PerceptionPipeline
from pbs.perception.sensor import LidarBody
from pbs.prediction.features import (
    HISTORY_STEPS,
    extract_lane_features,
    extract_traj_matrix,
    world_to_agent,
)
from pbs.prediction.neural import MODEL_DT, MODEL_HORIZON
from pbs.sim.collision import PEDESTRIAN_RADIUS, VEHICLE_LENGTH, VEHICLE_WIDTH
from pbs.types import Scenario, Trajectory
from pbs.utils import state_at

DEFAULT_OUT_DIR = ROOT / "data"
FORBIDDEN_FIXTURES_DIR = (ROOT / "tests" / "fixtures").resolve()
# Seeds in [0, RESERVED_EVAL_SEED_MAX) are reserved exclusively for held-out evaluation suites.
RESERVED_EVAL_SEED_MAX = 100_000

# Default scenario counts (full scale vs --quick smoke mode).
FULL_COUNTS = {
    "clean_mix": 750,
    "lidar_cut_in": 400,
    "lidar_lead_brake": 250,
    "lidar_occluded_cut_in": 500,
    "lidar_partial_occlusion_straight": 550,
}
QUICK_COUNTS = {
    "clean_mix": 20,
    "lidar_cut_in": 20,
    "lidar_lead_brake": 15,
    "lidar_occluded_cut_in": 25,
    "lidar_partial_occlusion_straight": 30,
}


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    kind: str
    seed: int
    is_lidar: bool
    split: str  # "train" or "val"
    waymo_path: str | None = None


def _arc_straight_frame(s: np.ndarray, radius: float, max_sweep: float = 0.65 * np.pi):
    r_abs = abs(radius)
    sign = 1.0 if radius >= 0.0 else -1.0
    s_arc_max = r_abs * max_sweep
    s_arr = np.asarray(s, dtype=float)
    s_clamped = np.minimum(s_arr, s_arc_max)
    s_extra = np.maximum(0.0, s_arr - s_arc_max)
    theta = sign * (s_clamped / r_abs)
    cx = radius * np.sin(theta)
    cy = radius * (1.0 - np.cos(theta))
    tx = np.cos(theta)
    ty = np.sin(theta)
    cx = cx + s_extra * tx
    cy = cy + s_extra * ty
    nx, ny = -ty, tx
    in_arc = s_arr <= s_arc_max
    return cx, cy, tx, ty, nx, ny, in_arc


def _make_clean_mix_scenario(rng: np.random.Generator, *, dt: float = MODEL_DT) -> Scenario:
    """Diverse clean scenario preserving baseline kinematics and curved roads."""
    choice = int(rng.integers(0, 6))
    lane_w = float(rng.uniform(3.2, 3.9))
    duration = 10.0

    if choice == 0:  # cut_in
        v_ego = float(rng.uniform(10.0, 22.0))
        rel_v = float(rng.uniform(-3.0, min(7.0, v_ego - 3.0)))
        lc_min = max(2.8, float(np.sqrt(5.774 * lane_w / 3.0)) + 0.05)
        lc_t = float(rng.uniform(lc_min, 5.0))
        v_cut = v_ego - rel_v
        a_min = max(-2.5, -(v_cut - 1.5) / lc_t)
        return make_scenario(
            "cut_in",
            gap_d=float(rng.uniform(12.0, 48.0)),
            rel_v=rel_v,
            cut_in_t=float(rng.uniform(0.3, 3.5)),
            lc_T=lc_t,
            a_cutter=float(rng.uniform(a_min, 2.5)),
            v_ego=v_ego,
            lane_width=lane_w,
            from_left=bool(rng.integers(0, 2)),
            duration=duration,
            dt=dt,
        )
    if choice == 1:  # lead_brake
        v_ego = float(rng.uniform(10.0, 22.0))
        rel_v = float(rng.uniform(-2.0, min(5.0, v_ego - 3.0)))
        return make_scenario(
            "lead_brake",
            init_gap=float(rng.uniform(15.0, 65.0)),
            decel=float(rng.uniform(0.8, 6.8)),
            t_brake=float(rng.uniform(0.4, 3.5)),
            rel_v=rel_v,
            v_ego=v_ego,
            lane_width=lane_w,
            duration=duration,
            dt=dt,
        )
    if choice == 2:  # crossing
        sc = make_scenario(
            "crossing",
            gap_d=float(rng.uniform(18.0, 52.0)),
            arrival_t=float(rng.uniform(1.5, 5.0)),
            lateral_v=float(rng.uniform(0.8, 2.8)),
            lane_width=lane_w,
            duration=duration,
            dt=dt,
        )
        if rng.random() < 0.5:
            sc.agents[0].y = -sc.agents[0].y
            sc.agents[0].heading = -sc.agents[0].heading
        return sc
    if choice == 3:  # lane cruise
        t = np.arange(0.0, duration + 0.5 * dt, dt)
        v_ag = float(rng.uniform(5.0, 22.0))
        y0 = float(rng.choice([-1.0, 0.0, 1.0])) * lane_w + float(rng.uniform(-0.35, 0.35))
        x0 = float(rng.uniform(10.0, 55.0))
        a_g = float(rng.uniform(-0.8, 0.8))
        v_t = np.maximum(0.5, v_ag + a_g * np.clip(t - 1.0, 0.0, 3.0))
        x = x0 + np.concatenate(([0.0], np.cumsum(0.5 * (v_t[:-1] + v_t[1:]) * dt)))
        y = np.full_like(t, y0)
        ag = Trajectory(t, x, y, v_t, np.zeros_like(t), agent_type="vehicle", agent_id="cruise")
        ego_path = np.array([[0.0, 0.0], [max(260.0, 25.0 * duration + 100.0), 0.0]])
        return Scenario(
            (0.0, 0.0, 0.0, 15.0), ego_path, [ag], dt=dt, kind="cruise", lane_width=lane_w
        )
    if choice == 4:  # aborted lane change
        t = np.arange(0.0, duration + 0.5 * dt, dt)
        sign = 1.0 if rng.integers(0, 2) else -1.0
        v_ag = float(rng.uniform(9.0, 20.0))
        t_start = float(rng.uniform(0.5, 2.5))
        half_dur = float(rng.uniform(1.3, 2.3))
        y0 = sign * lane_w
        y_mid = sign * (lane_w - float(rng.uniform(0.8, 1.7)))
        y_in = quintic_lateral(y0, y_mid, half_dur, t, t0=t_start)
        vy_in = quintic_lateral_vel(y0, y_mid, half_dur, t, t0=t_start)
        y_out = quintic_lateral(y_mid, y0, half_dur, t, t0=t_start + half_dur)
        vy_out = quintic_lateral_vel(y_mid, y0, half_dur, t, t0=t_start + half_dur)
        first_half = t <= t_start + half_dur
        y = np.where(first_half, y_in, y_out)
        vy = np.where(first_half, vy_in, vy_out)
        x = float(rng.uniform(12.0, 40.0)) + v_ag * t
        vx = np.full_like(t, v_ag)
        ag = Trajectory(t, x, y, np.hypot(vx, vy), np.arctan2(vy, vx), agent_id="abort")
        ego_path = np.array([[0.0, 0.0], [max(250.0, v_ag * duration + 100.0), 0.0]])
        return Scenario(
            (0.0, 0.0, 0.0, v_ag), ego_path, [ag], dt=dt, kind="abort", lane_width=lane_w
        )

    # choice == 5: curved road
    radius = float(rng.choice([-1.0, 1.0]) * rng.uniform(50.0, 240.0))
    v_ag = float(rng.uniform(8.0, 18.0))
    a_lon = float(rng.uniform(-1.5, 1.5))
    lc_start = float(rng.uniform(0.5, 2.8))
    lc_dur = float(rng.uniform(2.8, 4.6))
    if rng.random() < 0.5:
        lat_start, lat_end = float(rng.choice([-1.0, 1.0])) * lane_w, 0.0
    else:
        lat_start = float(rng.choice([-1.0, 0.0, 1.0])) * lane_w
        lat_end = lat_start
    t = np.arange(0.0, duration + 0.5 * dt, dt)
    s_path = np.arange(0.0, max(260.0, v_ag * duration + 120.0), 1.0)
    px, py, _, _, _, _, _ = _arc_straight_frame(s_path, radius)
    ego_path = np.column_stack((px, py))
    v_t = np.maximum(1.0, v_ag + a_lon * np.clip(t - lc_start, 0.0, lc_dur))
    s_t = np.concatenate(([0.0], np.cumsum(0.5 * (v_t[:-1] + v_t[1:]) * dt))) + rng.uniform(
        10.0, 40.0
    )
    if abs(lat_end - lat_start) > 1e-6:
        d_lat = quintic_lateral(lat_start, lat_end, lc_dur, t, t0=lc_start)
        d_lat_dot = quintic_lateral_vel(lat_start, lat_end, lc_dur, t, t0=lc_start)
    else:
        d_lat = np.full_like(t, lat_start)
        d_lat_dot = np.zeros_like(t)
    cx, cy, tx, ty, nx, ny, in_arc = _arc_straight_frame(s_t, radius)
    x = cx + d_lat * nx
    y = cy + d_lat * ny
    scale = np.where(in_arc, np.maximum(0.2, 1.0 - d_lat / radius), 1.0)
    vx = v_t * scale * tx + d_lat_dot * nx
    vy = v_t * scale * ty + d_lat_dot * ny
    ag = Trajectory(t, x, y, np.hypot(vx, vy), np.unwrap(np.arctan2(vy, vx)), agent_id="curved")
    return Scenario((0.0, 0.0, 0.0, v_ag), ego_path, [ag], dt=dt, kind="curved", lane_width=lane_w)


def _make_lidar_cut_in(rng: np.random.Generator, *, dt: float = MODEL_DT) -> Scenario:
    lane_w = float(rng.uniform(3.2, 3.9))
    v_ego = float(rng.uniform(10.0, 21.0))
    rel_v = float(rng.uniform(-2.5, min(6.5, v_ego - 3.5)))
    lc_min = max(2.8, float(np.sqrt(5.774 * lane_w / 3.0)) + 0.05)
    lc_t = float(rng.uniform(lc_min, 4.8))
    v_cut = v_ego - rel_v
    a_min = max(-2.5, -(v_cut - 1.5) / lc_t)
    return make_scenario(
        "cut_in",
        gap_d=float(rng.uniform(11.0, 42.0)),
        rel_v=rel_v,
        cut_in_t=float(rng.uniform(0.3, 3.2)),
        lc_T=lc_t,
        a_cutter=float(rng.uniform(a_min, 2.0)),
        v_ego=v_ego,
        lane_width=lane_w,
        from_left=bool(rng.integers(0, 2)),
        duration=9.5,
        dt=dt,
    )


def _make_lidar_lead_brake(rng: np.random.Generator, *, dt: float = MODEL_DT) -> Scenario:
    lane_w = float(rng.uniform(3.2, 3.9))
    v_ego = float(rng.uniform(10.0, 22.0))
    rel_v = float(rng.uniform(-2.0, min(5.5, v_ego - 3.5)))
    return make_scenario(
        "lead_brake",
        init_gap=float(rng.uniform(14.0, 56.0)),
        decel=float(rng.uniform(1.5, 6.8)),
        t_brake=float(rng.uniform(0.4, 3.4)),
        rel_v=rel_v,
        v_ego=v_ego,
        lane_width=lane_w,
        duration=9.5,
        dt=dt,
    )


def _make_lidar_occluded_cut_in(rng: np.random.Generator, *, dt: float = MODEL_DT) -> Scenario:
    """Two-vehicle occluded cut-in: adjacent blocker masks the cutter before cut-in."""
    lane_w = float(rng.uniform(3.3, 3.8))
    from_left = bool(rng.integers(0, 2))
    sign = 1.0 if from_left else -1.0
    v_ego = float(rng.uniform(11.0, 20.0))
    rel_v = float(rng.uniform(-1.5, min(5.5, v_ego - 4.0)))
    blocker_gap = float(rng.uniform(11.0, 26.0))
    cutter_lead = float(rng.uniform(6.5, 20.0))
    gap_d = blocker_gap + cutter_lead

    lc_min = max(2.8, float(np.sqrt(5.774 * lane_w / 3.0)) + 0.05)
    lc_t = float(rng.uniform(lc_min, 4.4))
    v_cut = v_ego - rel_v
    a_min = max(-2.0, -(v_cut - 1.5) / lc_t)
    sc = make_scenario(
        "cut_in",
        gap_d=gap_d,
        rel_v=rel_v,
        cut_in_t=float(rng.uniform(0.3, 2.8)),
        lc_T=lc_t,
        a_cutter=float(rng.uniform(a_min, 1.5)),
        v_ego=v_ego,
        lane_width=lane_w,
        from_left=from_left,
        duration=9.5,
        dt=dt,
    )
    times = sc.agents[0].t.copy()
    v_blocker = float(np.clip(v_ego - rel_v + rng.uniform(-2.5, 1.5), 6.0, 21.0))
    blocker_y = sign * float(rng.uniform(2.55, lane_w + 0.15))
    blocker = Trajectory(
        t=times,
        x=blocker_gap + v_blocker * times,
        y=np.full_like(times, blocker_y),
        v=np.full_like(times, v_blocker),
        heading=np.zeros_like(times),
        agent_type="vehicle",
        agent_id="blocker",
    )
    sc.agents.append(blocker)
    sc.kind = "lidar_occluded_cut_in"
    return sc


def _make_lidar_partial_occlusion_straight(
    rng: np.random.Generator, *, dt: float = MODEL_DT
) -> Scenario:
    """Adjacent straight-driving vehicle swept by an outer-side blocker shadow.

    Reproduces the asymmetric L-Shape center jump toward ego's lane while true vy = 0.
    """
    lane_w = float(rng.uniform(3.3, 3.8))
    sign = 1.0 if rng.integers(0, 2) else -1.0
    duration = 9.5
    t = np.arange(0.0, duration + 0.5 * dt, dt)

    v_ego = float(rng.uniform(11.0, 20.0))
    v_target = float(rng.uniform(8.0, 19.0))
    a_target = float(rng.uniform(-0.5, 0.5))
    v_t = np.maximum(3.0, v_target + a_target * np.clip(t - 1.0, 0.0, 3.5))
    x_target0 = float(rng.uniform(16.0, 40.0))
    x_target = x_target0 + np.concatenate(([0.0], np.cumsum(0.5 * (v_t[:-1] + v_t[1:]) * dt)))
    y_target = np.full_like(t, sign * (lane_w + float(rng.uniform(-0.20, 0.30))))

    target = Trajectory(
        t=t,
        x=x_target,
        y=y_target,
        v=v_t,
        heading=np.zeros_like(t),
        agent_type="vehicle",
        agent_id="adjacent",
    )

    # Outer-side blocker behind the target sweeps its angular shadow across the target's outer face.
    x_blocker0 = max(6.5, x_target0 - float(rng.uniform(6.5, 18.0)))
    v_blocker = float(np.clip(v_target + rng.uniform(-3.5, 1.5), 5.0, 20.0))
    y_blocker = np.full_like(t, sign * (lane_w + float(rng.uniform(0.35, 1.35))))
    blocker = Trajectory(
        t=t,
        x=x_blocker0 + v_blocker * t,
        y=y_blocker,
        v=np.full_like(t, v_blocker),
        heading=np.zeros_like(t),
        agent_type="vehicle",
        agent_id="blocker",
    )

    ego_path = np.array([[0.0, 0.0], [max(260.0, max(v_ego, v_target) * duration + 100.0), 0.0]])
    return Scenario(
        ego_start=(0.0, 0.0, 0.0, v_ego),
        ego_path=ego_path,
        agents=[target, blocker],
        dt=dt,
        kind="lidar_partial_occlusion_straight",
        lane_width=lane_w,
        params={"duration": duration, "target_vy": 0.0},
    )


def _ego_pose_along_path(ego_path: np.ndarray, s_query: float) -> tuple[np.ndarray, float]:
    segs = np.diff(ego_path, axis=0)
    lens = np.linalg.norm(segs, axis=1)
    valid = lens > 1e-9
    segs, lens = segs[valid], lens[valid]
    starts = ego_path[:-1][valid]
    cum = np.concatenate(([0.0], np.cumsum(lens)))
    idx = int(np.searchsorted(cum[1:], s_query, side="right"))
    idx = min(max(idx, 0), len(lens) - 1)
    frac = (s_query - cum[idx]) / lens[idx]
    pos = starts[idx] + frac * segs[idx]
    heading = float(np.arctan2(segs[idx, 1], segs[idx, 0]))
    return pos, heading


def _extract_clean_windows(
    sc: Scenario,
    *,
    scenario_id: str,
    kind: str,
    stride_steps: int,
    horizon: int = MODEL_HORIZON,
    max_target_length: float = 7.5,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[dict]]:
    hists, lanes, futures, metas = [], [], [], []
    agent_sizes: dict[str, tuple[float, float]] = sc.params.get("agent_sizes", {})
    for agent in sc.agents:
        ag_len = float(agent_sizes.get(agent.agent_id, (VEHICLE_LENGTH, VEHICLE_WIDTH))[0])
        if ag_len > max_target_length:
            continue
        n = len(agent.t)
        for idx in range(HISTORY_STEPS - 1, n - horizon, stride_steps):
            sl = slice(idx - HISTORY_STEPS + 1, idx + 1)
            hist = Trajectory(
                agent.t[sl],
                agent.x[sl],
                agent.y[sl],
                agent.v[sl],
                agent.heading[sl],
                agent.agent_type,
                agent.agent_id,
            )
            traj_mat = extract_traj_matrix(hist, dt=sc.dt, steps=HISTORY_STEPS, normalize=True)
            lane_vec = extract_lane_features(hist, sc.ego_path, lane_width=sc.lane_width)
            origin = np.array([agent.x[idx], agent.y[idx]], dtype=float)
            theta0 = float(agent.heading[idx])
            fut_world = np.column_stack(
                (agent.x[idx + 1 : idx + 1 + horizon], agent.y[idx + 1 : idx + 1 + horizon])
            )
            fut_local = world_to_agent(fut_world, origin, theta0).astype(np.float32)
            if not (
                np.isfinite(traj_mat).all()
                and np.isfinite(lane_vec).all()
                and np.isfinite(fut_local).all()
            ):
                continue
            hists.append(traj_mat)
            lanes.append(lane_vec)
            futures.append(fut_local)
            metas.append(
                {
                    "scenario_id": scenario_id,
                    "kind": kind,
                    "is_lidar": 0,
                    "obs_gt_err_m": 0.0,
                }
            )
    return hists, lanes, futures, metas


def _extract_lidar_windows(
    sc: Scenario,
    rng: np.random.Generator,
    *,
    scenario_id: str,
    kind: str,
    stride_steps: int,
    horizon: int = MODEL_HORIZON,
    max_match_dist: float = 3.2,
    merge_guard_dist: float = 2.5,
    max_target_length: float = 7.5,
    label_mode: str = "displacement",
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[dict]]:
    """Run ``PerceptionPipeline`` causally and pair confirmed tracks with GT futures."""
    num_beams = int(rng.choice([360, 720], p=[0.35, 0.65]))
    range_noise = float(rng.uniform(0.01, 0.08))
    cluster_dist = float(rng.uniform(0.75, 1.20))
    meas_std = float(rng.uniform(0.15, 0.30))

    sensor = Lidar2DSensor(
        n_beams=num_beams,
        range_noise_std=range_noise,
        seed=int(rng.integers(0, 2**31 - 1)),
    )
    tracker = MultiObjectKalmanTracker(measurement_std=meas_std)
    pipeline = PerceptionPipeline(
        sensor=sensor,
        tracker=tracker,
        cluster_distance=cluster_dist,
    )

    dt = float(sc.dt)
    t_end = min(float(ag.t[-1]) for ag in sc.agents)
    t_start = max(float(ag.t[0]) for ag in sc.agents)
    times = np.arange(t_start, t_end + 0.5 * dt, dt)
    if len(times) <= horizon + 2:
        return [], [], [], []

    ego_v0 = float(sc.ego_start[3])
    ego_v_jitter = float(rng.uniform(-1.0, 1.0))
    ego_v = max(2.0, ego_v0 + ego_v_jitter)
    # Determine initial ego arc length along ego_path (0 for synthetic, projected for Waymo).
    ego_xy0 = np.array([float(sc.ego_start[0]), float(sc.ego_start[1])], dtype=float)
    d_start = np.linalg.norm(sc.ego_path - ego_xy0[None, :], axis=1)
    start_idx = int(np.argmin(d_start)) + 1
    s0 = float(np.sum(np.linalg.norm(np.diff(sc.ego_path[:start_idx], axis=0), axis=1)))

    hists, lanes, futures, metas = [], [], [], []
    # Track ID -> (last_gt_idx, consecutive_same_matches)
    track_gt_state: dict[str, tuple[int, int]] = {}
    step_since_emit: dict[str, int] = {}

    agent_sizes = sc.params.get("agent_sizes", {}) if isinstance(sc.params, dict) else {}
    agent_lw = [
        agent_sizes.get(ag.agent_id, (VEHICLE_LENGTH, VEHICLE_WIDTH)) for ag in sc.agents
    ]
    agent_match_limits = [max(max_match_dist, 0.55 * float(lw[0]) + 0.8) for lw in agent_lw]

    for step_idx, t_now in enumerate(times):
        ego_xy, ego_heading = _ego_pose_along_path(sc.ego_path, s0 + ego_v * (t_now - t_start))
        bodies: list[LidarBody] = []
        gt_centers = np.empty((len(sc.agents), 2), dtype=float)
        for j, ag in enumerate(sc.agents):
            pos = state_at(ag, t_now)
            gt_centers[j] = pos
            hdg = float(np.interp(t_now, ag.t, np.unwrap(ag.heading)))
            length_j, width_j = agent_lw[j]
            bodies.append(
                LidarBody(
                    center=pos,
                    heading=hdg,
                    length=float(length_j),
                    width=float(width_j),
                    radius=PEDESTRIAN_RADIUS if ag.agent_type == "pedestrian" else None,
                )
            )

        tracks = pipeline.observe(
            t_now=float(t_now),
            ego_xy=ego_xy,
            ego_heading=ego_heading,
            current_agent_states=bodies,
        )
        if not tracks:
            continue

        # 1-to-1 greedy nearest GT association with size-aware gate (handles ~16 m trucks).
        candidates = sorted(
            (
                float(np.linalg.norm(np.array([tr.x[-1], tr.y[-1]]) - gt_centers[j])),
                i,
                j,
            )
            for i, tr in enumerate(tracks)
            for j in range(len(sc.agents))
        )
        used_tr: set[int] = set()
        used_gt: set[int] = set()
        matched: dict[int, tuple[int, float]] = {}
        for dist, i, j in candidates:
            if dist > agent_match_limits[j]:
                continue
            if i in used_tr or j in used_gt:
                continue
            used_tr.add(i)
            used_gt.add(j)
            matched[i] = (j, dist)

        # Remaining future time check.
        fut_times = t_now + np.arange(1, horizon + 1, dtype=float) * dt
        can_emit_horizon = float(fut_times[-1]) <= t_end + 1e-6

        for i, tr in enumerate(tracks):
            tid = tr.agent_id
            if i not in matched:
                track_gt_state.pop(tid, None)
                continue
            gt_idx, dist = matched[i]

            # Cluster-merge guard: skip ambiguous frames when another GT agent is too close.
            obs_xy = np.array([float(tr.x[-1]), float(tr.y[-1])], dtype=float)
            all_dists = np.linalg.norm(gt_centers - obs_xy[None, :], axis=1)
            other_close = np.any(np.delete(all_dists, gt_idx) < merge_guard_dist)

            prev = track_gt_state.get(tid)
            if prev is not None and prev[0] == gt_idx:
                streak = prev[1] + 1
            else:
                streak = 1
            track_gt_state[tid] = (gt_idx, streak)

            if not can_emit_horizon or other_close:
                continue
            # Keep oversized trucks (> max_target_length) in LidarBody as physical occluders,
            # but do not emit their unobservable ~8 m center-vs-rear-bumper offset as labels.
            if float(agent_lw[gt_idx][0]) > max_target_length:
                continue
            # Require at least 2 confirmed consistent frames (no ID switch) and stride spacing.
            if len(tr.t) < 2 or streak < 2:
                continue
            last_emit = step_since_emit.get(tid, -stride_steps)
            if step_idx - last_emit < stride_steps:
                continue

            gt_ag = sc.agents[gt_idx]
            if float(fut_times[-1]) > float(gt_ag.t[-1]) + 1e-6:
                continue

            traj_mat = extract_traj_matrix(tr, dt=dt, steps=HISTORY_STEPS, normalize=True)
            lane_vec = extract_lane_features(tr, sc.ego_path, lane_width=sc.lane_width)

            # Supervise true future displacement rotated into the observed heading frame.
            # This eliminates unobservable +/-2 m bumper-to-center offsets while preserving
            # full correction of tilted obs_heading, fake KF lateral velocity, and braking lag.
            fut_world = np.column_stack(
                (np.interp(fut_times, gt_ag.t, gt_ag.x), np.interp(fut_times, gt_ag.t, gt_ag.y))
            )
            obs_heading = float(tr.heading[-1])
            if label_mode == "displacement":
                gt_now = gt_centers[gt_idx]
                fut_disp_world = fut_world - gt_now[None, :]
                fut_local = world_to_agent(
                    obs_xy[None, :] + fut_disp_world, obs_xy, obs_heading
                ).astype(np.float32)
            elif label_mode == "absolute":
                fut_local = world_to_agent(fut_world, obs_xy, obs_heading).astype(np.float32)
            else:
                raise ValueError(f"Unsupported label_mode: {label_mode!r}")

            if not (
                np.isfinite(traj_mat).all()
                and np.isfinite(lane_vec).all()
                and np.isfinite(fut_local).all()
            ):
                continue

            step_since_emit[tid] = step_idx
            hists.append(traj_mat)
            lanes.append(lane_vec)
            futures.append(fut_local)
            metas.append(
                {
                    "scenario_id": scenario_id,
                    "kind": kind,
                    "is_lidar": 1,
                    "obs_gt_err_m": float(dist),
                }
            )

    return hists, lanes, futures, metas


def _run_one_spec(
    spec: ScenarioSpec, stride_steps: int, horizon: int
) -> tuple[str, list[np.ndarray], list[np.ndarray], list[np.ndarray], list[dict]]:
    rng = np.random.default_rng(spec.seed)
    if spec.kind == "clean_mix":
        sc = _make_clean_mix_scenario(rng)
    elif spec.kind == "lidar_cut_in":
        sc = _make_lidar_cut_in(rng)
    elif spec.kind == "lidar_lead_brake":
        sc = _make_lidar_lead_brake(rng)
    elif spec.kind == "lidar_occluded_cut_in":
        sc = _make_lidar_occluded_cut_in(rng)
    elif spec.kind == "lidar_partial_occlusion_straight":
        sc = _make_lidar_partial_occlusion_straight(rng)
    elif spec.kind == "waymo_lidar":
        assert spec.waymo_path is not None
        sc = load_clip(Path(spec.waymo_path))
    else:
        raise ValueError(f"Unknown scenario kind: {spec.kind}")

    if spec.is_lidar:
        h, ln, fu, meta = _extract_lidar_windows(
            sc,
            rng,
            scenario_id=spec.scenario_id,
            kind=spec.kind,
            stride_steps=stride_steps,
            horizon=horizon,
        )
    else:
        h, ln, fu, meta = _extract_clean_windows(
            sc,
            scenario_id=spec.scenario_id,
            kind=spec.kind,
            stride_steps=stride_steps,
            horizon=horizon,
        )
    return spec.split, h, ln, fu, meta


def _worker_star(args):
    return _run_one_spec(*args)


def _run_highd_recording(
    args: tuple[str, str, str, int, int, int, int]
) -> tuple[str, list[np.ndarray], list[np.ndarray], list[np.ndarray], list[dict]]:
    highd_dir, rec_id, split, max_per_rec, rec_seed, stride_steps, horizon = args
    rng = np.random.default_rng(rec_seed)
    scenarios = extract_highd_scenarios(
        Path(highd_dir),
        rec_id,
        max_scenarios=max_per_rec,
        seed=rec_seed,
    )
    h_all, l_all, f_all, m_all = [], [], [], []
    for idx, sc in enumerate(scenarios):
        sid = f"highd_rec{rec_id}_s{idx:03d}"
        h, ln, fu, meta = _extract_lidar_windows(
            sc,
            rng,
            scenario_id=sid,
            kind="highd_lidar",
            stride_steps=stride_steps,
            horizon=horizon,
        )
        h_all.extend(h)
        l_all.extend(ln)
        f_all.extend(fu)
        m_all.extend(meta)
    return split, h_all, l_all, f_all, m_all


def _run_womd_scenario(
    args: tuple[Scenario, str, str, int, int, int, bool]
) -> tuple[str, list[np.ndarray], list[np.ndarray], list[np.ndarray], list[dict]]:
    sc, split, w_sid, sc_seed, stride_steps, horizon, include_clean = args
    rng = np.random.default_rng(sc_seed)
    sid = f"womd_tf_{w_sid}"
    h_all, l_all, f_all, m_all = _extract_lidar_windows(
        sc,
        rng,
        scenario_id=sid,
        kind="womd_tfrecord_lidar",
        stride_steps=stride_steps,
        horizon=horizon,
    )
    if include_clean:
        hc, lc, fc, mc = _extract_clean_windows(
            sc,
            scenario_id=sid,
            kind="womd_tfrecord_clean",
            stride_steps=stride_steps,
            horizon=horizon,
        )
        h_all.extend(hc)
        l_all.extend(lc)
        f_all.extend(fc)
        m_all.extend(mc)
    return split, h_all, l_all, f_all, m_all


def _validate_waymo_dir(waymo_dir: Path) -> list[Path]:
    resolved = waymo_dir.resolve()
    if resolved == FORBIDDEN_FIXTURES_DIR or FORBIDDEN_FIXTURES_DIR in resolved.parents:
        raise ValueError(
            f"Refusing to load Waymo training clips from frozen test fixtures: {resolved}"
        )
    if not resolved.is_dir():
        raise FileNotFoundError(f"Waymo directory not found: {resolved}")
    paths = sorted(resolved.glob("*.npz"))
    if not paths:
        raise ValueError(f"No .npz Waymo clip files found in {resolved}")
    return paths


def _draw_train_seed(rng: np.random.Generator) -> int:
    """Draw a synthetic training seed outside [0, RESERVED_EVAL_SEED_MAX)."""
    sc_seed = int(rng.integers(0, 2**31 - 1))
    while sc_seed < RESERVED_EVAL_SEED_MAX:
        sc_seed = int(rng.integers(0, 2**31 - 1))
    return sc_seed


def build_specs(
    counts: dict[str, int],
    *,
    seed: int = 42,
    val_ratio: float = 0.2,
    waymo_dir: Path | None = None,
) -> list[ScenarioSpec]:
    rng = np.random.default_rng(seed)
    specs: list[ScenarioSpec] = []

    for kind, n_sc in counts.items():
        if n_sc <= 0:
            continue
        is_lidar = kind != "clean_mix"
        n_val = max(1, int(round(n_sc * val_ratio))) if n_sc >= 2 else 0
        perm = rng.permutation(n_sc)
        val_set = set(perm[:n_val].tolist())
        for i in range(n_sc):
            sc_seed = _draw_train_seed(rng)
            specs.append(
                ScenarioSpec(
                    scenario_id=f"{kind}_{i:06d}",
                    kind=kind,
                    seed=sc_seed,
                    is_lidar=is_lidar,
                    split="val" if i in val_set else "train",
                )
            )

    if waymo_dir is not None:
        waymo_paths = _validate_waymo_dir(waymo_dir)
        n_w = len(waymo_paths)
        n_val = max(1, int(round(n_w * val_ratio))) if n_w >= 2 else 0
        perm = rng.permutation(n_w)
        val_set = set(perm[:n_val].tolist())
        for i, path in enumerate(waymo_paths):
            sc_seed = _draw_train_seed(rng)
            specs.append(
                ScenarioSpec(
                    scenario_id=f"waymo_{path.stem}",
                    kind="waymo_lidar",
                    seed=sc_seed,
                    is_lidar=True,
                    split="val" if i in val_set else "train",
                    waymo_path=str(path),
                )
            )

    return specs


def generate_dataset(
    counts: dict[str, int],
    *,
    out_dir: Path,
    seed: int = 42,
    val_ratio: float = 0.2,
    stride_steps: int = 3,
    horizon: int = MODEL_HORIZON,
    workers: int = 1,
    waymo_dir: Path | None = None,
    highd_dir: Path | None = None,
    highd_recordings: int | None = None,
    highd_per_rec: int = 25,
    womd_tfrecord_dir: Path | None = None,
    womd_limit: int = 500,
    womd_clean_ratio: float = 0.25,
    womd_min_ego_speed: float = 2.0,
    prefix: str = "lidar",
) -> dict:
    t0 = time.perf_counter()
    specs = build_specs(counts, seed=seed, val_ratio=val_ratio, waymo_dir=waymo_dir)
    tasks = [(s, stride_steps, horizon) for s in specs]

    buckets = {
        "train": {"h": [], "l": [], "f": [], "meta": []},
        "val": {"h": [], "l": [], "f": [], "meta": []},
    }

    if tasks:
        if workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for split, h, ln, fu, meta in pool.map(_worker_star, tasks, chunksize=4):
                    buckets[split]["h"].extend(h)
                    buckets[split]["l"].extend(ln)
                    buckets[split]["f"].extend(fu)
                    buckets[split]["meta"].extend(meta)
        else:
            for task in tasks:
                split, h, ln, fu, meta = _worker_star(task)
                buckets[split]["h"].extend(h)
                buckets[split]["l"].extend(ln)
                buckets[split]["f"].extend(fu)
                buckets[split]["meta"].extend(meta)

    highd_info: dict | None = None
    if highd_dir is not None:
        rec_ids = discover_highd_recordings(highd_dir)
        if highd_recordings is not None:
            rec_ids = rec_ids[: int(highd_recordings)]
        rng_hd = np.random.default_rng(seed + 101)
        n_rec = len(rec_ids)
        n_val_rec = max(1, int(round(n_rec * val_ratio))) if n_rec >= 2 else 0
        perm_rec = rng_hd.permutation(n_rec)
        val_rec_idx = set(perm_rec[:n_val_rec].tolist())
        highd_tasks = [
            (
                str(highd_dir),
                rid,
                "val" if i in val_rec_idx else "train",
                int(highd_per_rec),
                int(rng_hd.integers(0, 2**31 - 1)),
                stride_steps,
                horizon,
            )
            for i, rid in enumerate(rec_ids)
        ]
        if workers > 1 and len(highd_tasks) > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for split, h, ln, fu, meta in pool.map(_run_highd_recording, highd_tasks):
                    buckets[split]["h"].extend(h)
                    buckets[split]["l"].extend(ln)
                    buckets[split]["f"].extend(fu)
                    buckets[split]["meta"].extend(meta)
        else:
            for htask in highd_tasks:
                split, h, ln, fu, meta = _run_highd_recording(htask)
                buckets[split]["h"].extend(h)
                buckets[split]["l"].extend(ln)
                buckets[split]["f"].extend(fu)
                buckets[split]["meta"].extend(meta)
        highd_info = {
            "dir": str(highd_dir),
            "n_recordings": n_rec,
            "train_recordings": [rec_ids[i] for i in range(n_rec) if i not in val_rec_idx],
            "val_recordings": [rec_ids[i] for i in sorted(val_rec_idx)],
            "max_per_recording": int(highd_per_rec),
        }

    womd_tf_info: dict | None = None
    if womd_tfrecord_dir is not None:
        from pbs.data.womd_lidar import iter_womd_lidar_scenarios

        if not (0.0 <= float(womd_clean_ratio) <= 1.0):
            raise ValueError(f"womd_clean_ratio must be in [0, 1], got {womd_clean_ratio}")
        rng_wm = np.random.default_rng(seed + 202)
        womd_scenarios = list(
            iter_womd_lidar_scenarios(
                womd_tfrecord_dir,
                limit=int(womd_limit),
                min_ego_speed=float(womd_min_ego_speed),
            )
        )
        n_wm = len(womd_scenarios)
        n_val_wm = max(1, int(round(n_wm * val_ratio))) if n_wm >= 2 else 0
        perm_wm = rng_wm.permutation(n_wm)
        val_wm_idx = set(perm_wm[:n_val_wm].tolist())
        womd_tasks = [
            (
                sc,
                "val" if i in val_wm_idx else "train",
                str(sc.params.get("womd_scenario_id", f"idx{i:06d}")),
                int(rng_wm.integers(0, 2**31 - 1)),
                stride_steps,
                horizon,
                bool(rng_wm.random() < float(womd_clean_ratio)),
            )
            for i, sc in enumerate(womd_scenarios)
        ]
        n_clean_sc = sum(1 for t in womd_tasks if t[6])
        if workers > 1 and len(womd_tasks) > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for split, h, ln, fu, meta in pool.map(_run_womd_scenario, womd_tasks, chunksize=4):
                    buckets[split]["h"].extend(h)
                    buckets[split]["l"].extend(ln)
                    buckets[split]["f"].extend(fu)
                    buckets[split]["meta"].extend(meta)
        else:
            for wtask in womd_tasks:
                split, h, ln, fu, meta = _run_womd_scenario(wtask)
                buckets[split]["h"].extend(h)
                buckets[split]["l"].extend(ln)
                buckets[split]["f"].extend(fu)
                buckets[split]["meta"].extend(meta)
        shard_counts: dict[str, int] = {}
        for sc in womd_scenarios:
            sname = str(sc.params.get("womd_shard", "unknown"))
            shard_counts[sname] = shard_counts.get(sname, 0) + 1
        womd_tf_info = {
            "path": str(womd_tfrecord_dir),
            "n_shards_used": len(shard_counts),
            "per_shard_scenarios": shard_counts,
            "n_scenarios": n_wm,
            "n_train_scenarios": n_wm - n_val_wm,
            "n_val_scenarios": n_val_wm,
            "womd_clean_ratio": float(womd_clean_ratio),
            "n_clean_paired_scenarios": int(n_clean_sc),
            "min_ego_speed": float(womd_min_ego_speed),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {
        "seed": seed,
        "val_ratio": val_ratio,
        "stride_steps": stride_steps,
        "horizon": horizon,
        "label_mode": "displacement",
        "counts_requested": counts,
        "waymo_dir": str(waymo_dir) if waymo_dir is not None else None,
        "highd": highd_info,
        "womd_tfrecord": womd_tf_info,
        "splits": {},
    }

    rng_shuffle = np.random.default_rng(seed + 999)
    for split_name in ("train", "val"):
        b = buckets[split_name]
        if not b["h"]:
            raise RuntimeError(f"Generated 0 samples for split '{split_name}'")
        n = len(b["h"])
        order = rng_shuffle.permutation(n)
        hist_arr = np.stack(b["h"]).astype(np.float32)[order]
        lane_arr = np.stack(b["l"]).astype(np.float32)[order]
        fut_arr = np.stack(b["f"]).astype(np.float32)[order]
        metas = [b["meta"][i] for i in order]

        is_lidar_arr = np.array([m["is_lidar"] for m in metas], dtype=np.int8)
        kind_arr = np.array([m["kind"] for m in metas])
        sid_arr = np.array([m["scenario_id"] for m in metas])
        err_arr = np.array([m["obs_gt_err_m"] for m in metas], dtype=np.float32)

        out_path = out_dir / f"{prefix}_{split_name}.npz"
        np.savez_compressed(
            out_path,
            hist_traj=hist_arr,
            lane_ctx=lane_arr,
            future_xy=fut_arr,
            traj_normalized=np.int32(1),
            is_lidar=is_lidar_arr,
            sample_kind=kind_arr,
            scenario_id=sid_arr,
            obs_gt_err_m=err_arr,
        )

        by_kind: dict[str, int] = {}
        for k in np.unique(kind_arr):
            by_kind[str(k)] = int(np.sum(kind_arr == k))
        lidar_mask = is_lidar_arr == 1
        summary["splits"][split_name] = {
            "path": str(out_path),
            "n_samples": int(n),
            "n_unique_scenarios": int(len(np.unique(sid_arr))),
            "n_lidar_samples": int(np.sum(lidar_mask)),
            "n_clean_samples": int(np.sum(~lidar_mask)),
            "mean_lidar_obs_gt_err_m": (
                round(float(np.mean(err_arr[lidar_mask])), 4) if np.any(lidar_mask) else 0.0
            ),
            "p90_lidar_obs_gt_err_m": (
                round(float(np.percentile(err_arr[lidar_mask], 90)), 4)
                if np.any(lidar_mask)
                else 0.0
            ),
            "by_kind": by_kind,
            "size_mb": round(out_path.stat().st_size / (1024 * 1024), 3),
        }

    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    (out_dir / f"{prefix}_dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--prefix", type=str, default="lidar")
    parser.add_argument("--quick", action="store_true", help="Fast smoke dataset (~110 scenarios)")
    parser.add_argument(
        "--scale", type=float, default=1.0, help="Multiplier on default scenario counts"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--stride-steps", type=int, default=3)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument(
        "--waymo-dir",
        type=Path,
        default=None,
        help="Optional directory of independent Waymo .npz clips (tests/fixtures/ is rejected)",
    )
    parser.add_argument(
        "--highd-dir",
        type=Path,
        default=None,
        help=(
            "Optional highD data/ directory containing "
            "*_tracks.csv / *_tracksMeta.csv / *_recordingMeta.csv"
        ),
    )
    parser.add_argument(
        "--highd-recordings",
        type=int,
        default=None,
        help="Max number of highD recordings to scan (default: all recordings in --highd-dir)",
    )
    parser.add_argument(
        "--highd-per-rec",
        type=int,
        default=25,
        help="Max multi-vehicle scenarios extracted per highD recording (default: 25)",
    )
    parser.add_argument(
        "--womd-tfrecord-dir",
        type=Path,
        default=None,
        help=(
            "Optional WOMD v1.2 .tfrecord shard file or directory "
            "(tests/fixtures/ IDs auto-blacklisted)"
        ),
    )
    parser.add_argument(
        "--womd-limit",
        type=int,
        default=500,
        help="Max WOMD raw TFRecord scenarios to scan (default: 500)",
    )
    parser.add_argument(
        "--womd-clean-ratio",
        type=float,
        default=0.25,
        help="Fraction of WOMD scenarios emitting paired clean GT windows (default: 0.25)",
    )
    parser.add_argument(
        "--womd-min-ego-speed",
        type=float,
        default=2.0,
        help="Minimum mean SDC speed (m/s) when filtering WOMD TFRecord scenarios (default: 2.0)",
    )
    parser.add_argument(
        "--no-synthetic",
        action="store_true",
        help="Disable synthetic scenarios (use only real data directories)",
    )
    args = parser.parse_args()

    if args.no_synthetic:
        counts = {}
    else:
        base = QUICK_COUNTS if args.quick else FULL_COUNTS
        counts = {k: max(2, int(round(v * args.scale))) for k, v in base.items()}
    summary = generate_dataset(
        counts,
        out_dir=args.out_dir,
        seed=args.seed,
        val_ratio=args.val_ratio,
        stride_steps=args.stride_steps,
        workers=args.workers,
        waymo_dir=args.waymo_dir,
        highd_dir=args.highd_dir,
        highd_recordings=args.highd_recordings,
        highd_per_rec=args.highd_per_rec,
        womd_tfrecord_dir=args.womd_tfrecord_dir,
        womd_limit=args.womd_limit,
        womd_clean_ratio=args.womd_clean_ratio,
        womd_min_ego_speed=args.womd_min_ego_speed,
        prefix=args.prefix,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
