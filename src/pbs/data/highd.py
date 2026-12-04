"""highD Highway Dataset -> 10 Hz right-handed multi-vehicle Scenario adapter.

Zero extra dependencies (NumPy + Pandas only) and zero changes to frozen
``pbs.types`` dataclasses.

Coordinate convention notes (highD v1.0):
- Raw ``(x, y)`` in ``XX_tracks.csv`` is the **top-left corner** of the vehicle
  bounding box in image coordinates (+x right, +y down), with ``width`` = length
  along x and ``height`` = width along y.
- We first convert to vehicle center ``(cx, cy) = (x + width/2, y + height/2)``,
  then transform both upper (``drivingDirection == 1``, moving -x) and lower
  (``drivingDirection == 2``, moving +x) highway directions into the project's
  canonical right-handed frame:
    - +x forward along ego's travel direction (ego starts at x = 0)
    - +y to ego's left (ego's lane centerline at y = 0)
- Per-agent true bounding dimensions ``(length, width)`` (including ~16 m trucks)
  are stored in ``scenario.params["agent_sizes"]`` so 2D LiDAR ray casting renders
  authentic highway car and truck occlusion shadows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pbs.types import Scenario, Trajectory

TARGET_DT = 0.1  # 10 Hz (matches MODEL_DT)
DEFAULT_DURATION = 7.0  # s (fits high-speed Autobahn cars within ~420 m FOV + 4 s future)


def discover_recordings(data_dir: str | Path) -> list[str]:
    """Return sorted recording IDs (e.g. ['01', '02', ...]) present in ``data_dir``."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"highD data directory not found: {root}")
    rec_ids: list[str] = []
    for p in sorted(root.glob("*_tracks.csv")):
        prefix = p.name[: -len("_tracks.csv")]
        if (root / f"{prefix}_tracksMeta.csv").is_file() and (
            root / f"{prefix}_recordingMeta.csv"
        ).is_file():
            rec_ids.append(prefix)
    if not rec_ids:
        raise FileNotFoundError(
            f"No complete highD recording triplets (*_tracks.csv, *_tracksMeta.csv, "
            f"*_recordingMeta.csv) found in {root}"
        )
    return rec_ids


def _parse_lane_markings(raw: str) -> np.ndarray:
    vals = [float(tok.strip()) for tok in str(raw).split(";") if tok.strip()]
    arr = np.asarray(vals, dtype=float)
    if len(arr) < 2 or not np.isfinite(arr).all():
        raise ValueError(f"Invalid highD lane markings: {raw!r}")
    return np.sort(arr)


def _lane_geometry(markings: np.ndarray, cy: float) -> tuple[float, float]:
    """Return ``(nearest_lane_center_y, median_lane_width)`` in image coordinates."""
    centers = 0.5 * (markings[:-1] + markings[1:])
    widths = np.diff(markings)
    idx = int(np.argmin(np.abs(centers - cy)))
    lane_w = float(np.median(widths))
    return float(centers[idx]), float(np.clip(lane_w, 2.8, 4.5))


def _to_right_handed(
    cx: np.ndarray,
    cy: np.ndarray,
    vx_raw: np.ndarray,
    vy_raw: np.ndarray,
    *,
    driving_direction: int,
    ego_x0: float,
    lane_y0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map highD image-frame centers/velocities into canonical right-handed ego frame.

    +x is forward along the driving direction; +y is to the driver's left.
    """
    if driving_direction == 2:
        # Moving right (+x in image); driver's left is -y in image.
        wx = cx - ego_x0
        wy = -(cy - lane_y0)
        vx = vx_raw
        vy = -vy_raw
    elif driving_direction == 1:
        # Moving left (-x in image); driver's left is +y in image.
        wx = -(cx - ego_x0)
        wy = cy - lane_y0
        vx = -vx_raw
        vy = vy_raw
    else:
        raise ValueError(f"Unsupported highD drivingDirection: {driving_direction}")
    return wx, wy, vx, vy


def _resample_track_10hz(
    frames: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    *,
    frame0: int,
    fps: float,
    duration: float,
    dt: float = TARGET_DT,
    agent_id: str,
) -> Trajectory:
    t_orig = (frames.astype(float) - float(frame0)) / float(fps)
    t_grid = np.arange(0.0, duration + 0.5 * dt, dt)
    qx = np.interp(t_grid, t_orig, wx)
    qy = np.interp(t_grid, t_orig, wy)
    qvx = np.interp(t_grid, t_orig, vx)
    qvy = np.interp(t_grid, t_orig, vy)
    speed = np.hypot(qvx, qvy)
    heading = np.arctan2(qvy, qvx)
    return Trajectory(
        t=t_grid,
        x=qx,
        y=qy,
        v=speed,
        heading=heading,
        agent_type="vehicle",
        agent_id=agent_id,
    )


def extract_recording_scenarios(
    data_dir: str | Path,
    recording_id: str,
    *,
    max_scenarios: int = 25,
    duration: float = DEFAULT_DURATION,
    dt: float = TARGET_DT,
    max_agents: int = 12,
    lon_range: tuple[float, float] = (-15.0, 85.0),
    lat_limit: float = 12.0,
    min_ego_speed: float = 5.0,
    seed: int = 42,
) -> list[Scenario]:
    """Extract balanced multi-vehicle 10 Hz ``Scenario`` clips from one highD recording.

    Balances scenarios containing at least one real lane-changing neighbor
    (``numLaneChanges >= 1``) and dense multi-lane / truck traffic scenarios so
    downstream 2D LiDAR scanning observes both real cut-ins and realistic
    partial-occlusion shadows.
    """
    root = Path(data_dir)
    rec_meta = pd.read_csv(root / f"{recording_id}_recordingMeta.csv").iloc[0]
    fps = float(rec_meta["frameRate"])
    upper_markings = _parse_lane_markings(rec_meta["upperLaneMarkings"])
    lower_markings = _parse_lane_markings(rec_meta["lowerLaneMarkings"])

    tracks_meta = pd.read_csv(root / f"{recording_id}_tracksMeta.csv")
    tracks_df = pd.read_csv(
        root / f"{recording_id}_tracks.csv",
        usecols=["frame", "id", "x", "y", "width", "height", "xVelocity", "yVelocity"],
    )

    # Index tracks_df by track id cleanly without slow pandas groupby loops.
    ids_col = tracks_df["id"].to_numpy(dtype=np.int64)
    order = np.argsort(ids_col, kind="mergesort")
    sorted_ids = ids_col[order]
    frames_all = tracks_df["frame"].to_numpy(dtype=np.int64)[order]
    x_all = tracks_df["x"].to_numpy(dtype=float)[order]
    y_all = tracks_df["y"].to_numpy(dtype=float)[order]
    w_all = tracks_df["width"].to_numpy(dtype=float)[order]
    h_all = tracks_df["height"].to_numpy(dtype=float)[order]
    vx_all = tracks_df["xVelocity"].to_numpy(dtype=float)[order]
    vy_all = tracks_df["yVelocity"].to_numpy(dtype=float)[order]

    uniq_ids, start_idx, counts = np.unique(sorted_ids, return_index=True, return_counts=True)
    track_slices: dict[int, slice] = {
        int(tid): slice(int(s), int(s + c))
        for tid, s, c in zip(uniq_ids, start_idx, counts, strict=True)
    }

    dur_frames = int(np.ceil(duration * fps))
    meta_by_id: dict[int, dict] = {}
    for row in tracks_meta.itertuples(index=False):
        tid = int(row.id)
        if tid not in track_slices:
            continue
        meta_by_id[tid] = {
            "id": tid,
            "length": float(row.width),
            "width": float(row.height),
            "initial_frame": int(row.initialFrame),
            "final_frame": int(row.finalFrame),
            "num_frames": int(row.numFrames),
            "cls": str(row.class_) if hasattr(row, "class_") else str(getattr(row, "class", "Car")),
            "direction": int(row.drivingDirection),
            "mean_speed": abs(float(row.meanXVelocity)),
            "num_lc": int(row.numLaneChanges),
        }

    # Note: pandas renames 'class' column in itertuples() to '_6' unless accessed safely.
    if "class" in tracks_meta.columns:
        cls_map = dict(
            zip(tracks_meta["id"].astype(int), tracks_meta["class"].astype(str), strict=True)
        )
        for tid, info in meta_by_id.items():
            info["cls"] = cls_map.get(tid, "Car")

    # Group track IDs by drivingDirection for fast neighbor lookup.
    by_dir: dict[int, list[dict]] = {1: [], 2: []}
    for info in meta_by_id.values():
        if info["direction"] in by_dir:
            by_dir[info["direction"]].append(info)

    rng = np.random.default_rng(seed)
    lc_candidates: list[tuple[int, int, int, list[int], bool, bool]] = []
    dense_candidates: list[tuple[int, int, int, list[int], bool, bool]] = []

    for direction, dir_tracks in by_dir.items():
        # Straight-cruising ego candidates (numLaneChanges == 0) with sufficient duration.
        ego_pool = [
            info
            for info in dir_tracks
            if info["num_lc"] == 0
            and (info["final_frame"] - info["initial_frame"]) >= dur_frames
            and info["mean_speed"] >= min_ego_speed
        ]
        if not ego_pool:
            continue

        # Sort neighbor pool by initial_frame for quick overlap filtering.
        for ego_info in ego_pool:
            ego_tid = ego_info["id"]
            sl_e = track_slices[ego_tid]
            e_frames = frames_all[sl_e]
            # Pick window start near ego entry (small slack if ego lasts longer than duration).
            slack = max(0, int(ego_info["final_frame"] - ego_info["initial_frame"] - dur_frames))
            offset = int(rng.integers(0, slack + 1)) if slack > 0 else 0
            f0 = int(ego_info["initial_frame"] + offset)
            f1 = f0 + dur_frames
            if e_frames[0] > f0 or e_frames[-1] < f1:
                continue

            i0 = int(np.searchsorted(e_frames, f0))
            if i0 >= len(e_frames) or e_frames[i0] != f0:
                continue
            ego_cx0 = float(x_all[sl_e][i0] + 0.5 * w_all[sl_e][i0])
            ego_cy0 = float(y_all[sl_e][i0] + 0.5 * h_all[sl_e][i0])

            # Find all same-direction neighbors covering [f0, f1] near ego.
            scored_neighbors: list[tuple[float, int, bool, bool]] = []
            for nb in dir_tracks:
                nb_tid = nb["id"]
                if nb_tid == ego_tid:
                    continue
                if nb["initial_frame"] > f0 or nb["final_frame"] < f1:
                    continue
                sl_n = track_slices[nb_tid]
                n_frames = frames_all[sl_n]
                if n_frames[0] > f0 or n_frames[-1] < f1:
                    continue
                ni0 = int(np.searchsorted(n_frames, f0))
                if ni0 >= len(n_frames) or n_frames[ni0] != f0:
                    continue
                nb_cx0 = float(x_all[sl_n][ni0] + 0.5 * w_all[sl_n][ni0])
                nb_cy0 = float(y_all[sl_n][ni0] + 0.5 * h_all[sl_n][ni0])
                dx = (nb_cx0 - ego_cx0) if direction == 2 else -(nb_cx0 - ego_cx0)
                dy = -(nb_cy0 - ego_cy0) if direction == 2 else (nb_cy0 - ego_cy0)
                if lon_range[0] <= dx <= lon_range[1] and abs(dy) <= lat_limit:
                    dist = float(np.hypot(dx, dy))
                    is_lc = nb["num_lc"] >= 1
                    is_truck = nb["cls"].lower() == "truck"
                    scored_neighbors.append((dist, nb_tid, is_lc, is_truck))

            if not scored_neighbors:
                continue
            scored_neighbors.sort(key=lambda item: item[0])
            chosen = scored_neighbors[:max_agents]
            nb_ids = [item[1] for item in chosen]
            has_lc = any(item[2] for item in chosen)
            has_truck = any(item[3] for item in chosen)
            entry = (ego_tid, direction, f0, nb_ids, has_lc, has_truck)
            if has_lc:
                lc_candidates.append(entry)
            elif len(nb_ids) >= 2:
                dense_candidates.append(entry)

    # Balance ~50% real lane-change scenarios and ~50% dense/truck multi-lane scenarios.
    rng.shuffle(lc_candidates)
    # Prioritize truck-containing dense scenarios first, then shuffle within tiers.
    truck_dense = [c for c in dense_candidates if c[5]]
    other_dense = [c for c in dense_candidates if not c[5]]
    rng.shuffle(truck_dense)
    rng.shuffle(other_dense)
    dense_ordered = truck_dense + other_dense

    n_lc_target = max_scenarios // 2
    selected = lc_candidates[:n_lc_target]
    rem = max_scenarios - len(selected)
    selected.extend(dense_ordered[:rem])
    if len(selected) < max_scenarios:
        selected.extend(lc_candidates[n_lc_target : n_lc_target + (max_scenarios - len(selected))])

    scenarios: list[Scenario] = []
    for ego_tid, direction, f0, nb_ids, has_lc, has_truck in selected:
        f1 = f0 + dur_frames
        markings = lower_markings if direction == 2 else upper_markings

        sl_e = track_slices[ego_tid]
        e_frames = frames_all[sl_e]
        mask_e = (e_frames >= f0) & (e_frames <= f1)
        ef = e_frames[mask_e]
        if len(ef) < 2:
            continue
        e_cx = x_all[sl_e][mask_e] + 0.5 * w_all[sl_e][mask_e]
        e_cy = y_all[sl_e][mask_e] + 0.5 * h_all[sl_e][mask_e]
        e_vx = vx_all[sl_e][mask_e]
        e_vy = vy_all[sl_e][mask_e]

        ego_x0 = float(e_cx[0])
        lane_y0, lane_width = _lane_geometry(markings, float(e_cy[0]))
        ewx, ewy, evx, evy = _to_right_handed(
            e_cx, e_cy, e_vx, e_vy, driving_direction=direction, ego_x0=ego_x0, lane_y0=lane_y0
        )
        ego_v0 = float(np.hypot(evx[0], evy[0]))
        if not np.isfinite(ego_v0) or ego_v0 < min_ego_speed:
            continue

        agents: list[Trajectory] = []
        agent_sizes: dict[str, tuple[float, float]] = {}
        for nb_tid in nb_ids:
            sl_n = track_slices[nb_tid]
            nf_all = frames_all[sl_n]
            mask_n = (nf_all >= f0) & (nf_all <= f1)
            nf = nf_all[mask_n]
            if len(nf) < 2 or nf[0] > f0 or nf[-1] < f1:
                continue
            n_cx = x_all[sl_n][mask_n] + 0.5 * w_all[sl_n][mask_n]
            n_cy = y_all[sl_n][mask_n] + 0.5 * h_all[sl_n][mask_n]
            n_vx = vx_all[sl_n][mask_n]
            n_vy = vy_all[sl_n][mask_n]
            nwx, nwy, nvx, nvy = _to_right_handed(
                n_cx,
                n_cy,
                n_vx,
                n_vy,
                driving_direction=direction,
                ego_x0=ego_x0,
                lane_y0=lane_y0,
            )
            aid = f"highd_{recording_id}_v{nb_tid}"
            traj = _resample_track_10hz(
                nf,
                nwx,
                nwy,
                nvx,
                nvy,
                frame0=f0,
                fps=fps,
                duration=duration,
                dt=dt,
                agent_id=aid,
            )
            if not (
                np.isfinite(traj.x).all()
                and np.isfinite(traj.y).all()
                and np.isfinite(traj.v).all()
                and np.isfinite(traj.heading).all()
            ):
                continue
            agents.append(traj)
            nb_meta = meta_by_id[nb_tid]
            agent_sizes[aid] = (float(nb_meta["length"]), float(nb_meta["width"]))

        if not agents:
            continue

        path_len = max(350.0, float(np.max(ewx)) + ego_v0 * 5.0 + 120.0)
        ego_path = np.array([[0.0, 0.0], [path_len, 0.0]], dtype=float)
        scenarios.append(
            Scenario(
                ego_start=(0.0, 0.0, 0.0, ego_v0),
                ego_path=ego_path,
                agents=agents,
                dt=dt,
                kind="highd_lidar",
                lane_width=lane_width,
                params={
                    "recording_id": str(recording_id),
                    "ego_track_id": int(ego_tid),
                    "driving_direction": int(direction),
                    "frame0": int(f0),
                    "duration": float(duration),
                    "has_lane_change_neighbor": bool(has_lc),
                    "has_truck": bool(has_truck),
                    "agent_sizes": agent_sizes,
                },
            )
        )

    return scenarios


__all__ = [
    "DEFAULT_DURATION",
    "TARGET_DT",
    "discover_recordings",
    "extract_recording_scenarios",
]
