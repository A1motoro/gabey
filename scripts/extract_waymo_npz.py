"""Extract observed-history -> true-future WOMD samples without future road/route leakage.

The reference road is the map lane matched to the SDC's observed state at t0, not
the target's lane and not the SDC's future trajectory. Branches use map tangent
continuity only. A fixed 3.5 m lane-width surrogate matches the existing replay.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from pbs.data.womd import (  # noqa: E402
    DT,
    VEHICLE,
    _time_grid,
    read_scenarios,
    sdc_index,
    shard_paths,
    track_arrays,
)
from pbs.prediction.features import (  # noqa: E402
    HISTORY_STEPS,
    _project_onto_path,
    extract_lane_features,
    extract_traj_matrix,
    world_to_agent,
)
from pbs.prediction.training_data import save_training_dataset  # noqa: E402
from pbs.types import Trajectory  # noqa: E402


def scene_split(scene_id: str, seed: int = 42, val_fraction: float = 0.2) -> str:
    """Stable across machines and incremental downloads; never Python's salted hash."""
    digest = hashlib.sha256(f"{seed}:{scene_id}".encode()).digest()
    return "val" if int.from_bytes(digest[:8], "big") / 2**64 < val_fraction else "train"


def map_lanes(scene) -> dict:
    lanes = {}
    for feature in scene.map_features:
        if not feature.HasField("lane"):
            continue
        path = np.array([(p.x, p.y) for p in feature.lane.polyline], dtype=float)
        if len(path) < 2 or not np.isfinite(path).all():
            continue
        keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6]
        path = path[keep]
        if len(path) >= 2:
            lanes[int(feature.id)] = (path, tuple(feature.lane.exit_lanes))
    return lanes


def reference_path(lanes: dict, position: np.ndarray, heading: float) -> tuple[np.ndarray, int]:
    """Match the present SDC state to directed map lanes; no future track input."""
    direction = np.array([np.cos(heading), np.sin(heading)])
    candidates = []
    for lane_id, (path, _) in lanes.items():
        vectors = np.diff(path, axis=0)
        lengths = np.linalg.norm(vectors, axis=1)
        fractions = np.clip(np.sum((position - path[:-1]) * vectors, axis=1) / lengths**2, 0, 1)
        projection = path[:-1] + fractions[:, None] * vectors
        distances = np.linalg.norm(position - projection, axis=1)
        angles = np.arccos(np.clip((vectors / lengths[:, None]) @ direction, -1, 1))
        eligible = (distances <= 8.0) & (angles <= np.pi / 4)
        if eligible.any():
            scores = np.where(eligible, distances + 4.0 * angles, np.inf)
            i = int(np.argmin(scores))
            candidates.append((float(scores[i]), lane_id))
    if not candidates:
        raise ValueError("no_observed_sdc_lane")
    _, lane_id = min(candidates)
    path = lanes[lane_id][0].copy()
    visited = {lane_id}
    current = lane_id
    # Extend short map pieces. At junctions choose continuity, never the true future route.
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


def scene_samples(scene, *, stride=5, per_scene=256, min_displacement=1.0, counts=None):
    """Yield near-SDC, same-flow vehicle samples with 50 continuously valid frames."""
    counts = Counter() if counts is None else counts
    try:
        times = _time_grid(scene)
        ego_index = sdc_index(scene)
    except ValueError:
        counts["invalid_scene_grid_or_sdc"] += 1
        return
    lanes = map_lanes(scene)
    if not lanes:
        counts["scene_without_map_lanes"] += 1
        return
    cached = {
        i: track_arrays(track)
        for i, track in enumerate(scene.tracks)
        if track.object_type == VEHICLE
    }
    ego_xy, ego_yaw, ego_velocity, ego_valid = track_arrays(scene.tracks[ego_index])
    emitted = 0
    for anchor in range(HISTORY_STEPS - 1, len(times) - 40, stride):
        if not ego_valid[anchor]:
            counts["invalid_observed_sdc"] += 1
            continue
        speed0 = float(np.linalg.norm(ego_velocity[anchor]))
        ego_heading = (
            float(np.arctan2(*ego_velocity[anchor, ::-1])) if speed0 > 0.2 else ego_yaw[anchor]
        )
        try:
            path, lane_id = reference_path(lanes, ego_xy[anchor], ego_heading)
        except ValueError:
            counts["no_observed_sdc_lane"] += 1
            continue
        for index in sorted(cached, key=lambda i: scene.tracks[i].id):
            if index == ego_index:
                continue
            xy, yaw, velocity, valid = cached[index]
            start, stop = anchor - HISTORY_STEPS + 1, anchor + 41
            if not valid[start:stop].all():
                counts["invalid_track_window"] += 1
                continue
            if np.linalg.norm(xy[anchor] - ego_xy[anchor]) > 80.0:
                counts["target_outside_80m"] += 1
                continue
            speed = np.linalg.norm(velocity[start : anchor + 1], axis=1)
            heading = np.where(
                speed > 0.2,
                np.arctan2(velocity[start : anchor + 1, 1], velocity[start : anchor + 1, 0]),
                yaw[start : anchor + 1],
            )
            _, d_lat, tangent, *_ = _project_onto_path(path, xy[anchor])
            relative_heading = heading[-1] - np.arctan2(tangent[1], tangent[0])
            if abs(d_lat) > 12.0 or np.cos(relative_heading) < np.cos(np.pi / 4):
                counts["target_outside_reference_road"] += 1
                continue
            if np.max(np.linalg.norm(xy[start:stop] - xy[start], axis=1)) < min_displacement:
                counts["stationary_track_window"] += 1
                continue
            hist = Trajectory(
                np.arange(HISTORY_STEPS) * DT,
                xy[start : anchor + 1, 0],
                xy[start : anchor + 1, 1],
                speed,
                np.unwrap(heading),
                agent_type="vehicle",
                agent_id=f"track{scene.tracks[index].id}",
            )
            arrays = {
                "hist_traj": extract_traj_matrix(hist, dt=DT, normalize=True),
                "lane_ctx": extract_lane_features(hist, path, lane_width=3.5),
                "future_xy": world_to_agent(xy[anchor + 1 : stop], xy[anchor], heading[-1]).astype(
                    np.float32
                ),
            }
            if not all(np.isfinite(v).all() for v in arrays.values()):
                counts["nonfinite_sample"] += 1
                continue
            track_id = int(scene.tracks[index].id)
            yield dict(
                arrays,
                scenario_id=scene.scenario_id,
                track_id=track_id,
                anchor=anchor,
                reference_lane_id=lane_id,
                sample_id=f"{scene.scenario_id}:{track_id}:{anchor}",
            )
            emitted += 1
            if per_scene and emitted >= per_scene:
                counts["scene_sample_cap"] += 1
                return


def reserved_scene_ids() -> set[str]:
    """Protect every currently frozen evaluation case even if source splits change."""
    ids = set()

    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("clip", "scenario_id") and isinstance(item, str):
                    ids.add(item)
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    for file in sorted((ROOT / "tests/fixtures").glob("*manifest.json")):
        visit(json.loads(file.read_text(encoding="utf-8")))
    return ids


class ChunkWriter:
    def __init__(self, path: Path, chunk_size: int):
        self.path, self.chunk_size = path, chunk_size
        self.rows, self.files = [], []
        self.count = 0
        self.scenes = set()

    def add(self, sample):
        self.rows.append(sample)
        self.count += 1
        self.scenes.add(sample["scenario_id"])
        if len(self.rows) >= self.chunk_size:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        dataset = {key: np.asarray([row[key] for row in self.rows]) for key in self.rows[0]}
        path = self.path / f"part-{len(self.files):05d}.npz"
        save_training_dataset(path, dataset)
        self.files.append(
            {
                "file": str(path.name),
                "samples": len(self.rows),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        self.rows.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=ROOT / "waymo/v1.2/training")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/waymo_pilot")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=12000,
        help="Total train+val sample cap; 0 processes all input",
    )
    parser.add_argument("--max-scenes", type=int, default=0)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--per-scene", type=int, default=256, help="0 disables the per-scene cap")
    parser.add_argument("--chunk-size", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if (
        args.stride < 1
        or args.chunk_size < 1
        or min(args.max_samples, args.max_scenes, args.per_scene) < 0
        or not 0 < args.val_fraction < 1
    ):
        parser.error("Invalid sample limits, stride, chunk size, or validation fraction")
    shards = shard_paths(args.path)
    if any(not p.name.startswith("training.tfrecord-") for p in shards):
        parser.error(
            "Use official training shards; validation and test sources are reserved for evaluation"
        )
    if args.output_dir.exists():
        parser.error(f"Output directory already exists; choose a new path: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    writers = {
        split: ChunkWriter(args.output_dir / split, args.chunk_size) for split in ("train", "val")
    }
    counts, seen, reserved, scanned, stop = Counter(), set(), reserved_scene_ids(), 0, False
    for shard in shards:
        for scene in read_scenarios(shard):
            if args.max_scenes and scanned >= args.max_scenes:
                stop = True
                break
            scanned += 1
            if scene.scenario_id in seen or scene.scenario_id in reserved:
                counts["duplicate_or_reserved_scene"] += 1
                continue
            seen.add(scene.scenario_id)
            split = scene_split(scene.scenario_id, args.seed, args.val_fraction)
            for sample in scene_samples(
                scene, stride=args.stride, per_scene=args.per_scene, counts=counts
            ):
                writers[split].add(sample)
                if args.max_samples and sum(w.count for w in writers.values()) >= args.max_samples:
                    stop = True
                    break
            if scanned % 20 == 0 or stop:
                print(
                    f"scenes={scanned} train={writers['train'].count} val={writers['val'].count}",
                    flush=True,
                )
            if stop:
                break
        if stop:
            break
    for writer in writers.values():
        writer.flush()
    manifest = {
        "dataset": "Waymo Open Motion v1.2 official training",
        "raw_shards": [{"name": p.name, "bytes": p.stat().st_size} for p in shards],
        "records_scanned": scanned,
        "crc32c_verified": True,
        "scene_split": {
            "method": "sha256(seed:scenario_id)",
            "seed": args.seed,
            "val_fraction": args.val_fraction,
        },
        "config": {
            "history_frames": 10,
            "future_frames": 40,
            "dt": DT,
            "stride": args.stride,
            "per_scene_cap": args.per_scene,
            "max_samples": args.max_samples,
        },
        "reference_path": (
            "Map lane matched to observed SDC at t0; "
            "successor selected by map tangent continuity; no future route"
        ),
        "lane_width_m": 3.5,
        "lane_width_is_surrogate": True,
        "target_scope": (
            "Non-SDC vehicles within 80 m, within 12 m of reference road, "
            "heading within 45 deg; stationary <1 m filtered"
        ),
        "reserved_eval_scenes_excluded": sorted(reserved),
        "counts": dict(counts),
        "splits": {
            split: {"samples": w.count, "scene_ids": sorted(w.scenes), "chunks": w.files}
            for split, w in writers.items()
        },
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if any(w.count == 0 for w in writers.values()):
        raise RuntimeError(
            "Extraction produced an empty split; "
            "inspect manifest and increase the scene/sample limit"
        )
    assert not (writers["train"].scenes & writers["val"].scenes)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "samples": {s: w.count for s, w in writers.items()},
                "scenes": {s: len(w.scenes) for s, w in writers.items()},
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
