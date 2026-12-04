"""Offline extraction invariants: scene isolation, observed-only inputs and missing data."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbs.data.womd import scenario_message_class  # noqa: E402
from pbs.prediction.training_data import (  # noqa: E402
    assert_disjoint_scenes,
    load_training_dataset,
    save_training_dataset,
)
from scripts.extract_waymo_npz import scene_samples, scene_split  # noqa: E402
from scripts.run_waymo_scaling import nested_indices  # noqa: E402


def tiny_scene():
    scene = scenario_message_class()()
    scene.scenario_id = "training-test"
    scene.sdc_track_index = 0
    scene.timestamps_seconds.extend(np.arange(91) * 0.1)
    for track_id, offset, lateral in ((10, 0, 0), (20, 15, 3.5)):
        track = scene.tracks.add(id=track_id, object_type=1)
        for t in scene.timestamps_seconds:
            track.states.add(
                center_x=offset + 10 * t,
                center_y=lateral,
                heading=0,
                velocity_x=10,
                velocity_y=0,
                valid=True,
            )
    for lane_id, lateral in ((100, 0), (200, 3.5)):
        feature = scene.map_features.add(id=lane_id)
        for x in (-50, 0, 50, 100, 150):
            feature.lane.polyline.add(x=x, y=lateral, z=0)
    return scene


def test_exported_largest_subset_reproduces_local_smaller_subsets():
    original = nested_indices(113, [10, 50, 100], 2026)
    exported_order = original[100]
    reproduced = nested_indices(len(exported_order), [10, 50, 100], 2026, prefix=True)
    for size in original:
        np.testing.assert_array_equal(exported_order[reproduced[size]], original[size])


def test_reference_is_observed_sdc_road_and_no_future_route_leaks():
    scene = tiny_scene()
    before = list(scene_samples(scene, stride=91))[0]
    assert before["reference_lane_id"] == 100
    assert before["lane_ctx"][0] == pytest.approx(1.0)
    np.testing.assert_allclose(before["future_xy"][:, 0], np.arange(1, 41), atol=1e-5)
    # Arbitrary SDC future, including missing states, must not change any sample.
    for state in scene.tracks[0].states[10:]:
        state.center_x, state.center_y, state.valid = -999, 999, False
    after = list(scene_samples(scene, stride=91))[0]
    for key in ("hist_traj", "lane_ctx", "future_xy"):
        np.testing.assert_array_equal(before[key], after[key])
    # Target future changes only the label, never the features.
    scene.tracks[1].states[20].center_y += 1
    changed = list(scene_samples(scene, stride=91))[0]
    np.testing.assert_array_equal(before["hist_traj"], changed["hist_traj"])
    np.testing.assert_array_equal(before["lane_ctx"], changed["lane_ctx"])
    assert not np.array_equal(before["future_xy"], changed["future_xy"])


def test_missing_target_frames_are_rejected_instead_of_interpolated():
    scene = tiny_scene()
    scene.tracks[1].states[20].valid = False
    assert list(scene_samples(scene, stride=91)) == []


def test_extracted_features_are_invariant_under_rigid_transform():
    scene = tiny_scene()
    before = list(scene_samples(scene, stride=91))[0]
    angle = 0.71
    matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for track in scene.tracks:
        for state in track.states:
            xy = matrix @ [state.center_x, state.center_y] + [123, -45]
            vel = matrix @ [state.velocity_x, state.velocity_y]
            state.center_x, state.center_y = xy
            state.velocity_x, state.velocity_y = vel
            state.heading += angle
    for feature in scene.map_features:
        for point in feature.lane.polyline:
            point.x, point.y = matrix @ [point.x, point.y] + [123, -45]
    after = list(scene_samples(scene, stride=91))[0]
    for key in ("hist_traj", "lane_ctx", "future_xy"):
        np.testing.assert_allclose(before[key], after[key], atol=3e-5)


def test_split_is_stable_when_more_scenes_are_added_and_subsets_are_nested():
    old = {str(i): scene_split(str(i)) for i in range(100)}
    extended = {str(i): scene_split(str(i)) for i in range(200)}
    assert all(old[key] == extended[key] for key in old)
    assert set(old.values()) == {"train", "val"}
    subsets = nested_indices(100, [10, 50, 100], 42)
    assert set(subsets[10]) < set(subsets[50]) < set(subsets[100])
    with pytest.raises(ValueError, match="available"):
        nested_indices(100, [101], 42)


def test_chunk_loader_retains_scene_ids_and_rejects_leakage_and_nonfinite(tmp_path):
    sample = list(scene_samples(tiny_scene(), stride=91))[0]
    dataset = {key: np.asarray([value]) for key, value in sample.items()}
    save_training_dataset(tmp_path / "part-00000.npz", dataset)
    loaded = load_training_dataset(tmp_path)
    assert loaded["scenario_id"].tolist() == ["training-test"]
    with pytest.raises(ValueError, match="leakage"):
        assert_disjoint_scenes(loaded, loaded)
    missing = {key: value for key, value in loaded.items() if key != "scenario_id"}
    with pytest.raises(ValueError, match="provenance"):
        assert_disjoint_scenes(missing, loaded)
    dataset["future_xy"][0, 0, 0] = np.nan
    save_training_dataset(tmp_path / "part-00000.npz", dataset)
    with pytest.raises(ValueError, match="non-finite"):
        load_training_dataset(tmp_path)
