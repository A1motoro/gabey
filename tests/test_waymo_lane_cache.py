"""Cached matching retains legacy directed-lane selection, ties and branch extension."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.extract_waymo_npz import reference_path as legacy_reference_path  # noqa: E402
from scripts.waymo_lane_cache import reference_path_cached  # noqa: E402


@pytest.mark.parametrize("angle", [0.0, 0.73, 2.0])
def test_cached_lane_matching_preserves_directed_ties_and_successors(angle):
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    origin = np.array([123.0, -42.0])
    definitions = {
        10: (np.array([[-10, 0], [0, 0], [10, 0]]), (20, 30)),
        11: (np.array([[-10, 0], [0, 0], [10, 0]]), (20,)),
        20: (np.array([[10, 0], [30, 0], [80, 0]]), ()),
        30: (np.array([[10, 0], [10, 40]]), ()),
        99: (np.array([[80, 0], [0, 0], [-10, 0]]), ()),
    }
    lanes = {key: (path @ rotation.T + origin, exits) for key, (path, exits) in definitions.items()}
    for point, direction in (
        ([0, 0], 0),
        ([0, 3.5], 0),
        ([10, 0], 0),
        ([70, 0], 0),
        ([70, 0], np.pi),
    ):
        position = rotation @ point + origin
        expected, expected_id = legacy_reference_path(lanes, position, direction + angle)
        actual, actual_id = reference_path_cached(lanes, position, direction + angle)
        assert expected_id == actual_id
        np.testing.assert_array_equal(expected, actual)
