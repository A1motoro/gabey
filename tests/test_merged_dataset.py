# ruff: noqa: E402
"""Balanced Waymo + LiDAR pool used to train the merged ensemble."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import build_merged_dataset as merged
from check_merged_acceptance import HANDOFF_MANIFEST, STRESS_FAMILIES, check


def _windows(n: int, marker: float) -> dict[str, np.ndarray]:
    return {
        "hist_traj": np.full((n, 10, 6), marker, dtype=np.float32),
        "lane_ctx": np.full((n, 20), marker, dtype=np.float32),
        "future_xy": np.full((n, 40, 2), marker, dtype=np.float32),
    }


def test_balance_pair_matches_counts_and_seed():
    waymo = _windows(11, 1.0)
    lidar = _windows(4, 2.0)
    first, n_first = merged.balance_pair(waymo, lidar, np.random.default_rng(7))
    second, n_second = merged.balance_pair(waymo, lidar, np.random.default_rng(7))
    assert n_first == n_second == 4
    assert len(first["hist_traj"]) == 8
    assert np.array_equal(first["lane_ctx"], second["lane_ctx"])
    markers = first["lane_ctx"][:, 0]
    assert int(np.sum(markers == 1.0)) == 4
    assert int(np.sum(markers == 2.0)) == 4


def test_build_merged_datasets_balances_train_and_val_separately():
    built = merged.build_merged_datasets(
        _windows(9, 1.0),
        _windows(5, 1.0),
        _windows(4, 2.0),
        _windows(8, 2.0),
        seed=3,
    )
    assert built["per_source_train"] == 4
    assert built["per_source_val"] == 5
    assert len(built["train"]["future_xy"]) == 8
    assert len(built["val"]["future_xy"]) == 10
    assert int(np.sum(built["val"]["lane_ctx"][:, 0] == 1.0)) == 5


def test_explicit_training_mix_keeps_all_lidar_and_the_same_validation_pool():
    waymo_train, lidar_train = _windows(11, 1.0), _windows(5, 2.0)
    waymo_train["lane_ctx"][:, 1] = np.arange(11)
    lidar_train["lane_ctx"][:, 1] = np.arange(5)
    pools = (waymo_train, _windows(5, 1.0), lidar_train, _windows(8, 2.0))
    balanced = merged.build_merged_datasets(*pools, seed=7)
    mixed = merged.build_merged_datasets(*pools, seed=7, waymo_train_count=8)
    assert mixed["sampled_waymo_train"] == 8
    assert mixed["sampled_lidar_train"] == 5
    rows = mixed["train"]["lane_ctx"]
    assert len(np.unique(rows[rows[:, 0] == 1, 1])) == 8
    np.testing.assert_array_equal(np.sort(rows[rows[:, 0] == 2, 1]), np.arange(5))
    for key in merged.KEYS:
        np.testing.assert_array_equal(mixed["val"][key], balanced["val"][key])
    with pytest.raises(ValueError, match="requested 12 windows"):
        merged.build_merged_datasets(*pools, seed=7, waymo_train_count=12)


def _write_npz(path: Path, n: int, marker: float) -> None:
    data = _windows(n, marker)
    np.savez_compressed(path, traj_normalized=np.int32(1), **data)


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="dataset loader imports torch"
)
def test_cli_rejects_small_waymo_and_allow_small_writes_contract(tmp_path: Path):
    waymo_train = tmp_path / "waymo_train.npz"
    waymo_val = tmp_path / "waymo_val.npz"
    lidar_train = tmp_path / "lidar_train.npz"
    lidar_val = tmp_path / "lidar_val.npz"
    _write_npz(waymo_train, 6, 1.0)
    _write_npz(waymo_val, 3, 1.0)
    _write_npz(lidar_train, 4, 2.0)
    _write_npz(lidar_val, 5, 2.0)
    out = tmp_path / "pool"
    base = [
        sys.executable,
        str(ROOT / "experiments/build_merged_dataset.py"),
        "--waymo-train",
        str(waymo_train),
        "--waymo-val",
        str(waymo_val),
        "--lidar-train",
        str(lidar_train),
        "--lidar-val",
        str(lidar_val),
        "--out",
        str(out),
        "--seed",
        "11",
    ]
    rejected = subprocess.run(base, cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert rejected.returncode != 0
    assert "million-window" in rejected.stderr
    assert not (out / "train.npz").exists()

    accepted = subprocess.run(
        [*base, "--allow-small"], cwd=ROOT, capture_output=True, text=True, timeout=60
    )
    assert accepted.returncode == 0, accepted.stderr
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    assert manifest["per_source_train"] == 4
    assert manifest["per_source_val"] == 3
    assert manifest["train_count"] == 8

    from train_waymo_neural import load_npz_dataset

    loaded = load_npz_dataset(out / "train.npz")
    assert loaded["hist_traj"].shape == (8, 10, 6)
    assert loaded["lane_ctx"].shape == (8, 20)
    assert loaded["future_xy"].shape == (8, 40, 2)

    original_manifest = (out / "manifest.json").read_bytes()
    reused = subprocess.run([*base, "--reuse"], capture_output=True, text=True, timeout=60)
    assert reused.returncode == 0, reused.stderr
    _write_npz(waymo_val, 3, 3.0)
    rejected = subprocess.run([*base, "--reuse"], capture_output=True, text=True, timeout=60)
    assert rejected.returncode != 0
    assert "input hashes differ" in rejected.stderr
    assert (out / "manifest.json").read_bytes() == original_manifest


def test_exp10_keeps_baseline_variants_and_rejects_a_missing_ensemble():
    sys.path.insert(0, str(ROOT / "experiments"))
    import exp10_lidar_robust_nn as exp10

    lidar = ROOT / "src/pbs/prediction/weights/waymo_nn_lidar.npz"
    variants = exp10._make_variants(lidar)
    assert "merged_k00" not in variants
    assert set(variants) == {
        "cv",
        "nn_clean",
        "nn_clean_ua",
        "nn_lidar",
        "nn_lidar_ua05",
        "nn_lidar_ua10",
    }
    with pytest.raises(FileNotFoundError, match="Merged ensemble"):
        exp10._make_variants(lidar, ROOT / "missing_ensemble.npz")

    ensemble = lidar.with_name("deep_ensemble_h256.npz")
    variants = exp10._make_variants(lidar, ensemble, merged_only=True)
    assert variants["merged_k00"].uncertainty_scale == 0
    assert variants["merged_k10"].uncertainty_scale == 1
    assert variants["merged_k10"].uncertainty_component == "epistemic"
    assert variants["merged_total_k10"].uncertainty_scale == 1
    assert variants["merged_total_k10"].uncertainty_component == "total"


def test_open_loop_metrics_are_zero_when_prediction_matches_future():
    sys.path.insert(0, str(ROOT / "experiments"))
    import eval_merged_open_loop as ev

    future = np.zeros((2, 40, 2), dtype=np.float64)
    std = np.ones_like(future)
    metrics = ev.displacement_metrics(future, std, future)
    assert metrics["ade_2s"] == 0.0
    assert metrics["ade_4s"] == 0.0
    assert metrics["n"] == 2
    assert ev.WAYMO_ADE4_LIMIT == pytest.approx(1.1758 * 1.05)


def test_acceptance_checks_fixed_inputs_both_variants_and_all_safety_families():
    manifest = json.loads(HANDOFF_MANIFEST.read_text(encoding="utf8"))
    open_loop = {"member_count": 10, "weights_sha256": "a" * 64}
    for name, data in (
        ("waymo", manifest["files"]["waymo_val"]),
        ("lidar", manifest["lidar_from_github"]["val"]),
    ):
        open_loop[name] = {
            "n": data["windows"],
            "validation_sha256": data["sha256"],
            "identity_gap": 0,
        }
    open_loop["waymo"]["ade_4s"] = 1.23459
    closed_loop = {
        "weights_sha256": "a" * 64,
        "n_stress_per_family": 20,
        "beams": 720,
        "range_noise": 0.02,
        "merged_uncertainty": {
            "merged_k00": {"component": "total", "scale": 0.0},
            "merged_k10": {"component": "epistemic", "scale": 1.0},
        },
        "stress_summary": [
            {
                "variant": variant,
                "family": family,
                "n": 20,
                "phantom_or_brake_rate": 0.55,
                "front_collision_rate": 0.0,
            }
            for variant in ("merged_k00", "merged_k10")
            for family in STRESS_FAMILIES
        ],
    }
    assert check(open_loop, closed_loop)["accepted"]
    closed_loop["stress_summary"][3]["phantom_or_brake_rate"] = 0.6
    closed_loop["stress_summary"][-1]["front_collision_rate"] = 0.05
    open_loop["waymo"]["ade_4s"] = 1.2346
    rejected = check(open_loop, closed_loop)
    assert not rejected["accepted"]
    assert not rejected["gates"]["waymo_ade4"]
    assert not rejected["gates"]["merged_k10_phantom_braking"]
    assert not rejected["gates"]["merged_k10_front_collision"]
    closed_loop["stress_summary"].pop()
    with pytest.raises(ValueError, match="Incomplete or duplicate"):
        check(open_loop, closed_loop)
    closed_loop["weights_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="same weights"):
        check(open_loop, closed_loop)
