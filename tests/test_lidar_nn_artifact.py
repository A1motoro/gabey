"""Artifact, layering, seed-disjointness, and experiment tests for Plan 3."""

from __future__ import annotations

# Allow running tests directly without editable install by adding experiments/ to sys.path.
# ruff: noqa: E402

import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import exp10_lidar_robust_nn as exp10
import generate_lidar_dataset as gld
from pbs.data import make_scenario, prediction_slices
from pbs.prediction import NeuralPredictor

WEIGHTS_PATH = ROOT / "src/pbs/prediction/weights/waymo_nn_lidar.npz"
EXPECTED_SHA256 = "2934d6687950d16a1c8b30a48110d6f4f304c0d7485d0b8aea0646384fba2dd1"
WEIGHT_KEYS = (
    "in_w",
    "in_b",
    "in_ln_w",
    "in_ln_b",
    "b1_w1",
    "b1_b1",
    "b1_ln_w",
    "b1_ln_b",
    "b1_w2",
    "b1_b2",
    "b2_w1",
    "b2_b1",
    "b2_ln_w",
    "b2_ln_b",
    "b2_w2",
    "b2_b2",
    "mean_w",
    "mean_b",
    "std_w",
    "std_b",
)


def test_shipped_lidar_weights_sha256_and_contract():
    assert WEIGHTS_PATH.is_file()
    raw_bytes = WEIGHTS_PATH.read_bytes()
    assert len(raw_bytes) < int(1.2 * 1024 * 1024)
    assert hashlib.sha256(raw_bytes).hexdigest() == EXPECTED_SHA256

    with np.load(WEIGHTS_PATH, allow_pickle=False) as z:
        assert int(z["schema_version"]) == 1
        assert int(z["use_lane"]) == 1
        n_params = sum(int(z[k].size) for k in WEIGHT_KEYS)
        assert n_params == 326560
        meta = json.loads(str(z["metadata_json"]))
        assert meta["n_train"] == 154872
        assert meta["n_val"] == 39957
        assert meta["seed"] == 42
        assert meta["best_epoch"] == 47

    torch_was_loaded = "torch" in sys.modules
    pred = NeuralPredictor(weights_path=WEIGHTS_PATH, use_lane=True, name="nn_lidar")
    if not torch_was_loaded:
        assert "torch" not in sys.modules
    assert pred.hidden_dim == 256
    assert pred.input_dim == 80
    assert pred.model_horizon == 40
    assert pred.history_steps == 10

    sc = make_scenario("cut_in", gap_d=25.0, rel_v=2.0)
    pred.bind(sc)
    hist = list(prediction_slices(sc, history=1.0, horizon=3.0, stride=0.5))[1].history

    mu_40 = pred.predict(hist, 40, 0.1)
    assert mu_40.shape == (40, 2) and np.isfinite(mu_40).all()
    std_40 = pred.latest_std
    assert std_40 is not None and std_40.shape == (40, 2)
    assert np.isfinite(std_40).all() and np.all(std_40 > 0.0)

    mu_25 = pred.predict(hist, 25, 0.2)
    assert mu_25.shape == (25, 2) and np.isfinite(mu_25).all()
    assert pred.latest_std is not None and pred.latest_std.shape == (25, 2)


def test_m1_data_modules_have_no_downstream_imports():
    forbidden = ("pbs.prediction", "pbs.sim", "pbs.eval")
    for py_path in sorted((ROOT / "src/pbs/data").glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), (py_path.name, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), (py_path.name, node.module)


def test_exp10_stress_seeds_strictly_disjoint_from_training():
    stress_cases = exp10._stress_suite(20)
    stress_seeds = {seed for _, _, _, _, seed in stress_cases}
    train_seeds = {s.seed for s in gld.build_specs(gld.FULL_COUNTS, seed=42)}

    assert all(0 <= s < gld.RESERVED_EVAL_SEED_MAX for s in stress_seeds)
    assert all(s >= gld.RESERVED_EVAL_SEED_MAX for s in train_seeds)
    assert stress_seeds.isdisjoint(train_seeds)

    try:
        exp10._stress_suite(20, base_seed=98000)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for overlapping stress base_seed")


def test_exp10_variants_and_canonical_cut_in_smoke():
    variants = exp10._make_variants(exp10.DEFAULT_LIDAR_WEIGHTS)
    expected = {"cv", "nn_clean", "nn_clean_ua", "nn_lidar", "nn_lidar_ua05", "nn_lidar_ua10"}
    assert set(variants.keys()) == expected

    sc = make_scenario("cut_in", gap_d=20.0, rel_v=0.0)
    res = exp10._eval_one_run(
        sc, variants["nn_lidar_ua05"], duration=8.0, horizon=40, sensor_seed=7
    )
    assert res["front_collision"] is False
    assert res["safe_both"] is True


def test_validation_docs_and_summary_json_consistency():
    summary = json.loads(
        (ROOT / "docs/plan3_lidar_nn_summary.json").read_text(encoding="utf-8")
    )
    report = (ROOT / "docs/plan3_lidar_nn_validation.md").read_text(encoding="utf-8")

    assert summary["selected_checkpoint"]["sha256"] == EXPECTED_SHA256
    assert EXPECTED_SHA256 in report
    assert "](../outputs/" not in report


def test_train_lidar_augment_fn_noise_toggle():
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    import train_lidar_neural as tln

    with pytest.raises(ValueError, match="noise_prob"):
        tln._make_augment_fn(-0.1)

    torch.manual_seed(0)
    bx_traj = torch.randn(16, 10, 6)
    bx_lane = torch.randn(16, 20)
    by = torch.randn(16, 40, 2) + 1.0

    aug_clean = tln._make_augment_fn(0.0)
    _, _, by_clean = aug_clean(bx_traj, bx_lane, by)
    assert torch.allclose(torch.abs(by_clean), torch.abs(by))

    aug_noisy = tln._make_augment_fn(1.0)
    _, _, by_noisy = aug_noisy(bx_traj, bx_lane, by)
    assert not torch.allclose(torch.abs(by_noisy), torch.abs(by))
