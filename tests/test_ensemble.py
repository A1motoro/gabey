"""Independent mixture arithmetic, member parity and frozen-contract regression."""

import numpy as np
import pytest

from pbs.data import make_scenario
from pbs.prediction import EnsemblePredictor, NeuralPredictor, decompose_uncertainty
from pbs.prediction.ensemble import pack_ensemble
from pbs.utils import history_until
from tests.test_neural_predictor import make_synthetic_weights


def bundle(weights):
    raw = {"ensemble_schema_version": 1, "member_count": len(weights)}
    for i, w in enumerate(weights):
        raw.update({f"member_{i}__{k}": v for k, v in w.items()})
    return raw


def test_known_total_variance():
    mu = np.array([[[0.0, 2.0]], [[4.0, 6.0]]])
    std = np.array([[[1.0, 2.0]], [[3.0, 4.0]]])
    mean, a, e = decompose_uncertainty(mu, std)
    np.testing.assert_allclose(mean, [[2, 4]])
    np.testing.assert_allclose(a**2, [[5, 10]])
    np.testing.assert_allclose(e**2, [[4, 4]])
    np.testing.assert_allclose(a**2 + e**2, [[9, 14]])


@pytest.mark.parametrize("horizon,dt", [(40, 0.1), (7, 0.23), (50, 0.1), (0, 0.1)])
def test_stacked_matches_independent_member_predictions(horizon, dt):
    weights = [make_synthetic_weights(80, 16, seed=i) for i in range(3)]
    p = EnsemblePredictor(bundle(weights))
    scene = make_scenario("cut_in")
    history = history_until(scene.agents[0], 1.8)
    members = [NeuralPredictor(weights=w) for w in weights]
    p.bind(scene)
    for m in members:
        m.bind(scene)
    mu = np.stack([m.predict(history, horizon, dt) for m in members])
    std = np.stack([m.latest_std for m in members])
    actual = p.predict(history, horizon, dt)
    np.testing.assert_allclose(actual, mu.mean(axis=0), atol=2e-6)
    np.testing.assert_allclose(p.latest_aleatoric_std**2, (std**2).mean(axis=0), atol=2e-6)
    np.testing.assert_allclose(
        p.latest_std**2, p.latest_aleatoric_std**2 + p.latest_epistemic_std**2
    )
    # Euclidean disagreement is invariant under the common local->world rotation.
    np.testing.assert_allclose(
        (p.latest_epistemic_std**2).sum(axis=-1),
        ((mu - mu.mean(axis=0)) ** 2).mean(axis=0).sum(axis=-1),
        atol=2e-6,
    )


def test_batch_and_single_member(tmp_path):
    w = make_synthetic_weights(80, 16)
    path = tmp_path / "member.npz"
    np.savez_compressed(path, **w)
    packed = tmp_path / "ensemble.npz"
    pack_ensemble([path], packed)
    p, m = EnsemblePredictor(packed), NeuralPredictor(weights=w)
    hist = np.zeros((5, 10, 6), dtype=np.float32)
    lane = np.zeros((5, 20), dtype=np.float32)
    mu, a, e = p.forward_components(hist, lane)
    expected_mu, expected_std = m.forward_batch(hist, lane)
    np.testing.assert_allclose(mu, expected_mu, atol=1e-6)
    np.testing.assert_allclose(a, expected_std, atol=1e-6)
    np.testing.assert_array_equal(e, 0)
    p.bind(make_scenario("cut_in"))
    assert p.latest_aleatoric_std is None and p.latest_epistemic_std is None


def test_multi_member_batch_parity_and_no_total_cap():
    weights = [make_synthetic_weights(80, 16, seed=i) for i in range(3)]
    # Deliberate large head offsets ensure epistemic uncertainty exceeds 5m.
    for i, w in enumerate(weights):
        w["mean_b"][:] += 20 * i
    p = EnsemblePredictor(bundle(weights))
    hist = np.random.default_rng(17).normal(size=(4, 10, 6)).astype(np.float32)
    lane = np.zeros((4, 20), dtype=np.float32)
    mu, a, e = p.forward_components(hist, lane)
    pairs = [NeuralPredictor(weights=w).forward_batch(hist, lane) for w in weights]
    expected = decompose_uncertainty(
        np.stack([pair[0] for pair in pairs]), np.stack([pair[1] for pair in pairs])
    )
    for actual, exp in zip((mu, a, e), expected, strict=True):
        np.testing.assert_allclose(actual, exp, atol=1e-5)
    _, total = p.forward_batch(hist, lane)
    assert np.all(total > 5)
    np.testing.assert_allclose(total**2, a**2 + e**2)


def test_stationary_single_frame_fallback():
    from pbs.types import Trajectory

    p = EnsemblePredictor(bundle([make_synthetic_weights(80, 16)]))
    h = Trajectory(
        np.array([0.0]), np.array([3.0]), np.array([4.0]), np.array([0.0]), np.array([0.0])
    )
    pred = p.predict(h, 10, 0.1)
    np.testing.assert_array_equal(pred, np.tile([3, 4], (10, 1)))
    np.testing.assert_array_equal(p.latest_epistemic_std, 0)
    np.testing.assert_array_equal(p.latest_aleatoric_std, p.latest_std)


def test_reject_mismatched_members():
    with pytest.raises(ValueError, match="identical"):
        EnsemblePredictor(bundle([make_synthetic_weights(80, 16), make_synthetic_weights(80, 32)]))


@pytest.mark.parametrize("std", [0, -1, float("nan")])
def test_reject_invalid_std(std):
    with pytest.raises(ValueError):
        decompose_uncertainty(np.zeros((2, 3, 2)), np.full((2, 3, 2), std))


@pytest.mark.parametrize("value", [True, 1.5, "1", [1]])
@pytest.mark.parametrize("key", ["member_count", "ensemble_schema_version"])
def test_reject_noninteger_metadata(key, value):
    raw = bundle([make_synthetic_weights(80, 16)])
    raw[key] = value
    with pytest.raises(ValueError, match="integer scalar"):
        EnsemblePredictor(raw)
