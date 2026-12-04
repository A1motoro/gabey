"""Batched validation must retain exact sample weighting and inference parity."""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.train_waymo_neural import (  # noqa: E402
    IndexedBatches,
    PhysicsAnchoredResMLP,
    _stage1_loss,
    _stage2_loss,
    _validation_loss,
    _validation_metrics,
)
from pbs.prediction import NeuralPredictor  # noqa: E402
from pbs.prediction.neural import gaussian_nll_2d  # noqa: E402


def test_indexed_batches_cover_every_sample_once_and_repeat_reproducibly():
    values = torch.arange(17, dtype=torch.float32)[:, None]
    arrays = (values, values + 100, values + 200)
    before = [tensor.clone() for tensor in arrays]
    loader = IndexedBatches(arrays, batch_size=7, seed=42)
    epoch1, epoch2 = list(loader), list(loader)
    assert [len(batch[0]) for batch in epoch1] == [7, 7, 3]
    first = torch.cat([batch[0] for batch in epoch1])
    second = torch.cat([batch[0] for batch in epoch2])
    assert torch.equal(first.sort(dim=0).values, values)
    assert torch.equal(second.sort(dim=0).values, values)
    assert not torch.equal(first, second)
    repeat = torch.cat([batch[0] for batch in IndexedBatches(arrays, 7, 42)])
    assert torch.equal(first, repeat)
    for batch in epoch1:
        assert torch.equal(batch[1], batch[0] + 100)
        assert torch.equal(batch[2], batch[0] + 200)
    assert all(torch.equal(a, b) for a, b in zip(arrays, before, strict=True))


@pytest.mark.parametrize("use_lane", [True, False])
def test_validation_batches_match_full_loss_and_metrics(tmp_path, use_lane):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    data = {
        "hist_traj": rng.normal(size=(17, 10, 6)).astype(np.float32),
        "lane_ctx": rng.normal(size=(17, 20)).astype(np.float32),
        "future_xy": rng.normal(size=(17, 40, 2)).astype(np.float32),
    }
    model = PhysicsAnchoredResMLP(80 if use_lane else 60, hidden_dim=16).eval()
    hist = torch.from_numpy(data["hist_traj"])
    features = hist.reshape(17, -1)
    if use_lane:
        features = torch.cat((features, torch.from_numpy(data["lane_ctx"])), dim=1)
    weights = torch.ones(40)
    weights[4:25] = 1.2
    with torch.no_grad():
        mu, std = model(features, hist[:, -1, 2:4] * 20)
        target = torch.from_numpy(data["future_xy"])
        expected = [_stage1_loss(mu, target, weights).item(), _stage2_loss(mu, std, target).item()]
    for nll, full in zip((False, True), expected, strict=True):
        actual = _validation_loss(
            model, data, use_lane=use_lane, device="cpu", batch_size=7, weights=weights, nll=nll
        )
        assert actual == pytest.approx(full, rel=2e-6)
    checkpoint = tmp_path / "weights.npz"
    model.export_npz(checkpoint, use_lane=use_lane)
    predictor = NeuralPredictor(checkpoint, use_lane=use_lane)
    actual = _validation_metrics(
        model, predictor, data, use_lane=use_lane, device="cpu", batch_size=7
    )
    forecast, uncertainty = predictor.forward_batch(
        data["hist_traj"], data["lane_ctx"] if use_lane else None, traj_normalized=True
    )
    error = np.linalg.norm(forecast - data["future_xy"], axis=-1)
    assert actual["val_ade_4s"] == pytest.approx(error.mean(), abs=1e-6)
    assert actual["val_fde_2s"] == pytest.approx(error[:, 19].mean(), abs=1e-6)
    assert actual["val_nll"] == pytest.approx(
        gaussian_nll_2d(forecast, uncertainty, data["future_xy"]).mean(), abs=1e-6
    )
    assert actual["cov_1sigma_lat"] == pytest.approx(
        np.mean(np.abs(forecast[:, :, 1] - data["future_xy"][:, :, 1]) <= uncertainty[:, :, 1])
    )
