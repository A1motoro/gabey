"""A rejected CLI restart must preserve the prior run's validation artifact."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="training requires torch")
@pytest.mark.parametrize("resume", [False, True])
def test_rejected_restart_preserves_evidence(tmp_path, resume):
    dataset = tmp_path / "dataset.npz"
    np.savez_compressed(
        dataset,
        hist_traj=np.zeros((1, 10, 6), dtype=np.float32),
        lane_ctx=np.zeros((1, 20), dtype=np.float32),
        future_xy=np.zeros((1, 40, 2), dtype=np.float32),
        traj_normalized=np.int32(1),
    )
    out = tmp_path / "run"
    out.mkdir()
    (out / "training_config.json").write_text('{"prior_run": true}', encoding="utf8")
    prior_bytes = b"prior validation artifact must remain untouched"
    (out / "validation.npz").write_bytes(prior_bytes)
    root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        str(root / "experiments/train_deep_ensemble.py"),
        "--train-npz",
        str(dataset),
        "--val-npz",
        str(dataset),
        "--members",
        "1",
        "--device",
        "cpu",
        "--out",
        str(out),
    ]
    if resume:
        command.append("--resume")
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=60)
    assert result.returncode != 0
    assert (
        "Resume config/data differs" in result.stderr
        if resume
        else "already contains" in result.stderr
    )
    assert (out / "validation.npz").read_bytes() == prior_bytes
    assert (out / "training_config.json").read_text() == '{"prior_run": true}'


def test_member_npz_round_trip_is_exact_and_rejects_bad_weights(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "experiments"))
    from train_waymo_neural import PhysicsAnchoredResMLP

    original = PhysicsAnchoredResMLP(80, 16)
    path = tmp_path / "member.npz"
    original.export_npz(path, use_lane=True)
    reloaded = PhysicsAnchoredResMLP(80, 16)
    reloaded.load_npz(path, use_lane=True)
    for name, param in original.state_dict().items():
        assert torch.equal(reloaded.state_dict()[name], param), name

    arrays = original.state_as_numpy_dict(use_lane=True)
    arrays["in_w"] = np.ones_like(arrays["in_w"])
    arrays["b2_b2"][0] = np.nan
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="Invalid model parameter b2_b2"):
        reloaded.load_npz(path, use_lane=True)
    assert torch.equal(reloaded.in_fc.weight, original.in_fc.weight)
