"""Training resumes optimizer, scheduler and augmentation/shuffle RNG exactly on CPU."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import experiments.train_waymo_neural as trainer  # noqa: E402
from waymo.womd_dl import load_completed_chunks  # noqa: E402


@pytest.mark.parametrize("batching", ["indexed", "dataloader"])
def test_interrupted_training_matches_uninterrupted_weights(tmp_path, monkeypatch, batching):
    torch.set_num_threads(2)
    rng = np.random.default_rng(12)
    data = dict(
        hist_traj=rng.normal(size=(17, 10, 6)).astype(np.float32),
        lane_ctx=rng.normal(size=(17, 20)).astype(np.float32),
        future_xy=rng.normal(size=(17, 40, 2)).astype(np.float32),
    )
    monkeypatch.setattr(trainer, "_evaluate_exp01_synthetic", lambda *args, **kwargs: (0.0, 0.0))
    monkeypatch.setattr(trainer, "_benchmark_latency_ms", lambda *args: (0.0, 0.0))
    common = dict(
        use_lane=True,
        hidden_dim=16,
        epochs_warmup=1,
        epochs_nll=3,
        batch_size=7,
        lr=1e-3,
        seed=42,
        device="cpu",
        data_source="unit",
        bench_iters=1,
        cv_synth_ade_2s=1.0,
        batching=batching,
        checkpoint_each_epoch=True,
    )
    complete = tmp_path / "complete/weights.npz"
    resumed = tmp_path / "resumed/weights.npz"
    trainer.train_and_verify_one(data, data, output_path=complete, **common)
    original_save = trainer._save_training_checkpoint

    def interrupt(path, state):
        original_save(path, state)
        if state["epoch"] == 2:
            raise InterruptedError("test interruption")

    monkeypatch.setattr(trainer, "_save_training_checkpoint", interrupt)
    with pytest.raises(InterruptedError):
        trainer.train_and_verify_one(data, data, output_path=resumed, **common)
    monkeypatch.setattr(trainer, "_save_training_checkpoint", original_save)
    trainer.train_and_verify_one(data, data, output_path=resumed, resume_training=True, **common)
    with np.load(complete) as expected, np.load(resumed) as actual:
        for key in expected.files:
            if key != "metadata_json":
                np.testing.assert_array_equal(expected[key], actual[key])
    changed = dict(data, future_xy=data["future_xy"] + 1)
    with pytest.raises(ValueError, match="configuration changed"):
        trainer.train_and_verify_one(
            changed, data, output_path=resumed, resume_training=True, **common
        )


def test_download_resume_reuses_only_hash_verified_ranges(tmp_path):
    path, progress = tmp_path / "data.part", tmp_path / "progress.json"
    path.write_bytes(b"abcdEFGHijkl")
    state = dict(
        size=12,
        chunk_size=4,
        chunks={"0": hashlib.sha256(b"abcd").hexdigest(), "4": hashlib.sha256(b"EFGH").hexdigest()},
    )
    progress.write_text(json.dumps(state))
    assert set(load_completed_chunks(path, progress, 12, 4)) == {"0", "4"}
    path.write_bytes(b"xxxxEFGHijkl")
    assert set(load_completed_chunks(path, progress, 12, 4)) == {"4"}
    assert load_completed_chunks(path, progress, 13, 4) == {}
