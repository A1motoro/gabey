"""Pin the shipped trained checkpoint and verify it without external run artifacts."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pbs.prediction import EnsemblePredictor

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "src/pbs/prediction/weights/deep_ensemble_h256.npz"
EVIDENCE = ROOT / "outputs/logs/idea2-validation"
TRAINED_SHA256 = "f8f4a8b52084fb1a5c3e3f28eb05b9cb12cd57ea620d1311dc246474a4602056"


def compact_cli(directory=EVIDENCE):
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/verify_idea2.py"),
            "--compact",
            "--run",
            str(directory),
        ],
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_shipped_checkpoint_and_actual_member_decomposition():
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == TRAINED_SHA256
    model = EnsemblePredictor(WEIGHTS)
    assert (model.member_count, model.hidden_dim, model.input_dim, model.n_res_blocks) == (
        10,
        256,
        80,
        2,
    )
    rng = np.random.default_rng(27)
    hist = rng.normal(0, 0.05, (3, 10, 6)).astype(np.float32)
    lane = np.zeros((3, 20), dtype=np.float32)
    mean, a, e = model.forward_components(hist, lane)
    assert mean.shape == a.shape == e.shape == (3, 40, 2)
    assert all(np.isfinite(x).all() for x in (mean, a, e))
    assert (a > 0).all() and (e > 0).any()
    independent = [member.forward_batch(hist, lane) for member in model.members]
    means = np.stack([m for m, _ in independent])
    stds = np.stack([s for _, s in independent])
    np.testing.assert_allclose(mean, means.mean(axis=0), atol=1e-4)
    np.testing.assert_allclose(a**2, (stds**2).mean(axis=0), atol=1e-4)
    np.testing.assert_allclose(e**2, ((means - means.mean(axis=0)) ** 2).mean(axis=0), atol=1e-4)
    _, total = model.forward_batch(hist, lane)
    np.testing.assert_allclose(total**2, a**2 + e**2, atol=1e-8)


def test_compact_verification_uses_shipped_evidence_and_no_torch(tmp_path):
    # No members/, validation.npz or full experiment/ exists in this isolated directory.
    evidence = tmp_path / "compact"
    shutil.copytree(EVIDENCE, evidence)
    # Git clones on Windows may use CRLF; evidence fingerprints must be portable.
    for path in evidence.iterdir():
        if path.suffix in (".json", ".csv"):
            text = path.read_text(encoding="utf8")
            path.write_bytes(text.replace("\n", "\r\n").encode("utf8"))
    before = {p.name: p.read_bytes() for p in evidence.iterdir()}
    result = compact_cli(evidence)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["verified"] and report["original_member_array_hashes_checked"] == 10
    assert report["model_sha256"] == TRAINED_SHA256
    assert report["scope"] == "bundled_weights_and_compact_evidence"
    assert "32160 decision timeline rows" in report["not_rechecked"]
    assert before == {p.name: p.read_bytes() for p in evidence.iterdir()}


@pytest.mark.parametrize("corruption", ["model_hash", "member_arrays", "evidence"])
def test_compact_verification_rejects_corruption(tmp_path, corruption):
    evidence = tmp_path / "compact"
    shutil.copytree(EVIDENCE, evidence)
    manifest_path = evidence / "model_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if corruption == "model_hash":
        manifest["model_sha256"] = "0" * 64
        expected = "Bundled model checksum mismatch"
    elif corruption == "member_arrays":
        manifest["members"][0]["arrays_sha256"] = "0" * 64
        expected = "Bundled member arrays mismatch"
    else:
        with (evidence / "closed_loop.csv").open("a", encoding="utf8") as stream:
            stream.write("corrupted\n")
        expected = "Compact evidence checksum mismatch"
    manifest_path.write_text(json.dumps(manifest), encoding="utf8")
    result = compact_cli(evidence)
    assert result.returncode != 0 and expected in result.stderr
