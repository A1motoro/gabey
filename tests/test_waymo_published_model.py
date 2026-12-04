"""The checked-in research model loads without retraining and matches its record."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from pbs.prediction.features import TRAJ_VEL_SCALE
from pbs.prediction.neural import NeuralPredictor

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts/waymo_scaling_million"


def test_recorded_evidence_and_validation_only_model_selection():
    checksums = json.loads((ARTIFACTS / "checksums.json").read_text())
    for relative, expected in checksums.items():
        assert hashlib.sha256((ARTIFACTS / relative).read_bytes()).hexdigest() == expected
    selected = json.loads((ARTIFACTS / "selected_model.json").read_text())
    with (ARTIFACTS / "scaling_runs.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12
    assert {(int(r["n_train"]), int(r["seed"])) for r in rows} == {
        (n, seed) for n in (1000, 10000, 100000, 1000000) for seed in (42, 43, 44)
    }
    million = [r for r in rows if int(r["n_train"]) == 1000000]
    best = min(million, key=lambda r: (float(r["val_ade_4s"]), float(r["val_nll"]), int(r["seed"])))
    assert int(best["seed"]) == selected["seed"]
    assert selected["eligible"] is False
    assert selected["default_weights_replaced"] is False


def test_published_weights_support_numpy_batch_inference():
    selected = json.loads((ARTIFACTS / "selected_model.json").read_text())
    predictor = NeuralPredictor(weights_path=ARTIFACTS / selected["weights"])
    history = np.zeros((2, 10, 6), dtype=np.float32)
    history[:, :, 2] = 10.0 / TRAJ_VEL_SCALE
    lane = np.zeros((2, 20), dtype=np.float32)
    mean, std = predictor.forward_batch(history, lane, traj_normalized=True)
    assert mean.shape == std.shape == (2, 40, 2)
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    assert (std > 0).all()
