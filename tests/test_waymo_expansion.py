"""Frozen evaluation isolation and per-shard interruption recovery."""

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbs.data.womd import _masked_crc  # noqa: E402
from pbs.prediction.training_data import save_training_dataset  # noqa: E402
from scripts.expand_waymo_training import commit_receipt, process_shard, sha256_file  # noqa: E402
from scripts.extract_waymo_npz import scene_samples, scene_split  # noqa: E402
from tests.test_waymo_training_data import tiny_scene  # noqa: E402


def write_record(path, scene):
    payload = scene.SerializeToString()
    length = struct.pack("<Q", len(payload))
    path.write_bytes(
        length
        + struct.pack("<I", _masked_crc(length))
        + payload
        + struct.pack("<I", _masked_crc(payload))
    )


def test_expansion_excludes_frozen_validation_before_extracting(tmp_path):
    scene = tiny_scene()
    for i in range(100):
        scene.scenario_id = f"expansion{i}"
        if scene_split(scene.scenario_id) == "train":
            break
    path = tmp_path / "shard"
    write_record(path, scene)
    kwargs = dict(workers=1, seen=set(), seed=42, stride=5, per_scene=256)
    rows, _, _, records = process_shard(path, None, excluded=set(), **kwargs)
    assert records == 1 and len(rows) > 0
    blocked, counts, _, _ = process_shard(path, None, excluded={scene.scenario_id}, **kwargs)
    assert blocked == []
    assert counts["frozen_eval_scene_excluded"] == 1


def test_receipt_recovery_is_idempotent_and_checks_provenance_and_hash(tmp_path):
    sample = list(scene_samples(tiny_scene(), stride=91))[0]
    dataset = {key: np.asarray([value]) for key, value in sample.items()}
    path = tmp_path / "pending/part-00000.npz"
    save_training_dataset(path, dataset)
    config = {"validation_sha256": "fixed", "stride": 5}
    receipt = dict(
        config=config,
        chunk=path.name,
        sha256=sha256_file(path),
        raw_shard="raw0",
        samples=1,
        train_scene_ids=["training-test"],
    )
    manifest = dict(config=config, shards=[], n_train=0)
    commit_receipt(tmp_path, receipt, manifest)
    commit_receipt(tmp_path, receipt, manifest)
    assert manifest["n_train"] == 1
    assert manifest["n_train_scenes"] == 1
    assert len(manifest["shards"]) == 1
    assert (tmp_path / "train/part-00000.npz").exists()
    changed = dict(receipt, config={"validation_sha256": "changed"})
    with pytest.raises(ValueError, match="different"):
        commit_receipt(tmp_path, changed, manifest)
    with (tmp_path / "train/part-00000.npz").open("ab") as handle:
        handle.write(b"modified")
    with pytest.raises(ValueError, match="changed"):
        commit_receipt(tmp_path, receipt, manifest)
