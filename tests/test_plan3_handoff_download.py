"""Published data extraction preserves user files and rejects altered archives."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.download_plan3_handoff import DATA_DIR, ZIP_MEMBERS, unpack_data  # noqa: E402


def make_archive(path, extra=None):
    train, val = b"test-train-array", b"test-validation-array"
    manifest = dict(
        files=dict(
            waymo_train=dict(sha256=hashlib.sha256(train).hexdigest()),
            waymo_val=dict(sha256=hashlib.sha256(val).hexdigest()),
        )
    )
    payloads = {
        f"{DATA_DIR}/waymo_train_scene_safe.npz": train,
        f"{DATA_DIR}/frozen_validation.npz": val,
        f"{DATA_DIR}/manifest.json": json.dumps(manifest).encode(),
        "PLAN3_HANDOFF.md": b"instructions",
        "verify_plan3_handoff.py": b"not executed",
    }
    with ZipFile(path, "w") as archive:
        for name, data in payloads.items():
            archive.writestr(name, data)
        if extra:
            archive.writestr(extra, b"unexpected")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_extracts_data_only_and_preserves_versioned_instructions(tmp_path):
    source = tmp_path / "handoff.zip"
    digest = make_archive(source)
    target = tmp_path / "repo"
    target.mkdir()
    (target / "PLAN3_HANDOFF.md").write_text("current repository instructions")
    unpack_data(source, target, digest)
    unpack_data(source, target, digest)
    assert (target / DATA_DIR / "waymo_train_scene_safe.npz").read_bytes() == b"test-train-array"
    assert (target / "PLAN3_HANDOFF.md").read_text() == "current repository instructions"
    assert not (target / "verify_plan3_handoff.py").exists()


def test_refuses_conflicting_inputs_before_writing_any_dataset(tmp_path):
    source = tmp_path / "handoff.zip"
    digest = make_archive(source)
    target = tmp_path / "repo"
    data = target / DATA_DIR
    data.mkdir(parents=True)
    (data / "frozen_validation.npz").write_bytes(b"user-validation")
    with pytest.raises(FileExistsError):
        unpack_data(source, target, digest)
    assert not (data / "waymo_train_scene_safe.npz").exists()
    assert (data / "frozen_validation.npz").read_bytes() == b"user-validation"


def test_rejects_corruption_and_path_traversal(tmp_path):
    source = tmp_path / "handoff.zip"
    digest = make_archive(source, extra="../outside")
    with pytest.raises(ValueError, match="Unexpected archive"):
        unpack_data(source, tmp_path / "repo", digest)
    with pytest.raises(ValueError, match="SHA256"):
        unpack_data(source, tmp_path / "repo", "0" * 64)
    assert len(ZIP_MEMBERS) == 5
    assert not (tmp_path / "repo").exists()
