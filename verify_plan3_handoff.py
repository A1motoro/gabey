"""Verify handoff hashes, array contracts and global scene separation before training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect(path, expected):
    assert path.is_file(), f"Missing input: {path}"
    assert sha256(path) == expected["sha256"], f"Hash mismatch: {path}"
    with np.load(path, allow_pickle=False) as z:
        ids = np.asarray([str(s).removeprefix("womd_tf_") for s in z["scenario_id"]])
        n = len(ids)
        assert n == expected["windows"], f"Wrong sample count: {path}"
        assert int(z["traj_normalized"]) == 1
        for key, shape in (
            ("hist_traj", (n, 10, 6)),
            ("lane_ctx", (n, 20)),
            ("future_xy", (n, 40, 2)),
        ):
            with z.zip.open(key + ".npy") as stream:
                version = np.lib.format.read_magic(stream)
                reader = (
                    np.lib.format.read_array_header_1_0
                    if version == (1, 0)
                    else np.lib.format.read_array_header_2_0
                )
                actual, _, dtype = reader(stream)
            assert actual == shape and dtype == np.dtype("float32"), (path, key, actual, dtype)
    return set(ids.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--lidar-dir", type=Path)
    args = parser.parse_args()
    data = args.root / "data/plan3_waymo_handoff"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    waymo = {
        split: inspect(
            data / manifest["files"]["waymo_" + split]["file"], manifest["files"]["waymo_" + split]
        )
        for split in ("train", "val")
    }
    lidar = {}
    for split in ("train", "val"):
        expected = manifest["lidar_from_github"][split]
        path = (
            args.lidar_dir / Path(expected["file"]).name
            if args.lidar_dir
            else args.root / expected["file"]
        )
        lidar[split] = inspect(path, expected)
    train = waymo["train"] | lidar["train"]
    val = waymo["val"] | lidar["val"]
    overlap = train & val
    assert not overlap, f"Global train/validation leakage: {len(overlap)} scenes"
    print(
        json.dumps(
            dict(
                status="passed",
                global_scene_overlap=0,
                waymo_train_windows=manifest["files"]["waymo_train"]["windows"],
                waymo_validation_windows=manifest["files"]["waymo_val"]["windows"],
                github_commit=manifest["github_commit"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
