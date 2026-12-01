"""Numeric, provenance-preserving datasets for offline neural training (no PyTorch)."""

from pathlib import Path

import numpy as np

from pbs.prediction.features import HISTORY_STEPS, LANE_FEATURE_DIM, TRAJ_POS_SCALE, TRAJ_VEL_SCALE

ARRAY_KEYS = ("hist_traj", "lane_ctx", "future_xy")
PROVENANCE_KEYS = ("scenario_id", "track_id", "anchor", "reference_lane_id", "sample_id")


def dataset_paths(path: Path) -> list[Path]:
    path = Path(path)
    files = sorted(path.glob("*.npz")) if path.is_dir() else [path]
    if not files or not all(p.is_file() for p in files):
        raise FileNotFoundError(f"No training NPZ files at {path}")
    return files


def load_training_dataset(path: Path) -> dict[str, np.ndarray]:
    """Read a single NPZ or a directory of NPZ chunks, preserving sample IDs."""
    chunks = []
    for file in dataset_paths(path):
        with np.load(file, allow_pickle=False) as z:
            arrays = {key: np.asarray(z[key], dtype=np.float32).copy() for key in ARRAY_KEYS}
            n = len(arrays["hist_traj"])
            expected = ((n, HISTORY_STEPS, 6), (n, LANE_FEATURE_DIM), (n, 40, 2))
            if n == 0 or any(
                arrays[key].shape != shape for key, shape in zip(ARRAY_KEYS, expected, strict=True)
            ):
                raise ValueError(f"Dataset {file} must be non-empty and match Contract 1 shapes")
            if not all(np.isfinite(arrays[key]).all() for key in ARRAY_KEYS):
                raise ValueError(f"Dataset {file} contains non-finite values")
            normalized = bool(int(z["traj_normalized"])) if "traj_normalized" in z else None
            if normalized is None:
                # Compatibility with early Contract 1 exports. New exports always mark scaling.
                hist, future = arrays["hist_traj"], arrays["future_xy"]
                vx = np.abs(hist[:, -1, 2].astype(np.float64))
                dx1 = np.abs(future[:, 0, 0].astype(np.float64))
                moving = (vx > 1e-4) & (dx1 > 0.05)
                unnormalized = (
                    float(np.median(dx1[moving] / vx[moving])) < 0.5
                    if moving.any()
                    else float(np.max(np.abs(hist[:, :, :4]))) > 3.0
                )
                normalized = not unnormalized
            if not normalized:
                arrays["hist_traj"][:, :, :2] /= TRAJ_POS_SCALE
                arrays["hist_traj"][:, :, 2:4] /= TRAJ_VEL_SCALE
            for key in PROVENANCE_KEYS:
                if key in z:
                    if z[key].shape != (n,):
                        raise ValueError(f"Invalid provenance shape for {key} in {file}")
                    arrays[key] = z[key].copy()
            chunks.append(arrays)
    if any(set(chunk) != set(chunks[0]) for chunk in chunks):
        raise ValueError("Dataset chunks disagree on their provenance fields")
    if len(chunks) == 1:
        return chunks[0]
    return {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}


def assert_disjoint_scenes(train: dict, val: dict, *, required: bool = True) -> None:
    if "scenario_id" not in train or "scenario_id" not in val:
        if required:
            raise ValueError("Real-data runs require scenario_id provenance in both datasets")
        return
    for label, dataset in (("train", train), ("val", val)):
        if dataset["scenario_id"].dtype.kind not in "US":
            raise ValueError(f"{label} scenario_id must contain strings")
        if np.any(dataset["scenario_id"] == ""):
            raise ValueError(f"{label} scenario_id contains empty IDs")
    overlap = set(train["scenario_id"]) & set(val["scenario_id"])
    if overlap:
        raise ValueError(f"Train/validation scene leakage: {len(overlap)} shared scene IDs")


def save_training_dataset(path: Path, dataset: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **dataset, traj_normalized=np.int32(1))
