"""Verify final GPU model and experiment artifacts against idea2 requirements."""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from pbs.prediction import EnsemblePredictor


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array_fingerprint(arrays):
    """Hash names and NPY representations, independent of ZIP compression/timestamps."""
    digest = hashlib.sha256()
    for key in sorted(arrays):
        name = key.encode("utf8")
        digest.update(len(name).to_bytes(8, "little"))
        digest.update(name)
        stream = io.BytesIO()
        np.save(stream, arrays[key], allow_pickle=False)
        digest.update(len(stream.getvalue()).to_bytes(8, "little"))
        digest.update(stream.getvalue())
    return digest.hexdigest()


def evidence_fingerprint(path):
    """Ignore Git's LF/CRLF conversion, while retaining all other evidence bytes."""
    return hashlib.sha256(Path(path).read_text(encoding="utf8").encode("utf8")).hexdigest()


def verify_components(model, hist, lane):
    """Check real stacked weights against ten independently evaluated members."""
    mean, a, e = model.forward_components(hist, lane)
    require(mean.shape == a.shape == e.shape == (len(hist), 40, 2), "Invalid component shapes")
    require(all(np.isfinite(x).all() for x in (mean, a, e)), "Nonfinite prediction components")
    pairs = [m.forward_batch(hist, lane) for m in model.members]
    member_mu = np.stack([p[0] for p in pairs])
    member_std = np.stack([p[1] for p in pairs])
    np.testing.assert_allclose(mean, member_mu.mean(axis=0), atol=1e-4)
    np.testing.assert_allclose(a**2, np.mean(member_std**2, axis=0), atol=1e-4)
    np.testing.assert_allclose(
        e**2, np.mean((member_mu - member_mu.mean(axis=0)) ** 2, axis=0), atol=1e-4
    )
    _, total = model.forward_batch(hist, lane)
    np.testing.assert_allclose(total**2, a**2 + e**2, atol=1e-8)


def export_compact_manifest(run, output):
    """Anchor bundled arrays to original checkpoints after complete verification."""
    run, output = Path(run), Path(output)
    verify(run)
    rows = json.loads((run / "members_summary.json").read_text())
    members = []
    for i, row in enumerate(rows):
        with np.load(run / "members" / f"member_{i:02d}.npz", allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        members.append(
            dict(
                member=i,
                checkpoint_sha256=row["checkpoint_sha256"],
                arrays_sha256=array_fingerprint(arrays),
            )
        )
    evidence = ["training_config.json", "members_summary.json"]
    evidence += [
        f"experiment/{name}"
        for name in (
            "summary.json",
            "validation.csv",
            "individual_members.csv",
            "closed_loop.csv",
            "closed_loop_rates.csv",
            "ood_histories.csv",
            "waymo_transfer.csv",
        )
    ]
    manifest = {
        "manifest_schema_version": 1,
        "fingerprint_format": (
            "sorted UTF-8 keys and allow_pickle=False NPY bytes with uint64 lengths"
        ),
        "evidence_fingerprint_format": "UTF-8 text with universal-newline normalization",
        "model_sha256": hashlib.sha256((run / "deep_ensemble_h256.npz").read_bytes()).hexdigest(),
        "members": members,
        "evidence_sha256": {Path(name).name: evidence_fingerprint(run / name) for name in evidence},
        "provenance": "Full run verified; array fingerprints computed from original member files",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest


def verify_compact(run, weights_path=None):
    """Read-only verification of shipped weights and compact evidence; no full ZIP needed."""
    run = Path(run)
    weights_path = Path(weights_path or ROOT / "src/pbs/prediction/weights/deep_ensemble_h256.npz")
    manifest = json.loads((run / "model_manifest.json").read_text())
    require(manifest["manifest_schema_version"] == 1, "Unsupported compact manifest schema")
    require(
        hashlib.sha256(weights_path.read_bytes()).hexdigest() == manifest["model_sha256"],
        "Bundled model checksum mismatch",
    )
    required_evidence = {
        "training_config.json",
        "members_summary.json",
        "summary.json",
        "validation.csv",
        "individual_members.csv",
        "closed_loop.csv",
        "closed_loop_rates.csv",
        "ood_histories.csv",
        "waymo_transfer.csv",
    }
    require(set(manifest["evidence_sha256"]) == required_evidence, "Incomplete evidence manifest")
    for name, expected_hash in manifest["evidence_sha256"].items():
        require(
            evidence_fingerprint(run / name) == expected_hash,
            f"Compact evidence checksum mismatch: {name}",
        )
    config = json.loads((run / "training_config.json").read_text())
    rows = json.loads((run / "members_summary.json").read_text())
    require(config["device"] == "cuda" and bool(config["gpu"]), "GPU training evidence required")
    require(
        config["members"] == len(rows) == len(manifest["members"]) == 10,
        "Exactly ten members required",
    )
    require(
        config["epochs_warmup"] >= 25 and config["epochs_nll"] >= 35,
        "Both full training stages required",
    )
    require(len({r["bootstrap_sha256"] for r in rows}) == 10, "Bootstrap draws must be distinct")
    with np.load(weights_path, allow_pickle=False) as z:
        bundle = {k: z[k] for k in z.files}
    model = EnsemblePredictor(bundle)
    require(
        model.member_count == 10 and model.hidden_dim == 256 and model.n_res_blocks == 2,
        "Final ensemble must contain ten unchanged h256 networks",
    )
    for i, (row, anchor) in enumerate(zip(rows, manifest["members"], strict=True)):
        require(anchor["member"] == i, "Manifest member order mismatch")
        require(
            anchor["checkpoint_sha256"] == row["checkpoint_sha256"],
            "Original member checksum anchor mismatch",
        )
        prefix = f"member_{i}__"
        arrays = {k[len(prefix) :]: v for k, v in bundle.items() if k.startswith(prefix)}
        require(
            array_fingerprint(arrays) == anchor["arrays_sha256"],
            f"Bundled member arrays mismatch: {i}",
        )
        metadata = json.loads(str(arrays["metadata_json"]))
        require(
            row["seed"] == metadata["seed"] == config["seed"] + 1009 * (i + 1),
            "Member seed mismatch",
        )
        require(
            metadata["hidden_dim"] == 256 and metadata["best_epoch"] == row["best_epoch"],
            "Member checkpoint metadata mismatch",
        )
        require(
            config["epochs_warmup"]
            < row["best_epoch"]
            <= config["epochs_warmup"] + config["epochs_nll"],
            "Best epoch outside NLL stage",
        )
        require(
            np.isfinite(row["numpy_parity_max_diff"]) and row["numpy_parity_max_diff"] <= 1e-3,
            "Invalid recorded PyTorch/NumPy parity",
        )
    rng = np.random.default_rng(27)
    verify_components(
        model,
        rng.normal(0, 0.05, (3, 10, 6)).astype(np.float32),
        np.zeros((3, 20), dtype=np.float32),
    )
    require("torch" not in sys.modules, "Online inference must not import PyTorch")
    summary = json.loads((run / "summary.json").read_text())
    require(
        summary["complete"] and not summary["smoke_only"] and summary["members"] == 10,
        "Final experiment incomplete or smoke-only",
    )
    closed = pd.read_csv(run / "closed_loop.csv")
    require(
        len(closed) == summary["n_closed_loop_runs"] == 402
        and not closed.duplicated(["scenario", "observation", "model"]).any(),
        "Invalid compact closed-loop records",
    )
    rates = pd.read_csv(run / "closed_loop_rates.csv")
    require(
        len(rates) == closed.groupby(["model", "observation"]).ngroups, "Incomplete rate records"
    )
    for (name, mode), group in closed.groupby(["model", "observation"]):
        match = rates[(rates.model == name) & (rates.observation == mode)]
        require(len(match) == 1, "Missing or duplicate rate record")
        rate = match.iloc[0]
        dangerous, benign = group[~group.benign], group[group.benign]
        require(
            rate.n == len(group)
            and rate.n_dangerous == len(dangerous)
            and rate.n_benign == len(benign),
            "Rate denominator mismatch",
        )
        np.testing.assert_allclose(rate.collision_rate, dangerous.collision.mean())
        np.testing.assert_allclose(rate.false_brake_rate, benign.false_brake.mean())
    require(
        set(pd.read_csv(run / "validation.csv").members) == {1, 3, 5, 10},
        "Missing calibration ablations",
    )
    require(
        len(pd.read_csv(run / "waymo_transfer.csv")) == summary["n_waymo_slices"] == 30,
        "Missing Waymo evidence",
    )
    return {
        "verified": True,
        "scope": "bundled_weights_and_compact_evidence",
        "model_sha256": manifest["model_sha256"],
        "members": 10,
        "original_member_array_hashes_checked": 10,
        "closed_loop_runs": 402,
        "waymo_slices": 30,
        "not_rechecked": [
            "training execution",
            "full validation.npz",
            "32160 decision timeline rows",
        ],
    }


def verify(run):
    run = Path(run)
    config = json.loads((run / "training_config.json").read_text())
    require(config["device"] == "cuda" and bool(config["gpu"]), "Actual GPU training required")
    require(config["members"] == 10, "Exactly ten independent members required")
    require(
        config["epochs_warmup"] >= 25 and config["epochs_nll"] >= 35,
        "Both full training stages required",
    )
    rows = json.loads((run / "members_summary.json").read_text())
    require(len(rows) == 10, "Missing member training evidence")
    require(len({r["bootstrap_sha256"] for r in rows}) == 10, "Bootstrap draws must be distinct")
    model = EnsemblePredictor(run / "deep_ensemble_h256.npz")
    require(
        model.member_count == 10 and model.hidden_dim == 256 and model.n_res_blocks == 2,
        "Final ensemble must contain ten unchanged h256 networks",
    )
    with np.load(run / "deep_ensemble_h256.npz", allow_pickle=False) as z:
        bundle = {k: z[k] for k in z.files}
    for i, row in enumerate(rows):
        require(row["seed"] == config["seed"] + 1009 * (i + 1), "Member seed mismatch")
        require(
            config["epochs_warmup"]
            < row["best_epoch"]
            <= config["epochs_warmup"] + config["epochs_nll"],
            "Best epoch outside NLL stage",
        )
        require(
            np.isfinite(row["numpy_parity_max_diff"]) and row["numpy_parity_max_diff"] <= 1e-3,
            "Member failed PyTorch/NumPy parity",
        )
        member_path = run / "members" / f"member_{i:02d}.npz"
        require(
            hashlib.sha256(member_path.read_bytes()).hexdigest() == row["checkpoint_sha256"],
            "Checkpoint checksum mismatch",
        )
        with np.load(member_path, allow_pickle=False) as z:
            metadata = json.loads(str(z["metadata_json"]))
            require(
                metadata["seed"] == row["seed"] and metadata["hidden_dim"] == 256,
                "Member checkpoint metadata mismatch",
            )
            for key in z.files:
                require(
                    np.array_equal(z[key], bundle[f"member_{i}__{key}"]), "Bundle/member mismatch"
                )
    with np.load(run / "validation.npz", allow_pickle=False) as z:
        data = {k: z[k] for k in ("hist_traj", "lane_ctx", "future_xy")}
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(data[key]).tobytes())
    require(digest.hexdigest() == config["val_sha256"], "Validation evidence changed")
    hist, lane = data["hist_traj"][:8], data["lane_ctx"][:8]
    verify_components(model, hist, lane)
    require("torch" not in sys.modules, "Online inference must not import PyTorch")
    exp = run / "experiment"
    summary = json.loads((exp / "summary.json").read_text())
    require(
        summary["complete"] and not summary["smoke_only"] and summary["members"] == 10,
        "Final experiment incomplete or smoke-only",
    )
    scenes = [f"ood_cut_in_g{gap}_r{rel}" for gap in (8, 12, 20, 30) for rel in (6, 9, 12)]
    scenes += ["normal_cut_in", "occluded_cut_in", "adjacent_partial_occlusion", "normal_cruise"]
    variants = (
        "cv",
        "single_ua",
        "ensemble_mean",
        "ensemble_alea",
        "ensemble_epi",
        "ensemble_total",
    )
    expected = set()
    for scene in scenes:
        modes = ["truth", "short2", "short3", "gaussian"]
        if scene in ("normal_cut_in", "occluded_cut_in", "adjacent_partial_occlusion"):
            modes.append("lidar")
        expected.update((scene, mode, variant) for mode in modes for variant in variants)
    closed = pd.read_csv(exp / "closed_loop.csv")
    actual = list(closed[["scenario", "observation", "model"]].itertuples(index=False, name=None))
    require(
        len(actual) == len(expected) and set(actual) == expected,
        "Closed-loop grid incomplete or contains duplicate cells",
    )
    require(summary["n_closed_loop_runs"] == len(expected), "Summary/grid mismatch")
    timeline = pd.read_csv(exp / "decision_timelines.csv")
    require(len(timeline) == len(expected) * 80, "Missing executed decision timeline rows")
    val = pd.read_csv(exp / "validation.csv")
    require(set(val.members) == {1, 3, 5, 10}, "Missing ensemble-size calibration ablations")
    require(
        np.isfinite(val.select_dtypes(include="number")).all().all(), "Invalid validation metrics"
    )
    require(len(pd.read_csv(exp / "individual_members.csv")) == 10, "Missing per-member scores")
    transfer = pd.read_csv(exp / "waymo_transfer.csv")
    require(
        len(transfer) > 0 and summary["n_waymo_slices"] == len(transfer),
        "Missing frozen Waymo transfer evidence",
    )
    require((exp / "uncertainty.png").is_file(), "Missing experiment figure")
    result = {
        "verified": True,
        "gpu": config["gpu"],
        "members": 10,
        "closed_loop_runs": len(expected),
        "waymo_slices": len(transfer),
        "latency": summary["latency"],
    }
    (run / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Full run or compact evidence directory")
    parser.add_argument(
        "--compact", action="store_true", help="Verify Git-shipped compact evidence"
    )
    parser.add_argument("--weights", type=Path, help="Override the bundled model in compact mode")
    parser.add_argument(
        "--export-compact-manifest",
        type=Path,
        help="Verify a full run and export original member array fingerprints",
    )
    args = parser.parse_args()
    if args.compact and args.export_compact_manifest:
        parser.error("Choose compact verification or full-run manifest export")
    if args.weights and not args.compact:
        parser.error("--weights requires --compact")
    if args.compact:
        result = verify_compact(args.run or ROOT / "outputs/logs/idea2-validation", args.weights)
    elif args.export_compact_manifest:
        result = export_compact_manifest(
            args.run or ROOT / "outputs/idea2", args.export_compact_manifest
        )
    else:
        result = verify(args.run or ROOT / "outputs/idea2")
    print(json.dumps(result, indent=2))
