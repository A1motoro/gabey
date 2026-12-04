"""Compare an exported real-data model to CV and the frozen synthetic-trained NN.

Results include held-out extracted samples, frozen primary/illustrative clips,
and a small closed-loop check. These are pilot checks, not traffic accident rates.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pbs.data import ca_scenario_set, make_scenario, prediction_slices  # noqa: E402
from pbs.data.womd import load_clip  # noqa: E402
from pbs.eval.counterfactual import is_benign  # noqa: E402
from pbs.eval.metrics import evaluate  # noqa: E402
from pbs.prediction import ConstantVelocityPredictor, NeuralPredictor  # noqa: E402
from pbs.prediction.features import TRAJ_VEL_SCALE, world_to_agent  # noqa: E402
from pbs.prediction.neural import DEFAULT_LANE_WEIGHTS, DEFAULT_TRAJ_WEIGHTS, gaussian_nll_2d  # noqa: E402
from pbs.prediction.training_data import load_training_dataset  # noqa: E402
from pbs.risk import PredictiveAssessor  # noqa: E402
from pbs.sim.policy import StagedBrakingPolicy  # noqa: E402
from pbs.sim.simulator import run_sim  # noqa: E402


def dataset_metrics(dataset, predictor=None, batch_size=512):
    totals = np.zeros(6)
    n = len(dataset["hist_traj"])
    for start in range(0, n, batch_size):
        hist = dataset["hist_traj"][start : start + batch_size]
        gt = dataset["future_xy"][start : start + batch_size]
        if predictor is None:
            velocity = hist[:, -1, 2:4] * TRAJ_VEL_SCALE
            mu = np.arange(1, 41)[None, :, None] * 0.1 * velocity[:, None, :]
            std = None
        else:
            lane = dataset["lane_ctx"][start : start + batch_size] if predictor.use_lane else None
            mu, std = predictor.forward_batch(hist, lane, traj_normalized=True)
        error = np.linalg.norm(mu - gt, axis=-1)
        totals[:4] += [error[:, :20].sum(), error[:, 19].sum(), error.sum(), error[:, 39].sum()]
        if std is not None:
            totals[4] += gaussian_nll_2d(mu, std, gt).sum()
            totals[5] += np.sum(np.abs(mu[:, :, 1] - gt[:, :, 1]) <= std[:, :, 1])
    return dict(
        ade_2s=totals[0] / (n * 20),
        fde_2s=totals[1] / n,
        ade_4s=totals[2] / (n * 40),
        fde_4s=totals[3] / n,
        nll=totals[4] / (n * 40) if predictor else None,
        coverage=totals[5] / (n * 40) if predictor else None,
        windows=n,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--val-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("lane", "traj"), default="lane")
    parser.add_argument("--uncertainty-scales", type=float, nargs="+", default=[1.0])
    parser.add_argument("--boundary", choices=("none", "quick", "full"), default="none")
    args = parser.parse_args()
    if not all(np.isfinite(scale) and scale >= 0 for scale in args.uncertainty_scales):
        parser.error("Uncertainty scales must be finite and nonnegative")
    if args.output_dir.exists():
        parser.error("Choose a new output directory to preserve existing evaluation evidence")
    args.output_dir.mkdir(parents=True)
    use_lane = args.model == "lane"
    frozen_path = DEFAULT_LANE_WEIGHTS if use_lane else DEFAULT_TRAJ_WEIGHTS
    frozen = NeuralPredictor(frozen_path, use_lane=use_lane)
    real = NeuralPredictor(args.weights, use_lane=use_lane)
    dataset = load_training_dataset(args.val_npz)
    heldout = {
        "cv": dataset_metrics(dataset),
        "nn_synthetic": dataset_metrics(dataset, frozen),
        "nn_real": dataset_metrics(dataset, real),
    }
    pd.DataFrame(heldout).T.to_csv(args.output_dir / "heldout_metrics.csv")

    clip_rows = []
    clips = [
        ("primary", p)
        for p in sorted((ROOT / "tests/fixtures").glob("womd_cut_in_*.npz"))
        + sorted((ROOT / "tests/fixtures").glob("womd_control_*.npz"))
    ]
    clips += [
        ("illustrative", p) for p in sorted((ROOT / "tests/fixtures/cases").glob("womd_*.npz"))
    ]
    for cohort, path in clips:
        scene = load_clip(path)
        for name, predictor in (
            ("cv", ConstantVelocityPredictor()),
            ("nn_synthetic", frozen),
            ("nn_real", real),
        ):
            predictor.bind(scene)
            for sample in prediction_slices(scene, history=1.0, horizon=3.0, stride=0.5):
                forecast = predictor.predict(sample.history, len(sample.truth), scene.dt)
                std = getattr(predictor, "latest_std", None)
                error = np.linalg.norm(forecast - sample.truth, axis=-1)
                origin = np.array([sample.history.x[-1], sample.history.y[-1]])
                heading = sample.history.heading[-1]
                for horizon in (2, 3):
                    k = horizon * 10
                    row = dict(
                        cohort=cohort,
                        file=path.name,
                        model=name,
                        horizon_s=horizon,
                        t0=sample.t0,
                        ade=float(error[:k].mean()),
                        fde=float(error[k - 1]),
                    )
                    if std is not None:
                        mu_local = world_to_agent(forecast[:k], origin, heading)
                        gt_local = world_to_agent(sample.truth[:k], origin, heading)
                        row["nll"] = float(gaussian_nll_2d(mu_local, std[:k], gt_local).mean())
                        row["coverage"] = float(
                            np.mean(np.abs(mu_local[:, 1] - gt_local[:, 1]) <= std[:k, 1])
                        )
                    clip_rows.append(row)
    clip_frame = pd.DataFrame(clip_rows)
    clip_frame.to_csv(args.output_dir / "frozen_clip_windows.csv", index=False)
    clip_summary = (
        clip_frame.groupby(["cohort", "model", "horizon_s"])[["ade", "fde", "nll", "coverage"]]
        .mean()
        .reset_index()
    )
    clip_summary.to_csv(args.output_dir / "frozen_clip_metrics.csv", index=False)

    scenarios = [
        ("synthetic", f"scenario{i}", s)
        for i, s in enumerate(
            ca_scenario_set().scenarios + [make_scenario("lead_brake"), make_scenario("crossing")]
        )
    ]
    scenarios += [(cohort, path.name, load_clip(path)) for cohort, path in clips]
    if args.boundary != "none":
        from scenario_sets import boundary_grid

        scenarios += [
            ("boundary", f"cell{i}", scene)
            for i, scene in enumerate(boundary_grid(quick=args.boundary == "quick"))
        ]
    systems = [("cv", ConstantVelocityPredictor(), 0.0)]
    for scale in sorted(set(args.uncertainty_scales)):
        suffix = "" if args.uncertainty_scales == [1.0] else f"_u{scale:g}"
        systems += [("nn_synthetic" + suffix, frozen, scale), ("nn_real" + suffix, real, scale)]
    closed = []
    for cohort, label, scenario in scenarios:
        duration = scenario.params.get("duration", 6.0)
        benign = is_benign(scenario, duration=duration, horizon=40)
        for name, predictor, scale in systems:
            assessor = PredictiveAssessor(predictor, uncertainty_scale=scale, name=name)
            log = run_sim(scenario, assessor, StagedBrakingPolicy(), duration=duration, horizon=40)
            closed.append(
                dict(
                    cohort=cohort,
                    scenario=label,
                    model=name,
                    uncertainty_scale=scale,
                    **evaluate(log, benign),
                )
            )
    closed_frame = pd.DataFrame(closed)
    closed_frame.to_csv(args.output_dir / "closed_loop_runs.csv", index=False)
    closed_summary = []
    for (cohort, model), group in closed_frame.groupby(["cohort", "model"]):
        benign = group[group.benign]
        closed_summary.append(
            dict(
                cohort=cohort,
                model=model,
                scenarios=len(group),
                collision_rate=float(group.collision.mean()),
                benign_scenarios=len(benign),
                false_brake_rate_on_benign=float(benign.false_brake.mean())
                if len(benign)
                else None,
            )
        )
    summary = {
        "weights": str(args.weights.resolve()),
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "frozen_weights_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
        "heldout": heldout,
        "frozen_clips": clip_summary.to_dict(orient="records"),
        "closed_loop": closed_summary,
        "uncertainty_scales": args.uncertainty_scales,
        "boundary": args.boundary,
        "limitations": (
            "Controlled synthetic/frozen cohorts, not natural-traffic accident rates. "
            "CV uses uncertainty_scale=0; NN scales are explicitly recorded. "
            "Boundary is a fixed-policy grid, not operating-point selection "
            "under a false-brake budget."
        ),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"heldout": heldout, "closed_loop": closed_summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
