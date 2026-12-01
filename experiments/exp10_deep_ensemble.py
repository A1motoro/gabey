"""Idea2 evaluation: held-out calibration, OOD/history, LiDAR and staged braking.

Produces raw CSV/JSON and figures. Uses unchanged risk/simulation interfaces.
All fixture results are finite-window case evidence, not population safety claims.
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pbs.data import make_scenario, prediction_slices
from pbs.data.perception_scenarios import adjacent_partial_occlusion, occluded_cut_in
from pbs.data.womd import load_clip
from pbs.eval.metrics import brake_activity, evaluate
from pbs.perception import Lidar2DSensor, PerceptionPipeline
from pbs.prediction import ConstantVelocityPredictor, EnsemblePredictor, NeuralPredictor
from pbs.prediction.ensemble import decompose_uncertainty
from pbs.prediction.neural import gaussian_nll_2d
from pbs.risk.assessors import NullAssessor, PredictiveAssessor
from pbs.sim.observation import GaussianObservationModel
from pbs.sim.policy import NeverBrakePolicy, StagedBrakingPolicy
from pbs.sim.simulator import run_sim
from pbs.types import Trajectory
from pbs.utils import history_until


def tail(history, n):
    return Trajectory(
        *(getattr(history, k)[-n:].copy() for k in ("t", "x", "y", "v", "heading")),
        agent_type=history.agent_type,
        agent_id=history.agent_id,
    )


class ComponentPredictor:
    """Experiment-only ablation adapter, does not change risk or prediction code."""

    def __init__(self, base, component="total", *, history_frames=None):
        self.base, self.component = base, component
        self.history_frames = history_frames
        self.name = f"{base.name}_{component}"
        self.rows = []

    def bind(self, scene):
        self.base.bind(scene)
        self.rows = []

    def predict(self, history, horizon, dt):
        if self.history_frames is not None:
            history = tail(history, self.history_frames)
        mu = self.base.predict(history, horizon, dt)
        self.latest = getattr(self.base, "latest", mu)
        self.latest_std = getattr(self.base, "latest_std", None)
        if isinstance(self.base, EnsemblePredictor):
            a, e = self.base.latest_aleatoric_std, self.base.latest_epistemic_std
            self.rows.append(
                {
                    "t": float(history.t[-1]),
                    "agent_id": history.agent_id,
                    "history_frames": len(history.t),
                    "aleatoric_lat": float(a[:, 1].mean()),
                    "epistemic_lat": float(e[:, 1].mean()),
                    "epistemic_rms": float(np.sqrt(np.mean(e**2))),
                }
            )
            if self.component == "aleatoric":
                self.latest_std = a
            elif self.component == "epistemic":
                self.latest_std = e
        return mu


def metrics(mu, std, target):
    disp = np.linalg.norm(mu - target, axis=-1)
    return {
        "ade_2s": float(disp[:, :20].mean()),
        "fde_2s": float(disp[:, 19].mean()),
        "ade_4s": float(disp.mean()),
        "fde_4s": float(disp[:, -1].mean()),
        "moment_gaussian_nll": float(gaussian_nll_2d(mu, std, target).mean()),
        "coverage_1sigma_lat": float(np.mean(np.abs(mu[..., 1] - target[..., 1]) <= std[..., 1])),
        "coverage_2sigma_lat": float(
            np.mean(np.abs(mu[..., 1] - target[..., 1]) <= 2 * std[..., 1])
        ),
    }


def validation(predictor, data):
    member_means, member_stds = [], []
    for member in predictor.members:
        pairs = [
            member.forward_batch(data["hist_traj"][i : i + 256], data["lane_ctx"][i : i + 256])
            for i in range(0, len(data["hist_traj"]), 256)
        ]
        member_means.append(np.concatenate([p[0] for p in pairs]))
        member_stds.append(np.concatenate([p[1] for p in pairs]))
    member_means, member_stds = np.stack(member_means), np.stack(member_stds)
    rows = []
    for count in sorted(
        {1, min(3, predictor.member_count), min(5, predictor.member_count), predictor.member_count}
    ):
        mean, a, e = decompose_uncertainty(member_means[:count], member_stds[:count])
        total = np.hypot(a, e)
        row = {"members": count, **metrics(mean, total, data["future_xy"])}
        # Actual Gaussian mixture likelihood: moment-matched Gaussian is a separate metric.
        log_probs = -np.stack(
            [
                gaussian_nll_2d(mu, std, data["future_xy"])
                for mu, std in zip(member_means[:count], member_stds[:count], strict=True)
            ]
        )
        max_log = log_probs.max(axis=0)
        log_mix = max_log + np.log(np.exp(log_probs - max_log).mean(axis=0))
        row.update(
            mixture_nll=float(-log_mix.mean()),
            aleatoric_lat=float(a[..., 1].mean()),
            epistemic_lat=float(e[..., 1].mean()),
        )
        rows.append(row)
    member_rows = [
        dict(member=i, **metrics(mu, std, data["future_xy"]))
        for i, (mu, std) in enumerate(zip(member_means, member_stds, strict=True))
    ]
    return rows, member_rows


def fixtures(quick=False):
    scenes = {}
    gaps, speeds = ([12], [9]) if quick else ([8, 12, 20, 30], [6, 9, 12])
    for gap in gaps:
        for rel in speeds:
            scenes[f"ood_cut_in_g{gap}_r{rel}"] = make_scenario(
                "cut_in",
                gap_d=gap,
                rel_v=rel,
                v_ego=28,
                cut_in_t=0.3,
                lc_T=2.8,
                duration=12,
            )
    scenes["normal_cut_in"] = make_scenario("cut_in", gap_d=24, rel_v=3, duration=12)
    scenes["occluded_cut_in"] = occluded_cut_in(duration=12)
    scenes["adjacent_partial_occlusion"] = adjacent_partial_occlusion(duration=12)
    normal = make_scenario("cut_in", gap_d=30, rel_v=0, duration=12)
    ag = normal.agents[0]
    ag.y[:] = normal.lane_width
    ag.v[:] = 15
    ag.heading[:] = 0
    ag.accel = None
    scenes["normal_cruise"] = normal
    return scenes


def ood_histories(p, scenes):
    rows = []
    for name, scene in scenes.items():
        if name not in ("normal_cruise", "normal_cut_in") and not name.startswith("ood_"):
            continue
        p.bind(scene)
        for timestamp in np.arange(0.5, 3.1, 0.2):
            full = history_until(scene.agents[0], float(timestamp))
            truth_t = timestamp + np.arange(1, 41) * 0.1
            truth = np.column_stack(
                [
                    np.interp(truth_t, scene.agents[0].t, values)
                    for values in (scene.agents[0].x, scene.agents[0].y)
                ]
            )
            for n in (2, 3, 10):
                h = tail(full, n)
                pred = p.predict(h, 40, 0.1)
                a, e = p.latest_aleatoric_std, p.latest_epistemic_std
                rows.append(
                    {
                        "scenario": name,
                        "t": float(timestamp),
                        "frames": len(h.t),
                        "ood": name.startswith("ood_"),
                        "ade_4s": float(np.linalg.norm(pred - truth, axis=-1).mean()),
                        "aleatoric_lat": float(a[:, 1].mean()),
                        "epistemic_lat": float(e[:, 1].mean()),
                        "epistemic_rms": float(np.sqrt(np.mean(e**2))),
                    }
                )
    return rows


def latency(p, scene, iters=500):
    p.bind(scene)
    h = history_until(scene.agents[0], 1.5)
    for _ in range(20):
        p.predict(h, 40, 0.1)
    samples = []
    for _ in range(iters):
        start = time.perf_counter_ns()
        p.predict(h, 40, 0.1)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "mean_ms": float(np.mean(samples)),
        "p50_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "iters": iters,
    }


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--run", type=Path, default=ROOT / "outputs/idea2")
    arg.add_argument("--quick", action="store_true", help="Smoke only; not the final experiment")
    args = arg.parse_args()
    out = args.run / "experiment"
    out.mkdir(parents=True, exist_ok=True)
    path = args.run / "deep_ensemble_h256.npz"
    p = EnsemblePredictor(path)
    with np.load(args.run / "validation.npz", allow_pickle=False) as z:
        data = {k: z[k] for k in ("hist_traj", "lane_ctx", "future_xy")}
    val, members = validation(p, data)
    pd.DataFrame(val).to_csv(out / "validation.csv", index=False)
    pd.DataFrame(members).to_csv(out / "individual_members.csv", index=False)
    scenes = fixtures(args.quick)
    ood = pd.DataFrame(ood_histories(p, scenes))
    ood.to_csv(out / "ood_histories.csv", index=False)
    lat = latency(p, scenes["normal_cut_in"])
    variants = {
        "cv": lambda: (ConstantVelocityPredictor(), 0),
        "single_ua": lambda: (NeuralPredictor(args.run / "members/member_00.npz"), 1),
        "ensemble_mean": lambda: (EnsemblePredictor(path), 0),
        "ensemble_alea": lambda: (ComponentPredictor(EnsemblePredictor(path), "aleatoric"), 1),
        "ensemble_epi": lambda: (ComponentPredictor(EnsemblePredictor(path), "epistemic"), 1),
        "ensemble_total": lambda: (ComponentPredictor(EnsemblePredictor(path)), 1),
    }
    closed, telemetry, timelines = [], [], []
    for scene_name, scene in scenes.items():
        duration = 8.0
        baseline = run_sim(scene, NullAssessor(), NeverBrakePolicy(), duration=duration, horizon=40)
        benign = not baseline.collision
        modes = ["truth", "short2", "short3", "gaussian"]
        if scene_name in ("occluded_cut_in", "adjacent_partial_occlusion", "normal_cut_in"):
            modes.append("lidar")
        if args.quick:
            modes = ["truth", "lidar"] if "lidar" in modes else ["truth"]
        for mode in modes:
            for variant, factory in variants.items():
                predictor, scale = factory()
                if mode.startswith("short"):
                    if isinstance(predictor, ComponentPredictor):
                        predictor.history_frames = int(mode[-1])
                    else:
                        predictor = ComponentPredictor(predictor, history_frames=int(mode[-1]))
                observation = (
                    GaussianObservationModel(seed=17) if mode == "gaussian" else None
                )
                perception = (
                    PerceptionPipeline(Lidar2DSensor(seed=17), record_frames=True)
                    if mode == "lidar"
                    else None
                )
                log = run_sim(
                    scene,
                    PredictiveAssessor(predictor, uncertainty_scale=scale),
                    StagedBrakingPolicy(),
                    duration=duration,
                    horizon=40,
                    observation_model=observation,
                    perception_model=perception,
                )
                row = dict(
                    scenario=scene_name,
                    observation=mode,
                    model=variant,
                    never_brake_contact=baseline.first_collision_t,
                    **evaluate(log, benign),
                    brake_duration=brake_activity(log)["total_duration_s"],
                    first_soft_brake=next(
                        (
                            float(t)
                            for t, a in zip(
                                log.t[: log.executed_steps],
                                log.action[: log.executed_steps],
                                strict=True,
                            )
                            if a == "soft_brake"
                        ),
                        None,
                    ),
                )
                closed.append(row)
                for r in getattr(predictor, "rows", []):
                    telemetry.append(
                        dict(scenario=scene_name, observation=mode, model=variant, **r)
                    )
                for i in range(log.executed_steps):
                    timelines.append(
                        dict(
                            scenario=scene_name,
                            observation=mode,
                            model=variant,
                            t=float(log.t[i]),
                            action=log.action[i],
                            ttc=float(log.ttc[i]),
                            ego_v=float(log.ego_v[i]),
                        )
                    )
                if perception is not None and variant == "ensemble_total":
                    tracks = [
                        dict(
                            t=f.t,
                            track=tr.history.agent_id,
                            frames=len(tr.history.t),
                            observed_frames=int(np.sum(tr.observed_history)),
                        )
                        for f in perception.frames
                        for tr in f.tracks
                    ]
                    pd.DataFrame(tracks).to_csv(out / f"{scene_name}_lidar_tracks.csv", index=False)
                print(json.dumps(row), flush=True)
                # Durable progress lets a interrupted evaluation be diagnosed.
                pd.DataFrame(closed).to_csv(out / "closed_loop.csv", index=False)
    pd.DataFrame(telemetry).to_csv(out / "uncertainty_telemetry.csv", index=False)
    pd.DataFrame(timelines).to_csv(out / "decision_timelines.csv", index=False)
    # Frozen Waymo snapshots remain external transfer evaluation, never training data.
    transfer = []
    for clip in sorted((ROOT / "tests/fixtures").glob("womd_*track*.npz")):
        scene = load_clip(clip)
        p.bind(scene)
        for sl in prediction_slices(scene, history=1, horizon=4, stride=0.5):
            pred = p.predict(sl.history, len(sl.truth), scene.dt)
            transfer.append(
                dict(
                    clip=clip.name,
                    ade=float(np.linalg.norm(pred - sl.truth, axis=-1).mean()),
                    epistemic_lat=float(p.latest_epistemic_std[:, 1].mean()),
                )
            )
    pd.DataFrame(transfer).to_csv(out / "waymo_transfer.csv", index=False)
    auc = {}
    for frames in (2, 3, 10):
        sub = ood[ood.frames == frames]
        if sub.ood.nunique() == 2:
            auc[str(frames)] = float(roc_auc_score(sub.ood, sub.epistemic_rms))
    df = pd.DataFrame(closed)
    rates = []
    for (model, observation), group in df.groupby(["model", "observation"]):
        dangerous, benign = group[~group.benign], group[group.benign]
        rates.append(
            dict(
                model=model,
                observation=observation,
                n=len(group),
                n_dangerous=len(dangerous),
                n_benign=len(benign),
                collision_rate=float(dangerous.collision.mean()) if len(dangerous) else None,
                false_brake_rate=float(benign.false_brake.mean()) if len(benign) else None,
            )
        )
    pd.DataFrame(rates).to_csv(out / "closed_loop_rates.csv", index=False)
    summary = {
        "complete": True,
        "smoke_only": args.quick or p.member_count < 10,
        "members": p.member_count,
        "validation": val,
        "latency": lat,
        "ood_auc": auc,
        "n_closed_loop_runs": len(closed),
        "n_waymo_slices": len(transfer),
        "closed_loop_rates": rates,
        "limitations": [
            "Finite synthetic fixture grid, 8s outcome window",
            "OOD uncertainty rise and safety gain are empirical, not guaranteed",
            "Diagonal local variance; cross-axis covariance not consumed by UA-TTC",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for label, sub in ood.groupby("ood"):
        grouped = sub.groupby("frames")[["aleatoric_lat", "epistemic_lat"]].mean()
        axes[0].plot(grouped.index, grouped.epistemic_lat, "o-", label="OOD" if label else "ID")
        axes[1].plot(grouped.index, grouped.aleatoric_lat, "o-", label="OOD" if label else "ID")
    vd = pd.DataFrame(val)
    axes[2].plot(vd.members, vd.coverage_1sigma_lat, "o-", label="1 sigma lateral")
    axes[2].axhline(0.6827, ls="--", color="gray", label="Gaussian target")
    for ax, title in zip(
        axes, ["Epistemic std [m]", "Aleatoric std [m]", "Held-out coverage"], strict=True
    ):
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.2)
    axes[0].set_xlabel("History frames")
    axes[1].set_xlabel("History frames")
    axes[2].set_xlabel("Ensemble members")
    fig.savefig(out / "uncertainty.png", dpi=160)
    plt.close(fig)
    print("EXPERIMENT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
