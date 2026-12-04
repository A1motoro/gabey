"""Closed-loop evaluation for Plan-3 LiDAR-robust NeuralPredictor (exp10).

Compares CV, clean NN (waymo_nn_lane.npz), and LiDAR-robust NN (waymo_nn_lidar.npz)
across κ ∈ {0.0, 0.5, 1.0} under ``PerceptionPipeline`` + ``StagedBrakingPolicy``
and bidirectional rear-end safety (``pbs.eval.rear_end.simulate_following_vehicle``):

1. Suite A — Canonical exp08 held-out cases:
   cut_in, occluded_cut_in, adjacent_partial_occlusion, noisy lead_brake, frozen Waymo.
2. Suite B — Held-out multi-seed LiDAR stress grid (seeds >= 10000, disjoint from training):
   - adjacent_partial_occlusion (benign straight cars) -> phantom-brake & rear-end rate
   - occluded_cut_in (dangerous cut-ins) -> front collision & bidirectional safe rate
   - noisy_lead_brake (dangerous braking) -> front collision & bidirectional safe rate
"""

from __future__ import annotations

# Direct-script execution needs ROOT/src and ROOT/experiments on sys.path.
# ruff: noqa: E402

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np
import pandas as pd

import generate_lidar_dataset as gld
from pbs.data.perception_scenarios import adjacent_partial_occlusion, occluded_cut_in
from pbs.data.scenarios import make_scenario
from pbs.data.womd import load_clip
from pbs.eval.rear_end import FollowerConfig, simulate_following_vehicle
from pbs.perception import Lidar2DSensor, PerceptionPipeline
from pbs.prediction import ConstantVelocityPredictor, EnsemblePredictor, NeuralPredictor
from pbs.risk.assessors import PredictiveAssessor
from pbs.sim.policy import StagedBrakingPolicy, is_braking_action
from pbs.sim.simulator import run_sim

DEFAULT_LIDAR_WEIGHTS = ROOT / "src/pbs/prediction/weights/waymo_nn_lidar.npz"
DEFAULT_OUT_DIR = ROOT / "outputs/logs/lidar_robust_nn"
DEFAULT_FOLLOWER = FollowerConfig(init_rear_gap=9.5, reaction_time=1.1)


def _make_variants(
    lidar_weights: Path, ensemble_weights: Path | None = None
) -> dict[str, PredictiveAssessor]:
    if not lidar_weights.is_file():
        raise FileNotFoundError(
            f"LiDAR-robust weights not found: {lidar_weights}. "
            "Run `python experiments/train_lidar_neural.py` first."
        )
    variants = {
        "cv": PredictiveAssessor(ConstantVelocityPredictor(), name="cv"),
        "nn_clean": PredictiveAssessor(
            NeuralPredictor(use_lane=True, name="nn_clean"),
            uncertainty_scale=0.0,
            name="nn_clean",
        ),
        "nn_clean_ua": PredictiveAssessor(
            NeuralPredictor(use_lane=True, name="nn_clean_ua"),
            uncertainty_scale=1.0,
            name="nn_clean_ua",
        ),
        "nn_lidar": PredictiveAssessor(
            NeuralPredictor(weights_path=lidar_weights, use_lane=True, name="nn_lidar"),
            uncertainty_scale=0.0,
            name="nn_lidar",
        ),
        "nn_lidar_ua05": PredictiveAssessor(
            NeuralPredictor(weights_path=lidar_weights, use_lane=True, name="nn_lidar_ua05"),
            uncertainty_scale=0.5,
            name="nn_lidar_ua05",
        ),
        "nn_lidar_ua10": PredictiveAssessor(
            NeuralPredictor(weights_path=lidar_weights, use_lane=True, name="nn_lidar_ua10"),
            uncertainty_scale=1.0,
            name="nn_lidar_ua10",
        ),
    }
    if ensemble_weights is not None:
        if not ensemble_weights.is_file():
            raise FileNotFoundError(f"Merged ensemble weights not found: {ensemble_weights}")
        for scale, name in ((0.0, "merged_k00"), (1.0, "merged_k10")):
            variants[name] = PredictiveAssessor(
                EnsemblePredictor(ensemble_weights, use_lane=True, name=name),
                uncertainty_scale=scale,
                name=name,
            )
    return variants


def _eval_one_run(
    sc,
    assessor: PredictiveAssessor,
    *,
    duration: float,
    horizon: int,
    sensor_seed: int,
    num_beams: int = 720,
    range_noise: float = 0.02,
    cluster_distance: float = 0.8,
) -> dict:
    pipe = PerceptionPipeline(
        sensor=Lidar2DSensor(
            n_beams=num_beams, range_noise_std=range_noise, seed=sensor_seed
        ),
        cluster_distance=cluster_distance,
    )
    policy = StagedBrakingPolicy()
    log = run_sim(
        sc,
        assessor,
        policy,
        duration=duration,
        horizon=horizon,
        perception_model=pipe,
    )
    rear = simulate_following_vehicle(log, DEFAULT_FOLLOWER)
    exec_n = log.executed_steps if log.executed_steps is not None else len(log.action)
    brake_idx = [i for i, a in enumerate(log.action[:exec_n]) if is_braking_action(a)]
    return {
        "front_collision": bool(log.collision),
        "rear_collision": bool(rear.rear_collision),
        "safe_both": bool(rear.safe_both),
        "any_brake": bool(len(brake_idx) > 0),
        "brake_steps": int(len(brake_idx)),
        "first_brake_t": float(log.t[brake_idx[0]]) if brake_idx else None,
        "min_dist": round(float(log.min_dist), 4),
        "min_rear_gap": round(float(rear.min_bumper_gap), 4),
        "ego_peak_decel": round(float(rear.ego_peak_decel), 3),
    }


def _canonical_cases() -> list[tuple[str, object, float, int]]:
    return [
        ("cut_in", make_scenario("cut_in", gap_d=14, rel_v=4, duration=8.0), 8.0, 40),
        ("occluded_cut_in", occluded_cut_in(duration=8.0), 8.0, 40),
        ("adjacent_partial_occlusion", adjacent_partial_occlusion(duration=8.0), 8.0, 40),
        (
            "noisy_lead_brake",
            make_scenario("lead_brake", init_gap=25, rel_v=4, decel=6, t_brake=1, duration=6.0),
            6.0,
            40,
        ),
        (
            "waymo_dangerous",
            load_clip(ROOT / "tests/fixtures/cases/womd_dangerous_6e86a639df5d4fa1_track1782.npz"),
            6.0,
            30,
        ),
    ]


def _stress_suite(
    n_per_family: int, base_seed: int = 10000
) -> list[tuple[str, str, object, float, int]]:
    """Held-out parameterized LiDAR stress scenarios (strictly disjoint from training seeds)."""
    if base_seed < 0 or base_seed + 3000 + n_per_family > gld.RESERVED_EVAL_SEED_MAX:
        raise ValueError(
            f"Stress seeds must stay within [0, {gld.RESERVED_EVAL_SEED_MAX}) "
            "to remain strictly disjoint from training seeds"
        )
    cases = []
    for i in range(n_per_family):
        rng_p = np.random.default_rng(base_seed + 1000 + i)
        sc_p = gld._make_lidar_partial_occlusion_straight(rng_p)
        cases.append(("stress_partial_occlusion", f"po_{i:03d}", sc_p, 7.5, base_seed + 1000 + i))

        rng_o = np.random.default_rng(base_seed + 2000 + i)
        sc_o = gld._make_lidar_occluded_cut_in(rng_o)
        cases.append(("stress_occluded_cut_in", f"oc_{i:03d}", sc_o, 7.5, base_seed + 2000 + i))

        rng_b = np.random.default_rng(base_seed + 3000 + i)
        sc_b = gld._make_lidar_lead_brake(rng_b)
        cases.append(("stress_noisy_lead_brake", f"lb_{i:03d}", sc_b, 7.5, base_seed + 3000 + i))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lidar-weights", type=Path, default=DEFAULT_LIDAR_WEIGHTS)
    parser.add_argument(
        "--ensemble-weights",
        type=Path,
        default=None,
        help="Optional merged ensemble; adds merged_k00 and merged_k10 variants",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--n-stress", type=int, default=20, help="Held-out scenarios per stress family"
    )
    parser.add_argument(
        "--quick", action="store_true", help="Fast smoke run (6 scenarios per family)"
    )
    parser.add_argument("--range-noise", type=float, default=0.02)
    parser.add_argument("--beams", type=int, default=720)
    args = parser.parse_args()

    n_stress = 6 if args.quick else args.n_stress
    variants = _make_variants(args.lidar_weights, args.ensemble_weights)

    # Suite A: canonical cases
    canon_rows = []
    for case_name, sc, dur, hor in _canonical_cases():
        for vname, assessor in variants.items():
            res = _eval_one_run(
                sc,
                assessor,
                duration=dur,
                horizon=hor,
                sensor_seed=7,
                num_beams=args.beams,
                range_noise=args.range_noise,
            )
            canon_rows.append({"case": case_name, "variant": vname, **res})

    # Suite B: held-out stress grid
    stress_rows = []
    for family, cid, sc, dur, sseed in _stress_suite(n_stress):
        for vname, assessor in variants.items():
            res = _eval_one_run(
                sc,
                assessor,
                duration=dur,
                horizon=40,
                sensor_seed=sseed,
                num_beams=args.beams,
                range_noise=args.range_noise,
            )
            stress_rows.append({"family": family, "case_id": cid, "variant": vname, **res})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_canon = pd.DataFrame(canon_rows)
    df_stress = pd.DataFrame(stress_rows)
    df_canon.to_csv(args.out_dir / "exp10_canonical.csv", index=False)
    df_stress.to_csv(args.out_dir / "exp10_stress_raw.csv", index=False)

    agg = (
        df_stress.groupby(["family", "variant"], as_index=False)
        .agg(
            n=("case_id", "count"),
            phantom_or_brake_rate=("any_brake", "mean"),
            front_collision_rate=("front_collision", "mean"),
            rear_collision_rate=("rear_collision", "mean"),
            safe_both_rate=("safe_both", "mean"),
            mean_brake_steps=("brake_steps", "mean"),
        )
        .round(4)
    )
    agg.to_csv(args.out_dir / "exp10_stress_summary.csv", index=False)

    summary = {
        "lidar_weights": str(args.lidar_weights),
        "n_stress_per_family": n_stress,
        "beams": args.beams,
        "range_noise": args.range_noise,
        "stress_summary": agg.to_dict(orient="records"),
    }
    (args.out_dir / "exp10_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=== Canonical exp08 Cases ===")
    cols = ["case", "variant", "front_collision", "rear_collision", "any_brake", "first_brake_t"]
    print(df_canon[cols].to_string(index=False))
    print("\n=== Held-Out LiDAR Stress Grid ===")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
