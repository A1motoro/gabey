"""Trained-model evidence and open-loop forecasts for the presentation slides.

Nothing here trains a model. The model card reads checkpoint metadata and the recorded
1M-window Waymo study in ``artifacts/waymo_scaling_million``; forecasts run the shipped
NumPy checkpoints on the frozen Waymo fixtures and on the synthetic cut-in.
"""

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from pbs.data.scenarios import make_scenario
from pbs.data.womd import load_clip
from pbs.prediction.constant import ConstantVelocityPredictor
from pbs.prediction.ensemble import EnsemblePredictor
from pbs.prediction.neural import DEFAULT_LANE_WEIGHTS, DEFAULT_TRAJ_WEIGHTS, NeuralPredictor
from pbs.utils import history_until, path_point

ROOT = Path(__file__).resolve().parents[3]
WAYMO_DIR = ROOT / "artifacts" / "waymo_scaling_million"
WAYMO_WEIGHTS = WAYMO_DIR / "weights" / "waymo_nn_lane_n1000000_seed44.npz"
FIXTURES = ROOT / "tests" / "fixtures"
# Plan 3 final predictor: the same network trained on LiDAR tracks (highD + simulator + WOMD).
LIDAR_WEIGHTS = Path(DEFAULT_LANE_WEIGHTS).with_name("waymo_nn_lidar.npz")
LIDAR_SUMMARY = ROOT / "docs" / "plan3_lidar_nn_summary.json"
# Plan 3 final, accepted ten-member ensemble trained on Waymo and LiDAR windows together (PR #32).
ENSEMBLE_WEIGHTS = Path(DEFAULT_LANE_WEIGHTS).with_name("plan3_merged_ensemble_h256.npz")
ENSEMBLE_EVIDENCE = ROOT / "artifacts" / "plan3_merged_validation"
HORIZON = 30  # The same 3 s horizon as the closed-loop braking decisions.

# Reference values on the same frozen validation set, from docs/waymo_scaling_million_results.md.
VALIDATION_BASELINES = {"cv_ade_4s": 2.5104, "synthetic_nn_ade_4s": 1.9117}
CV_CLOSED_LOOP = {"boundary_collisions": [5, 25], "primary_benign_false_brakes": [0, 10]}
EVIDENCE = (
    "scaling_runs.csv",
    "closed_loop_all_seeds.csv",
    "provenance.json",
    "selected_model.json",
)


def waymo_weights() -> Path | None:
    return WAYMO_WEIGHTS if WAYMO_WEIGHTS.is_file() else None


def lidar_weights() -> Path | None:
    return LIDAR_WEIGHTS if LIDAR_WEIGHTS.is_file() else None


def ensemble_weights() -> Path | None:
    return ENSEMBLE_WEIGHTS if ENSEMBLE_WEIGHTS.is_file() else None


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _ensemble_card() -> dict | None:
    """Recorded acceptance evidence for the merged ensemble; None if it is not checked in."""
    base = ENSEMBLE_EVIDENCE
    final = _read_json(base / "open_loop.json")
    if final is None:
        return None
    rounds = [
        ("50/50", _read_json(base / "baseline" / "open_loop.json")),
        ("60/40", _read_json(base / "waymo60" / "open_loop.json")),
        ("75/25", final),
    ]
    stress = []
    summary = base / "exp10" / "exp10_stress_summary.csv"
    if summary.is_file():
        with summary.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                stress.append(
                    {k: (row[k] if k in ("family", "variant") else float(row[k])) for k in row}
                )
    return {
        "open_loop": final,
        "rounds": [
            {
                "label": label,
                "waymo_ade_2s": r["waymo"]["ade_2s"],
                "waymo_ade_4s": r["waymo"]["ade_4s"],
                "waymo_nll": r["waymo"]["nll"],
                "lidar_ade_2s": r["lidar"]["ade_2s"],
                "lidar_ade_4s": r["lidar"]["ade_4s"],
            }
            for label, r in rounds
            if r is not None
        ],
        "acceptance": _read_json(base / "acceptance.json"),
        "training": _read_json(base / "training_config.json"),
        "dataset": _read_json(base / "dataset_manifest.json"),
        "stress": stress,
    }


def forecast_models():
    """Model key -> factory. The 1M Waymo checkpoint is offered only when it exists."""
    models = {
        "cv": ConstantVelocityPredictor,
        "nn": lambda: NeuralPredictor(use_lane=True),
    }
    path = waymo_weights()
    if path is not None:
        models["nn_waymo"] = lambda: NeuralPredictor(
            weights_path=path, use_lane=True, name="nn_waymo"
        )
    ensemble = ensemble_weights()
    if ensemble is not None:
        models["ensemble"] = lambda: EnsemblePredictor(ensemble, use_lane=True, name="ensemble")
    lidar = lidar_weights()
    if lidar is not None:
        models["nn_lidar"] = lambda: NeuralPredictor(
            weights_path=lidar, use_lane=True, name="nn_lidar"
        )
    return models


def _metadata(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as raw:
        meta = json.loads(str(raw["metadata_json"])) if "metadata_json" in raw.files else {}
        return {
            **meta,
            "file": path.name,
            "input_dim": int(raw["in_w"].shape[1]),
            "hidden_dim": int(raw["in_w"].shape[0]),
            "horizon": int(raw["horizon"]),
            "history_steps": int(raw["history_steps"]),
        }


def _aggregate(rows, key, fields):
    groups = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row)
    out = []
    for group_key, members in sorted(groups.items()):
        entry = {"key": group_key, "seeds": len(members)}
        for name in fields:
            values = np.array([float(m[name]) for m in members])
            entry[name] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
        out.append(entry)
    return out


@lru_cache(maxsize=1)
def model_card() -> dict:
    card = {
        "checkpoints": {
            "nn_traj": _metadata(DEFAULT_TRAJ_WEIGHTS),
            "nn": _metadata(DEFAULT_LANE_WEIGHTS),
        },
        "baselines": VALIDATION_BASELINES,
        "cv_closed_loop": CV_CLOSED_LOOP,
        "waymo": None,
        "lidar": None,
        "ensemble": None,
    }
    if ensemble_weights() is not None:
        card["ensemble"] = _ensemble_card()
    if lidar_weights() is not None:
        card["checkpoints"]["nn_lidar"] = _metadata(LIDAR_WEIGHTS)
        if LIDAR_SUMMARY.is_file():
            card["lidar"] = json.loads(LIDAR_SUMMARY.read_text(encoding="utf-8"))
    if waymo_weights() is None:
        return card
    card["checkpoints"]["nn_waymo"] = _metadata(WAYMO_WEIGHTS)
    if not all((WAYMO_DIR / name).is_file() for name in EVIDENCE):
        return card  # Weights without the recorded study: offer the model, skip the charts.
    with open(WAYMO_DIR / "scaling_runs.csv", newline="", encoding="utf-8") as handle:
        runs = list(csv.DictReader(handle))
    with open(WAYMO_DIR / "closed_loop_all_seeds.csv", newline="", encoding="utf-8") as handle:
        loops = list(csv.DictReader(handle))
    provenance = json.loads((WAYMO_DIR / "provenance.json").read_text(encoding="utf-8"))
    selected = json.loads((WAYMO_DIR / "selected_model.json").read_text(encoding="utf-8"))
    scaling = _aggregate(
        runs,
        lambda r: int(r["n_train"]),
        ["val_ade_4s", "val_fde_4s", "val_nll", "cov_1sigma_lat", "mlp_latency_ms"],
    )
    for entry in scaling:
        entry["n_train"] = entry.pop("key")
        subset = next((s for s in provenance["subsets"] if s["n"] == entry["n_train"]), {})
        entry["scene_count"] = subset.get("scene_count")
    closed = _aggregate(
        loops,
        lambda r: (r["cohort"], float(r["uncertainty_scale"]), int(r["n_train"])),
        ["collision_rate", "false_brake_rate_on_benign"],
    )
    for entry in closed:
        cohort, scale, n_train = entry.pop("key")
        sample = next(r for r in loops if r["cohort"] == cohort)
        entry.update(
            cohort=cohort,
            uncertainty_scale=scale,
            n_train=n_train,
            scenarios=int(sample["scenarios"]),
            benign_scenarios=int(sample["benign_scenarios"]),
        )
    card["waymo"] = {
        "dataset": provenance["dataset"],
        "training_pool_windows": provenance["training_pool_windows"],
        "processed_shards": provenance["processed_shards"],
        "processed_gb": round(provenance["processed_raw_bytes"] / 1e9, 2),
        "validation_windows": provenance["validation_windows"],
        "validation_scenes": provenance["validation_scenes"],
        "protocol": provenance["protocol"],
        "selected": selected,
        "scaling": scaling,
        "closed_loop": closed,
    }
    return card


def _fixture_entries():
    entries = []
    for manifest in ("womd_cases_manifest.json", "womd_manifest.json"):
        path = FIXTURES / manifest
        if not path.is_file():
            continue
        for item in json.loads(path.read_text(encoding="utf-8"))["selected"]:
            if item.get("group") == "cut_in":
                entries.append(item)
    return entries


@lru_cache(maxsize=1)
def forecast_scenes() -> dict:
    """Scene key -> label. Waymo cut-ins come from the frozen fixtures used by exp07."""
    scenes = {"synthetic": "Synthetic cut-in · 20 m gap · 5 m/s"}
    for item in _fixture_entries():
        role = item.get("case_role")
        name = {
            "dangerous": "Waymo · hazardous cut-in",
            "false_brake": "Waymo · false-braking case",
        }.get(role, f"Waymo cut-in · {item['gap_d']:.0f} m gap")
        scenes["waymo:" + item["clip"]] = name
    return scenes


def _schematic_lanes(scenario, duration):
    width = scenario.lane_width
    first = last = 0
    for agent in scenario.agents:
        offsets = agent.y[(agent.t >= 0) & (agent.t <= duration)]
        if offsets.size:
            indices = np.floor(offsets / width + 0.5).astype(int)
            first, last = min(first, int(indices.min())), max(last, int(indices.max()))
    return [((i - 0.5) * width) for i in range(first, last + 2)]


def load_forecast_scene(scene_id: str):
    if scene_id == "synthetic":
        scenario = make_scenario(
            "cut_in", gap_d=20.0, rel_v=5.0, cut_in_t=0.5, lc_T=3.0, duration=10.0, v_ego=15.0
        )
        return scenario, 10.0, {"kind": "synthetic", "label": "Synthetic cut-in"}
    clip = scene_id.removeprefix("waymo:")
    item = next(
        (e for e in _fixture_entries() if e["clip"] == clip and scene_id.startswith("waymo:")), None
    )
    if item is None:
        raise ValueError(f"Unknown forecast scene: {scene_id}")
    scenario = load_clip(FIXTURES / item["filename"])
    return (
        scenario,
        float(scenario.params["duration"]),
        {
            "kind": "waymo",
            "label": forecast_scenes()[scene_id],
            "clip": clip,
            "source": scenario.params.get("source"),
        },
    )


def open_loop_forecasts(scene_id: str, *, horizon: int = HORIZON) -> dict:
    """Run every forecaster on the recorded agent at each 0.1 s step.

    Open loop: forecasts depend only on agent history, so ego braking cannot change them.
    Errors use the truth samples that exist inside the horizon.
    """
    scenario, duration, source = load_forecast_scene(scene_id)
    dt = scenario.dt
    predictors = {}
    for name, factory in forecast_models().items():
        predictors[name] = factory()
        predictors[name].bind(scenario)
    agents = []
    for agent in scenario.agents:
        steps = []
        first = max(0.0, float(agent.t[0]) + dt)  # CV needs two observed samples.
        for t in np.round(np.arange(first, min(duration, agent.t[-1] - dt) + 1e-9, dt), 6):
            history = history_until(agent, float(t))
            future = t + dt * np.arange(1, horizon + 1)
            future = future[future <= agent.t[-1] + 1e-9]
            truth = np.column_stack(
                (np.interp(future, agent.t, agent.x), np.interp(future, agent.t, agent.y))
            )
            entry = {
                "t": float(t),
                "history": np.column_stack((history.x[-10:], history.y[-10:])).round(3).tolist(),
                "truth": truth.round(3).tolist(),
                "models": {},
            }
            for name, predictor in predictors.items():
                mean = np.asarray(predictor.predict(history, horizon, dt), dtype=float)
                std = getattr(predictor, "latest_std", None)
                epistemic = getattr(predictor, "latest_epistemic_std", None)
                errors = np.linalg.norm(mean[: len(truth)] - truth, axis=1)
                entry["models"][name] = {
                    "mean": mean.round(3).tolist(),
                    "std": None if std is None else np.asarray(std).round(3).tolist(),
                    **(
                        {"std_epistemic": np.asarray(epistemic).round(3).tolist()}
                        if epistemic is not None
                        else {}
                    ),
                    "errors": errors.round(3).tolist(),
                    "ade": float(errors.mean()) if len(errors) else None,
                }
            steps.append(entry)
        summary = {
            name: {
                "mean_ade": float(np.mean(ades))
                if (
                    ades := [
                        s["models"][name]["ade"]
                        for s in steps
                        if s["models"][name]["ade"] is not None
                    ]
                )
                else None,
            }
            for name in predictors
        }
        agents.append(
            {
                "agent_id": agent.agent_id,
                "t": agent.t.tolist(),
                "x": agent.x.tolist(),
                "y": agent.y.tolist(),
                "heading": agent.heading.tolist(),
                "steps": steps,
                "summary": summary,
            }
        )
    x0, y0, heading, v0 = scenario.ego_start
    times = np.round(np.arange(0, duration + 1e-9, dt), 6)
    ego = path_point(scenario.ego_path, v0 * times)
    return {
        "scene_id": scene_id,
        "source": source,
        "dt": dt,
        "horizon": horizon,
        "duration": duration,
        "models": list(predictors),
        "lane_width": scenario.lane_width,
        "lane_lines": _schematic_lanes(scenario, duration),
        "ego": {
            "t": times.tolist(),
            "x": ego[:, 0].tolist(),
            "y": ego[:, 1].tolist(),
            "heading": float(heading),
        },
        "agents": agents,
    }


@lru_cache(maxsize=1)
def fixture_summary() -> dict:
    """Mean 3 s ADE of every forecaster on each frozen Waymo cut-in fixture (not cherry-picked)."""
    clips = []
    for scene_id, label in forecast_scenes().items():
        if not scene_id.startswith("waymo:"):
            continue
        summary = open_loop_forecasts(scene_id)["agents"][0]["summary"]
        clips.append(
            {
                "scene_id": scene_id,
                "label": label,
                "ade": {name: value["mean_ade"] for name, value in summary.items()},
            }
        )
    models = list(forecast_models())
    mean = {m: float(np.mean([c["ade"][m] for c in clips])) for m in models} if clips else {}
    wins = {m: sum(min(c["ade"], key=c["ade"].get) == m for c in clips) for m in models}
    return {"clips": clips, "mean_ade": mean, "wins": wins, "horizon_s": HORIZON / 10}
