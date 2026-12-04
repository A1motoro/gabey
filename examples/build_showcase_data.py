"""Collect the recorded baseline results the showcase draws into src/pbs/demo/showcase_data.json.

The showcase slides do not run the 252-case grid or the threshold sweeps live; they read this file.
Run the full experiments first (no --quick), then:

    python examples/build_showcase_data.py --logs outputs/logs

Inputs: exp02.csv / exp02_summary.json (threshold sweep), exp03.csv (failure boundary),
exp05.csv / exp05_summary.json (lead time), cut-in-demo/comparison.csv (exp06 grid).
The CV look-ahead curve is recomputed from the recorded Waymo cut-in fixtures.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pbs.demo.model import forecast_scenes, open_loop_forecasts  # noqa: E402

OUT = ROOT / "src/pbs/demo/showcase_data.json"


def _num(value):
    value = float(value)
    return int(value) if value.is_integer() else round(value, 3)


def exp06(logs: Path) -> dict:
    frame = pd.read_csv(logs / "cut-in-demo/comparison.csv")
    axes = {
        key: sorted(_num(v) for v in frame[key].unique())
        for key in ("gap_d", "rel_v", "cut_in_t", "lc_T")
    }
    rows = [
        [_num(r.gap_d), _num(r.rel_v), _num(r.cut_in_t), _num(r.lc_T), r.category]
        for r in frame.itertuples()
    ]
    return {"axes": axes, "rows": rows, "counts": frame["category"].value_counts().to_dict()}


def exp02(logs: Path) -> dict:
    summary = json.loads((logs / "exp02_summary.json").read_text())
    keep = ("system", "threshold", "collision_rate", "false_brake_rate")
    return {
        "n_scenarios": summary["n_scenarios"],
        "n_dangerous": summary["n_dangerous_scenarios"],
        "n_benign": summary["n_benign_scenarios"],
        "tradeoff": [{k: row[k] for k in keep} for row in summary["tradeoff"]],
    }


def _outcome(row) -> str:
    if row.label == "benign":
        return "benign"
    if row.collision:
        return "late" if row.label == "late_contact" else "collision"
    return "avoided"


def exp03(logs: Path) -> dict:
    frame = pd.read_csv(logs / "exp03.csv")
    systems = list(dict.fromkeys(frame["system"]))
    thresholds = sorted(_num(v) for v in frame["threshold"].unique())
    cells = {}
    for (system, threshold), group in frame.groupby(["system", "threshold"], sort=False):
        cells[f"{system}|{_num(threshold)}"] = [
            [_num(r.gap_d), _num(r.rel_v), _outcome(r)] for r in group.itertuples()
        ]
    axes = {key: sorted(_num(v) for v in frame[key].unique()) for key in ("gap_d", "rel_v")}
    return {"systems": systems, "thresholds": thresholds, "axes": axes, "cells": cells}


def exp05(logs: Path) -> dict:
    summary = json.loads((logs / "exp05_summary.json").read_text())
    frame = pd.read_csv(logs / "exp05.csv")
    onset = frame.pivot_table(
        index="scenario_id", columns="system", values="brake_onset_t", aggfunc="first"
    )
    systems = [s for s in ("cv", "ctrv") if s in onset.columns]
    lead = {}
    for system in systems:
        both = onset[["reactive", system]].dropna()
        lead[system] = [round(float(v), 2) for v in (both["reactive"] - both[system])]
    return {
        "threshold_s": summary["threshold_s"],
        "systems": systems,
        "lead": lead,
        "median_when_earlier": summary["median_lead_time_when_predictive_is_earlier_s"],
        "counts": summary["counts"],
    }


def cv_horizon() -> dict:
    scenes = [key for key in forecast_scenes() if key.startswith("waymo:")]
    errors: dict[str, list[list[float]]] = {}
    windows = 0
    for scene in scenes:
        data = open_loop_forecasts(scene)
        for agent in data["agents"]:
            for step in agent["steps"]:
                if len(step["truth"]) < 30:
                    continue
                windows += 1
                for name, model in step["models"].items():
                    errors.setdefault(name, []).append(model["errors"][:30])
    models = {}
    for name, rows in errors.items():
        array = np.asarray(rows)
        models[name] = {
            "mean": array.mean(axis=0).round(3).tolist(),
            "p90": np.percentile(array, 90, axis=0).round(3).tolist(),
        }
    return {
        "clips": len(scenes),
        "windows": windows,
        "lookahead": [round((k + 1) / 10, 1) for k in range(30)],
        "models": models,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logs", type=Path, default=ROOT / "outputs/logs")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    payload = {
        "source": "full (non-quick) experiment runs",
        "exp02": exp02(args.logs),
        "exp03": exp03(args.logs),
        "exp05": exp05(args.logs),
        "exp06": exp06(args.logs),
        "cv_horizon": cv_horizon(),
    }
    args.out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
