"""Evaluate every completed scaling seed under identical fixed-policy conditions."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scaling-dir", type=Path, required=True)
    parser.add_argument("--val-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--boundary", choices=("none", "quick", "full"), default="quick")
    args = parser.parse_args()
    manifest = json.loads((args.scaling_dir / "manifest.json").read_text(encoding="utf-8"))
    if any(run["status"] != "complete" for run in manifest["runs"]):
        parser.error("All scaling training runs must complete before this evaluation")
    if args.output_dir.exists() or args.jobs < 1:
        parser.error("Choose a new output directory and positive jobs")
    args.output_dir.mkdir(parents=True)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"

    def evaluate_run(run):
        output = args.output_dir / f"n{run['n']}_seed{run['seed']}"
        model = "traj" if manifest["models"] == "traj" else "lane"
        weights = Path(run["directory"]) / "weights" / f"waymo_nn_{model}.npz"
        command = [
            sys.executable,
            str(ROOT / "experiments/evaluate_waymo_weights.py"),
            "--weights",
            str(weights),
            "--val-npz",
            str(args.val_npz),
            "--model",
            model,
            "--uncertainty-scales",
            "0",
            "1",
            "--boundary",
            args.boundary,
            "--output-dir",
            str(output),
        ]
        with (args.output_dir / f"n{run['n']}_seed{run['seed']}.log").open(
            "w", encoding="utf-8"
        ) as log:
            subprocess.run(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        print(f"[EVAL_DONE] n={run['n']} seed={run['seed']}", flush=True)
        return run, json.loads((output / "summary.json").read_text(encoding="utf-8"))

    completed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(evaluate_run, run) for run in manifest["runs"]]
        for future in as_completed(futures):
            completed.append(future.result())
    import pandas as pd

    rows = []
    for run, summary in completed:
        for row in summary["closed_loop"]:
            if row["model"].startswith("nn_real_u"):
                rows.append(
                    dict(
                        row,
                        n_train=run["n"],
                        seed=run["seed"],
                        uncertainty_scale=float(row["model"].split("_u")[-1]),
                    )
                )
    frame = pd.DataFrame(rows).sort_values(["n_train", "seed", "cohort", "uncertainty_scale"])
    frame.to_csv(args.output_dir / "closed_loop_all_seeds.csv", index=False)
    aggregate = frame.groupby(["cohort", "uncertainty_scale", "n_train"])[
        ["collision_rate", "false_brake_rate_on_benign"]
    ].agg(["mean", "std", "count"])
    aggregate.to_csv(args.output_dir / "closed_loop_scaling_summary.csv")
    (args.output_dir / "manifest.json").write_text(
        json.dumps(
            dict(
                training_source=str(args.scaling_dir.resolve()),
                validation=str(args.val_npz.resolve()),
                boundary=args.boundary,
                uncertainty_scales=[0, 1],
                runs=len(completed),
                scope=(
                    "Controlled fixed-policy scenarios; seed variation is not "
                    "natural-traffic accident-rate uncertainty"
                ),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
