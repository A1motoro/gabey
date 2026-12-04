"""Aggregate Plan-3 3-run batch training & exp10 closed-loop results into one table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

RUN_SPECS = [
    ("run1_highd_fixed", "Run 1: highD-only (fixed disp, noise=0.3)"),
    ("run2_highd_sim_n03", "Run 2: highD+Sim (fixed disp, noise=0.3)"),
    ("run3_highd_sim_n00", "Run 3: highD+Sim (fixed disp, noise=0.0)"),
    ("run4_highd_sim_womd_n00", "Run 4: highD+Sim+WOMD (fixed disp, noise=0.0)"),
]


def _load_run_rows(
    batch_dir: Path, run_specs: list[tuple[str, str]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_rows = []
    eval_rows = []
    baseline_added = False

    for slug, label in run_specs:
        run_dir = batch_dir / slug
        ts_path = run_dir / "train_summary.json"
        stress_path = run_dir / "exp10" / "exp10_stress_summary.csv"
        canon_path = run_dir / "exp10" / "exp10_canonical.csv"
        if not ts_path.is_file() or not stress_path.is_file() or not canon_path.is_file():
            continue

        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        train_rows.append(
            {
                "run": slug,
                "label": label,
                "noise_prob": ts.get("noise_prob"),
                "val_ade_2s": ts.get("val_ade_2s"),
                "val_ade_4s": ts.get("val_ade_4s"),
                "val_nll": ts.get("val_nll"),
                "cov_1sigma_lat": ts.get("cov_1sigma_lat"),
                "synth_ade_2s": ts.get("synth_ade_2s"),
                "noisy_ade_2s": ts.get("noisy_ade_2s"),
                "eligible": ts.get("eligible"),
                "train_time_s": ts.get("train_time_s"),
                "size_mb": ts.get("size_mb"),
            }
        )

        df_s = pd.read_csv(stress_path)
        df_c = pd.read_csv(canon_path)

        def _extract_variant(run_tag: str, vname: str) -> dict:
            sub_s = df_s[df_s["variant"] == vname].set_index("family")
            sub_c = df_c[df_c["variant"] == vname].set_index("case")
            return {
                "run": run_tag,
                "variant": vname,
                "po_phantom_rate": float(
                    sub_s.loc["stress_partial_occlusion", "phantom_or_brake_rate"]
                ),
                "po_brake_steps": float(sub_s.loc["stress_partial_occlusion", "mean_brake_steps"]),
                "po_rear_col": float(sub_s.loc["stress_partial_occlusion", "rear_collision_rate"]),
                "oc_front_col": float(sub_s.loc["stress_occluded_cut_in", "front_collision_rate"]),
                "oc_safe_both": float(sub_s.loc["stress_occluded_cut_in", "safe_both_rate"]),
                "lb_front_col": float(sub_s.loc["stress_noisy_lead_brake", "front_collision_rate"]),
                "lb_safe_both": float(sub_s.loc["stress_noisy_lead_brake", "safe_both_rate"]),
                "canon_cutin_col": bool(sub_c.loc["cut_in", "front_collision"]),
                "canon_po_rear_col": bool(
                    sub_c.loc["adjacent_partial_occlusion", "rear_collision"]
                ),
                "canon_waymo_safe": bool(sub_c.loc["waymo_dangerous", "safe_both"]),
            }

        if not baseline_added:
            for base_v in ("cv", "nn_clean", "nn_clean_ua"):
                if base_v in set(df_s["variant"]):
                    eval_rows.append(_extract_variant("baseline", base_v))
            baseline_added = True

        for v in ("nn_lidar", "nn_lidar_ua05", "nn_lidar_ua10"):
            if v in set(df_s["variant"]):
                eval_rows.append(_extract_variant(slug, v))

    return pd.DataFrame(train_rows), pd.DataFrame(eval_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--run", metavar="SLUG", help="Summarize one run directory by name.")
    args = parser.parse_args()

    run_specs = [(args.run, args.run)] if args.run else RUN_SPECS
    df_train, df_eval = _load_run_rows(args.batch_dir, run_specs)
    if args.run and df_train.empty:
        parser.error(f"Missing training or exp10 reports for {args.batch_dir / args.run}")
    df_train.to_csv(args.batch_dir / "comparison_train.csv", index=False)
    df_eval.to_csv(args.batch_dir / "comparison_closed_loop.csv", index=False)

    md_lines = [
        "# Plan 3 Batch Training & Closed-Loop Comparison",
        "",
        "## 1. Open-Loop Training & Gate Summary",
        "",
        "```text",
        df_train.to_string(index=False) if not df_train.empty else "(no runs found)",
        "```",
        "",
        "## 2. Closed-Loop exp10 Summary (Lower phantom/col, Higher safe_both)",
        "",
        "```text",
        df_eval.to_string(index=False) if not df_eval.empty else "(no eval rows found)",
        "```",
    ]
    md_text = "\n".join(md_lines) + "\n"
    (args.batch_dir / "comparison_summary.md").write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
