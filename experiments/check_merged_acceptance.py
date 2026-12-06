"""Check the Plan 3 delivery gates against open-loop and exp10 reports."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

WAYMO_ADE4_LIMIT = 1.1758 * 1.05
STRESS_FAMILIES = (
    "stress_partial_occlusion",
    "stress_occluded_cut_in",
    "stress_noisy_lead_brake",
)
STRESS_COUNT = 20
VARIANTS = {"merged_k00": ("total", 0.0), "merged_k10": ("epistemic", 1.0)}
HANDOFF_MANIFEST = (
    Path(__file__).resolve().parents[1] / "artifacts/plan3_team_handoff/manifest.json"
)


def check(open_loop: dict, closed_loop: dict) -> dict:
    sha = open_loop.get("weights_sha256")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError("Open-loop report must identify its weights by SHA256")
    if closed_loop.get("weights_sha256") != sha:
        raise ValueError("Open-loop and closed-loop reports must refer to the same weights")
    manifest = json.loads(HANDOFF_MANIFEST.read_text(encoding="utf8"))
    for split, expected in (
        ("waymo", manifest["files"]["waymo_val"]),
        ("lidar", manifest["lidar_from_github"]["val"]),
    ):
        if (open_loop[split]["n"], open_loop[split]["validation_sha256"]) != (
            expected["windows"],
            expected["sha256"],
        ):
            raise ValueError(f"Open-loop report must use the fixed {split} validation set")
    if (closed_loop["n_stress_per_family"], closed_loop["beams"], closed_loop["range_noise"]) != (
        STRESS_COUNT,
        720,
        0.02,
    ):
        raise ValueError("Expected the full exp10 stress grid with the standard sensor settings")

    ade = open_loop["waymo"]["ade_4s"]
    gaps = [open_loop[split]["identity_gap"] for split in ("waymo", "lidar")]
    gates = {
        "ten_members": open_loop["member_count"] == 10,
        "waymo_ade4": math.isfinite(ade) and 0 <= ade <= WAYMO_ADE4_LIMIT,
        "variance_identity": all(math.isfinite(gap) and 0 <= gap <= 1e-6 for gap in gaps),
    }
    closed_results = {}
    for variant, (component, scale) in VARIANTS.items():
        expected = {"component": component, "scale": scale}
        if closed_loop["merged_uncertainty"].get(variant) != expected:
            raise ValueError(f"Unexpected exp10 uncertainty configuration for {variant}")
        rows = [row for row in closed_loop["stress_summary"] if row["variant"] == variant]
        by_family = {row["family"]: row for row in rows}
        if (
            len(rows) != len(STRESS_FAMILIES)
            or set(by_family) != set(STRESS_FAMILIES)
            or any(row["n"] != STRESS_COUNT for row in rows)
        ):
            raise ValueError(f"Incomplete or duplicate exp10 stress rows for {variant}")
        phantom = by_family["stress_partial_occlusion"]["phantom_or_brake_rate"]
        collisions = {
            family: by_family[family]["front_collision_rate"] for family in STRESS_FAMILIES
        }
        gates[f"{variant}_phantom_braking"] = math.isfinite(phantom) and 0 <= phantom <= 0.55
        gates[f"{variant}_front_collision"] = all(rate == 0 for rate in collisions.values())
        closed_results[variant] = {
            "phantom_brake_rate": phantom,
            "front_collision_rates": collisions,
        }
    return {
        "weights_sha256": sha,
        "waymo_ade_4s": ade,
        "waymo_ade_4s_limit": WAYMO_ADE4_LIMIT,
        "maximum_identity_gap": max(gaps),
        "closed_loop": closed_results,
        "gates": gates,
        "accepted": all(gates.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open-loop", type=Path, required=True)
    parser.add_argument("--closed-loop", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = check(
            json.loads(args.open_loop.read_text(encoding="utf8")),
            json.loads(args.closed_loop.read_text(encoding="utf8")),
        )
        result = json.dumps(report, indent=2, allow_nan=False)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Invalid acceptance inputs: {exc}\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(result + "\n", encoding="utf8")
    print(result)
    if not report["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
