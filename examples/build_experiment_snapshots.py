"""Bundle measured artifacts after running the catalog's experiment commands."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pbs.demo.portal import SNAPSHOTS, collect_artifacts  # noqa: E402
from pbs.demo.portal_catalog import EXPERIMENTS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-outputs",
        type=Path,
        required=True,
        help="directory containing the figures/ and logs/ produced by the experiments",
    )
    args = parser.parse_args()
    artifacts = {
        experiment.id: collect_artifacts(experiment, args.from_outputs)
        for experiment in EXPERIMENTS.values()
        if experiment.script
    }
    missing = [id_ for id_, files in artifacts.items() if not files]
    if missing:
        parser.error(f"Artifacts missing: {', '.join(missing)}")
    if not {"replays.json", "live_grid.json"}.issubset(artifacts["exp06"]):
        parser.error("exp06 quick replay or live grid is missing")
    metadata = {
        "baseline_revision": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commands": {id_: EXPERIMENTS[id_].public()["command"] for id_ in artifacts},
    }
    pending = SNAPSHOTS.with_suffix(".tmp")
    try:
        with ZipFile(pending, "w", ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", json.dumps(metadata, indent=2))
            for experiment_id, files in artifacts.items():
                for name, source in files.items():
                    archive.write(source, f"{experiment_id}/{name}")
        pending.replace(SNAPSHOTS)
    finally:
        pending.unlink(missing_ok=True)
    print(f"{len(artifacts)} snapshots: {SNAPSHOTS}")


if __name__ == "__main__":
    main()
