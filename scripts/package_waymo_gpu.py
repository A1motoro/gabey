"""Build a compact cloud-upload ZIP with code and extracted samples only."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/waymo_pilot")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/logs/waymo_gpu_bundle.zip")
    args = parser.parse_args()
    if not (args.data_dir / "manifest.json").is_file():
        parser.error("Extract the dataset before packaging")
    if args.output.exists():
        parser.error("Output ZIP already exists; choose a new name")
    files = [
        ROOT / "pyproject.toml",
        ROOT / "requirements.txt",
        ROOT / "docs/waymo_gpu_workflow.md",
        ROOT / "docs/waymo_scaling_million_results.md",
    ]
    files += sorted((ROOT / "src").rglob("*.py"))
    files += [ROOT / "src/pbs/data/womd.desc"]
    files += sorted((ROOT / "src/pbs/prediction/weights").glob("*.npz"))
    files += [
        ROOT / "experiments/train_waymo_neural.py",
        ROOT / "experiments/evaluate_waymo_weights.py",
    ]
    files += [ROOT / "scripts/extract_waymo_npz.py", ROOT / "scripts/run_waymo_scaling.py"]
    files += [ROOT / "scripts/run_gpu_python.ps1"]
    files += sorted((ROOT / "tests/fixtures").rglob("*.npz"))
    files += sorted((ROOT / "tests/fixtures").glob("*manifest.json"))
    # Completed experiment evidence stays separate from the repository baseline weights.
    evidence = [
        "outputs/logs/waymo_gpu_formal/weights/waymo_nn_lane.npz",
        "outputs/logs/waymo_gpu_formal/logs/summary.json",
        "outputs/logs/waymo_gpu_formal/logs/verification_summary.csv",
        "outputs/logs/waymo_gpu_formal_evaluation/summary.json",
        "outputs/logs/waymo_scaling_formal/scaling_summary.csv",
        "outputs/logs/waymo_scaling_formal/scaling_runs.csv",
        "outputs/logs/waymo_scaling_formal/scaling_curve.png",
    ]
    files += [ROOT / name for name in evidence if (ROOT / name).is_file()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, str(Path("gabey") / file.relative_to(ROOT)))
        for file in sorted(args.data_dir.rglob("*")):
            if file.is_file() and file.suffix in (".npz", ".json"):
                archive.write(
                    file, str(Path("gabey/data/waymo_pilot") / file.relative_to(args.data_dir))
                )
        archive.writestr(
            "gabey/run_pilot.sh",
            """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -c 'import sys; assert sys.version_info >= (3,10), "Python >=3.10 required"'
python -m pip install -e '.[womd]'
python - <<'PY'
import torch
assert torch.cuda.is_available(), "Compatible CUDA PyTorch required"
print(torch.__version__, torch.cuda.get_device_name())
PY
python experiments/train_waymo_neural.py \\
  --train-npz data/waymo_pilot/train --val-npz data/waymo_pilot/val \\
  --require-real-data --hidden-dims 256 --models lane --device cuda \\
  --epochs-warmup 3 --epochs-nll 5 \\
  --models-dir outputs/logs/cloud_pilot/models --log-dir outputs/logs/cloud_pilot/logs \\
  --fig-dir outputs/logs/cloud_pilot/figures --export-best-to outputs/logs/cloud_pilot/weights
""",
        )
    print(f"Cloud bundle: {args.output.resolve()} ({args.output.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
