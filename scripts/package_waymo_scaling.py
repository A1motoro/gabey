"""Package immutable scaling subsets and results for a compatible school GPU image."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pbs.prediction.training_data import (  # noqa: E402
    assert_disjoint_scenes,
    dataset_paths,
    load_training_dataset,
)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-npz", type=Path, required=True)
    parser.add_argument("--val-npz", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--evaluation-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-name", default="waymo_expanded")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.dataset_name):
        parser.error("Dataset name must contain only letters, numbers, underscores or hyphens")
    if args.output.exists():
        parser.error("Output archive exists; choose a new path")
    train, val = load_training_dataset(args.train_npz), load_training_dataset(args.val_npz)
    assert_disjoint_scenes(train, val)
    n_train, n_val = len(train["hist_traj"]), len(val["hist_traj"])
    prefix_subsets = False
    if args.results_dir:
        prepared = json.loads((args.results_dir / "manifest.json").read_text(encoding="utf-8"))
        largest = max(prepared["subsets"], key=lambda row: row["n"])
        train_paths, val_paths = dataset_paths(args.train_npz), dataset_paths(args.val_npz)
        if (
            n_train != largest["n"]
            or len(train_paths) != 1
            or len(val_paths) != 1
            or file_hash(train_paths[0]) != largest["sha256"]
            or file_hash(val_paths[0]) != prepared["validation_sha256"]
        ):
            parser.error(
                "Result reproduction requires its unchanged largest prepared subset and validation"
            )
        prefix_subsets = True
    sizes = [n for n in (1000, 10000, 100000, 1000000) if n <= n_train]
    if not sizes:
        sizes = [n_train]
    del train, val
    sources = [ROOT / "pyproject.toml", ROOT / "requirements.txt"]
    sources += sorted((ROOT / "src").rglob("*.py"))
    sources += [ROOT / "src/pbs/data/womd.desc"]
    sources += sorted((ROOT / "src/pbs/prediction/weights").glob("*.npz"))
    sources += [
        ROOT / f"experiments/{name}"
        for name in ("train_waymo_neural.py", "evaluate_waymo_weights.py", "scenario_sets.py")
    ]
    sources += [
        ROOT / "scripts/run_waymo_scaling.py",
        ROOT / "scripts/evaluate_waymo_scaling.py",
        ROOT / "docs/waymo_scaling_results.md",
        ROOT / "docs/waymo_gpu_workflow.md",
    ]
    sources += sorted((ROOT / "tests/fixtures").rglob("*.npz"))
    sources += sorted((ROOT / "tests/fixtures").glob("*manifest.json"))
    million_report = ROOT / "docs/waymo_scaling_million_results.md"
    if million_report.is_file():
        sources.append(million_report)
    manifest = dict(
        n_train=n_train,
        n_val=n_val,
        scene_isolation_checked=True,
        dataset_name=args.dataset_name,
        sizes=sizes,
        preserve_prepared_subset_prefixes=prefix_subsets,
        train_files=[],
        val_files=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED) as archive:

        def add(path, name):
            archive.write(
                path, name, compress_type=ZIP_STORED if path.suffix == ".npz" else ZIP_DEFLATED
            )

        for source in sources:
            add(source, "gabey/" + source.relative_to(ROOT).as_posix())
        for split, source in (("train", args.train_npz), ("val", args.val_npz)):
            for index, path in enumerate(dataset_paths(source)):
                name = f"part-{index:05d}.npz"
                add(path, f"gabey/data/{args.dataset_name}/{split}/{name}")
                manifest[split + "_files"].append(
                    dict(file=name, bytes=path.stat().st_size, sha256=file_hash(path))
                )
        if args.results_dir:
            for path in sorted(args.results_dir.rglob("*")):
                if not path.is_file():
                    continue
                relative = path.relative_to(args.results_dir)
                if "datasets" in relative.parts:
                    continue
                if path.suffix in (".json", ".csv", ".png") or (
                    path.suffix == ".npz" and "weights" in relative.parts
                ):
                    add(path, "gabey/results/" + relative.as_posix())
        if args.evaluation_dir:
            for path in sorted(args.evaluation_dir.rglob("*")):
                if path.is_file() and path.suffix in (".json", ".csv", ".png"):
                    add(
                        path,
                        "gabey/evaluation/" + path.relative_to(args.evaluation_dir).as_posix(),
                    )
        subset_description = (
            "The largest dataset preserves the local sample order; --prefix-subsets reconstructs "
            "the same smaller subsets without drawing a new permutation."
            if prefix_subsets
            else "The runner prepares nested subsets from the supplied training pool."
        )
        archive.writestr(
            f"gabey/data/{args.dataset_name}/manifest.json", json.dumps(manifest, indent=2)
        )
        archive.writestr(
            "gabey/run_scaling.sh",
            f"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -c 'import sys; assert sys.version_info >= (3,10), "Python >=3.10 required"'
python -m pip install -e .
python - <<'PY'
import torch
assert torch.cuda.is_available(), "Compatible CUDA PyTorch required"
print(torch.__version__, torch.cuda.get_device_name())
PY
python scripts/run_waymo_scaling.py \\
  --train-npz data/{args.dataset_name}/train --val-npz data/{args.dataset_name}/val \\
  --sizes {" ".join(str(n) for n in sizes)} --seeds 42 43 44 \\
  {"--prefix-subsets" if prefix_subsets else ""} \\
  --epochs-warmup 25 --epochs-nll 35 --batch-size 1024 --batching indexed \\
  --checkpoint-each-epoch --device cuda --output-dir outputs/logs/cloud_scaling "$@"
""",
        )
        archive.writestr(
            "gabey/README_CLOUD.md",
            f"""# Real Waymo sample scaling

This archive contains {n_train:,} training windows and {n_val:,} fixed validation windows.
Raw TFRecord files, Google credentials, the local virtual environment and optimizer
checkpoints are excluded. Result weights remain separate from the bundled baseline.
{subset_description}

Use a PyTorch GPU image with Python >=3.10 and a CUDA build compatible with its GPU
and host driver. After uploading and extracting to mounted persistent storage:

```bash
cd gabey
bash run_scaling.sh
```

Resume an interrupted experiment with `bash run_scaling.sh --resume`. This reuses
the prepared dataset files and completed models, and resumes saved epoch state.
After all training runs complete, reproduce the fixed-policy checks with:

```bash
python scripts/evaluate_waymo_scaling.py \\
  --scaling-dir outputs/logs/cloud_scaling --val-npz data/{args.dataset_name}/val \\
  --jobs 3 --boundary quick --output-dir outputs/logs/cloud_evaluation
```

Download the output directory before releasing the GPU resources. Compare accuracy,
NLL and coverage, and evaluate safety separately; lower ADE alone does not justify
replacing the default model. Sample windows overlap and are not independent scenes.
""",
        )
    print(f"Scaling bundle: {args.output.resolve()} ({args.output.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
