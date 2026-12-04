"""Run the complete idea2 GPU workflow from an extracted persistent-volume checkout."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=root / "outputs/idea2")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        KMP_DUPLICATE_LIB_OK="TRUE",
        PYTHONPATH=str(root / "src"),
    )
    # A real CUDA kernel is required: a visible device alone does not establish
    # that the image supports the RTX 5090 architecture.
    probe = (
        "import torch,json; assert torch.cuda.is_available(), 'CUDA unavailable'; "
        "x=torch.ones((64,64),device='cuda'); y=x@x; torch.cuda.synchronize(); "
        "print(json.dumps({'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,"
        "'cuda':torch.version.cuda,'probe':float(y[0,0])}))"
    )
    subprocess.run([sys.executable, "-c", probe], env=env, cwd=root, check=True)
    args.out.mkdir(parents=True, exist_ok=True)
    stages = [
        (
            "training",
            [
                sys.executable,
                str(root / "experiments/train_deep_ensemble.py"),
                "--synthetic",
                "--members",
                "10",
                "--device",
                "cuda",
                "--out",
                str(args.out),
            ]
            + (["--resume"] if args.resume else []),
        ),
        (
            "experiment",
            [
                sys.executable,
                str(root / "experiments/exp10_deep_ensemble.py"),
                "--run",
                str(args.out),
            ],
        ),
    ]
    for name, command in stages:
        print(f"Starting {name}; log={args.out / (name + '.log')}", flush=True)
        with (args.out / f"{name}.log").open("a" if args.resume else "w", encoding="utf8") as log:
            subprocess.run(
                command, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        print(f"Finished {name}", flush=True)
    summary = json.loads((args.out / "experiment/summary.json").read_text())
    config = json.loads((args.out / "training_config.json").read_text())
    if not summary["complete"] or summary["smoke_only"] or summary["members"] != 10:
        raise RuntimeError("Final experiment did not satisfy completion requirements")
    if config["device"] != "cuda":
        raise RuntimeError("Training was not GPU training")
    subprocess.run(
        [sys.executable, str(root / "scripts/verify_idea2.py"), "--run", str(args.out)],
        env=env,
        cwd=root,
        check=True,
    )
    archive = args.out.parent / "idea2_results.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(args.out.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(args.out))
    print(f"IDEA2_GPU_COMPLETE: {archive}", flush=True)


if __name__ == "__main__":
    main()
