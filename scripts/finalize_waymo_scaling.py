"""Verify completed million-window runs, evaluate them, and prepare a reviewable packet."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--scaling-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    path = args.scaling_dir / "manifest.json"
    while True:
        manifest = read_json(path) if path.is_file() else None
        if manifest and any(run["status"] == "failed" for run in manifest["runs"]):
            raise RuntimeError("A training run failed; inspect its console.log before finalizing")
        if (
            manifest
            and all(run["status"] == "complete" for run in manifest["runs"])
            and (args.scaling_dir / "scaling_runs.csv").is_file()
            and (args.scaling_dir / "scaling_curve.png").is_file()
        ):
            break
        if not args.wait:
            parser.error("All training runs and summaries must complete first")
        time.sleep(20)

    expected = {(n, seed) for n in (1000, 10000, 100000, 1000000) for seed in (42, 43, 44)}
    if len(manifest["runs"]) != 12 or {(r["n"], r["seed"]) for r in manifest["runs"]} != expected:
        raise ValueError("Expected four training sizes and three seeds, exactly 12 runs")
    protocol = dict(
        hidden_dim=256,
        models="lane",
        batch_size=1024,
        batching="indexed",
        epochs_warmup=25,
        epochs_nll=35,
    )
    if any(manifest.get(key) != value for key, value in protocol.items()):
        raise ValueError("Training protocol differs from the reported experiment")
    pool = read_json(args.data_root / "manifest.json")
    val = args.data_root / "frozen_validation.npz"
    val_hash = sha256(val)
    if val_hash != pool["config"]["validation_sha256"] or val_hash != manifest["validation_sha256"]:
        raise ValueError("Frozen validation changed")
    for subset in manifest["subsets"]:
        if sha256(Path(subset["file"])) != subset["sha256"]:
            raise ValueError("A prepared training subset changed")
    frame = pd.read_csv(args.scaling_dir / "scaling_runs.csv")
    if len(frame) != 12 or set(zip(frame.n_train, frame.seed, strict=True)) != expected:
        raise ValueError("Training results do not match the expected experiment")
    parity = frame.numpy_parity_max_diff
    if parity.isna().any() or (parity > 1e-4).any():
        raise ValueError("NumPy parity verification failed")
    baseline_files = sorted((ROOT / "src/pbs/prediction/weights").glob("*.npz"))
    baseline_hashes = {str(p): sha256(p) for p in baseline_files}
    if not (args.evaluation_dir / "manifest.json").is_file():
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/evaluate_waymo_scaling.py"),
                "--scaling-dir",
                str(args.scaling_dir),
                "--val-npz",
                str(val),
                "--jobs",
                "3",
                "--boundary",
                "quick",
                "--output-dir",
                str(args.evaluation_dir),
            ],
            cwd=ROOT,
            check=True,
        )
    evaluation = read_json(args.evaluation_dir / "manifest.json")
    if (
        evaluation["runs"] != 12
        or Path(evaluation["training_source"]) != args.scaling_dir.resolve()
    ):
        raise ValueError("Evaluation belongs to another experiment")
    candidate = (
        frame[frame.n_train == 1000000].sort_values(["val_ade_4s", "val_nll", "seed"]).iloc[0]
    )
    seed = int(candidate.seed)
    weights = args.scaling_dir / f"n1000000_seed{seed}/weights/waymo_nn_lane.npz"
    summary = read_json(args.evaluation_dir / f"n1000000_seed{seed}/summary.json")
    if summary["weights_sha256"] != sha256(weights):
        raise ValueError("Evaluation weights changed")
    selection = dict(
        n_train=1000000,
        seed=seed,
        criterion="Minimum fixed-validation 4s ADE; NLL and seed break ties; no test selection",
        weights=str(weights.resolve()),
        weights_sha256=sha256(weights),
        validation_ade_4s=float(candidate.val_ade_4s),
        validation_nll=float(candidate.val_nll),
        eligible=str(candidate.eligible).lower() == "true",
        default_weights_replaced=False,
        numpy_parity_max_diff=float(parity.max()),
        validation_sha256=val_hash,
    )
    (args.scaling_dir / "representative_model.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )
    closed = pd.read_csv(args.evaluation_dir / "closed_loop_all_seeds.csv")
    if len(closed) != 12 * 4 * 2:
        raise ValueError("Missing fixed-policy evaluation cohorts or uncertainty settings")
    raw_files = list((args.data_root / "raw/training").glob("training.tfrecord-*-of-01000"))
    lines = [
        "# Waymo 百万窗口数据规模实验结果",
        "",
        "本机 RTX 5060 Laptop GPU 上的 12 次正式训练和全部种子闭环评估已完成。"
        "学校云平台上传包已准备；学校云端训练尚未运行。",
        "",
        f"训练池共 {pool['n_train']:,} 个唯一窗口、{pool['n_train_scenes']:,} 个训练场景，"
        f"已处理并通过 CRC 校验的分片 {len(pool['shards'])} 个，"
        f"对应原始数据 {sum(r['raw_bytes'] for r in pool['shards']) / 1e9:.2f} GB。"
        f"磁盘已完整下载 {len(raw_files)} 个分片、"
        f"{sum(p.stat().st_size for p in raw_files) / 1e9:.2f} GB。",
        "",
        f"固定验证集 {pool['n_val']:,} 个窗口；SHA256：`{val_hash}`。"
        "训练与验证按场景隔离，训练窗口具有唯一 sample_id。",
        "",
        "h256（326,560 参数），batch=1024，indexed 读取，25 轮 Smooth L1 +35 轮 NLL；"
        "每个规模使用 seed=42/43/44。四个子集均从最终训练池重新生成，彼此嵌套。",
        "",
        "| N | 子集场景数 | ADE4 / m（均值 ± 种子标准差） | FDE4 / m | NLL | 横向 1σ 覆盖率 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for subset in manifest["subsets"]:
        block = frame[frame.n_train == subset["n"]]
        lines.append(
            f"| {subset['n']:,} | {subset['scene_count']:,} | "
            f"{block.val_ade_4s.mean():.4f} ± {block.val_ade_4s.std():.4f} | "
            f"{block.val_fde_4s.mean():.4f} ± {block.val_fde_4s.std():.4f} | "
            f"{block.val_nll.mean():.4f} | {block.cov_1sigma_lat.mean():.2%} |"
        )
    baseline_heldout = summary["heldout"]
    million_ade = frame[frame.n_train == 1000000].val_ade_4s.mean()
    lines += [
        "",
        f"固定验证集 CV ADE4={baseline_heldout['cv']['ade_4s']:.4f}m，"
        f"冻结合成 NN ADE4={baseline_heldout['nn_synthetic']['ade_4s']:.4f}m；"
        f"百万规模均值分别降低 {1 - million_ade / baseline_heldout['cv']['ade_4s']:.2%}"
        f"和 {1 - million_ade / baseline_heldout['nn_synthetic']['ade_4s']:.2%}。",
        "",
        "| N | 边界碰撞率，scale=0 / 1 | primary benign 误刹率，scale=0 / 1 |",
        "| ---: | ---: | ---: |",
    ]
    for n in (1000, 10000, 100000, 1000000):
        block = closed[closed.n_train == n]
        boundary = (
            block[block.cohort == "boundary"].groupby("uncertainty_scale").collision_rate.mean()
        )
        primary = (
            block[block.cohort == "primary"]
            .groupby("uncertainty_scale")
            .false_brake_rate_on_benign.mean()
        )
        lines.append(
            f"| {n:,} | {boundary.loc[0]:.1%} / {boundary.loc[1]:.1%} | "
            f"{primary.loc[0]:.1%} / {primary.loc[1]:.1%} |"
        )
    lines += [
        "",
        "闭环使用相同 StagedBrakingPolicy：primary 10 个、boundary 25 个、synthetic 14 个，"
        "另有 2 个 illustrative 场景单列。表内是种子均值；重复评估相同场景不能视为独立交通样本。"
        "结果属于固定策略检查，没有按误刹预算选择运行点，不能解释为真实交通事故率。",
        "",
        f"用于复现的模型按固定验证集 ADE4 选择 seed={seed}；没有根据闭环结果选种子。"
        f"所有导出权重的 NumPy/PyTorch 最大差值不超过 {parity.max():.3g}。"
        f"此模型的训练校准资格标记为 `{selection['eligible']}`。默认权重保持原值。",
        "",
        "窗口相互重叠，N 不等于独立场景数；误差棒是训练种子的标准差。"
        "固定训练轮数下，大 N 带来更多梯度更新，所以本实验同时反映数据和计算量增长。"
        "固定验证集较小；更低 ADE 不足以证明更好的安全性。横向 1σ 的高斯参考覆盖率为 68.27%。",
        "",
        f"训练结果：`{args.scaling_dir.resolve()}`。闭环结果：`{args.evaluation_dir.resolve()}`。",
        f"上传包：`{args.bundle.resolve()}`。解压后运行 `bash run_scaling.sh`；"
        "中断恢复使用 `bash run_scaling.sh --resume`。",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if {str(p): sha256(p) for p in baseline_files} != baseline_hashes:
        raise ValueError("Bundled baseline weights changed")
    if not args.bundle.exists():
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/package_waymo_scaling.py"),
                "--train-npz",
                str(args.scaling_dir / "datasets/train_n1000000.npz"),
                "--val-npz",
                str(val),
                "--results-dir",
                str(args.scaling_dir),
                "--evaluation-dir",
                str(args.evaluation_dir),
                "--output",
                str(args.bundle),
            ],
            cwd=ROOT,
            check=True,
        )
    with ZipFile(args.bundle) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"ZIP CRC verification failed: {bad}")
        packet = json.loads(archive.read("gabey/data/waymo_expanded/manifest.json"))
        if packet["n_train"] != 1000000 or packet["n_val"] != pool["n_val"]:
            raise ValueError("Packet dataset does not match the million experiment")
        required = {
            "gabey/evaluation/closed_loop_all_seeds.csv",
            "gabey/results/representative_model.json",
            "gabey/docs/waymo_scaling_million_results.md",
        }
        if not required.issubset(archive.namelist()):
            raise ValueError("Packet is missing final evaluation, selection or report")
    completion = dict(
        status="complete",
        training_runs=12,
        evaluated_runs=12,
        school_cloud_training="not run",
        report=str(args.report.resolve()),
        bundle=str(args.bundle.resolve()),
        bundle_bytes=args.bundle.stat().st_size,
        bundle_sha256=sha256(args.bundle),
        **selection,
    )
    (args.data_root / "million_completion.json").write_text(
        json.dumps(completion, indent=2) + "\n", encoding="utf-8"
    )
    for name in ("pause_checkpoint.json", "continuation_plan.json"):
        state_path = args.data_root / name
        state = read_json(state_path) if state_path.exists() else {}
        state.update(
            status="complete",
            n_train=pool["n_train"],
            n_train_scenes=pool["n_train_scenes"],
            raw_shards=len(pool["shards"]),
            raw_bytes=sum(row["raw_bytes"] for row in pool["shards"]),
            completed=[
                "Million pool",
                "12 CUDA runs",
                "All-seed evaluations",
                "Verified upload ZIP",
            ],
            remaining=[],
            school_cloud_training="not run",
            completion_record=str(args.data_root / "million_completion.json"),
            current_work="Local million-window experiment completed",
            next_action="School upload packet is ready; no school GPU resource has been created",
        )
        state.pop("not_started", None)
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(completion, indent=2), flush=True)


if __name__ == "__main__":
    main()
