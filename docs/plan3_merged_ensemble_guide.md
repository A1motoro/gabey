# Plan 3 合并集成训练与验收

每个成员在场景隔离的 Waymo 与 Run 4 LiDAR 窗口上联合训练。十成员协议沿用 PR 27 的 h256 网络、独立种子、Bootstrap、镜像和噪声增强，以及 25 轮 Smooth L1 和 35 轮高斯 NLL。训练选用 4,436 个按来源配平的验证窗口。开环验收分别读取两份完整验证文件，Waymo 固定验证的 2,218 个窗口曾用于选取训练检查点。

## 准备数据与 GPU

在仓库根目录运行 `python scripts/download_plan3_handoff.py`。它下载两份 Waymo NPZ，验证 ZIP 和四份 NPZ 的哈希、数组格式及全局场景隔离。手动下载可加 `--archive /path/to/handoff.zip`。训练使用删去 90 个重叠场景后的 `data/plan3_waymo_handoff/waymo_train_scene_safe.npz` 及同目录 `frozen_validation.npz`。两份 LiDAR 文件位于 `data/plan3_run4/`。详情见 [数据交接](../PLAN3_HANDOFF.md)。

使用 Python 3.10 或更高版本，安装项目及与显卡兼容的 CUDA PyTorch。RTX 5060 和 RTX 5090 可用 CUDA 12.8 版 PyTorch 2.8。训练前运行下面的 GPU 计算检查。训练程序要求 CUDA 可用。

```bash
python -c "import torch; x=torch.ones(8,device='cuda',requires_grad=True); (x@x).backward(); print(torch.cuda.get_device_name(),x.grad)"
```

## 启动和恢复

默认入口取两种来源各 154,872 个训练窗口。按下面的命令复训 60% Waymo 与 40% LiDAR 的版本，使用 232,308 个 Waymo 窗口和全部 154,872 个 LiDAR 窗口。采样种子固定为 `20261201`，验证池与各半训练相同。

Linux

```bash
MERGED_OUT=outputs/merged_ensemble_waymo60 \
MERGED_WAYMO_TRAIN_COUNT=232308 \
MERGED_CLOSED_LOOP_WORKERS=8 \
bash experiments/run_merged_ensemble.sh \
  data/plan3_waymo_handoff/waymo_train_scene_safe.npz \
  data/plan3_waymo_handoff/frozen_validation.npz
```

Windows PowerShell

```powershell
.\experiments\run_merged_ensemble.ps1 `
  -WaymoTrain data/plan3_waymo_handoff/waymo_train_scene_safe.npz `
  -WaymoVal data/plan3_waymo_handoff/frozen_validation.npz `
  -WaymoTrainCount 232308 -ClosedLoopWorkers 8 `
  -Out outputs/merged_ensemble_waymo60
```

如 CUDA PyTorch 位于项目的 `.venv`，可使用该环境的 `python` 或增加 `-UseGpuLauncher`。训练批大小为 256。闭环可按主机 CPU 数调整工作进程，默认单进程。

两个入口依次准备采样数据、训练、跑开环与 exp10 闭环，再运行验收脚本。每个阶段输出单独存放。当训练中断后使用相同参数和输出目录重跑。程序校验输入和上次配置，跳过已有且哈希一致的成员。调整配比或训练参数时使用新输出目录。需要分开跑时可用 `MERGED_SKIP_CLOSED_LOOP=1` 或 `-SkipClosedLoop` 先做训练与开环。

## 复现交付的 75/25 版本

先以 60/40 命令生成十个成员检查点。可以加 `MERGED_SKIP_CLOSED_LOOP=1` 直接进入微调。第二阶段从每个对应的成员继续，采用新的 AdamW 优化器、3 轮 Smooth L1 和 7 轮高斯 NLL。批大小为 256，按张量索引组批。初始化文件哈希随训练配置保存，续训要使用同一组初始化权重。

```bash
out=outputs/merged_ensemble_waymo75
waymo_val=data/plan3_waymo_handoff/frozen_validation.npz
lidar_val=data/plan3_run4/run4_highd_sim_womd_val.npz

python experiments/build_merged_dataset.py \
  --waymo-train data/plan3_waymo_handoff/waymo_train_scene_safe.npz \
  --waymo-val "$waymo_val" \
  --lidar-train data/plan3_run4/run4_highd_sim_womd_train.npz \
  --lidar-val "$lidar_val" --waymo-train-count 464616 --out "$out/data"

python experiments/train_deep_ensemble.py \
  --train-npz "$out/data/train.npz" --val-npz "$out/data/val.npz" \
  --init-members outputs/merged_ensemble_waymo60/run/members \
  --members 10 --epochs-warmup 3 --epochs-nll 7 --lr 0.0002 --device cuda --out "$out/run"

python experiments/eval_merged_open_loop.py \
  --weights "$out/run/deep_ensemble_h256.npz" \
  --waymo-val "$waymo_val" --lidar-val "$lidar_val" --out "$out/open_loop.json"
python experiments/exp10_lidar_robust_nn.py \
  --ensemble-weights "$out/run/deep_ensemble_h256.npz" --workers 8 --out-dir "$out/exp10"
python experiments/check_merged_acceptance.py \
  --open-loop "$out/open_loop.json" --closed-loop "$out/exp10/exp10_summary.json" \
  --out "$out/acceptance.json"
```

微调中断后在原训练命令末尾加 `--resume`，复用已经生成的训练池和初始化权重。实际对照数据和交付路径见 [验证报告](plan3_merged_ensemble_validation.md)。

## 验收条件

`acceptance.json` 汇总固定十成员、开环报告和闭环报告。命令在任一门槛失败时返回非零退出状态。

| 条件 | 门槛 |
| --- | --- |
| Waymo 固定验证集 4 秒 ADE | ≤ 1.23459 m，即 PR 28 的 1.1758 m 加 5% |
| 方差合成 | 两个验证集检查的最大标准差误差 ≤ 1e-6 |
| `merged_k00` 与 `merged_k10` 半遮挡误刹率 | 各 ≤ 55%，每版 20 个用例 |
| 两个变体的前向碰撞率 | 半遮挡、遮挡切入、带噪跟车急刹各 20 个用例，每类为 0 |

`merged_k00` 只使用平均轨迹。`merged_k10` 用 κ=1 把十个成员均值的分歧加到目标车包络上。`merged_total_k10` 保留旧实现使用总方差的对照。总方差仍用于开环 NLL 和方差恒等式。三类压力场景也报告后向碰撞率与双向安全率。

可以用已生成权重单独跑闭环与验收。下面以 60/40 输出路径为例。

```bash
python experiments/exp10_lidar_robust_nn.py \
  --ensemble-weights outputs/merged_ensemble_waymo60/run/deep_ensemble_h256.npz \
  --workers 8 --out-dir outputs/merged_ensemble_waymo60/exp10
python experiments/check_merged_acceptance.py \
  --open-loop outputs/merged_ensemble_waymo60/open_loop.json \
  --closed-loop outputs/merged_ensemble_waymo60/exp10/exp10_summary.json \
  --out outputs/merged_ensemble_waymo60/acceptance.json
```

## 交付文件

| 产物 | 路径相对于输出目录 |
| --- | --- |
| 十成员集成及训练记录 | `run/deep_ensemble_h256.npz`、`run/members_summary.json`、`run/training_config.json` |
| 采样记录 | `data/manifest.json` |
| 开环及验收 | `open_loop.json`、`acceptance.json` |
| 闭环逐例及汇总 | `exp10/exp10_canonical.csv`、`exp10/exp10_stress_raw.csv`、`exp10/exp10_stress_summary.csv`、`exp10/exp10_summary.json` |

四份原始输入、重采样池及各成员中间检查点用于复现或续训。验收通过后可把集成权重以 `plan3_merged_ensemble_h256.npz` 作为单独模型交付。门槛失败时，保留输出目录中的权重及证据供下一轮比较。
