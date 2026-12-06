# Plan 3 联合训练数据交接（2026-12-04）

此包只提供 GitHub 未包含的两份 Waymo 输入，供 `plan3训练代码` 分支的合并集成训练使用。
代码版本：`a4c4bcb35ceacea597a626fbd3eb003d8a9cd4c1`。队友从 GitHub 获取源码与两份 Run 4 LiDAR NPZ。

## GitHub 获取

两份外部 Waymo 输入已发布为 [GitHub Release](https://github.com/A1motoro/gabey/releases/tag/plan3-waymo-handoff-2026-12-04)。
在含 Plan 3 训练入口的分支上，从仓库根目录运行：

```bash
python scripts/download_plan3_handoff.py
```

脚本会下载约 613MB 的包、校验 SHA256、只解压数据文件，并核对四份数据的全局场景隔离。
下载中断后可重跑；已有不同数据不会覆盖。已经手动下载 ZIP 可使用 `--archive /path/to/file.zip`。

## 文件

- `data/plan3_waymo_handoff/waymo_train_scene_safe.npz`：994,127 个干净 Waymo 训练窗口。
- `data/plan3_waymo_handoff/frozen_validation.npz`：原固定验证集，2,218 窗口、51 场景。
- 同目录 `manifest.json`：文件 SHA256、数量、对方 LiDAR 文件版本和场景排除记录。

原百万训练文件与 LiDAR 验证集有 90 个共同场景。本副本剔除这些场景的全部
5,873 个训练窗口，保留两边原验证集；两类数据的训练/验证场景交叉已确认是 0。
不要用未经排除的原百万训练文件替换这份副本。每份数据仍有相同的 10 帧历史、20 维车道、
40 帧未来及归一化契约。训练入口默认从此副本抽 154,872 窗口，与 Run 4 的 154,872 窗口配平，
合计 309,744 条；选择验证集是 4,436 条，完整原验证集还会分别做开环评测。

## 队友步骤

1. 新克隆源码：`git clone --branch "plan3训练代码" --single-branch https://github.com/A1motoro/gabey.git`。
   若使用已有仓库，请按团队习惯保存本地修改，再 fetch 并切换该分支。
   训练实现来自上述 a4c4bcb 版本；新增提交提供数据下载和校验，保留当前训练分支即可。
2. 运行上面的下载脚本。已经下载 ZIP 时传入 `--archive /path/to/file.zip`。
3. 确认 GitHub 已带下来的 `data/plan3_run4/run4_highd_sim_womd_train.npz` 与 `_val.npz`
   大小分别为 77,933,158 与 20,392,886 字节。
4. 使用兼容 GPU 的 CUDA PyTorch 环境，Python >=3.10；`torch.cuda.is_available()` 应为 True。
5. 运行本包的验证脚本后再开始训练。

校验（在仓库根目录）：
```bash
python verify_plan3_handoff.py
```

Linux 初次运行：
```bash
MERGED_OUT=outputs/merged_ensemble_scene_safe bash experiments/run_merged_ensemble.sh \
  data/plan3_waymo_handoff/waymo_train_scene_safe.npz \
  data/plan3_waymo_handoff/frozen_validation.npz
```

Windows 初次运行：
```powershell
.\experiments\run_merged_ensemble.ps1 `
  -WaymoTrain "data/plan3_waymo_handoff/waymo_train_scene_safe.npz" `
  -WaymoVal "data/plan3_waymo_handoff/frozen_validation.npz" `
  -Out "outputs/merged_ensemble_scene_safe"
```
首次使用本包要用新的输出目录，避免自动续接用旧数据准备的训练。

若 CUDA 在本机 `.venv` 中且使用已有的 Windows GPU 启动脚本，可增加 `-UseGpuLauncher`。

这是训练新十成员模型的数据交接，不需要旧单模型 `.npz`、37GB 原始 TFRecord、Cloud SDK
登录资料或本机 `.venv`。中断后按 GitHub 的合并训练指南恢复；不要覆盖已有输出。
Linux 和 Windows 入口均运行开环、闭环和验收。复训配比及跳过闭环的选项见
[合并集成训练与验收指南](docs/plan3_merged_ensemble_guide.md)。

## 训练后交回

交回 `outputs/merged_ensemble_scene_safe/run/deep_ensemble_h256.npz`、`members_summary.json`、
`training_config.json`，以及 `outputs/merged_ensemble_scene_safe/data/manifest.json`、`open_loop.json`、`acceptance.json`、
`exp10/exp10_stress_summary.csv`、`exp10/exp10_summary.json` 和 `exp10/exp10_canonical.csv`。
保留训练输出以便恢复。确认精度与闭环指标后再决定模型采用方式。
