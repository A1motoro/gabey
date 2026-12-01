# Waymo 真实轨迹训练与已训练模型使用流程

百万窗口实验已经完成，模型和结果见 [结果报告](waymo_scaling_million_results.md)。直接加载提交的 `.npz` 权重使用纯 NumPy，无需重新训练，也无需学校 GPU。下列下载、训练与打包步骤用于可选复现。

## 数据契约

每个窗口包含 float32 的 `hist_traj (10,6)`、`lane_ctx (20,)`、`future_xy (40,2)`，以及 scenario_id、track_id、anchor、reference_lane_id、sample_id。历史覆盖 `[t0-0.9,t0]`，未来覆盖 `[t0+0.1,t0+4.0]`。归一化、车辆坐标、参考道路和筛选条件与结果报告一致；不插值缺失真值，不用未来轨迹选择道路。

先用小分片验证权限、CRC、解析、坐标、场景隔离、CUDA 和权重导出，再扩充训练池。GPU 加速训练；网络容量固定为 h256。下载与几何处理主要使用网络和 CPU，训练数组保存在 CPU 内存，GPU 只读取当前批次。

## 1. 下载并提取小分片

安装 Google Cloud SDK 并完成 `gcloud auth login`；下载器从 PATH 或 Windows 默认 SDK 安装位置查找 gcloud，不保存 token。安装解析依赖：

```bash
python -m pip install -e '.[womd]'
python waymo/womd_dl.py --split training --total 1000 --first 0 --count 1 \
  --out waymo/v1.2/training --workers 16
python scripts/extract_waymo_npz.py --max-samples 12000 --output-dir data/waymo_pilot
```

官方对象路径为 `gs://waymo_open_dataset_motion_v_1_2_0/uncompressed/scenario/training/`。分片 00000 约 449MB，为 Scenario 轨迹/地图数据。输出 `data/waymo_pilot/{train,val}` 的 NPZ 块与 manifest；同一场景只进入一个集合。已有输出目录不覆盖。

## 2. 冻结验证并扩充训练池

将初次提取的验证块合并保存为冻结文件；所有后续规模使用同一文件：

```python
from pbs.prediction.training_data import load_training_dataset, save_training_dataset

save_training_dataset(
    "data/waymo_scaling/frozen_validation.npz",
    load_training_dataset("data/waymo_pilot/val"),
)
```

```bash
python scripts/expand_waymo_training.py \
  --data-root data/waymo_scaling \
  --fixed-val data/waymo_scaling/frozen_validation.npz \
  --target-train 1000000 --workers 4 --download-workers 32 --batch-shards 16 --prefetch
```

此过程保留原始数据、分块下载哈希、逐分片收据和总 manifest。恢复时复用校验通过的分块；规则或验证 SHA 变化时拒绝继续。新增 training 场景排除所有 hash-validation 和冻结评估场景，禁止用重复样本凑 N。固定验证集不足以代表全部交通分布。

## 3. 可选 CUDA 复现

本次已完成全部训练，无需重跑才能使用模型。若重现实验，使用 Python >=3.10、适配 GPU/驱动的 CUDA PyTorch，先检查 `torch.cuda.is_available()`。本次环境为 Python 3.11.3、PyTorch 2.11.0+cu128、RTX 5060 Laptop GPU。

```bash
python scripts/run_waymo_scaling.py \
  --train-npz data/waymo_scaling/train --val-npz data/waymo_scaling/frozen_validation.npz \
  --sizes 1000 10000 100000 1000000 --seeds 42 43 44 \
  --epochs-warmup 25 --epochs-nll 35 --batch-size 1024 --batching indexed \
  --checkpoint-each-epoch --jobs 3 --device cuda --output-dir outputs/logs/waymo_scaling
```

在 Windows 保护目录拒绝新虚拟环境 Python 写入时，可用 `scripts/run_gpu_python.ps1` 加载 `.venv` 中的 CUDA 依赖；普通 Python 可正常写入时直接运行即可。训练需要足够 CPU RAM，`--jobs 1` 可减少同时加载的数据副本。

中断后用相同参数加 `--resume`：验证原始子集与验证文件，跳过完成的模型，恢复模型、优化器、调度器和随机状态。`--prepare-only` 仅保存子集和命令。模型导出至单独目录，默认权重不覆盖。

## 4. 评估已有权重

评估本次提交模型时只需原有冻结验证文件，不需训练：

```bash
python experiments/evaluate_waymo_weights.py \
  --weights artifacts/waymo_scaling_million/weights/waymo_nn_lane_n1000000_seed44.npz \
  --val-npz data/waymo_scaling/frozen_validation.npz --uncertainty-scales 0 1 \
  --boundary quick --output-dir outputs/logs/waymo_pretrained_evaluation
```

对新完成的全部种子评估可运行 `scripts/evaluate_waymo_scaling.py`；输出必须使用新目录。CV、原合成 NN、真实 NN 用相同策略与场景，primary 和 illustrative 单列，quick boundary 为 25 场景。更低 ADE 不自动构成安全提升。

## 5. 可选打包与完整性检查

`scripts/package_waymo_scaling.py` 可打包最大预备子集、冻结验证、代码和结果；小子集用最大子集的原有前缀构建，避免再抽样改变本机输入。原始 TFRecord、SDK 凭据、虚拟环境和优化器检查点不进上传包。已有 ZIP 不覆盖。

`scripts/finalize_waymo_scaling.py --wait` 在 12 次训练和曲线生成后验证矩阵、子集 SHA、验证 SHA、NumPy 导出一致性，再评估、生成报告与校验 ZIP。这是可选的实验收尾工具，不是使用预训练模型的前置步骤。学校云端训练本次未运行。
