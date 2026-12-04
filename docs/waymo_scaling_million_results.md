# Waymo 百万窗口数据规模实验

仓库原有 h256 权重使用合成语料训练。本实验保持同一 PhysicsAnchoredResMLP、特征契约和纯 NumPy 推理接口，比较真实 Waymo 轨迹数量对精度、校准和固定策略闭环的影响。四档规模、三个种子的 12 次 CUDA 训练及全部种子评估已于 2026-12-01 完成，实际设备是 RTX 5060 Laptop GPU。

**使用已训练模型不需要再次训练，也不需要学校 GPU。** 已提交 [实验权重](../artifacts/waymo_scaling_million/weights/waymo_nn_lane_n1000000_seed44.npz)（约 1.17MB）、[逐种子指标](../artifacts/waymo_scaling_million/scaling_runs.csv)、[闭环结果](../artifacts/waymo_scaling_million/closed_loop_all_seeds.csv)、[来源与数据哈希](../artifacts/waymo_scaling_million/provenance.json)及[完整性校验](../artifacts/waymo_scaling_million/checksums.json)。原始分片、训练/验证 NPZ 数据、优化器检查点和大型上传包保留在本地。

## 直接加载模型

在仓库根目录安装项目后，可用现有预测器接口显式加载实验权重；推理不依赖 PyTorch 或 Cloud SDK：

```python
from pbs.prediction.neural import NeuralPredictor

predictor = NeuralPredictor(
    weights_path="artifacts/waymo_scaling_million/weights/waymo_nn_lane_n1000000_seed44.npz"
)
```

默认 `NeuralPredictor()` 仍加载原有基准权重。实验模型未通过现有覆盖率资格检查，尚未作为默认模型推广。

## 数据与固定协议

下载 WOMD v1.2 官方 training 的 82 个 Scenario 分片，共 37.60GB；处理前 80 个（36.65GB）即可得到 1,000,959 个唯一窗口、22,932 个训练场景。无需下载全部 Waymo 相机或 LiDAR 数据。

每个窗口有 10 帧历史 `[t0-0.9,t0]` 和 40 帧未来 `[t0+0.1,t0+4.0]`，原生 10Hz；缺失帧剔除，真值不插值。使用非 SDC、80m 内、距当前参考道路横向不超过 12m、航向差不超过 45°、全窗口位移至少 1m 的车辆，stride=5，每场景最多 256 个窗口。参考道路仅使用地图和 t0 的 SDC 观测，不读取未来路线；车道宽度为 3.5m 代理值。

场景按 `SHA256(seed:scenario_id)`、seed=42、80/20 划分。冻结验证集为 2,218 个窗口、51 个场景，SHA256 为 `0285fadf5e360c6425117f33f1985ddffd57c9fa28643dd985fe5e216fd5527e`。训练排除所有 hash-validation 场景和冻结评估场景，样本 ID 无重复。

最终训练池生成四个嵌套子集，各用 seed=42/43/44。h256 共 326,560 参数，batch=1024、indexed 读取，25 轮 Smooth L1 预热 +35 轮 Gaussian NLL 校准。CUDA 环境为 Python 3.11.3、PyTorch 2.11.0+cu128。

## 预测和校准结果

| 窗口 N | 子集场景数 | ADE4 / m（均值 ± 种子标准差） | FDE4 / m | NLL | 横向 1σ 覆盖率 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 962 | 1.6496 ± 0.0543 | 4.6409 ± 0.1574 | 2.6842 | 93.99% |
| 10,000 | 7,256 | 1.3985 ± 0.0165 | 3.9539 ± 0.0362 | 1.1714 | 89.33% |
| 100,000 | 19,699 | 1.2669 ± 0.0048 | 3.6030 ± 0.0127 | 0.8618 | 89.69% |
| 1,000,000 | 22,931 | 1.1810 ± 0.0057 | 3.3681 ± 0.0133 | 0.7080 | 89.36% |

同一验证集 CV ADE4=2.5104m，原合成 NN ADE4=1.9117m；百万规模均值分别降低 52.96% 和 38.22%。十万到百万增加 10 倍窗口，ADE4 降低约 6.8%。NLL 继续下降，覆盖率仍远高于高斯 1σ 的 68.27% 参考值。

![固定 h256 的四档规模曲线](../artifacts/waymo_scaling_million/scaling_curve.png)

## 相同策略的闭环结果

使用相同 StagedBrakingPolicy，NN uncertainty_scale 分别为 0 和 1，CV 为 0；每个种子均评估 primary 10 个、boundary 25 个、synthetic 14 个场景，另有 2 个 illustrative 场景单列。

| N | boundary 碰撞率，scale=0 / 1 | primary benign 误刹率，scale=0 / 1 |
| ---: | ---: | ---: |
| 1,000 | 20.0% / 16.0% | 0.0% / 53.3% |
| 10,000 | 20.0% / 20.0% | 20.0% / 50.0% |
| 100,000 | 20.0% / 20.0% | 10.0% / 43.3% |
| 1,000,000 | 20.0% / 20.0% | 10.0% / 46.7% |

primary 各模型无碰撞，synthetic 各真实 NN 无碰撞或误刹。CV 的 boundary 为 5/25 碰撞、0/11 benign 误刹，primary 为 0/10 碰撞、0/10 误刹。NN scale=1 的 boundary benign 误刹率在十万及百万规模均为 1/11。更低 ADE 没有带来一致的闭环安全改善，因此保留默认权重。

表内是三个训练种子的均值；相同场景的重复评估不能当作独立交通样本。boundary 是 5×5 固定策略网格，没有按误刹预算选择运行点。这些是受控测试，不是自然交通事故率。完整统计见 [闭环聚合 CSV](../artifacts/waymo_scaling_million/closed_loop_scaling_summary.csv)。

## 模型选择与验证

提交的单模型为百万规模 seed=44，按固定验证集 ADE4 最小、NLL 和种子作平局判定选择，未根据闭环结果选种子。其 ADE4=1.1758m、NLL=0.7022，SHA256 为 `1b7c556cdb87359dfa16f7298a0a534f2ec8dd13ca7fb14464b9e072f61220e0`。所有 12 次导出权重的 NumPy/PyTorch 最大差值不超过 `2.69e-5`，选择记录见 [selected_model.json](../artifacts/waymo_scaling_million/selected_model.json)。

原实验完成时回归为 614 个测试通过，见 [原实验验证记录](../artifacts/waymo_scaling_million/validation_checks.json)；这是历史记录，发布版另有模型/下载器兼容性测试，独立 worktree 记录为 619 passed、2 skipped。当前修订的可复现命令、完整回归结果与跳过原因统一记录在 [PR #28 复核验证](pr28_review_validation.md)，不再将历史实验测试数作为当前版本结果。数据、验证文件、逐分片 CRC 与 SHA256 均已核对；最大子集导出的较小前缀与原始各规模子集完全一致，复现不会重新抽样改变数据。

下载器现会查询官方分片大小，仅跳过大小完全一致的已有文件；空文件、截短或过长文件通过 `.part` 重新下载并成功后原子替换，失败保留原文件与可恢复分块。同长度内容损坏仍由提取阶段默认开启的 TFRecord CRC32C 检查发现，大小一致不代表内容校验已通过。

窗口相互重叠，N 不等于独立场景数；误差棒是种子标准差。固定轮数下大 N 同时增加梯度更新次数，所以本实验反映数据与计算量共同增长，不能单独证明普遍 scaling law。固定验证集较小，结论仅适用于本文的取样范围和测试协议。操作与可选复现步骤见 [工作流程](waymo_gpu_workflow.md)。
