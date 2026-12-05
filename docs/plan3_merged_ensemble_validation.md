# Plan 3 合并集成验收报告

2026-12-06，十成员 75/25 微调版在学校 RTX 5090 通过固定开环和 exp10 闭环验收。加载 [Plan 3 集成权重](../src/pbs/prediction/weights/plan3_merged_ensemble_h256.npz) 可使用这一版本。

```python
from pbs.prediction import EnsemblePredictor
from pbs.risk.assessors import PredictiveAssessor

predictor = EnsemblePredictor("src/pbs/prediction/weights/plan3_merged_ensemble_h256.npz")
assessor = PredictiveAssessor(predictor, uncertainty_scale=1.0, uncertainty_component="epistemic")
```

## 开环

Waymo 使用固定的 2,218 个窗口，LiDAR 使用完整 Run 4 验证集的 39,957 个窗口。Waymo 验证窗口也用于检查点选择。训练与验证的全局场景交集为 0，三轮使用同一选择池。

| 十成员版本 | Waymo ADE2 / m | Waymo ADE4 / m | Waymo NLL | LiDAR ADE2 / m | LiDAR ADE4 / m |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首轮 50/50 | 0.3589 | 1.2634 | 0.9525 | 0.6051 | 1.5866 |
| 60/40 复训 | 0.3525 | 1.2497 | 0.9136 | 0.6124 | 1.6051 |
| 75/25 微调 | 0.3442 | **1.2194** | 0.8565 | 0.6117 | 1.6019 |

最终 Waymo ADE4 比首轮降低 3.48%，低于 1.23459 m 门槛。LiDAR ADE4 比首轮增加 0.0153 m。两个验证集的最大标准差恒等式误差均为 `1.78e-15`。原始数据见 [75/25](../artifacts/plan3_merged_validation/open_loop.json)、[60/40](../artifacts/plan3_merged_validation/waymo60/open_loop.json) 和 [50/50](../artifacts/plan3_merged_validation/baseline/open_loop.json)。

## 闭环

`merged_k00` 使用平均轨迹。`merged_k10` 按指南对成员均值分歧使用 κ=1。旧实现对总方差使用 κ=1，原样保留为 `merged_total_k10` 对照。

| 75/25 变体 | 半遮挡误刹 | 半遮挡前向碰撞 | 遮挡切入前向碰撞 | 带噪跟车急刹前向碰撞 |
| --- | ---: | ---: | ---: | ---: |
| `merged_k00` | 11/20（55%） | 0/20 | 0/20 | 0/20 |
| `merged_k10` | 11/20（55%） | 0/20 | 0/20 | 0/20 |
| `merged_total_k10` | 14/20（70%） | 0/20 | 0/20 | 0/20 |

两项验收变体的误刹率均恰好达到上限。旧总方差对照在 50/50 时为 80%。最终应对带噪跟车急刹时，两项验收变体的模拟后向碰撞均为 12/20。每例结果、后向碰撞和双向安全率见 [闭环逐例 CSV](../artifacts/plan3_merged_validation/exp10/exp10_stress_raw.csv) 和 [汇总 CSV](../artifacts/plan3_merged_validation/exp10/exp10_stress_summary.csv)。

## 训练与复验

1. `e004ff8` 用 232,308 个 Waymo 和 154,872 个 LiDAR 窗口训练十个成员。Waymo ADE4 未达标，保留成员检查点给下一轮。记录见 [60/40 配置](../artifacts/plan3_merged_validation/waymo60/training_config.json) 和 [成员摘要](../artifacts/plan3_merged_validation/waymo60/members_summary.json)。
2. `91ee0ae` 从该十个检查点续训，使用 464,616 个 Waymo 和全部 154,872 个 LiDAR 窗口，种子 `20261201`，3 轮 Smooth L1 加 7 轮高斯 NLL，学习率 `0.0002`。数据与初始检查点哈希见 [采样清单](../artifacts/plan3_merged_validation/dataset_manifest.json) 和 [75/25 配置](../artifacts/plan3_merged_validation/training_config.json)。
3. 学校环境为 RTX 5090、PyTorch 2.8.0+cu128。全量 pytest 729 项通过、3 项跳过。跳过的是两项可选课程 CSV 用例和一项 Windows SDK 回退用例。复现步骤见 [训练指南](plan3_merged_ensemble_guide.md)。

交付权重与学校开环、闭环的 SHA256 一致，可从仓库根目录用 `sha256sum -c artifacts/plan3_merged_validation/weights.sha256` 检查。验收程序汇总了所有门槛与同一份权重的哈希。[验收 JSON](../artifacts/plan3_merged_validation/acceptance.json)
