# 项目下一阶段加码方案：基于高级 GPU 的模型规模化验证、深度集成与感知鲁棒学习

> **文档定位**：随着前期规划的两大系统级闭环加码——**白盒 2D 激光雷达感知栈（`pbs.perception`，PR #24）**与**防后车追尾纵向安全博弈（`pbs.eval.rear_end`，PR #23）**——以及 **L3 物理残差异方差网络（`PhysicsAnchoredResMLP`，PR #22）** 和 **三级温和制动策略（`StagedBrakingPolicy`，PR #17）** 已全部合入 `main` 分支，本文档已移除上述已落地的扩展条目，聚焦于下一阶段**利用学校高级 GPU 算力深化实验厚度与学术严谨性**的三个加码（Extension）方向。

---

## 0. 核心前提：为什么“不盲目加深网络”，而把 GPU 算力花在刀刃上？

本项目的核心特征输入为 **80 维紧凑几何表征**（`1.0 s` 局部运动历史 60 维 + 相对参考车道几何 20 维），且已在 [l3-validation.md](l3-validation.md) 的四档宽度消融（`H_dim ∈ {128, 256, 512, 1024}`）中实证表明：
- 在物理恒速残差锚点（$\hat{p}_k = \hat{p}_k^{\text{cv}} + \Delta\mu_k$）约束下，**`h256`（约 32.7 万参数，`< 1.2 MB`）已达精度与抗噪的帕累托最优**；
- 盲目扩大至 `h512 / h1024` 或强套重型 Transformer / Diffusion，不仅在低维几何输入上出现过拟合反弹，还会破坏线上纯 NumPy 亚毫秒级（`< 0.1 ms`）无依赖推理的架构准则。

因此，高级 GPU 的正确打开方式**绝不是堆砌冗余层数**，而是**锁死经过严谨推演的 `h256` 物理残差网络架构与现有冻结契约（`pbs.types`）**，将算力投向以下三个单机 CPU 难以完成、且能把全栈各模块真正拧成一股绳的高价值方向：

```text
方向一 (Data Scaling)    : 全量 Waymo 真实轨迹百万级切片训练 + 数据规模扩展定律 (Scaling Law)
方向二 (Deep Ensembles)  : 多模型深度集成 → 正交拆解“偶然不确定度 (Aleatoric)”与“认知不确定度 (Epistemic)”
方向三 (LiDAR-Robust NN) : 大规模 2D LiDAR 物理伪影域随机化训练 → 攻克半遮挡 L-Shape 框漂移“幽灵误刹”
```

---

## 加码方向一：全量 Waymo 真实轨迹训练与 Data Scaling Law 实验

### 1. 解决的现有缺口
当前仓库内打包的权重（[`waymo_nn_lane.npz`](../src/pbs/prediction/weights/waymo_nn_lane.npz) 与 [`waymo_nn_traj.npz`](../src/pbs/prediction/weights/waymo_nn_traj.npz)）是在未阻塞开发阶段基于多样化**合成语料**零样本训练得到的（见 [l3-validation.md §2](l3-validation.md)）。虽然零样本迁移在 Waymo 冻结片段上已优于传统运动学基线，但尚未经过大规模真实人类驾驶分布的锤炼。

### 2. GPU 实验与落地方案
1. **大规模真实切片构建**：从 Waymo Open Motion Dataset (WOMD v1.2) 原始分片中按场景 ID 严格 80/20 划分，滑窗提取 $10^5 \sim 10^6$ 量级的 `1.0 s (10 帧) → 4.0 s (40 帧)` 真实轨迹与局部车道样本（`waymo_train.npz` / `waymo_val.npz`）。
2. **两阶段重训与无缝替换**：保持 `PhysicsAnchoredResMLP (h256)` 网络结构与接口一字不动，在高级 GPU 上运行两阶段训练（Stage 1 时间加权 Smooth L1 预热 + Stage 2 异方差 Gaussian NLL 校准）及多随机种子重复实验（统计均值 ± 标准差误差棒），直接产出真实数据版轻量 `.npz` 权重。
3. **Data Scaling Curve（数据规模扩展曲线）**：
   - 在对数刻度训练集规模 $N \in \{10^3, 10^4, 10^5, 10^6\}$ 下分别训练同构 `h256` 模型；
   - 量化对比**预测精度（ADE / FDE）**、**概率校准度（Gaussian NLL 与 $1\sigma$ 经验覆盖率）**以及在合成 Failure Boundary 网格上的**跨域闭环碰撞率 / 误刹率**随真实数据量增长的收敛规律。
4. **核心论证价值**：用实证回答*“在模型容量科学固定为 `h256` 的前提下，真实交通大数据对长时域不确定度校准（$\sigma$）与闭环安全边界到底贡献了多少收益”*。

---

## 加码方向二：物理锚定深度集成（Deep Ensembles）与双源不确定度正交分解

### 1. 物理与概率动机
当前单模型 `NeuralPredictor` 输出的异方差标准差 $\sigma(x)$ 仅能刻画**偶然不确定度（Aleatoric Uncertainty）**——即传感器测量噪声与常规驾驶的固有随机性。然而，当遇到训练集罕见的极端切入或感知刚露头的残缺历史（Out-of-Distribution, OOD）时，单个神经网络极易“盲目自信”（给出错误的均值 $\mu$ 却伴随过小的 $\sigma$）。

### 2. 零改结构的 GPU 集成方案
1. **并行训练同构集成簇**：保持单网络 `h256` 结构完全不变，利用高级 GPU 并行训练 $M = 10 \sim 20$ 个独立初始化（不同随机种子 + Bootstrap 采样 + 差异化噪声增强）的 `PhysicsAnchoredResMLP` 成员模型。
2. **全方差公式正交分解（Law of Total Variance）**：
   线上推理时无需 PyTorch，在纯 NumPy 中将 $M$ 组权重堆叠做批量矩阵乘法，即可严格分离两类不确定度。原定 `M=10 <0.5ms` 是目标；2026-12-01 正式实验服务器/本机完整预测平均为 0.842/1.581ms，未达目标，见 [Idea2 验证](idea2_validation.md)：
   $$\sigma_{\text{total}, k}^2 = \underbrace{\frac{1}{M}\sum_{m=1}^{M} \sigma_{m, k}^2}_{\sigma_{\text{aleatoric}}^2 \text{（偶然：噪声与驾驶模糊性）}} + \underbrace{\frac{1}{M}\sum_{m=1}^{M} \left(\mu_{m, k} - \bar{\mu}_k\right)^2}_{\sigma_{\text{epistemic}}^2 \text{（认知：OOD 罕见工况与盲区初现）}}$$
3. **与闭环安全模块的联动检验**：
   - 将分解后的 $\sigma_{\text{total}}$（或针对性加权的 $\kappa_a \sigma_{\text{aleatoric}} + \kappa_e \sigma_{\text{epistemic}}$）直接喂入现有的 `PredictiveAssessor(uncertainty_scale=...)` 与 `StagedBrakingPolicy`；
   - 检验在**极端近距急切入**与 **2D LiDAR 盲区刚露头（仅 2~3 帧残缺历史）** 场景下，$\sigma_{\text{epistemic}}$ 是否能敏锐飙升并提前触发 `-2.5 m/s²` 舒适预制动，而在正常直行巡航时保持极低分歧以抑制误刹。

---

方向二正式训练及实验已完成，精度略有提升，但概率过覆盖、闭环未优于单成员 UA、LiDAR 半遮挡误刹仍存在；上述机制是待检验设想，不能解释成已证实的安全收益。完整证据见 [Idea2 验证](idea2_validation.md)。

## 加码方向三：面向 2D LiDAR 几何伪影的感知鲁棒训练（Perception-Aware Domain Randomization）

### 1. 核心痛点（打通上游 LiDAR 与中游 NN 的最后一公里）
`pbs.perception`（`exp08_lidar_perception.py`）的闭环实验暴露了一个极具代表性的真实痛点：
- 传统高斯白噪声（`GaussianObservationModel`）是零均值、各向同性且无遮挡截断的；
- 但真实白盒 2D LiDAR 在**邻道直行车进入半遮挡**时，可见边缘的收缩会导致 L-Shape 拟合框中心在 $0.2\text{ s}$ 内向本车道内侧系统性跳变 $0.5\sim 0.9\text{ m}$（非对称几何漂移），叠加卡尔曼跟踪确认延迟与相位滞后，不仅欺骗了 `CV / LR`，也会误导仅在干净轨迹与高斯白噪声上训练的常规 `NeuralPredictor` 产生“幽灵误刹”。

### 2. GPU 大规模仿真采样与训练方案
1. **批量生成带真实物理伪影的配对语料**：
   在服务端并行运行数万组参数化场景（含无遮挡切入、邻道双车全遮挡/半遮挡切入、邻道直行局部遮挡扫掠、不同线束密度 `360/720 beams` 与测距噪声）通过 `PerceptionPipeline`（射线求交 → 聚类 → L-Shape → KF 跟踪），采集真实的**感知航迹历史 → 上帝真值未来位移**配对数据集 `(lidar_track_history, lane_ctx) -> gt_future_xy`。
2. **训练感知鲁棒权重（`waymo_nn_lidar.npz`）**：
   依然沿用完全相同的 `h256` 网络结构，在 GPU 上用混合了干净轨迹与真实 LiDAR 伪影轨迹的数据集进行训练与 NLL 校准。
3. **预期物理机制与实验对比**：
   - 当网络观测到典型的“半遮挡入影框跳变 + 邻道纵向匀速”特征模式时，学会抑制虚假的横向均值外推（修正 $\Delta\mu_y$），同时适度放大横向不确定度 $\sigma_{\text{lat}}$；
   - 在 `exp08`（LiDAR 感知闭环）与 `exp09`（前后追尾博弈）上直接对比 `CV`、`NN (Clean/Gaussian)` 与 `NN-LiDAR`：验证其在**不牺牲真实遮挡切入提前量**的前提下，显著消除邻道半遮挡引发的幽灵误刹与后车追尾风险。

---

## 总结：三大 GPU 深化方向的架构兼容性对照

| 维度 | 方向一：Waymo 全量训练与 Scaling Law | 方向二：Deep Ensembles 双源不确定度分解 | 方向三：LiDAR 物理伪影鲁棒训练 |
| :--- | :--- | :--- | :--- |
| **为什么需要高级 GPU** | 几十万～百万级真实轨迹滑窗训练 + 多规模网格 × 多随机种子重复实验 | $M = 10 \sim 20$ 个独立模型并行两阶段 NLL 训练与超参网格校准 | 数万场景射线感知采样 + 伪影域随机化大规模混合训练 |
| **是否改动单网络结构** | **完全不改**（锁死帕累托最优 `h256`） | **完全不改**（同构 `h256` 成员集成） | **完全不改**（锁死 `h256`，仅替换训练分布） |
| **线上推理与环境依赖** | 导出单文件 `.npz`（`< 1.2 MB`），纯 NumPy 推理零依赖 | 纯 NumPy 零 PyTorch 运行时依赖；十成员服务器/本机平均 0.842/1.581ms（0.5ms 目标未达） | 导出 `waymo_nn_lidar.npz`，直接无缝接入 `NeuralPredictor(weights_path=...)` |
| **串联的系统模块** | `pbs.data (WOMD)` → `pbs.prediction` → `pbs.eval (Failure Boundary)` | `pbs.prediction` → `pbs.risk (UA-TTC)` → `pbs.sim (StagedBraking)` | `pbs.perception (2D LiDAR)` → `pbs.prediction` → `pbs.eval (Rear-End)` |
| **对现有测试与契约影响** | `pbs.types` 与现有 470+ 回归测试 **100% 零侵入** | 兼容 `latest` / `latest_std` 契约，**100% 向后兼容** | 独立权重文件按需加载，默认基准结果 **100% 不变** |
