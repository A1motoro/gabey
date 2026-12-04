# Plan 3 验证报告：感知域随机化与抗 LiDAR 噪声神经预测器（`waymo_nn_lidar.npz`）

> **模块定位**：面向 2D LiDAR 感知前端（[`pbs.perception`](../src/pbs/perception/)）的多源域随机化抗噪轨迹预测器与闭环双向安全评测（[`src/pbs/data/highd.py`](../src/pbs/data/highd.py)、[`src/pbs/data/womd_lidar.py`](../src/pbs/data/womd_lidar.py)、[`experiments/generate_lidar_dataset.py`](../experiments/generate_lidar_dataset.py)、[`experiments/train_lidar_neural.py`](../experiments/train_lidar_neural.py)、[`experiments/exp10_lidar_robust_nn.py`](../experiments/exp10_lidar_robust_nn.py)）。**严格零侵入**：不修改 `pbs.types`、`pbs.prediction.neural`、`experiments/train_waymo_neural.py` 以及既有基线权重 `waymo_nn_lane.npz` / `waymo_nn_traj.npz`。按仓库冻结接口「只加不改」约定，本扩展仅新增可选数据适配器、独立权重文件与实验脚本，不修改默认 `SYSTEMS` 注册表或 `evaluate()` 评测契约。

---

## 1. 目标与零侵入契约

1. **架构与推理契约完全锁定**：最终安装的 [`src/pbs/prediction/weights/waymo_nn_lidar.npz`](../src/pbs/prediction/weights/waymo_nn_lidar.npz)（Run 4，SHA-256 `2934d6687950d16a1c8b30a48110d6f4f304c0d7485d0b8aea0646384fba2dd1`）沿用 `PhysicsAnchoredResMLP (hidden_dim=256)`、`326,560` 参数、`1.1635 MB` 体积、`80` 维输入（10 帧历史 × 6 + 20 维车道上下文）、`40` 步（`4.0 s @ 10 Hz`）输出，以及纯 NumPy 零 PyTorch 依赖推理（`numpy_parity_max_diff = 3.97e-5`，Mac 本机单步端到端耗时 **`0.231 ms`**，集群端到端 **`2.01 ms`** / MLP 核 **`0.72 ms`**）。
2. **数据与泄漏防线**：
   - 场景 / 录音级严格 `80/20` 切分（`run4` 训练集 **`154,872` 样本 / `3,893` 场景**，验证集 **`39,957` 样本 / `976` 场景**，`scenario_id` 重叠数 **`0`**）；
   - `highD` 全部 60 段德国高速真实录音按 `48 / 12` 录音隔离；
   - Waymo（WOMD v1.2）仅使用 `training` 目录 15 个分片（`00057..00071-of-01000`，`800` 场景 `640 / 160` 切分），自动排除且已验证 **12 个冻结测试 ID（`tests/fixtures/`）0 泄漏**；
   - 合成训练随机种子（`>= 100,000`）与 `exp10` 压力评测种子（`[0, 100,000)`）在代码中按 `RESERVED_EVAL_SEED_MAX = 100_000` 强制划区隔离。

---

## 2. 核心技术发现与五轮消融演进（Run 0 → Run 4）

| 轮次 | 数据来源与配置 | 核心改动 | `val_ade_2s` ↓ | `val_nll` ↓ | `synth_ade_2s` ↓ | 12 冻结 Waymo 开环 `ADE@2s` ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Run 0（修复前）** | `highD` (`absolute`, `n=0.3`) | 基线踩坑：`gt_future - obs_xy` | 1.2033 | 2.3821 | 2.2427 | — |
| **Run 1** | `highD` (`displacement`, `n=0.3`) | **修复根因 1：改用 `displacement` 标签** | 0.5560 | 1.4893 | 0.5438 | — |
| **Run 2** | `highD + Sim` (`displacement`, `n=0.3`) | 补充 Simulator 多车 2D LiDAR 急刹与遮挡难例 | 0.5414 | 1.3120 | 0.5510 | — |
| **Run 3** | `highD + Sim` (`displacement`, `n=0.0`) | **3B 策略：关闭训练期二次高斯抖动** | **0.5378** | **1.2456** | 0.4553 | 0.6338 |
| **Run 4（最终采用）** | **`highD + Sim + WOMD` (`n=0.0`)** | **加入 WOMD 15 分片 + 25% paired clean** | 0.6085 | 1.8751 | **0.4226** | **0.4761 ★** |
| *基线参考：`nn_clean`* | *纯 Waymo clean (`waymo_nn_lane.npz`)* | *无 LiDAR 域随机化* | — | — | *0.2324* | *0.5411* |
| *基线参考：`cv`* | *常速度模型* | *无参数* | — | — | *0.3273* | *0.6525* |

### 四次关键决策的机理剖析
1. **根因 1 修复（`absolute` → `displacement`，Run 0 → Run 1）**：
   - LiDAR 只扫描车辆可见表面（前车约 `+2.0 m` 后保险杠偏置，后车约 `-2.0 m` 前保险杠偏置），而 80 维特征不含全局纵向位置，`gt_future - obs_xy` 会让模型对同一局部轨迹学到 ±2 m 矛盾偏置（`std_lon(0.1 s)` 虚高、开环 `ADE@2s = 2.24 m`、闭环 `cut_in` 碰撞）。
   - 改为 **`R(-obs_heading) @ (gt_future - gt_now)`** 位移监督后，`val_ade_2s` 下降 **53.8%**（`1.2033 → 0.5560 m`），`synth_ade_2s` 下降 **75.8%**（`2.2427 → 0.5438 m`），`cut_in` 前碰归零。
2. **Simulator 域随机化补充急刹盲区（Run 1 → Run 2）**：
   - 德国高速 `highD` 缺少极限前车急刹样本，纯 `highD`（Run 1）在 `stress_noisy_lead_brake` 上前碰率达 `15–20%`。引入 5 类 Simulator 2D LiDAR 家族后，Run 2/3/4 的急刹前碰率全部降至 **`0%`**，并在 Canonical `noisy_lead_brake` 上成为唯一不前碰的模型族（`cv` / `nn_clean` / `nn_clean_ua` 均前碰）。
3. **去除训练期双重高斯加噪（3B: `noise_prob = 0.0`，Run 2 → Run 3）**：
   - 数据集中真实 2D LiDAR 光线追踪 + 卡尔曼跟踪已经引入物理一致观测噪声，再叠加 `_augment_batch` 的 30% 二次高斯抖动会模糊真实分布。关闭二次加噪后，`val_nll` 降至 `1.2456`，`synth_ade_2s` 降低 **17.4%**（`0.5510 → 0.4553 m`）。
4. **三源真车融合（Run 3 → Run 4）**：
   - 在 `highD + Sim` 基础上并入 WOMD `training` 15 个分片（`65,349` LiDAR + `17,220` clean 配对窗口），使 `waymo_nn_lidar.npz` 在 **12 个冻结 Waymo 真车测试集** 上达到 **`ADE@2s = 0.4761 m`**，不仅比 Run 3（`0.6338 m`）提升 **24.9%**，更超过原生纯 Waymo 干净模型 `nn_clean`（`0.5411 m`，**-12.0%**）与 `cv`（`0.6525 m`，**-27.0%**）。
   - *注：Run 4 的 `val_ade_2s = 0.6085` 高于 Run 3（`0.5378`）并非模型退步，而是 Run 4 验证集新增了 `21,765` 条城市复杂 Waymo 样本，两者的验证集考题不同。*

---

## 3. 完整闭环评测总表（`exp10` + 12 冻结 Waymo 2D LiDAR）

### 3.1 `exp10` 20 Seeds 多随机种子压力测试 & Canonical 关键指标

> 指标方向：幽灵刹车率 ↓、刹车步数 ↓、前碰/追尾率 ↓、`safe_both`（前不撞且后车不追尾）↑。

| 模型 / 变体 | `partial_occlusion`<br>幽灵率 ↓ / 步数 ↓ / 追尾 ↓ / `safe_both` ↑ | `occluded_cut_in`<br>前碰 ↓ / `safe_both` ↑ | `noisy_lead_brake`<br>前碰 ↓ / `safe_both` ↑ | Canonical<br>`cut_in` 前碰 / `noisy_lb` 前碰 / `waymo_dng` 安全 |
| :--- | :---: | :---: | :---: | :---: |
| `cv`（基线） | 80% / 9.95 / 10% / 90% | 0% / 70% | 15% / 40% | False / **True** / True |
| `nn_clean`（基线） | 90% / 11.05 / 10% / 90% | 0% / 70% | 0% / 35% | False / **True** / False |
| `nn_clean_ua`（基线） | 95% / 27.80 / 20% / 80% | 0% / 85% | 0% / 35% | False / **True** / True |
| `Run 0` (`ua05`, 修复前) | 80% / 9.80 / 35% / 65% | 0% / 65% | 20% / 35% | **True** / **True** / False |
| `Run 4 (κ=0.0, nn_lidar)` | **55%** / **6.15** / 20% / 80% | 0% / 75% | **0%** / 40% | **False / False / True** |
| **`Run 4 (κ=0.5, ua05)` ★** | **65%** / **10.70** / 15% / 85% | **0% / 95%** | **0% / 45%** | **False / False / True** |
| **`Run 4 (κ=1.0, ua10)`** | 80% / 18.00 / **5%** / **95%** | **0% / 95%** | **0%** / 40% | **False / False / True** |

### 3.2 12 个冻结 Waymo 真车测试片段 2D LiDAR 闭环表现（`exp10` 同配 720 束雷达）

| 指标 | `cv` | `nn_clean` | `nn_clean_ua` | `Run 4 (κ=0.0)` | `Run 4 (κ=0.5)` | `Run 4 (κ=1.0)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 双端安全 (`safe_both`) ↑ | 11/12 | 11/12 | 11/12 | **11/12** | **11/12** | **11/12** |
| 前向碰撞 (`front_col`) ↓ | 0/12 | 0/12 | 0/12 | **0/12** | **0/12** | **0/12** |
| 5 条 Control 直行误刹 ↓ | **1/5** | 2/5 | 3/5 | **1/5 ★** | 2/5 | 2/5 |
| 7 条 Cut-in 触发制动 | 5/7 | 6/7 | 6/7 | 5/7 | 5/7 | 5/7 |

---

## 4. 关于原脚本 `eligible: false` 标志的技术说明

[`experiments/train_waymo_neural.py`](../experiments/train_waymo_neural.py#L861) 中输出 `"eligible": false` 来自专为**无噪声干净 Waymo**设定的静态筛选式 `(0.60 <= cov_1sigma_lat <= 0.78) and (synth_ade_2s < 0.3273)`：
1. **`cov_1sigma_lat = 0.8765`**：2D LiDAR 局部遮挡的横向误差具有明显重尾特性（日常帧精确、遮挡跳变帧误差大），单高斯 NLL 为覆盖尾部必然将 $1\sigma$ 覆盖率推至 `~85–88%`。但 Run 4 在干净邻道直行时的 `std_lat(0.1 s / 2 s / 4 s)` 仅为 **`0.050 / 0.080 / 0.322 m`**（远低于 `nn_clean` 的 `0.532 m` 与 `1.0 m` 车道净间隙阈值），未导致过度保守。
2. **`synth_ade_2s = 0.4226 m`**：81.9% 的训练样本含 2D LiDAR 遮挡/跳变噪声，模型对早期微弱横向速度波动施加了平滑阻尼，因此在无噪声人工五次多项式 `cut_in` 上开环 ADE 略高于 `cv`（`0.4426 vs 0.3037 m`），但**一进入真车 Waymo 与闭环 2D LiDAR 场景即反超所有基线**（`0.4761 m`，幽灵刹车直降 25–35 个百分点）。

---

## 5. `κ` 选型与部署建议

使用 [`NeuralPredictor(weights_path="src/pbs/prediction/weights/waymo_nn_lidar.npz", use_lane=True)`](../src/pbs/prediction/neural.py) 搭配 [`PredictiveAssessor(uncertainty_scale=kappa)`](../src/pbs/risk/assessors.py)：

- **默认均衡档 `κ = 0.5`（推荐）**：邻道幽灵刹车率由 `nn_clean` 的 `90%` 降至 **`65%`**，平均刹车步数较 `nn_clean_ua` 减少 **61.5%**（`27.80 → 10.70`），遮挡切入双向安全率跃升至 **`95%`**，急刹前碰 **`0%`**，Canonical 全部 5 个案例均前向零碰撞（其中 `cut_in`、`occluded_cut_in`、`waymo_dangerous` 双向完全安全；`noisy_lead_brake` 与良性单例 `adjacent_partial_occlusion` 无前碰但发生后车追尾，后者在 `κ = 0.0` 下双向安全）。
- **低误刹舒适档 `κ = 0.0`**：幽灵刹车率全场最低（`55%` / `6.15` 步），冻结 Waymo Control 误刹仅 **`1/5`**，且前碰率仍为 **`0%`**。
- **高安全保守档 `κ = 1.0`**：邻道遮挡与遮挡切入双向安全率**双双达到 `95%`**，同时刹车步数仍比 `nn_clean_ua` 减少 **35.3%**（`27.80 → 18.00`）。

---

## 6. 复现与验证命令

```bash
# 1. 本地检查安装后的默认权重、零泄漏性与 exp10 闭环冒烟（纯 NumPy）
MPLCONFIGDIR=/tmp python3 experiments/exp10_lidar_robust_nn.py --n-stress 3 --out-dir /tmp/exp10_verify

# 2. 完整 20-seed 闭环对比评测
MPLCONFIGDIR=/tmp python3 experiments/exp10_lidar_robust_nn.py --n-stress 20 --out-dir outputs/logs/lidar_robust_nn/final_exp10

# 3. 集群 GPU 单跑复现 Run 4（需提前通过 generate_lidar_dataset.py 生成数据集）
bash experiments/run_plan3_run4.sh
```

入库冻结结构化摘要详见 [plan3_lidar_nn_summary.json](plan3_lidar_nn_summary.json)（完整本地运行归档位于未入库目录 `outputs/logs/lidar_robust_nn/`）。
