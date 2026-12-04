# 方案三（LiDAR-Robust NN）RTX 5090 一键三连训实操交接手册

> **给接手 Agent 的阅读说明**：本文档是一份**直接照着执行就能完成全部 3 轮 GPU 训练、3 轮闭环 `exp10` 验收与结果打包**的实操手册。所有代码修改、单元测试、修复后相对位移标签（`label_mode="displacement"`）的两套正式数据集，以及一键总控脚本均已在本机 `feat/nn-lidar-robust` 分支准备就绪并打包完成。

---

## 1. 背景与本次三连训的核心改动

### 1.1 上一轮（纯 highD 修复前）归档与根因修复
- 旧版纯 highD 权重与日志已归档在 `outputs/logs/lidar_robust_nn/ablation_highd_only/`（作为报告里的 Stage 0 失败基线）。
- **已修复的核心物理根因（根因 1）**：旧标签用 `gt_future - obs_xy` 混入了不可观测的 **±2.0 m 车尾/车头可见面偏置**（导致 `std_lon(0.1 s) = 2.85 m`、`synth_ade_2s = 2.24 m`、`cut_in` 与 `lead_brake` 刹车偏晚撞车）。现已在 `experiments/generate_lidar_dataset.py` 中切换为 **`label_mode="displacement"`**（监督 `R(-obs_heading) @ (gt_future - gt_now)`），单测验证车尾扫描（`obs_err = 2.51 m`）的首步标签中位误差已降至 **`0.0000 m`**。
- **已新增二次叠噪开关（选项 3B）**：`experiments/train_lidar_neural.py` 新增 `--noise-prob` 参数（**不关闭 2D LiDAR Simulator 里的任何物理测距噪声与遮挡伪影**，只控制训练循环 `augment_batch` 里额外叠加的那层 30% 人工高斯白噪声），用于对比是否能把 $\sigma_{\text{lat}}$ 校准得更紧、进一步压低邻道 `1.0 m` 净空下的幽灵误刹与后车追尾。

### 1.2 本次三连训矩阵（全部锁死 `PhysicsAnchoredResMLP h256`，纯 NumPy `< 1.2 MB`）

| 轮次 | 权重输出名 | 使用数据集 | `--noise-prob` | 科学目的 |
| :---: | :--- | :--- | :---: | :--- |
| **Run 1** | `run1_highd_fixed.npz` | `run1_highd_{train,val}.npz`（60 路段纯 highD，Train `24,650` / Val `6,395`） | `0.3` | 对照已归档的旧纯 highD，隔离验证“修复 ±2 m 车尾偏置”的独立收益 |
| **Run 2** | `run2_highd_sim_n03.npz` | `run2_highd_sim_{train,val}.npz`（60 路段 highD + Simulator，Train `72,303` / Val `18,192`） | `0.3` | 主力候选版 #1：验证多域混合（`14.9%` 干净保底 + `34.1%` highD + `51.0%` 极限 LiDAR 伪影）的全面达标表现 |
| **Run 3** | `run3_highd_sim_n00.npz` | 与 Run 2 共用 `run2_highd_sim_{train,val}.npz` | `0.0` | 主力候选版 #2（3B）：保留全部 2D LiDAR 物理噪声与 50% 左右镜像，仅关闭训练循环 30% 二次人工叠噪，对比 $\sigma_{\text{lat}}$ 校准与邻道误刹抑制 |

---

## 2. 本机已就绪的文件与上传包清单

仓库根目录：`/Users/qianbt/Downloads/1CUHKSZstudy学习/AIE19/AIE1903/gabey`（分支 `feat/nn-lidar-robust`）

### 2.1 本次用到的核心代码与数据位置
- **已打包好的单文件上传包**：`data/plan3_batch/gabey-plan3-batch.tar.gz`（含全部代码 + 下述两套 `.npz` 数据集 + 一键总控脚本，约 `65 MB`）
- **两套正式数据集（均采用 `label_mode="displacement"`，按路段/场景严格 80/20 隔离）**：
  - `data/plan3_batch/run1_highd_{train,val}.npz`（`13.10 MB + 3.39 MB`，60 路段：48 Train / 12 Val）
  - `data/plan3_batch/run2_highd_sim_{train,val}.npz`（`37.15 MB + 9.32 MB`，`clean_mix 10,800` + `highd_lidar 24,650` + `lidar_cut_in 5,761` + `lidar_lead_brake 3,584` + `lidar_occluded_cut_in 12,217` + `lidar_partial_occlusion_straight 15,291`）
- **关键脚本**：
  - `experiments/run_plan3_batch.sh`：一键总控脚本（自动使用 `/ai/highd-runtime` 离线 Python 3.11 + PyTorch 2.7.1+cu128，依次跑完单测 → Run 1/2/3 训练 → 3 轮 `exp10 --n-stress 20` 闭环验收 → 生成汇总对比表 → 打包结果）
  - `experiments/train_lidar_neural.py`：GPU 两阶段训练封装（支持 `--noise-prob`）
  - `experiments/exp10_lidar_robust_nn.py`：闭环验收脚本（`exp08` 5 经典案例 + `3 × 20 = 60` 场景留出 LiDAR 压力网格 + `rear_end` 后车追尾）
  - `experiments/summarize_plan3_batch.py`：自动汇总 3 轮开环 + 闭环对比表（`comparison_train.csv` / `comparison_closed_loop.csv` / `comparison_summary.md`）

---

## 3. CUHKSZ 算力集群（RTX 5090）实操步骤

> **前提**：沿用已验证跑通的离线运行时方案（`pytorch-gpu / 1.13.1-cuda11.4-py38` 容器 + 单卡 `1*GPU*5090` + 挂载文件存储 `/ai/gabey` + 离线 Python `3.11.18` & `PyTorch 2.7.1+cu128` 解压至临时盘 `/ai/highd-runtime`）。

### Step 1：上传项目批量包到 `/ai/gabey`
1. 在平台创建或进入已运行环境的 **Mlab → Files → gabey**（即 `/ai/gabey`）。
2. 点击 **Upload**，上传本机文件：
   `gabey/data/plan3_batch/gabey-plan3-batch.tar.gz`（约 `65 MB`，单文件直传无需分卷）。
3. *(若为新开的容器，先确认 `/ai/highd-runtime/python/bin/python3.11` 是否已解包；若未解包，按你既有的离线环境手册先合并 `/ai/gabey/highd-env.part-*` 并解压到 `/ai/highd-runtime`。)*

### Step 2：在 Jupyter Terminal 解包并执行一键三连训（总耗时预计 6～10 分钟）
打开 **Files → New → Terminal**，复制整段执行：

```bash
(
  set -e
  # 1. 解压到临时盘高速工作目录
  WORK=/ai/plan3-run
  rm -rf "$WORK"
  mkdir -p "$WORK"
  tar -xzf /ai/gabey/gabey-plan3-batch.tar.gz -C "$WORK"
  cd "$WORK"

  # 2. 一键执行：5090 CUDA 自检 -> 3 项单测 -> Run 1/2/3 训练 + exp10 闭环验收 -> 汇总表 -> 结果打包
  RUNTIME_DIR=/ai/highd-runtime \
  WORK_DIR="$WORK" \
  OUT_TAR=/ai/plan3-batch-results.tar.gz \
  N_STRESS=20 \
  bash experiments/run_plan3_batch.sh
)
```

> **提示**：脚本会自动在终端打印完整的 3 轮开环 + 闭环对比表（并保存于 `outputs/plan3_batch/comparison_summary.md`），最后自动生成并校验 **`/ai/plan3-batch-results.tar.gz`**。

### Step 3：（顺手 10 秒，为后续接入 Waymo 探路）
在同一个 Terminal 顺便检查平台是否具备 Waymo 下载条件（记下结果即可，不耽误当前结果下载）：
```bash
curl -I --connect-timeout 5 https://storage.googleapis.com || echo "NO_GOOGLE_ACCESS"
```
同时在平台左侧「存储管理 → 公共数据」看一眼是否有学校预存的 Waymo 数据。

### Step 4：下载结果包 & 立刻回收机器（⚠️ 务必执行！）
1. 在 Jupyter **Files 顶层**（`/ai`）勾选 **`plan3-batch-results.tar.gz`** 点击 **Download**（约 `5～8 MB`）。
2. 在本机 Mac 终端校验压缩包完整：
   ```bash
   gzip -t ~/Downloads/plan3-batch-results.tar.gz && tar -tzf ~/Downloads/plan3-batch-results.tar.gz | head -n 40
   ```
3. 确认下载完整后，**立刻回到算力平台「开发环境 → 更多 → 回收」释放 RTX 5090 资源**，避免浪费机时配额。

---

## 4. 拿到结果后的选优标准与入库落地（供接手 Agent 研判）

解压 `plan3-batch-results.tar.gz` 后，首先查看 `plan3_batch/comparison_summary.md`（以及 `comparison_train.csv` / `comparison_closed_loop.csv`），按以下 **4 条门禁** 从 Run 2 与 Run 3 中选出最终权重：

1. **干净开环门禁**：`eligible == True` 且 `synth_ade_2s <= 0.35 m`（对比修复前纯 highD 的 `2.24 m`，应已彻底恢复到与 `nn_clean` `0.23 m` 同量级）；
2. **邻道半遮挡幽灵误刹抑制**：在 `stress_partial_occlusion`（20 场景留出网格）上，`po_phantom_rate`、`po_brake_steps` 和 `po_rear_col` 显著低于 `nn_clean`（`90%` / `11.05` 步）与 `nn_clean_ua`（`95%` / `27.8` 步）；
3. **高危避撞不退化**：
   - 经典 `cut_in` 案例 `canon_cutin_col == False`（修复前纯 highD 为 `True`）；
   - `stress_occluded_cut_in` 与 `stress_noisy_lead_brake` 的前撞率与 `safe_both` 持平或优于 `nn_clean`；
4. **选定最佳 `κ` 与权重入库**：
   - 对比 `nn_lidar (κ=0.0)`、`nn_lidar_ua05 (κ=0.5)`、`nn_lidar_ua10 (κ=1.0)`（特别观察 Run 2 vs Run 3 在 `κ=0.5` 下的后车追尾率与误刹率差异）；
   - 将胜出的单个 `.npz`（`< 1.2 MB`）复制为仓库正式权重：
     ```bash
     cp <winner_ckpt>.npz src/pbs/prediction/weights/waymo_nn_lidar.npz
     ```
   - 保留全部 3 轮日志至 `outputs/logs/lidar_robust_nn/plan3_batch/`，与已归档的 `ablation_highd_only/` 共同构成完整的 4 阶段消融证据（旧纯 highD → Run 1 修复标签纯 highD → Run 2 highD+Sim → Run 3 highD+Sim 无二次叠噪）。

### 后续接入 Waymo（预留，不阻塞本次落地）
若 Step 3 确认后续可获取 `5~15` 个 WOMD v1.2 `training` `.tfrecord` 分片（约 `1.5~4.5 GB`），直接复用 `generate_lidar_dataset.py --womd-tfrecord-dir <WOMD_DIR> --womd-limit 800`（自动黑名单 `tests/fixtures/` 中 12 条测试 `scenario_id`）补跑一轮 **Run 4（highD + Waymo + Simulator 三源混训）** 即可，无需修改任何训练或评测代码。
