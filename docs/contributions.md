# Contributions

每周更新一次（周日前）。写具体产出（PR / 文件 / 图），不写「参与讨论」。

## 最终贡献与权重汇总（对齐 Final Report §4）

| 成员 | 角色与模块 | 核心产出（PR / 模块 / 实验） | 权重 |
| --- | --- | --- | ---: |
| **黄子昱 · Huang Ziyu (A)** | 场景与数据 (`pbs.data`, `pbs.perception`) | 参数化 `cut_in`/`lead_brake`/`crossing` 与五次多项式换道（PR #4）；CA 评测底座与固定预测切片（PR #7, #9）；WOMD 读取器、40 切入窗口全审计与真实回放 `exp07`（PR #16, #21）；Waymo 百万窗口数据规模实验（PR #28）；白盒 2D LiDAR 感知前端与闭环对照 `exp08`（PR #24） | 1.0 |
| **华富培 · Hua Fupei (P)** | 预测与风险 (`pbs.prediction`, `pbs.risk`) | L1 `CV`、TTC 与 `ReactiveAssessor`/`PredictiveAssessor`；L2 `CA`/`CTRV`/`Oracle` 与 `exp01`（PR #10）；L3 `LR` 窗口拟合（PR #11）；物理锚定残差 MLP 与不确定度膨胀 Swept TTC（PR #22）；后车追尾双向安全分析 `exp09`（PR #23）；十成员深度集成（PR #27）及最终 Waymo–LiDAR 合并集成微调与联合门禁验收（PR #32） | 1.0 |
| **钱北桐 · Qian Beitong (C)** | 仿真与控制 (`pbs.sim`, `pbs.demo`) | 闭环 `run_sim`、滞回制动、延迟缓冲、步内刹停与连续子步碰撞及缺失观测契约（PR #3）；2.5D 交互回放演示与 L3 多源对比升级（PR #6, #26, #30）；定向矩形碰撞与 Swept TTC 全链路评测对齐（PR #12, #13）；L3 并行规范、双档 Jerk 分级制动、高斯观测噪声、弯道缓存及帧级看门狗容错协调器（PR #15, #17, #20）；`highD`/WOMD LiDAR 场景适配器、五轮消融抗噪预测器 `waymo_nn_lidar.npz` 与 `exp10` 压力测试（PR #29）；合并集成数据配平与训练流水线入口（PR #32 基础提交） | 1.0 |
| **于嘉 · Yu Jia (D)** | 评测与统筹 (`pbs.eval`, `pbs.systems`, `pbs.demo`) | 项目骨架、系统注册表、反事实标定器与矩阵扫描框架（PR #8）；`15 s / 19 s` 双窗口三分类评分规则及窗口复验、`exp02`/`exp03`/`exp05` 全量实验、结果与复现文档（PR #14, #18）；仓库维护与 PR 审核合并；实验门户与含实时模型预测的 14 页展示幻灯片（PR #31, #33, #34）；最终报告统稿 | 1.0 |
| **合计** | | | **4.0** |

---

## 周度与阶段提交记录

| 周 | C（钱北桐） | P（华富培） | A（黄子昱） | D（于嘉） |
| --- | --- | --- | --- | --- |
| W4–W7 | M3 L1 交付（PR #3）：闭环 `pbs/sim/{simulator,policy,collision}.py`（`run_sim`、滞回制动、步内停车、子步碰撞、`MissingObservationError`）、`examples/c_smoke.py`、`tests/test_{policy,simulator}.py`、`docs/C_baseline.md` | M2 L1 交付：`ConstantVelocityPredictor`、`ReactiveAssessor`/`PredictiveAssessor`、TTC、`experiments/exp00_l1_baseline.py`、`docs/l1-validation.md` | M1 交付（PR #4）：`pbs/data/{scenarios,loader}.py`（quintic 换道 + `cut_in`/`lead_brake`/`crossing` 三类场景 + 横向加速度过滤 + 96 场景网格，47% benign）；`experiments/exp00_scenarios.py`（3 图 + CSV + 汇总）；`tests/test_data.py`（31 项）；`docs/scenarios.md`、`docs/A_baseline_handoff.md` | 仓库初始骨架、`pbs/types.py` 冻结接口、反事实 `is_benign` 与基础评测指标 |
| W9–W10 | 2.5D 浏览器切入对比演示（PR #6）：`pbs/demo/{server,service,scene,assessors}.py` 与前端双面板同步播放、`examples/cut_in_demo.py`、`docs/cut_in_demo.md` | | | `run_matrix` / trade-off / rescue rate / 四边界图（PR #8）；`exp02`、`exp03`、`exp05` 的 `--quick`（场景用 A 的 `make_scenario` / `scenario_set`） |
| W11 | L2 定向矩形（OBB）分离轴连续扫掠碰撞与 12 场景闭环验证（PR #12：`experiments/c_l2_closed_loop.py`、`docs/C_L2_closed_loop.md`）；统一全仓 L2 OBB/滞回评测基线与 Swept TTC 风险几何（PR #13） | `ConstantAccelPredictor`、`CTRVPredictor`、`OraclePredictor`（PR #10：`tests/test_l2_predictors.py`、`exp01_predictor_ade.py`、`docs/l2-validation.md`）；`LinearRegressionPredictor` 窗口位置拟合（PR #11：`tests/test_l3_predictors.py`、`docs/l3-validation.md`） | CA 评测底座（PR #7, #9）：`cut_in` 的 `a_cutter` 纵向加速度、`Trajectory.accel` 解析真值、`CA_GRID`/`ca_scenario_set()`（12 场景，6/6）、`prediction_slices()` 固定切片；修 exp00 的 `min_dist`/`collision` 口径（96 场景 52 dangerous / 44 benign，1 个 marginal）；`tests/test_data.py` 40 项；`docs/CA_scenario_support.md` | |
| W12 | L3 四人并行架构总纲与神经网络/双档 Jerk/容错规范（PR #15, #20）；`StagedBrakingPolicy` 双档 Jerk 分级制动、车身尺寸参数化、`GaussianObservationModel`、弯道弧长缓存及 `FrameFailsafeCoordinator` 帧级看门狗容错协调器（PR #17, #20） | Option-B 物理锚定残差 MLP（纯 NumPy 推理）与不确定度膨胀 Swept TTC（PR #22：`pbs/prediction/{features,neural}.py`、`train_waymo_neural.py`）；后车跟驰追尾双向安全评测 `exp09`（PR #23：`pbs/eval/rear_end.py`） | L3 Waymo（PR #16, #21）：8 分片 / 2321 记录的 CRC 核验与筛选；`womd.py`、loader、官方 descriptor；5+5 首批和 2 个说明快照；40 切入窗口全审计；`exp07_real_clip.py` 三图 + CSV；真实危险案例 CV 提前 0.3 s、误刹案例如实披露；NPZ 无原始数据依赖测试；`L3_waymo_case_study.md` 与 `L3_A_handoff.md` | M3 草稿（PR #14, #18）：`docs/results.md`、`docs/reproducibility.md`；评分改为 15 s 决策窗口 + 19 s 结果窗口、场景分 dangerous / late_contact / benign 三类（定义由 A、C 于 2026-11-24 确认并写入共享文档），`experiments/check_outcome_window.py` 及净增 16 项测试，exp02/03/05 重跑并更新结果文档 |
| W13 | L3 英文交互回放升级（PR #26, #30：离线 Waymo、NN-UA 包络、后车追尾与 LiDAR 对照）；`highD`/WOMD LiDAR 适配器、五轮消融抗噪预测器 `waymo_nn_lidar.npz` 与 `exp10` 20-seed 压力评测（PR #29）；Waymo–LiDAR 合并数据集构建、开环/闭环验收脚本与跨平台训练指南（PR #32 基础提交 `a95a2ca`） | 十成员深度集成与方差分解（PR #27：`pbs/prediction/ensemble.py`、`deep_ensemble_h256.npz`）；RTX 5090 上 60/40 与 75/25 十成员合并微调、认知不确定度对齐与联合门禁验收交付（PR #32：`plan3_merged_ensemble_h256.npz`） | 白盒 2D LiDAR 感知前端与闭环对照 `exp08`（PR #24：`pbs/perception/`、`lidar_review_validation.md`）；真实 Waymo 1k–1M 窗口四档规模 × 3 种子缩放实验与边界碰撞分析（PR #28：`artifacts/waymo_scaling_million/`） | 实验门户 `pbs.demo/portal` 与含实时模型预测及交通动画的 14 页展示幻灯片（PR #31, #33, #34）；全量实验矩阵运行、PR 审核合并与最终报告统稿 |

---

## 补充阶段记录

2026-11-24，A（黄子昱）：PR #16 评审后续修复（PR #21）——旧状态快照移至明确归档；外部课程数据缺失的测试明确 skip；新增无下载依赖的 CSV loader 单元测试；验证有数据环境 408 passed、干净克隆 406 passed / 2 skipped，并同步验收前提。

2026-11-27，A（黄子昱）：2D LiDAR 扩展（PR #24）——新增 `pbs.perception` 的射线扫描、欧氏聚类、L-Shape 最小方差框拟合、多目标 KF 跟踪；为 `run_sim` 添加可选感知入口，保留真值碰撞与默认轨迹模式；新增双车遮挡场景、exp08 真值 / 雷达对照、可拖动的自包含网页、CSV / JSON / 俯视图及中文说明。没有修改队友 `feat/ext-rear-end-safety` 的防追尾实现。自动验证与人工复核边界见 AI 使用记录。

2026-12-01，A（黄子昱）：PR #24 评审修订——分离检测框几何轴与轨迹运动航向，排除未确认样本并补 CTRV / NN 特征回归；调整聚类门限、逐样本诊断标记、制动持续时间输出和规格范围。同步 C L3 / 后车 main，后车代码未修改。七系统五案例对照、环境说明和评审证据见 `lidar_review_validation.md`。

2026-12-04，C（钱北桐）：PR #29 抗 LiDAR 噪声预测器交付与评审修订——新增 `highD` 60 段高速录音与 WOMD 15 训练分片 2D LiDAR 场景适配器，通过 Run 0 → Run 4 五轮消融修复绝对残差 `±2 m` 保险杠偏置为车体局部真值位移标签（2 s 验证 ADE 下降 53.8%），补充评测随机种子硬隔离、M1 模块分层隔离与交付权重 SHA-256 回归测试（`plan3_lidar_nn_validation.md`）；同日提交十成员合并集成配平构建与训练入口（`plan3_merged_ensemble_guide.md`）。

2026-12-06，P（华富培）与 D（于嘉）：PR #32 交付通过开环（Waymo 4 s ADE 1.2194 m）与 `exp10` 闭环联合门禁的最终 75/25 微调十成员集成模型（`plan3_merged_ensemble_h256.npz`，学校 RTX 5090 全量回归 729 passed / 3 skipped）；PR #31 / #33 / #34 集成浏览器实验门户、14 页英文展示幻灯片与最终模型看板。
