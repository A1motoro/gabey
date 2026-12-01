# Contributions

每周更新一次（周日前）。写具体产出（PR / 文件 / 图），不写「参与讨论」。

| 周 | C | P | A | D |
| --- | --- | --- | --- | --- |
| W11（P L3） | | `LinearRegressionPredictor` 窗口位置拟合；`tests/test_l3_predictors.py`；exp01 `--include-lr` 五模型同切片 CSV/图；`docs/l3-validation.md` | | |
| W11（P L2） | | `ConstantAccelPredictor`、`CTRVPredictor`、`OraclePredictor`；`tests/test_l2_predictors.py` 与原跳过用例；`exp01_predictor_ade.py` 同切片误差 CSV/图；`docs/l2-validation.md` 与接口追加约定 | | |
| W4 | | | M1 交付：`pbs/data/{scenarios,loader}.py`（quintic 换道 + `cut_in`/`lead_brake`/`crossing` 三类场景 + 横向加速度过滤 + 96 场景网格，47% benign）；`experiments/exp00_scenarios.py`（3 图 + CSV + 汇总）；`tests/test_data.py`（31 项）；`docs/scenarios.md`、`docs/A_baseline_handoff.md` | |
| W12 | | | | M3 草稿：`docs/results.md`（F2 / F3 / F4 的 claim → evidence → limitation，quick 模式）、`docs/reproducibility.md`；15 s 评分窗口对 benign 标签和误刹计数的影响实测（PR #14）；评分改为 15 s 决策窗口 + 19 s 结果窗口、场景分 dangerous / late_contact / benign 三类（`pbs/eval/{counterfactual,metrics,sweep}.py`、`experiments/{scenario_sets,matrix_setup,exp02,exp03,exp05}`，定义已由 A、C 于 2026-11-24 确认，并写入 `docs/scenarios.md`、`docs/spec.md`、`docs/l2-baseline.md`、`docs/interfaces.md`），`experiments/check_outcome_window.py` 及 `tests/test_sweep.py`、`tests/test_scenario_sets.py` 净增 16 项测试，exp02/03/05 `--quick` 重跑并更新结果文档（叠在 PR #14 上的独立 PR） |
| W10 | | | | `run_matrix` / trade-off / rescue rate / 四边界图；`exp02`、`exp03`、`exp05` 的 `--quick`（场景用 A 的 `make_scenario` / `scenario_set`） |
| W11 | | | CA 评测底座：`cut_in` 的 `a_cutter` 纵向加速度、`Trajectory.accel` 解析真值、`CA_GRID`/`ca_scenario_set()`（12 场景，6/6）、`prediction_slices()` 固定切片；修 exp00 的 `min_dist`/`collision` 口径（96 场景 52 dangerous / 44 benign，1 个 marginal）；`tests/test_data.py` 40 项；`docs/CA_scenario_support.md` | |
| W12（11-23） | | | L3 Waymo：8 分片 / 2321 记录的 CRC 核验与筛选；`womd.py`、loader、官方 descriptor；5+5 首批和 2 个说明快照；40 切入窗口全审计；`exp07_real_clip.py` 三图 + CSV；真实危险案例 CV 提前 0.3 s、误刹案例如实披露；NPZ 无原始数据依赖测试；`L3_waymo_case_study.md` 与 `L3_A_handoff.md` | |

2026-11-24，A：PR #16 评审后续修复——旧状态快照移至明确归档；外部课程数据缺失的测试明确 skip；新增无下载依赖的 CSV loader 单元测试；验证有数据环境 408 passed、干净克隆 406 passed / 2 skipped，并同步验收前提。

2026-11-27，2D LiDAR 扩展（本次用户负责）：新增 `pbs.perception` 的射线扫描、欧氏聚类、L-Shape 最小方差框拟合、多目标 KF 跟踪；为 `run_sim` 添加可选感知入口，保留真值碰撞与默认轨迹模式；新增双车遮挡场景、exp08 真值 / 雷达对照、可拖动的自包含网页、CSV / JSON / 俯视图及中文说明。没有修改队友 `feat/ext-rear-end-safety` 的防追尾实现；不计为用户完成了队友工作。自动验证与人工复核边界见 AI 使用记录。

2026-12-01，PR #24 评审修订：分离检测框几何轴与轨迹运动航向，排除未确认样本并补 CTRV / NN 特征回归；调整聚类门限、逐样本诊断标记、制动持续时间输出和规格范围。同步 C L3 / 后车 main，后车代码未修改。七系统五案例对照、环境说明和评审证据见 `lidar_review_validation.md`。
