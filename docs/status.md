# 仓库状态更新 — 2026-12-01：Idea2 正式训练及实验完成

当前 main 已合入 C 的三级制动底座（#17）、P 的神经网络与 UA-TTC（#22）、
防后车追尾评估（#23）及白盒 2D LiDAR（#24）。实现与各自限制分别见
[L3 总纲](L3_global_guide.md)、[L3 验证](l3-validation.md)、
[防追尾报告](rear_end_validation.md)及 [LiDAR 说明](2d_lidar_guide.md)。
以下 Idea2 是本分支交付，PR #27 尚待团队验证与批准，不代表已合入 main。

P 的 Idea2 已完成 RTX 5090 十成员 h256 训练，产出独立集成权重并保留既有接口。
402 闭环 / 32160 已执行决策 / 30 Waymo 切片通过服务器和本机验收；本机完整复跑
的碰撞、误刹与决策动作一致。首轮全回归 613 passed / 1 skipped；审阅后本地修订
618 passed / 1 skipped，补入库模型测试和精简证据验收；GPU 环境已回收。
相对本次首成员，集成精度略改善，但校准偏保守、未优于单成员 UA 的安全证据，LiDAR
误刹仍存在，服务器/本机平均预测延迟 0.842/1.581ms，未达 0.5ms 目标。
训练入口、模型路径及实验限制见 [Idea2 执行文档](idea2_deep_ensemble.md) 和
[正式验证报告](idea2_validation.md)。

## 2026-11-24：PR #16 评审后续修复

**A 的 L3 已从“只有数据”推进到可独立复现的真实数据证据**：Waymo 原始 CRC 读取、
官方 SDC 索引、有效窗口、5+5 首批和 2 个说明案例共 12 个 NPZ；三张主图、BEV、
两组 CSV、说明案例表、CV ADE/FDE、全候选审计、测试与交接说明。

8 分片 / 2321 条记录 → 40 个切入目标窗口、435 个对照窗口；首批 5+5 都 benign，均无刹车。
完整切入审计中 1 dangerous / 39 benign（39 个场景）；真实危险说明案例 CV 2.9 s、Reactive 3.2 s，
均避免碰撞；另有两者均误刹的说明案例。说明案例不进入首批统计。
**已合入最新 main 的 CA/CTRV/LR/Oracle、D 的 L2 评测与 OBB 基线。**
L3 默认实验仍比较 Reactive/CV，并显式使用圆形兼容参数；CA 可选、Oracle 真值未来不足跳过、GRU 未注册。

复现：`python experiments/exp07_real_clip.py`；报告和限制见
[L3_waymo_case_study.md](L3_waymo_case_study.md)，给 P 的输入契约与 A 的答辩说明见
[L3_A_handoff.md](L3_A_handoff.md)。原始分片继续被 ignore；小型 `exp07` 图表已允许纳入代码包。
此前 demo 测试的 Windows 路径、端口预留与子进程编码问题已在测试侧修正。

## 本次验收（2026-11-24）

基于最新 main `e7453f1` 的评审后续修复：

| 环境 | 命令 | 本机实测 |
| --- | --- | --- |
| 有外部课程 toy CSV；基础与 `[womd]` 依赖已安装 | `python -m pytest -q -p no:cacheprovider` | **408 passed**（67.88 s） |
| 纯 Git 克隆；无 toy CSV、无原始 TFRecord；同一依赖环境 | 同上 | **406 passed / 2 skipped**（51.22 s），0 failed |

两项 skip 只针对外部课程 CSV 的集成检查。自包含 CSV 单元测试、缺目录报错测试、
L3 快照和真实案例测试仍运行；存在但损坏的 CSV 不会被跳过。
干净克隆 `python experiments/exp07_real_clip.py` 运行成功，默认圆形兼容实验保持
Reactive 3.2 s / CV 2.9 s 和误刹 4.8 s 的结果。`ruff check .` 与差异空白检查通过。

## 环境前提与历史归档

`pip install -r requirements.txt`、`pip install -e .` 是基础环境；
`pip install -e ".[womd]"` 另外启用原始 TFRecord/CRC 验证。NPZ 实验不需要这项额外依赖。
无课程 CSV 时只跳过两项外部数据集成测试；自包含 toy loader 单元测试和 L3 快照测试照常运行。
若没有安装可选 google-crc32c，原始读取 CRC 测试也会单独 skip。

原 2026-11-23 21:30 的旧分支快照已移至 [历史归档](archive/status_2026-11-23_2130.md)。
当前状态文件不再混入旧的模块进度或失效排期。
