# Idea2 正式 GPU 训练与实验验证（2026-12-01）

已在 RTX 5090 完成十个固定 h256 成员的正式训练，并产出可在本机纯 NumPy
计算偶然、认知及总不确定性的集成模型。402 个闭环格点、32160 行已执行决策、
30 个冻结 Waymo 切片和 M=1/3/5/10 消融全部完成，`complete=true`、
`smoke_only=false`。集成精度略有改善，未证明比单成员 UA 更安全，概率校准偏保守，
LiDAR 半遮挡误刹没有解决，服务器延迟未达到原定 0.5ms 目标。

协议和接口以 [Idea2 执行文档](idea2_deep_ensemble.md) 和 [interfaces](interfaces.md)
为准；保持 `PhysicsAnchoredResMLP(D=80,h256,blocks=2,H=40,dt=0.1)`、原权重 schema、
`pbs.types`、风险与仿真接口。模型显式加载，不替换原默认权重或系统注册表。

## 训练与证据

- GPU：NVIDIA GeForce RTX 5090，PyTorch 2.8.0+cu128，CUDA 12.8；实际 CUDA
  矩阵乘法通过。每成员 25 轮 Smooth L1 + 35 轮 NLL，batch=256、lr=1e-3。
- 6880 train / 1728 validation，合成场景级 80/20 拆分；固定验证集无增强或 Bootstrap。
  十个独立种子、十个不同 Bootstrap 哈希，差异增强按 1/2/3 次循环。不是 Waymo 真实数据训练。
- 十个成员累计训练时间 106.54s（训练器计时，包含最佳状态恢复；不包括实验及传输）。
  最大 PyTorch/NumPy 差异 `2.31e-5`，阈值 `1e-3`。集成包 12,150,886 bytes。
- 最终 ZIP SHA-256：`c2b56ea05a70b655cbc52d9eba3d83dd7df9658ba4384918545ce6d207fde9c2`。
  本机下载字节与服务器一致；ZIP 解压和 `verify_idea2.py` 本机回验通过。
- 本机另核验真实权重的世界坐标均值、旋转后的分歧范数、非标准 dt、超长/空时域，
  独立逐成员预测最大均值差 `4.18e-6`；总方差恒等式通过，推理未导入 torch。
  从原始 CSV 重算碰撞/误刹分母和所有决策时间网格，通过。

数据哈希、训练配置、每成员种子/最佳 epoch/权重哈希在
`outputs/idea2/training_config.json`、`members_summary.json`、`members/*.json`。
原始实验在 `outputs/idea2/experiment/`；额外本机审计在 `local_audit.json`。
这些运行产物不默认进入 Git，交付时应同时保留 `outputs/idea2_results.zip`。
模型另以 `src/pbs/prediction/weights/deep_ensemble_h256.npz` 独立入库；精简原始表、
训练配置和回验 JSON 在 `outputs/logs/idea2-validation/`，图在
`outputs/figures/idea2_uncertainty.png`。可直接显式传这个权重路径给 `EnsemblePredictor`。

PR #27 审阅后补充 `model_manifest.json`：先对完整运行重新验收，再从原始
`members/member_XX.npz` 导出每成员数组指纹，并关联原成员文件 SHA-256。
集成模型的文件 SHA-256 为
`f8f4a8b52084fb1a5c3e3f28eb05b9cb12cd57ea620d1311dc246474a4602056`。
`python scripts/verify_idea2.py --compact` 可从干净克隆核对该模型、十组成员数组
和精简证据；不依赖被 ignore 的完整运行目录，不重新认证训练执行或完整时间线。

## 验证集精度与校准

下表的 M=1 是本次 member_00，不能解释成已入库旧默认模型的比较。
NLL 是不含训练正则的平均 2D 负对数似然；moment 和 mixture 分别是矩匹配高斯
与实际高斯混合的指标，不能混为一项。

| M | 2s ADE/FDE (m) | 4s ADE/FDE (m) | moment NLL | mixture NLL | 横向 1σ / 2σ 覆盖率 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.2645 / 0.7258 | 0.9500 / 2.6365 | 0.3324 | 0.3324 | 86.14% / 96.74% |
| 3 | 0.2575 / 0.7097 | 0.9358 / 2.6099 | 0.3863 | 0.3583 | 87.53% / 97.16% |
| 5 | 0.2526 / 0.6959 | 0.9187 / 2.5691 | 0.3444 | 0.3126 | 88.10% / 97.11% |
| 10 | 0.2523 / 0.6936 | 0.9161 / 2.5628 | 0.3550 | 0.3199 | 88.04% / 97.10% |

M=10 相对 M=1 的 2s/4s ADE 改善 4.61%/3.56%。M=5→10 的增益很小，
mixture NLL 还略变差。1σ 理想高斯参考为 68.27%，本次明显过覆盖，不能声称校准达标。
旧单模型训练器的 `eligible=false` 是其原先容量选择的覆盖率条件，不是训练失败；
Idea2 没有借此换成员、调参或按结果挑选更有利的集成。

## OOD 与残缺历史

OOD 标签由预设场景参数确定，不由预测结果筛选。分歧 RMS 对固定 ID/OOD 夹具的
AUROC：2 帧 **0.8609**、3 帧 **0.8156**、10 帧 **0.8430**。
2 帧分歧 RMS 的 ID/OOD 均值为 0.1452/0.2525m，3 帧为 0.1399/0.2197m，
10 帧为 0.1268/0.1904m。说明本夹具中 OOD 的成员分歧更高，但不是可靠 OOD 检测保证，
也没有证明分歧随历史缩短必然剧烈升高。

10 帧截取在最早两个观测时刻仅有 6/8 帧，CSV 和图记录实际帧数；
10 帧 AUROC 仅统计实际有十帧的时刻，不把 6/8 帧冒充十帧。
这些时刻和窗口重复相关，不能作为独立样本总体统计。

## 闭环收益与代价

8s 决策/碰撞窗口，L2 矩形与 swept TTC，原三级制动策略。
truth/short2/short3/Gaussian 各 16 场景：13 dangerous、3 benign；LiDAR 单独
3 场景：2 dangerous、1 benign。标签来自同窗口无刹车真值仿真。
极端 `g8/r12` 在该有限窗口内属于 benign，不能按参数直觉重新标成 dangerous。

| 模型 | truth 碰撞 / 误刹 | short2 碰撞 / 误刹 | short3 碰撞 / 误刹 | Gaussian 碰撞 / 误刹 |
| --- | --- | --- | --- | --- |
| CV | 6/13 · 0/3 | 6/13 · 0/3 | 6/13 · 0/3 | 6/13 · 2/3 |
| 单成员 UA | 5/13 · 1/3 | 5/13 · 1/3 | 5/13 · 1/3 | 4/13 · 2/3 |
| 集成均值 | 6/13 · 0/3 | 6/13 · 0/3 | 6/13 · 0/3 | 5/13 · 1/3 |
| 仅偶然 | 5/13 · 1/3 | 5/13 · 1/3 | 5/13 · 1/3 | 5/13 · 2/3 |
| 仅认知 | 6/13 · 0/3 | 6/13 · 0/3 | 6/13 · 0/3 | 5/13 · 1/3 |
| 总不确定性 | 5/13 · 1/3 | 5/13 · 1/3 | 5/13 · 1/3 | 5/13 · 2/3 |

truth 下总不确定性救回 CV 碰撞的 `ood_cut_in_g12_r6`，但在
`adjacent_partial_occlusion` 新增误刹。仅认知与集成均值的最终碰撞/误刹计数相同，
总不确定性与仅偶然的计数相同，不能把本次多救一例归因于认知分歧。
Gaussian 下单成员 UA 的碰撞数还少于集成总不确定性。

LiDAR 六种模型都为 0/2 碰撞、1/1 误刹。邻道半遮挡中 CV 首刹 1.9s，
总不确定性 0.1s，提早发生的是误刹；普通切入与遮挡切入两者首刹分别均为 2.2s、0.3s。
因此不能声称 Idea2 消除了感知几何漂移或改善了这些 LiDAR 案例。
`first_soft_brake` 记录命令时间，不等价于实际加速度已达到 -2.5m/s²。

## 外部迁移与延迟

冻结 Waymo 的 30 个 4s 切片：平均 ADE **2.1395m**，平均横向认知标准差 **0.0743m**。
这里没有重新运行 CV/旧默认 NN 对照，不能声称真实数据精度提升。
它不进入合成闭环碰撞/误刹分母，不代表全量 Waymo 泛化能力。

服务器纯 NumPy 单目标完整 `predict`，20 次预热 + 500 次计时：
平均 **0.8418ms**、P50 **0.8360ms**、P95 **0.8844ms**。原规划 `<0.5ms`
目标未达到，不以单成员的 MLP 延迟替代十成员完整接口延迟。
本机独立完整复跑（Windows 课程 conda 环境、单线程 BLAS，同样预热/计时次数）：
平均 **1.5810ms**、P50 **1.5229ms**、P95 **1.9449ms**。
402 次闭环和 30 个 Waymo 切片全部完成，类别结果与决策动作逐行一致；
闭环数值最大差 `6.22e-15`，决策 TTC 最大差 `2.51e-5`，预测指标差 `<=1.40e-6`。
本机复现记录在 `local_reproduction.json`，没有覆盖服务器的原始计时证据。

## 复现与审查

```bash
python experiments/train_deep_ensemble.py --synthetic --members 10 --device cuda --out outputs/idea2
python experiments/exp10_deep_ensemble.py --run outputs/idea2
python scripts/verify_idea2.py --run outputs/idea2
```

GPU 完整入口是 `scripts/run_idea2_gpu.py`，本次实际持久路径为 `/ai/data/gabey`，
Python 为 `/tmp/miniconda3-idea2-check/bin/python`。
本机运行使用课程 conda 环境和单线程 BLAS；避免把本机 CPU-only torch 环境用于 GPU 训练。
产物保存并通过本机回验后，`gabey-idea2-pt` 已回收，平台确认状态为“已回收”；
挂载存储保留，GPU 资源释放。恢复环境后需重新检查临时 Python/CUDA 依赖。

对抗审查覆盖全方差 1/M、单成员零认知分歧、世界/局部坐标区别、成员重采样顺序、
无未来输入、短历史因果截取、恢复时不覆盖旧证据、危险/良性分母、LiDAR 检测延迟
和说明案例不混入主分母。未发现需要修改现有架构的缺陷。
本机完整回归 **613 passed / 1 skipped**（123.73s），Ruff 与差异空白检查通过。
人工理解、独立组员审阅和课程答辩仍由团队完成，未声称已人工验收。

## PR #27 审阅后本地修订

针对 A1motoro 对 `ef4a8e6482aa626e13e372236c0e063a5ec564fa` 的审阅：

- 新增 `tests/test_ensemble_artifact.py`，直接加载入库真实模型，固定模型哈希、
  十成员 h256 架构、组件形状、有限值、独立成员矩及总方差；不再只测合成权重。
- 新增只读精简验收及原始成员数组清单，补充 LF/CRLF 可移植性和被篡改时拒绝的测试。
  模型加载/分解与精简验收无需 torch 或完整结果 ZIP。
- 所有快速推理示例统一为入库模型路径；重新训练的 `outputs/idea2/` 路径另作说明。
  明示模型约 12.15MB 及安装包体积代价，保留离线可直接推理的交付方式。
- `status.md` 补齐 #17/#22/#23/#24 已合入状态，并标明 Idea2 尚待团队批准。
  恢复共享加码文档原方案，后续 GPU 方案移至 `gpu_extension_ideas.md`。
- 修订后的全回归 **618 passed / 1 skipped**（125.79s），集成/验收专项 **28 passed**。
  这是作者侧本机验证记录，不替代组员独立复核，未新增 CI 或声称 PR 已批准。

另将审阅锁定的原始 SHA `ef4a8e6482aa626e13e372236c0e063a5ec564fa` 用 Git archive
展开为独立干净快照，在该快照内运行完整回归：**611 passed / 3 skipped**（120.84s）。
相对有外部课程数据的本机原始回归 **613 passed / 1 skipped**（122.76s），干净快照
额外跳过两项课程 CSV 集成检查；没有失败。原始 SHA 的入库十成员模型另在独立进程
加载并核对成员矩和总方差，通过，模型 SHA 与修订前一致，未导入 torch。
记录在 `outputs/logs/idea2-validation/review_revalidation.json`。

本轮修订先完成本地验证，现提交到 PR #27 供团队继续复核。
