# Idea2：物理锚定深度集成与双源不确定性

## 当前交付状态

2026-12-01：**正式 RTX 5090 十成员训练、完整实验及本机产物回验已完成**。
402 次闭环、32160 行已执行决策、30 个 Waymo 切片，`complete=true, smoke_only=false`。
本机独立完整复跑的碰撞、误刹和决策动作一致；最大 PyTorch/NumPy 差异 `2.31e-5`。
首轮全回归 613 passed / 1 skipped；PR #27 审阅后的本地修订全回归
618 passed / 1 skipped，真实入库权重已纳入测试。权重随代码独立打包于
`src/pbs/prediction/weights/deep_ensemble_h256.npz`，精简证据在 `outputs/logs/idea2-validation/`。
集成精度略改善，但不确定性偏保守、没有优于单成员 UA 的安全证据，LiDAR 误刹仍存在，
服务器/本机平均延迟 0.842/1.581ms，均未达到原定 0.5ms 目标。
真实结果与限制见 [正式验证报告](idea2_validation.md)。

依据 [GPU 深化方案方向二](gpu_extension_ideas.md)；保持原
`PhysicsAnchoredResMLP(D=80, h256, two blocks, H=40, dt=0.1)`、`pbs.types`、风险和仿真接口。
现有默认单模型权重、系统注册表和主实验入口保持原行为；通过新预测器显式启用集成。

## 推理接口与概率含义

```python
from pbs.prediction import EnsemblePredictor
from pbs.risk import PredictiveAssessor
from pbs.sim.policy import StagedBrakingPolicy
from pbs.sim.simulator import run_sim

predictor = EnsemblePredictor("src/pbs/prediction/weights/deep_ensemble_h256.npz")
log = run_sim(scenario, PredictiveAssessor(predictor, uncertainty_scale=1.0),
              StagedBrakingPolicy(), duration=8, horizon=40)
```

`predict(history, horizon, dt)` 返回世界坐标均值 `(H,2)`，时间仍为 `t_last+(k+1)*dt`。
`latest` 存相同均值；三个标准差属性均使用目标车局部坐标 `(纵向, 横向)`、单位米：

| 属性 | 语义 |
| --- | --- |
| `latest_aleatoric_std` | `sqrt(mean(sigma_m ** 2))`，成员内预测方差 |
| `latest_epistemic_std` | `sqrt(mean((mu_m - mean(mu_m)) ** 2))`，成员均值分歧 |
| `latest_std` | `hypot(aleatoric_std, epistemic_std)`，提供给现有 UA-TTC |

`forward_components(hist_traj, lane_ctx, traj_normalized=True)` 返回局部坐标的
`(mean, aleatoric_std, epistemic_std)`，每项 `(N,40,2)`。
`forward_batch` 保留原二元 `(mean,total_std)` 返回约定。

上述路径是从仓库根目录运行的入库模型，干净克隆无需训练即可加载。
`outputs/idea2/deep_ensemble_h256.npz` 是重新训练或下载完整结果后的运行目录产物，
不属于 Git 克隆内容。入库模型约 12.15MB，会随 `weights/*.npz` 打进安装包；
这是保证离线可直接推理的交付选择，十成员合计约为单成员十倍体积。

按全方差公式使用 **1/M**，不用样本方差的 1/(M-1)。总标准差不截断到成员的 5m 上界。
重采样时先对各成员的轨迹/标准差独立重采样，再计算矩，避免轨迹交叉时算错分歧。
`horizon=0` 返回空数组。保持已有单帧静止 CV 回退，此时认知不确定性为零；这个
兼容回退不能解释为“对未知环境有信心”。预测不访问场景中的目标真值或未来。

这里只输出局部对角方差；成员均值之间可能存在横纵相关性，当前 UA-TTC 不消费完整协方差。
认知分歧不是严格的 OOD 检测保证；所有成员都可能在同一工况下共同出错。

## 训练与产物

正式配置：10 个成员，各自独立初始化种子 `20261201+1009*(i+1)`，Bootstrap 采样
6880 个训练窗口，并对成员施加 1/2/3 次独立、坐标一致的噪声/镜像增强；训练中仍使用
原有随机增强。每个成员固定 h256，25 epoch 时间加权 Smooth L1 + 35 epoch Gaussian NLL
及原有单调 sigma 正则。由**同一固定验证集**选择各成员 NLL 阶段的最佳 epoch。
单 GPU 逐成员训练，成员之间不共享优化器或参数；这是同构独立集成，不增加单网络容量。

本地没有 Waymo train/val NPZ，因此本任务显式使用原训练器的合成语料：按场景 80/20
拆分，6880 train / 1728 validation。Bootstrap 只作用于训练集；验证集不增强、不重抽样。
冻结 Waymo NPZ 只用于外部迁移评估。不是方向一的全量真实数据训练或 scaling law。
需要真实数据时，传入显式 `--train-npz/--val-npz`，调用方负责其场景级隔离。

```bash
python experiments/train_deep_ensemble.py --synthetic --members 10 --device cuda --out outputs/idea2
python experiments/exp10_deep_ensemble.py --run outputs/idea2
```

输出包括 `training_config.json`（数据哈希、CUDA 设备、配置）、`members/member_XX.npz`
及对应 JSON（种子、Bootstrap 哈希、噪声增强次数、最佳 epoch、一致性、模型哈希），
`deep_ensemble_h256.npz` 和 `validation.npz`。成员使用现有 schema-1 权重；集成包使用
`ensemble_schema_version=1`、`member_count` 与 `member_i__<original_key>`，禁止 pickle。
恢复使用 `--resume`，严格比较配置及数据哈希，并验证已完成成员的权重哈希。
拒绝静默 CPU 回退或覆盖已有运行目录。

## GPU 执行

本地运行 `python scripts/package_idea2_gpu.py` 得到 `outputs/idea2-gpu/gabey_idea2.zip`。
包包含代码、入库独立权重、冻结测试夹具、精简证据及相关文档；
**不包含 memory、凭据或 `outputs/idea2/` 完整训练运行目录**。
将 ZIP 上传到校内平台的持久卷 `/ai/gabey_idea2/` 并解压，代码根为
`/ai/gabey_idea2/gabey/`。选择支持 RTX 5090 的 PyTorch/CUDA 镜像。

```bash
cd /ai/gabey_idea2/gabey
python scripts/run_idea2_gpu.py
```

入口先执行真实 CUDA 矩阵乘法确认镜像支持当前显卡，再训练 10 成员、运行完整实验，
最后将全部证据打包为 `outputs/idea2_results.zip`。日志分别在
`outputs/idea2/training.log` 与 `experiment.log`。中断后使用 `--resume`。
必须下载产物、在本机验证和记录结果后再回收环境，代码/数据/产物不得保存在系统盘。

打包前自动运行 `scripts/verify_idea2.py`：核对 CUDA 配置、十个独立种子/Bootstrap、
完整两阶段 epoch、成员哈希与集成包逐项一致性、NumPy 分解恒等式，以及全部 402 个
闭环实验格点和 32160 行已执行决策。成功后写入 `verification.json`。
在本机下载后可用 `python scripts/verify_idea2.py --run <下载结果目录>` 再验一次。
不兼容的重跑/恢复先检查再写入，保留旧验证集；恢复运行的训练日志采用追加方式。

干净 Git 克隆无需完整 ZIP，可直接验入库权重与精简证据：

```bash
python scripts/verify_idea2.py --compact
python -m pytest tests/test_ensemble_artifact.py -q -p no:cacheprovider
```

`--compact` 默认读取 `outputs/logs/idea2-validation/` 与上述入库模型；也可显式
`--run <精简证据目录> --weights <集成模型>`。此模式只读，核对集成文件 SHA-256、
从原始成员导出的逐数组指纹、训练元数据、精简表哈希、率的分母及实际权重分解。
指纹包含数组名、形状、dtype 与 NPY 字节，文本证据哈希容许 Git 的 LF/CRLF 转换。
它不重做训练、完整验证集或 32160 行决策时间线，输出明确列出未重验项。
原始成员文件 SHA 与数组指纹的对应清单通过完整运行验收后生成：

```bash
python scripts/verify_idea2.py --run outputs/idea2 --export-compact-manifest outputs/logs/idea2-validation/model_manifest.json
```

## 实验协议

固定 8s 评分/碰撞窗口，合成夹具提供 12s 道路/真值以覆盖末端 4s 预测。
沿用 L2 定向矩形 + Swept TTC，使用原 `StagedBrakingPolicy`（舒适阶段目标 -2.5m/s²，
实际加速度受既有 jerk 限制，不把首次 soft 命令误称为已达到 -2.5m/s²）。

1. 独立验证：M=1/3/5/10 的 2s/4s ADE/FDE、moment Gaussian NLL、**实际混合 NLL**、
   横向 1σ/2σ 覆盖率，以及成员间精度分布。
2. OOD/历史：高车速 28m/s、gap=8/12/20/30m、rel_v=6/9/12m/s 的 12 个切入夹具；
   对照正常巡航和正常切入，在同一时间点使用 2/3/10 帧历史，记录分歧及误差。
   短历史在实验预测适配器内部因果截取；观测模型继续保留全部输入时间戳，遵守仿真边界。
   OOD 标识按预设参数决定，不按模型结果挑选；AUROC 仅是这个固定夹具集上的诊断。
3. 闭环：CV、单成员 UA、集成均值、仅偶然、仅认知、总不确定性六组消融；truth、
   2/3 帧历史、Gaussian 观测，另对普通切入/遮挡切入/邻道半遮挡运行真实 2D LiDAR。
   真值无刹车仿真给出 benign/dangerous；碰撞率仅在 dangerous 分母、误刹率仅在 benign
   分母计算。保存首次刹车、首次 soft 命令、刹车持续时间、全部决策时间线和分歧遥测。
4. 外部迁移：冻结 Waymo 片段的 4s 轨迹误差和认知分歧，不混入合成安全分母。
5. 延迟：纯 NumPy 单目标完整 `predict` 的均值/P50/P95，预热 20 次后测 500 次；
   文档中的 M=10 <0.5ms 是待检验目标，不预先声称达标。GPU 主机与本机延迟分别记录。

`experiment/` 保存 CSV、`summary.json` 和 `uncertainty.png`。`--quick` 仅用于冒烟，
summary 显式标记 `smoke_only=true`，不能替代正式实验。收益可能为负或为零，报告必须
按实际输出陈述，不能把“不确定性升高”自动当作“安全提升”。

## 完成验收

- GPU 10 个 h256 成员训练结束，权重文件齐全，所有 NumPy/PyTorch 最大差异 <=1e-3。
- 完整实验 `complete=true, smoke_only=false, members=10`，原始表及图可复现。
- 在本机加载最终模型、验证分解恒等式和接口回归，记录真实延迟与收益/局限。
- 对抗审查、修复、全回归、PR 交付；当前文档中的“待运行”状态必须由实际证据更新。
