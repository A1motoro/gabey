# 实验中心与答辩展示

在项目根目录使用已有课程环境启动服务。首次配置环境时，先按 README 安装依赖。

```bash
conda activate aie1903_ad
python examples/cut_in_demo.py --portal
```

浏览器打开实验目录。默认端口为 8765。

- [实验目录](http://127.0.0.1:8765/experiments)可搜索和分组浏览各实验，打开实验详情时会自动尝试本机运行。已完成的结果在当前服务会话内复用，点击「重新运行」可发起新的计算。
- [答辩展示](http://127.0.0.1:8765/showcase)是 13 页铺满整个浏览器窗口的幻灯片，字号随窗口缩放，以神经网络为主线。把浏览器移到 HDMI 外接屏后按 `F` 或点击底栏「全屏」，用 ←/→（或 PageUp/PageDown、Home/End）翻页，或从底栏跳转；底栏可切换中英文。
  - 问题（1 页）：切入动画与 Reactive / CV / NN 三种机制。
  - 基线（第 2–4 页）：读取完整（非 quick）实验结果，不在现场重跑。第 2 页把 exp06 的 252 个合成切入画成 2×3 小格热力图，点格子即在本机实时回放该场景；第 3 页为 exp02 完整阈值扫描与 exp03 四个系统的碰撞边界（可切阈值）；第 4 页为 exp05 提前量分布，以及 CV 在 7 段 Waymo 切入上随预测时长增长的误差。
  - 神经网络（第 5–9 页）：训练数据流程、模型结构与 7 段真实切入上的逐段误差、数据规模曲线（ADE / FDE / NLL）、实时开环预测、σ 如何膨胀占位框（可拖动预测时刻和系数 k）以及 σ 覆盖率。数字读取 `artifacts/waymo_scaling_million` 与 checkpoint 元数据。
  - 闭环（第 10–11 页）：Reactive、CV 与 NN-Waymo(-UA) 三车道实时闭环对比（可选合成预设或 Waymo 场景、L2/L3 制动），以及边界/主测试集的闭环结果。
  - 扩展实验（第 12 页）：LiDAR 遮挡与追尾合并为一页；最后一页为结论、局限与下一步。
- 基线页的数据来自 `src/pbs/demo/showcase_data.json`。完整运行 exp02、exp03、exp05、exp06 后执行 `python examples/build_showcase_data.py --logs outputs/logs` 重新生成。
- [原版 2.5D 切入演示](http://127.0.0.1:8765/presentation)继续提供改参、播放和预测轨迹查看。

页面资源都从本机读取。Waymo 案例用已入库的小型 NPZ 快照，不需要原始 TFRecord。实验文档及分支链接指向 GitHub。

## 实时运行与回退

打开详情后服务在隔离目录启动实验脚本。支持 quick 的批量任务使用 quick，最多两个实验并发。每次运行的超时上限为 240 秒。用户切到其他章节时，已提交的任务继续执行。等待时可点击「先看离线快照」，计算完成后再手动切换到本次结果。Ctrl+C 停止服务与正在执行的实验。

成功产物写入 `outputs/logs/experiment-portal/`。失败时首先读取本机该实验最近一次成功结果，再尝试项目附带的实跑快照和仓库已有产物。页面显示当前来源。离线快照覆盖 12 个可运行入口，包含实际图表、指标与可用回放；快照记录基线提交、生成时间和复现命令。

`exp04` 在目录中保留为待实现。 `exp08` 提供主线 LiDAR 案例的点云、检测框、跟踪轨迹和首刹对比。评分窗口核验和神经预测器训练属于复现辅助工具，源码分别为 `experiments/check_outcome_window.py` 和 `experiments/train_waymo_neural.py`。新增或调整实验时更新 `src/pbs/demo/portal_catalog.py` 的入口和产物映射。

更新离线证据时，用各详情中的复现命令生成实验产物，再执行：

```bash
python examples/build_experiment_snapshots.py --from-outputs outputs
```

需要共享同一套展示证据时，将生成的 `src/pbs/demo/snapshots.zip` 随代码一同保存。
