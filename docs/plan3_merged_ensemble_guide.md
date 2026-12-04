# 合并集成训练指南（Windows RTX 5060）

这份文档给黄子昱那台已经跑过 PR 28 的笔记本。目标是训出一份新的十成员权重：每个成员都在「一半干净 Waymo、一半激光雷达」上训练，再用 PR 27 的方式把十个成员打成一个文件。

不替换仓库里已有的四份权重：

- `src/pbs/prediction/weights/waymo_nn_lane.npz`（默认单网络）
- `src/pbs/prediction/weights/waymo_nn_traj.npz`
- `src/pbs/prediction/weights/waymo_nn_lidar.npz`
- `src/pbs/prediction/weights/deep_ensemble_h256.npz`（PR 27 的合成数据集成）

新文件出现在 `outputs/merged_ensemble/run/deep_ensemble_h256.npz`。三项考试都通过之前，它不进入 `src/pbs/prediction/weights/`，也不改默认预测器。

## 用哪台机器

用这台 RTX 5060。PR 28 的百万窗口 npz 和 CUDA 环境已经在上面，省掉把大约几百 MB 的训练集再上传一遍。

时间按连续开机、中途不休眠来估：

| 步骤 | RTX 5060 笔记本 | 学校 RTX 5090 |
| --- | --- | --- |
| 拉代码、找到 Waymo 数据、确认 CUDA | 20–40 分钟 | 激光雷达 npz 随分支下载；还要把两个 Waymo npz 传到集群 |
| 配平训练集 | 5–15 分钟 | 5–15 分钟 |
| 10 个成员训练 | 2–4 小时 | 大约 40–60 分钟 |
| 开环评测 | 20–40 分钟 | 20–40 分钟 |
| exp10 闭环，20 个种子，含两个新变体 | 1–1.5 小时 | 大约 1 小时 |
| 合计 | 一个下午到一晚，约 4–6 小时 | 数据已经在集群上时，大约 2–3 小时 |

5090 上 PR 29 的单模型（15.5 万窗、60 轮）用了 104 秒。这次是 10 个成员，每个大约 31 万窗，计算量大约是那一次的 20 倍，所以 5090 上训练本身大约 40–60 分钟。笔记本更慢，按 2–4 小时留。

笔记本能连续开 4 小时以上，就用 5060。只能断断续续开，或者中途必须合盖，再改用学校 5090。合盖休眠会打断训练；脚本支持从最近一个完成的成员接着训，但不要在睡眠之后指望显存里的状态还在。

## 需要的文件

训练只读这四个 npz。前两个在分支 `plan3训练代码` 里，`git pull` 之后就在仓库中。后两个不在 Git 里，用这台笔记本上 PR 28 已经生成的文件。

| 作用 | 路径 | 大约大小 | 从哪里来 |
| --- | --- | --- | --- |
| 激光雷达训练集 | `data/plan3_run4/run4_highd_sim_womd_train.npz` | 74MB，154,872 窗 | 本分支已包含。highD + 仿真激光雷达 + 15 个 WOMD 分片 |
| 激光雷达验证集 | `data/plan3_run4/run4_highd_sim_womd_val.npz` | 19MB，39,957 窗 | 本分支已包含。和训练集按场景分开 |
| Waymo 训练集 | 本机的 `train_n1000000.npz` | 几百 MB，1,000,000 窗 | 不在 Git 里。PR 28 留在这台笔记本上 |
| Waymo 验证集 | 本机的 `frozen_validation.npz`，或 `datasets/validation.npz` | 较小，2,218 窗 | 不在 Git 里。必须是 PR 28 那份固定验证集 |

下面这些不能拿来顶替上表里的四个文件：Mac 上的原始 highD、仓库里的 12 个冻结 Waymo 切片、笔记本上的仿真器源码、37GB 的 WOMD 原始分片，以及 `data/waymo_scaling/train` 这种分片目录。

拉完分支后先确认两个激光雷达文件真的在：

```powershell
Get-Item data\plan3_run4\run4_highd_sim_womd_train.npz, data\plan3_run4\run4_highd_sim_womd_val.npz | Select-Object FullName, Length
```

大小应分别在 70MB 和 15MB 以上。如果显示找不到文件，说明当前分支不是 `plan3训练代码`，或 pull 没有完成。

### Waymo 两个文件在这台笔记本上的位置

PR 28 训完后留下的单文件，不是 37GB 的原始 tfrecord：

- 训练：`train_n1000000.npz`，100 万个窗口
- 验证：`frozen_validation.npz`，或同一次运行写出的 `datasets/validation.npz`，2,218 个窗口

常见位置：

- `outputs/logs/waymo_scaling/datasets/train_n1000000.npz`
- `data/waymo_scaling/frozen_validation.npz`
- `outputs/logs/waymo_scaling/datasets/validation.npz`

在仓库根目录用 PowerShell 找：

```powershell
Get-ChildItem -Recurse -Filter train_n1000000.npz -ErrorAction SilentlyContinue | Select-Object FullName, Length
Get-ChildItem -Recurse -Filter frozen_validation.npz -ErrorAction SilentlyContinue | Select-Object FullName, Length
Get-ChildItem -Recurse -Filter validation.npz -ErrorAction SilentlyContinue | Select-Object FullName, Length
```

用单个 `.npz`。训练文件应在几百 MB 这一量级；如果只有几 KB，那不是百万窗口文件。

## 0. 在笔记本上拿到代码

仓库：<https://github.com/A1motoro/gabey>

```powershell
cd 你的 gabey 目录
git status
git fetch origin
git checkout "plan3训练代码"
git pull origin "plan3训练代码"
```

`git status` 如果有未提交的本地修改，先不要切分支，把修改移走或提交之后再切。这个分支基于已合入 PR 27、28、29 的 `main`。

安装仍用这台机器上 PR 28 的 Python 3.11 和 CUDA PyTorch。先确认显卡可见：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')"
```

期望看到 `True` 和 `NVIDIA GeForce RTX 5060 Laptop GPU`。如果这里是 `False`，而 `.venv` 里有 CUDA 版 PyTorch，后面的命令加上 `-UseGpuLauncher`。那个开关走 `scripts/run_gpu_python.ps1`。

训练脚本在 CUDA 不可用时会直接退出，不会悄悄改用 CPU。

## 1. 一条命令跑完

把下面两个路径换成上一节搜到的 Waymo 文件。激光雷达使用分支里的默认路径，不要改。

```powershell
.\experiments\run_merged_ensemble.ps1 `
  -WaymoTrain "D:\path\train_n1000000.npz" `
  -WaymoVal "D:\path\frozen_validation.npz"
```

CUDA 在 `.venv` 里时：

```powershell
.\experiments\run_merged_ensemble.ps1 `
  -UseGpuLauncher `
  -WaymoTrain "D:\path\train_n1000000.npz" `
  -WaymoVal "D:\path\frozen_validation.npz"
```

这条命令依次做四件事：

1. 从 Waymo 训练集里无放回抽出和激光雷达训练集一样多的窗口（154,872），拼成 309,744 条，打乱。验证集同样配平：2,218 条 Waymo 固定验证全部保留，再从激光雷达验证里抽 2,218 条。种子固定为 `20261201`。
2. 用 PR 27 的协议训 10 个成员。每个成员独立种子 `20261201 + 1009 * (序号+1)`，Bootstrap，再做 1、2 或 3 次镜像和噪声增强。结构仍是 h256、80 维输入、40 步输出。25 轮 Smooth L1，35 轮高斯 NLL，batch 256。
3. 在原始的 Waymo 固定验证集和原始的激光雷达验证集上分别算开环 ADE，写出 `outputs/merged_ensemble/open_loop.json`。
4. 跑 exp10，在原有变体之外增加 `merged_k00` 和 `merged_k10`。

开始前接上电源，Windows 电源设置里把睡眠改成「从不」，合盖也选择「不采取任何操作」。训练时不要再开别的占显存的程序。

终端里会逐个打印 `START member=0` 到 `member=9`。一个成员结束会打印一行 JSON。十个都结束时出现 `TRAINING_COMPLETE`，整条命令结束时出现 `MERGED_ENSEMBLE_DONE`。

## 2. 中途断电或手滑关掉

已经写完的成员在 `outputs/merged_ensemble/run/members/member_00.npz` 到 `member_09.npz`，旁边有同名 `.json`。不要删这个目录，也不要重新配平数据。直接再执行上一节同一条命令。

脚本看到已有的 `training_config.json` 会跳过配平，并给训练加上 `--resume`。已有 npz 和 json 的成员会跳过，从下一个成员继续。配平种子和成员种子都是固定的，续训不会换成另一批数据。

如果续训报 `Resume config/data differs`，说明数据文件或参数和中断前不一样。不要改种子、成员数或 npz 路径。把原命令原样再跑一次。

只想先确认训练、暂时不跑闭环时，加上 `-SkipClosedLoop`。权重和开环 JSON 仍会留下，闭环可以事后单独跑：

```powershell
python experiments\exp10_lidar_robust_nn.py `
  --ensemble-weights outputs\merged_ensemble\run\deep_ensemble_h256.npz `
  --out-dir outputs\merged_ensemble\exp10
```

## 3. 怎样算过关

打开 `outputs/merged_ensemble/open_loop.json`。

- `waymo.ade_4s` 小于等于 `1.2346`（PR 28 选出的 1.1758 m 再放 5%）。`waymo_ade4_gate` 为 `true` 就是这一项通过。
- `identity_gate` 为 `true`。这只检查十个成员的方差有没有按 PR 27 的公式合成，不代表车开得更安全。
- `lidar.ade_2s` 和 `lidar.ade_4s` 记下来，和 PR 29 的 Run 4 对照。激光雷达的通过条件不看这个 ADE，看下一步的闭环。

再看 `outputs/merged_ensemble/exp10/exp10_stress_summary.csv` 里 `stress_partial_occlusion` 这一家的两行：

- `merged_k00`：不确定性缩放为 0，只使用十条轨迹的平均。半遮挡误刹率 `phantom_or_brake_rate` 不超过 0.55，前向碰撞率 `front_collision_rate` 为 0。
- `merged_k10`：缩放为 1，把成员之间的分歧加进刹车。同样希望误刹不超过 0.55、前向碰撞为 0。这一行变差，而 `merged_k00` 合格，说明平均轨迹学到了，分歧把刹车调得太保守。那种情况记下来，回头调缩放系数，不重新发明网络结构。

`occluded_cut_in` 和 `noisy_lead_brake` 两家的 `front_collision_rate` 也看一眼，PR 29 的 Run 4 在这两家里前向碰撞是 0。

任一关没过，权重留在 `outputs/merged_ensemble/`，不要复制进 `src/pbs/prediction/weights/`。把 JSON 和 CSV 拷回去即可，下一轮只改采样比例再训。

## 4. 拷回这些文件

训练机器上的 `outputs/merged_ensemble/` 不必整个打包。拷回下面这些：

| 文件 | 大约大小 | 用途 |
| --- | --- | --- |
| `run/deep_ensemble_h256.npz` | 约 12MB | 最终集成权重 |
| `run/members_summary.json` | 很小 | 十个成员各自的 ADE、种子、检查点哈希 |
| `run/training_config.json` | 很小 | 数据哈希和训练配置，用来证明续训没有换数据 |
| `data/manifest.json` | 很小 | 配平后的条数 |
| `open_loop.json` | 很小 | Waymo 和激光雷达开环门禁 |
| `exp10/exp10_stress_summary.csv` | 很小 | 闭环误刹和碰撞 |
| `exp10/exp10_summary.json` | 很小 | 同一份闭环的 JSON |
| `exp10/exp10_canonical.csv` | 很小 | 5 个固定场景 |

十个单独的 `member_XX.npz` 可以留在笔记本上。集成文件已经包含它们。原始 Waymo 分片、配平后的 `data/train.npz`（约 200MB）和优化器状态都不必拷回。

拷回之后先不要开 PR，也不要替换默认权重。对照第 3 节把过关和没过关的数字记在一起，再决定这份权重是入库还是再训一轮。

## 5. 改到学校 5090 时

只有笔记本不能连续开够 4 小时才走这条。命令和考试标准不变，差别是系统为 Linux，入口是 bash：

```bash
bash experiments/run_merged_ensemble.sh \
  /ai/gabey/data/waymo_scaling/train_n1000000.npz \
  /ai/gabey/data/waymo_scaling/frozen_validation.npz \
  /ai/gabey/data/plan3_run4/run4_highd_sim_womd_train.npz \
  /ai/gabey/data/plan3_run4/run4_highd_sim_womd_val.npz
```

集群环境和离线 PyTorch 沿用 `CUHKSZ_算力集群_离线配置_PyTorch.md`。先 checkout 本分支，激光雷达两个 npz 会随代码下载到 `data/plan3_run4/`。再把两个 Waymo npz 传到集群，不要上传 37GB 原始分片。中断后在同一目录重跑这条 bash；训练程序看到已有配置会要求 `--resume`，这时不要删 `outputs/merged_ensemble/run`，手动给 `experiments/train_deep_ensemble.py` 加上和第一次相同的参数以及 `--resume`。

## 6. 常见卡点

- `Missing dataset file`：四个路径里有一个没指对。Waymo 用搜到的单文件。激光雷达应已经在 `data\plan3_run4\`，先执行上面的 `Get-Item`。
- `Waymo train has N windows` 且 N 远小于 100000：指到了试点小文件。换 `train_n1000000.npz`。
- `CUDA unavailable`：当前 `python` 不是 CUDA 版。加上 `-UseGpuLauncher`，或先修好 PR 28 用过的那个环境。
- 显存不足：关掉浏览器硬件加速和别的 Python。这台模型只有约 33 万参数，batch 256 在 5060 上应该放得下。不要把 batch 改成别的数，否则续训配置对不上。
- 内存不足：百万窗口 npz 读入时大约要 1GB 出头的内存，配平之后训练副本更大。关掉其他大程序再跑。
- exp10 很久没有新输出：20 个种子、3 类场景、原有变体再加两个集成变体，CPU 仿真会跑满大约一小时。权重已经在 `run/deep_ensemble_h256.npz`，这段可以重跑，不必重训。
