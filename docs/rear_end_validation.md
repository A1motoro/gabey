# 加码方向二验证报告：防后车追尾纵向安全博弈（Rear-End Sandwich）

> **模块定位**：基于已冻结 `SimLog` 契约的零侵入后处理耦合仿真与双向安全评测（[`src/pbs/eval/rear_end.py`](../src/pbs/eval/rear_end.py)、[`experiments/exp09_rear_end_safety.py`](../experiments/exp09_rear_end_safety.py)、[`tests/test_rear_end.py`](../tests/test_rear_end.py)）。不修改 `pbs.types`、`pbs.sim` 等任何既有模块代码。

---

## 1. 研究问题与物理建模

单车前向 AEB 的核心盲点在于**风险转移（Risk Transfer）**：自车若因晚发现切入或采用二值满制动（`-6.0 m/s²`）猛烈急刹，即便避免前向追尾，也可能导致后方存在人类感知反应延迟（$\tau_{\text{rear}}$）的跟驰车辆追尾自车。

### 1.1 自车分级制动与日志契约

自车采用总纲的 `-2.5/-6.0 m/s²` 软/硬制动、`+1.5 m/s²` 恢复加速和 `10 m/s³` Jerk 指令限幅；恢复时预留平滑收油距离，避免达速后加速度突降。`a_recover=0.0` 仅用于显式无恢复消融。该 helper 在 P 的扩展模块内实现纵向策略，车身尺寸和碰撞契约沿用当前主线，不替代 C 的其他 L3 工作。

`SimLog.action` 使用主线的 `brake/cruise`；软刹、硬刹均记为 `brake`，恢复加速记为 `cruise`，实际加速度由 `ego_a` 保留。碰撞扫掠包含路径内角、步内刹停/达速时刻及前车回放结点；后车重建从纵向运动学积分弧长，避免弯道弦长低估。

### 1.2 后车跟驰与反应延迟模型（`FollowerConfig`）
- **初始稳态平衡**：$t = 0$ 时，后车位于自车正后方净保险杠间距 $d_{\text{rear}, 0} > 0\text{ m}$ 处（中心距 $d_{\text{rear}, 0} + L_{\text{veh}}$，$L_{\text{veh}} = 5.0\text{ m}$），初速度与自车相等（$v_{\text{rear}}(0) = v_{\text{ego}}(0)$）；当自车不制动时，后车严格保持匀速等距巡航（加速度恒为 `0`）。
- **因果延迟与物理限幅**：后车驾驶员在时刻 $t$ 仅能感知到 $t - \tau_{\text{rear}}$ 时刻的车距、相对接近速度与自车制动状态，最大制动减速度受路面附着极限约束（$a_{\text{rear, max}} = 6.0\text{ m/s}^2$），踏板与液压建压受加加速度上限约束（$J_{\max} = 10.0\text{ m/s}^3$）。同时支持运动学防御跟驰（`model="kinematic"`）与稳态校准延迟智能驾驶员模型（`model="idm"`）交叉验证。
- **双向安全判定**：在 `0.01 s` 连续子步长积分下，同时统计**前向碰撞**（`front_collision`）、**后向被追尾**（`rear_collision`，净保险杠间距 `< 0`）与**双向完全安全**（`safe_both = not front_collision and not rear_collision`）。当前向发生碰撞时，按仓库统一准则在 `first_collision_t` 处截断，避免碰撞后穿模轨迹污染后方统计。

---

## 2. 复现命令

```powershell
conda activate aie1903_ad
$env:KMP_DUPLICATE_LIB_OK = "TRUE"  # 本机 NumPy / Torch 的 OpenMP 兼容设置
python -m pytest tests/test_rear_end.py -q -p no:cacheprovider
python experiments/exp09_rear_end_safety.py          # 完整 89 切入场景 + 21x17 后车网格 + Waymo 案例
python experiments/exp09_rear_end_safety.py --quick  # 快速冒烟模式
```

产出路径：
- 图表：`outputs/figures/rear-end/exp09_{bidirectional_outcomes,rear_safety_boundary,sandwich_timeline}.png`
- 数据与摘要：`outputs/logs/rear-end/exp09_{cut_in_outcomes.csv,rear_plane.csv,waymo_plane.csv,summary.json}`

---

## 3. 核心实测结果（2026-11-28 评审修复后完整重跑）

本表与下列观察均来自修复后的完整 `exp09`，覆盖 89 场景 × 7 变体、运动学/IDM 两种后车模型、21×17 后车参数网格和冻结 Waymo 案例。入库证据为 [rear_end_summary.json](rear_end_summary.json)；`test_validation_report_matches_frozen_full_experiment` 校验表格与该摘要一致。原先无恢复加速策略的结果已由本次结果替换。

### 3.1 合成切入基准集（89 个切入场景：63 危险 / 25 良性 / 1 晚接触；名义后车 $d_{\text{rear}, 0} = 9.5\text{ m}, \tau_{\text{rear}} = 1.1\text{ s}$）

| 系统 × 制动策略 | 危险切入前撞率 ↓ | 前向安全但后车追尾率 ↓ | 双向完全安全率 ↑ | IDM 双向安全率 ↑ | 平均峰值 Jerk (m/s³) ↓ | 后车网格 50% 安全区域占比 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Reactive + Binary` | 36.5% | 17.5% | 46.0% | 46.0% | 48.6 | 70.6% |
| `Reactive + Staged` | 47.6% | 7.9% | 44.4% | 44.4% | 8.1 | 62.5% |
| `CV + Binary` | 11.1% | 33.3% | 55.6% | 60.3% | 60.0 | 77.3% |
| `CV + Staged` | 23.8% | 15.9% | 60.3% | 55.6% | 10.0 | 81.2% |
| `CTRV + Staged` | 28.6% | 14.3% | 57.1% | 47.6% | 10.0 | 77.6% |
| `NN-UA + Staged` | 6.3% | 14.3% | 79.4% | 81.0% | 10.0 | 89.6% |
| `Oracle + Staged` | 7.9% | 7.9% | 84.1% | 84.1% | 10.0 | 91.9% |

前三项比例均以 63 个危险场景为分母，分为“前撞（包括前后都撞）”“仅后撞”“双向安全”三个互斥类别；“前向安全但后车追尾率”不是所有后撞的总发生率。最后一列统计 21×17 个后车网格点中，至少一半危险场景双向安全的网格点占比。

### 3.2 冻结 Waymo 危险切入案例（`6e86a639df5d4fa1`）

沿用 A 的圆形兼容碰撞参数 `r_safe=2.5 m`、6 s 评测时长和 30 步预测窗口。下表为 21×17 个后车网格点中双向安全点的等权占比；Oracle 因真值时长不足未参加。

| 系统 × 制动策略 | 后车网格双向安全占比 ↑ |
| :--- | :---: |
| `Reactive + Binary` | 88.2% |
| `Reactive + Staged` | 91.3% |
| `CV + Binary` | 88.2% |
| `CV + Staged` | 98.0% |
| `CTRV + Staged` | 97.2% |
| `NN-UA + Staged` | 99.7% |

### 3.3 受控消融的观察与解释

1. `Reactive + Staged` 的前撞率仍高于 `Reactive + Binary`。在本基准集中，晚检测后再温和预制动会减少可用制动距离；分级策略本身不能保证前向改善。
2. `CV + Binary` 相对 `Reactive + Binary` 少了 16 个前撞场景，但仍有 21/63 个“前向安全、后向追尾”场景。前撞减少量与后向追尾总量是不同统计口径，不能推出“每救下约 3 次前撞就有 1 次追尾”；原报告的这一比值表述已删除。
3. 采用预测提前量、UA 包络与分级制动后，`NN-UA + Staged` 的双向安全率为 79.4%（IDM：81.0%）。具体收益由上表与冻结摘要支持；这是一组受控模型对比，不等同于真实交通事故率或对所有场景的安全保证。

### 3.4 适用边界与局限性（Limitations）
- 后车为单车道一维纵向跟驰模型，不模拟后车横向紧急变道避让或多车连环碰撞动力学传递；
- 前车切入轨迹仍采用开环日志回放（不因自车温和点刹而二次改变切入意图）；
- 统计比率基于参数化切入网格与单条冻结 Waymo 危险案例，代表受控机理边界而非自然交通流真实事故率。
