const storageKey = "gabey.portal.language";
const supported = new Set(["en", "zh-CN"]);

function storedLanguage() {
  try {
    return localStorage.getItem(storageKey);
  } catch {
    return null;
  }
}

const requested = new URLSearchParams(location.search).get("lang");
const saved = storedLanguage();
export const language = supported.has(requested) ? requested : supported.has(saved) ? saved : "en";
document.documentElement.lang = language;

if (supported.has(requested) && requested !== saved) {
  try {
    localStorage.setItem(storageKey, requested);
  } catch {
    // A restricted browser can still render the language in the URL.
  }
}

export function switchLanguage(next) {
  if (!supported.has(next) || next === language) return;
  try {
    localStorage.setItem(storageKey, next);
  } catch {
    // The URL still works when browser storage is disabled.
  }
  const url = new URL(location.href);
  url.searchParams.set("lang", next);
  location.assign(url);
}

const chinese = new Map(String.raw`
Experiment Hub|实验中心
What did the network learn from real traffic?|网络从真实交通中学到了什么？
A physics-anchored residual network trained on one million Waymo windows.|以物理先验为锚的残差网络，用 100 万个 Waymo 窗口训练。
Watch the trained model forecast a cut-in|看训练好的模型实时预测切入
Every 0.1 s each model sees one second of history and predicts the next three.|每 0.1 s，各模型读取 1 s 历史并预测未来 3 s。
← Previous|← 上一页
Next →|下一页 →
← / → · F full screen|← / → 翻页 · F 全屏
Catalog|实验目录
Trained NN|训练好的神经网络
A residual network trained on one million Waymo windows corrects the constant-velocity forecast and reports its uncertainty.|用 100 万个 Waymo 窗口训练的残差网络，在匀速预测的基础上修正轨迹，并给出不确定度。
Loading model card…|正在读取模型信息…
INPUTS · AGENT FRAME|输入 · 目标车坐标系
Agent history|目标车历史
10 frames × 6 features\nposition, velocity, heading\n= 60 values|10 帧 × 6 个特征\n位置、速度、航向\n共 60 维
Lane ahead|前方车道
offset, heading, curvature\n+ 7 look-ahead points\n= 20 values|横向偏移、航向、曲率\n+ 7 个前视点\n共 20 维
Stem|输入层
Linear 80 → 256\nLayerNorm · SiLU|线性层 80 → 256\nLayerNorm · SiLU
Residual block ×2|残差块 ×2
h + Linear(SiLU(LN(\n  Linear(h))))\nwidth 256|h + Linear(SiLU(LN(\n  Linear(h))))\n宽度 256
Mean head|均值头
Linear 256 → 40 × 2\nΔ correction per step|线性层 256 → 40 × 2\n逐步修正量 Δ
σ head|σ 头
softplus + 0.05\nclip to [0.05, 5] m|softplus + 0.05\n截断到 [0.05, 5] m
CV anchor|匀速锚点
constant-velocity path\nfrom the last two frames|由最近两帧外推\n的匀速轨迹
Mean path μ|均值轨迹 μ
40 steps · 4 s in (x, y)|40 步 · 4 s 的 (x, y)
Uncertainty σ|不确定度 σ
σ_lon, σ_lat per step|每步的 σ_纵向、σ_横向
Loss: Smooth-L1 warm-up,|损失：先 Smooth-L1 预热，
then Gaussian NLL|再用高斯负对数似然
Model architecture: history and lane features feed a 256-wide stem and two residual blocks; a mean head corrects the constant-velocity anchor and a σ head outputs uncertainty.|模型结构：历史与车道特征经 256 宽输入层和两个残差块；均值头修正匀速锚点，σ 头输出不确定度。
parameters · 256 wide, 2 residual blocks|个参数 · 宽 256，2 个残差块
parameters · synthetic-trained checkpoint|个参数 · 合成数据训练的权重
training windows from {scenes} Waymo scenes|个训练窗口，来自 {scenes} 个 Waymo 场景
WOMD v1.2 processed ({shards} shards)|已处理的 WOMD v1.2（{shards} 个分片）
epochs: Smooth-L1 warm-up + Gaussian NLL · batch {batch}|轮：Smooth-L1 预热 + 高斯 NLL · 批大小 {batch}
4 s ADE on {count} held-out windows|在 {count} 个留出窗口上的 4 s ADE
per forward pass in pure NumPy · trained on {gpu}|纯 NumPy 单次前向耗时 · 训练于 {gpu}
The recorded Waymo scaling study (artifacts/waymo_scaling_million) is not in this checkout.|当前代码中没有 Waymo 数据规模实验记录（artifacts/waymo_scaling_million）。
Forecast error falls as real data grows · {gain}% below CV at 1M|真实数据越多，预测误差越低 · 100 万窗口时比 CV 低 {gain}%
4 s ADE on the frozen validation set ({windows} windows, {scenes} scenes). Mean of {seeds} training seeds; seed SD ≤ {sd} m.|冻结验证集上的 4 s ADE（{windows} 个窗口，{scenes} 个场景）。{seeds} 个训练种子的均值；种子标准差 ≤ {sd} m。
Training windows (log scale)|训练窗口数（对数刻度）
ADE over 4 s (m)|4 s 平均位移误差（m）
{n} windows · ADE {ade} m ± {sd}|{n} 个窗口 · ADE {ade} m ± {sd}
Constant velocity {value} m|匀速预测 {value} m
NN trained on synthetic data {value} m|合成数据训练的 NN {value} m
Constant velocity (CV)|匀速预测（CV）
NN · synthetic-trained|NN · 合成数据训练
NN · Waymo 1M-trained|NN · Waymo 100 万窗口训练
NN · synthetic|NN · 合成数据
NN · Waymo 1M|NN · Waymo 100 万
Forecast scene|预测场景
Overhead view: observed history, the true future and each model's forecast|俯视图：观测历史、真实未来与各模型预测
Show σ ellipses|显示 σ 椭圆
Error at this moment|当前时刻误差
Error vs look-ahead|误差随预测时长变化
This clip · mean 3 s ADE|本片段 · 3 s 平均 ADE
All Waymo cut-in fixtures · mean 3 s ADE|全部 Waymo 切入片段 · 3 s 平均 ADE
Forecast time|预测时刻
Playback speed|播放速度
Scene|场景
True future|真实未来
Running the models…|正在运行模型…
Recorded Waymo agent · open loop: forecasts never see the future, ego shown cruising|Waymo 真实轨迹 · 开环：预测看不到未来，自车按匀速显示
Synthetic cut-in · open loop: forecasts never see the future, ego shown cruising|合成切入 · 开环：预测看不到未来，自车按匀速显示
t = {time} s · {truth} s of truth|t = {time} s · 真值 {truth} s
Forecast error against look-ahead time|预测误差随预测时长的变化
Lowest error per clip: {wins} · {count} clips|各片段误差最低者：{wins} · 共 {count} 个片段
Ego|自车
Target|目标车
Cut-in|切入车
Same scale in both views. Grey car: the cut-in vehicle. Brake lights glow while the system brakes.|两侧比例尺相同。灰色车为切入车，系统制动时刹车灯亮起。
Synthetic cut-in · 20 m gap · 5 m/s|合成切入 · 车距 20 m · 5 m/s
Waymo · hazardous cut-in|Waymo · 危险切入
Waymo · false-braking case|Waymo · 误刹案例
Experiment Catalog|实验目录
gabey Experiment Catalog|gabey 实验目录
Presentation|答辩展示
Full Screen|全屏
Exit Full Screen|退出全屏
Use browser full screen|请使用浏览器全屏
Original 2.5D Demo|原版 2.5D 演示
2.5D Cut-in Demo|2.5D 切入演示
Open 2.5D Demo|打开 2.5D 演示
Predictive Braking Simulator|预测制动模拟器
AIE1903 · Predictive Braking Simulator|AIE1903 · 预测制动模拟器
AIE1903 · Autonomous Driving · Topic 9|AIE1903 · 自主驾驶 · Topic 9
GitHub Repository|GitHub 仓库
Source Code|项目源代码
Skip to content|跳转到内容
Loading experiments…|正在加载实验…
Compare how prediction and braking strategies handle cut-ins, sudden braking, crossing vehicles, and approaching followers.|比较不同预测与制动策略如何应对切入、急刹、横穿与后车追近。
Featured Experiments|重点实验
Frame-by-frame comparison|逐帧对比
Trade-off Curves|权衡曲线
Collisions and false braking|碰撞与误刹
Waymo Cases|Waymo 案例
Recorded road data|真实道路数据
Search by experiment, method, or ID|搜索实验、方法或编号
Experiment Groups|实验分组
All Experiments|全部实验
Browse|浏览
{count} experiments|{count} 项实验
No matching experiments.|没有匹配的实验。
Scenarios and Prediction|场景与预测
Closed-Loop Evaluation|闭环评估
Case Studies and Extensions|案例与扩展
CV and TTC Baseline|CV 与 TTC 基线
Measure prediction error on analytical trajectories and compare when each system first brakes in a fixed cut-in.|用解析轨迹验证预测误差，并对比固定切入样例中两套系统的首刹时刻。
Synthetic Scenarios and Risk Map|合成场景与危险分布
Classify cut-ins, lead-vehicle braking, and crossing scenarios by whether a collision would occur without braking.|按无制动时是否碰撞，给切入、前车急刹和横穿场景分类。
CV Error in Accelerating Cut-ins|加速切入的 CV 误差
Compare CV trajectory error at different cut-in accelerations and lane-change phases.|比较不同加速度和换道阶段的 CV 轨迹误差。
Predictor ADE and FDE|预测器 ADE 与 FDE
Compare CV, CA, CTRV, LR, neural predictors, and Oracle at the same forecast start times.|在相同的预测起点比较 CV、CA、CTRV、LR、神经预测器和 Oracle。
Closed-Loop CA Cut-ins|CA 切入闭环验证
Compare six braking or prediction configurations on the same set of accelerating cut-ins.|在同一批加速切入场景中比较六种制动或预测配置。
Collision and False Braking Trade-off|碰撞与误刹权衡
Compare collision rates, false braking rates, and TTC thresholds across a mixed set of scenarios.|在混合场景中比较碰撞率、误刹率与 TTC 阈值。
Cut-in Failure Boundaries|切入失效边界
Map baseline risk, avoided collisions, and collisions by initial gap and relative speed.|用初始车距和相对速度标出危险、避碰和碰撞区域。
Sensitivity to Perception Delay|感知延迟敏感性
Planned evaluation of perception delays from 0 to 300 ms. The repository currently has a placeholder script.|计划评估 0–300 ms 感知延迟，仓库目前保留占位脚本。
Cut-in Braking Lead Time|切入制动提前量
Compare first brake times for Reactive, CV, and CTRV, including cases where one or neither system brakes.|比较 Reactive、CV 和 CTRV 的首刹时刻，保留仅一方或双方均未制动的案例。
Synthetic Cut-in Comparison|合成切入对比
Replay a standard cut-in, a benign cut-in, and a collision case. Explore the parameter sweep results.|回放标准切入、无需制动和发生接触的案例，并查看参数扫描结果。
Waymo Road Cases|Waymo 真实道路案例
Replay a hazardous cut-in and a false braking case, and compare prediction error and braking on recorded clips.|回放危险切入和误刹案例，并比较真实轨迹上的预测误差和制动表现。
2D LiDAR Perception|2D LiDAR 感知
Compare ground-truth and LiDAR observations and replay scan points, detection boxes, and tracks under occlusion.|比较真值和 LiDAR 观测，回放遮挡时的扫描点、检测框和轨迹。
Front and Rear Collisions with Staged Braking|前后向碰撞与分级制动
Compare front and rear collision outcomes across follower reaction times, gaps, and braking strategies.|比较不同后车反应时间、跟车距离与制动策略的前后碰撞结果。
Research Question|问题与机制
How much can prediction expand the safe operating range of automatic emergency braking?|预测能把自动紧急制动的安全工作区扩大多少？
Synthetic Cut-in|合成切入
Compare Reactive and CV side by side on the same road and starting conditions.|在相同道路和初始条件下并排比较 Reactive 和 CV。
Experiment Results|总体图表
Measure the gains from prediction through trade-offs, failure boundaries, and braking lead times.|用权衡、失效边界和制动提前量衡量预测的收益。
Replay a hazardous cut-in and a false braking event, or switch to a LiDAR perception replay.|回放危险切入和误刹案例，也可以切换到 LiDAR 感知回放。
Rear-End Safety|追尾安全
Compare binary and staged braking while varying the follower's reaction time and gap.|改变后车反应时间和跟车距离，对比二档与分级制动。
Prediction can help the system brake early enough to avoid a collision. It can also trigger unnecessary braking. How do we measure both outcomes?|预测能帮助系统及时避碰，也可能触发不必要的制动。怎样衡量这两种结果？
Estimates time to collision from the current longitudinal gap and relative speed of vehicles already in the ego lane.|根据已进入本车道的目标的纵向距离和相对速度估计碰撞时间。
Forecasts nearby vehicles' motion in two dimensions and checks whether a cut-in will cross the ego vehicle's path.|预测周围车辆的二维运动，检查切入车辆会否与本车轨迹冲突。
Uses the simulated future trajectory to benchmark how many collisions could be avoided with perfect foresight.|用仿真真值作为未来轨迹，估计已知未来时可以避免多少次碰撞。
Each scenario is also run without braking. Collisions and false braking are counted separately.|每个场景另跑一次不制动的对照，碰撞与误刹分开计数。
Previous|上一章
Next|下一章
Back to Experiments|返回实验目录
Presentation Chapters|答辩章节
Choose Experiment|选择实验
Chapter Navigation|章节翻页
{current} / {total} · ← / → to navigate|{current} / {total} · ← / → 翻页
Breadcrumbs|路径
Ready to run|可运行
Planned|待实现
Waiting to start|等待启动
Queued|正在排队
Running live|正在实时运行
Live Results|本次实时结果
Fallback results|回退结果
Run failed|运行失败
Generated by the current run.|来自本次实时运行。
From the latest successful local run.|来自本机最近一次成功运行。
From the bundled offline snapshot.|来自随项目附带的离线快照。
From existing repository artifacts.|来自仓库已有实验产物。
The local server returned HTTP {status}.|本机服务返回 HTTP {status}。
The experiment failed. See the server terminal for details.|实验运行失败，详细日志见服务终端。
Run exceeded {seconds} seconds.|运行超过 {seconds} 秒。
Run Again|重新运行
View Offline Snapshot|先看离线快照
Reproduction Command|复现命令
Experiment Notes|实验说明
Viewing the offline snapshot.|正在查看离线快照。
View Live Results|查看本次实时结果
View Fallback Results|查看自动回退结果
The perception delay experiment is planned. Results will appear here once it is implemented.|感知延迟实验待实现，完成后将在这里显示结果。
Starting the quick batch run. You can browse other experiments while it runs.|正在启动 quick 批量实验。等待期间可以查看其他实验，任务会继续运行。
Starting the experiment. Charts and case replays will appear when the run finishes.|正在启动实验，完成后将显示图表和案例。
No results are available for this run.|当前没有可展示的运行结果。
Results could not be loaded. Run the experiment again or open the experiment notes.|结果暂时无法读取。可重新运行或打开实验说明。
Could not load the experiment catalog. {message}|实验目录加载失败。{message}
Analytical cases verify the implementation. The original results below include the CV and Reactive cut-in timelines.|通过解析样例验证实现，下方原图包含两套系统的切入时序。
Each point represents one cut-in. Its color shows what happens when the ego vehicle never brakes.|每个点代表一次切入，颜色表示本车始终不制动时的结果。
Compare CV error before and after the cut-in by grouping forecast samples by acceleration and start time.|按加速度和预测起点聚合切片，对比切入前后的 CV 误差。
ADE is the average displacement error over the forecast horizon. FDE is the error at the final forecast step.|ADE 是预测时域内的平均位移误差，FDE 是终点位移误差。
Every system runs the same CA cut-ins. Braking and collisions are evaluated on the closed-loop trajectories.|各系统使用同一批 CA 切入场景。制动与碰撞根据闭环轨迹评估。
Collision rates use hazardous scenarios as the denominator. False braking rates use scenarios where braking is unnecessary. Late contacts are counted separately.|碰撞率以危险场景为分母，误刹率以无需制动的场景为分母，延后接触另计。
Each point represents one initial gap and relative speed. Switch systems and thresholds to compare outcomes.|每个点代表一组初始车距和相对速度，可切换系统和阈值来对照。
For scenarios where both systems brake, lead time is the Reactive brake onset minus the predictive brake onset.|对双方都制动的场景，提前量为 Reactive 首刹时刻减去预测系统首刹时刻。
Both systems replay the same road and starting conditions. A panel freezes at first contact.|两套系统使用相同道路与初始条件。发生首次接触时，对应画面冻结。
The trajectories come from frozen Waymo clips. The two illustrative cases are separate from the primary set of five cut-ins and five controls.|轨迹来自固定 Waymo 片段。两个说明案例与首批 5 个切入和 5 个对照分开统计。
Gray vehicles show ground truth. Detection boxes and tracks come from the scan points. Read first brake time alongside braking duration.|灰色车身为真值。检测框和轨迹来自扫描点，首刹时刻须结合制动时长理解。
The collision-free rate is the share of hazardous scenarios with neither front nor rear contact. Results depend on the follower model.|双向安全率为危险场景中前后均无接触的比例，取决于后车模型。
This run produced no data to filter.|本次运行没有可筛选的数据。
Could not load experiment artifacts.|读取实验产物失败。
This run produced no data for this chart.|本次运行未产生该图表的数据。
Show Data Series|显示数据系列
Hover over or focus a data point to see its value.|悬停或聚焦数据点查看数值。
Average Displacement Error (ADE)|平均位移误差（ADE）
Final Displacement Error (FDE)|终点位移误差（FDE）
Forecast horizon (s)|预测时域（s）
Error (m)|误差（m）
Initial gap (m)|初始车距（m）
Relative speed (m/s)|相对速度（m/s）
Initial gap|初始车距
Relative speed|相对速度
Cut-in Outcomes Without Braking|切入时不制动的结果
Scenario Counts by Type|各类场景样本数
Scenario type|场景类型
Samples|样本数
CV Error by Forecast Start Time|各预测起点的 CV 误差
Forecast start time (s)|预测起点（s）
Collisions and False Braking in CA Cut-ins|CA 切入场景的碰撞与误刹
Choose a scenario|选择单个场景
Ego Vehicle Speed Over Time|本车速度时间线
Ego speed (m/s)|本车速度（m/s）
Ego Vehicle Speed|本车速度
Time (s)|时间（s）
All scenarios|全部场景
Collision and False Braking Rates by System|各系统的碰撞率与误刹率
Each point represents a system and a TTC threshold.|每个点对应一个系统与 TTC 阈值。
False braking rate (%)|误刹率（%）
Collision rate (%)|碰撞率（%）
Collision Avoidance in Hazardous Scenarios|危险场景中的避碰率
Fixed TTC threshold of 2 s.|固定 TTC 阈值为 2 秒。
System and threshold|系统和阈值
Closed-Loop Outcomes by Initial Cut-in Conditions|不同切入初始条件下的闭环结果
Median Lead Time When Both Systems Brake|双方都制动时的中位提前量
Predictive system|预测系统
Lead time (s)|提前量（s）
Which Systems Braked|制动覆盖
Outcomes Across the Parameter Grid · {count} scenarios|参数网格的结果分布 · {count} 个场景
Counts come from the quick parameter grid.|统计来自当前 quick 网格。
Outcome|结果分类
Scenarios|场景数
Both safe, comparable|均安全且相当
Both safe|均安全
Only prediction avoids contact|仅预测系统避碰
Only Reactive avoids contact|仅 Reactive 避碰
CV avoids|CV 避碰
Reactive avoids|Reactive 避碰
Predictive control advantage|预测系统指标占优
Reactive control advantage|Reactive 指标占优
Reactive leads|Reactive 占优
CV leads|CV 占优
Metrics trade off|指标存在权衡
Trade-off|存在权衡
Both collide|均碰撞
Standard cut-in|标准切入
No braking needed|无需制动
Contact case|发生接触
Choose a synthetic case|选择合成案例
False braking case|误刹案例
Hazardous cut-in|危险切入
Waymo Timeline Replay|Waymo 时序回放
Waymo case|Waymo 案例
LiDAR scenario|LiDAR 场景
Unoccluded cut-in|无遮挡切入
Cut-in after occlusion|邻道遮挡后切入
Adjacent vehicle, partially occluded|邻车部分遮挡
Lead vehicle braking|前车急刹
Reconstructed Waymo trajectory|Waymo 轨迹重建
First Brake Time with Ground Truth vs. LiDAR|真值与 LiDAR 观测的首刹时刻
First brake time (s)|首刹时刻（s）
Only runs with braking are plotted. The CSV includes braking durations and collision records.|只显示发生制动的组合。CSV 含制动时长和碰撞记录。
Ground-truth first brake|真值观测首刹
LiDAR first brake|LiDAR 观测首刹
Ground truth|真值观测
LiDAR observations|LiDAR 观测
Front and Rear Collision Outcomes in Hazardous Scenarios|危险场景中的前后碰撞结果
System and strategy|系统与策略
Share of scenarios|场景比例
Front collision|前向碰撞
Rear collision|后向碰撞
Collision-free|双向安全
R = Reactive, B = binary braking, S = staged braking.|R = Reactive，B = 二档制动，S = 分级制动。
Replay timeline|回放进度
Replay progress|回放进度
Play|播放
Pause|暂停
Restart|从头
{system} overhead follow-camera view|{system} 跟拍道路俯视图
{system} first brake|{system} 首刹
No braking|未制动
Contact · Frozen|接触 · 已冻结
Braking|制动
Cruising|巡航
Finished|结束
Jump to {system} first brake|跳至 {system} 首刹
Reactive and CV Road Replay|Reactive 与 CV 同步道路回放
Same scale in both views. Road markers every 10 m. Purple shows the cut-in vehicle.|同尺度跟拍 · 路边标桩每 10 m 一处 · 紫色为切入车辆
Clip {id} · circular collision model · illustrative case|片段 {id} · 圆形碰撞模型 · 说明案例
Overhead view of ground-truth vehicles, LiDAR scan points, detection boxes, and tracks|LiDAR 真值车身、扫描点、检测框与轨迹俯视图
First LiDAR braking episode|LiDAR 首段制动时长
Ground-truth vehicles|真值车身
Ego vehicle|本车
Scan points|扫描点
Detection boxes|检测框
Tracks|跟踪轨迹
{points} scan points · {boxes} detection boxes · {tracks} tracks|{points} 个扫描点 · {boxes} 个检测框 · {tracks} 条跟踪轨迹
2D LiDAR Replay|2D LiDAR 回放
CV Error Curves|CV 误差曲线
Fixed Cut-in Timeline|固定切入时序
Geometry of Three Scenario Types|三类场景的几何例子
Lane-change Profile and Lateral Acceleration|换道形状与横向加速度
Hazard Map Without Braking|无制动危险分布
CV Error at Different Cut-in Accelerations|不同切入加速度下的 CV 误差
Prediction Error by Model|各预测器误差对比
Decelerating Cut-in Timeline|减速切入时序
Collision vs. False Braking Rates|碰撞率与误刹率图
Waymo Prediction Error|Waymo 预测误差
Recorded Trajectories, Overhead View|真实轨迹俯视图
Hazardous Cut-in Timeline|危险切入时序
Recorded and Synthetic Data Ranges|真实与合成数据范围
Three LiDAR Scenarios, Overhead View|三种 LiDAR 场景俯视图
Front and Rear Collision Outcomes|前后碰撞结果
Follower Gap and Reaction Time Grid|后车车距与反应时间网格
Front and Rear Conflict Timeline|前后夹击时间线
Open original figure · {caption}|打开原图 · {caption}
Original Experiment Figures|实验原图
Figure|图件
Download Run Files ({count})|下载运行文件（{count}）
Cut-in|切入
Crossing|横穿
Control|对照
Hazardous|危险
Late contact|延后接触
Both brake|双方制动
Neither brakes|双方未制动
Only prediction brakes|仅预测系统制动
Only Reactive brakes|仅 Reactive 制动
Collision avoided|成功避碰
Collision avoidance rate|避碰率
False braking|误刹
Collision|碰撞
System|系统
Speed (m/s)|速度（m/s）
Results|结果
{count} scenarios|{count} 个场景
Can prediction buy braking time?|预测能争取多少制动时间？
Automatic emergency braking|自动紧急制动
Watch the cut-in change the outcome|切入如何改变制动结果？
One experiment. Nine fixed cases. Two systems on the same road.|同一实验的 9 组固定场景，两套系统在同一道路上对照。
How often does earlier braking help?|提前制动有多大收益？
Compare collision and false braking rates at different TTC thresholds.|比较不同 TTC 阈值下的碰撞率和误刹率。
Where does collision avoidance break down?|避碰在哪些条件下失效？
Change the system and threshold to see how initial gap and relative speed affect the outcome.|切换系统和阈值，观察初始车距和相对速度如何改变结果。
How much earlier do predictors brake?|预测能提前多久制动？
Lead time is measured only in scenarios where both systems brake.|只对双方都制动的场景计算提前量。
What does braking look like on recorded roads?|真实道路上是怎么刹车的？
Compare a hazardous cut-in and a case of false braking on Waymo clips.|对照 Waymo 中的危险切入和误刹案例。
What can LiDAR see through occlusion?|遮挡下 LiDAR 能看到什么？
Follow the scan points, detection boxes, and tracks as the vehicles come into view.|随车辆进入视野，观察扫描点、检测框和跟踪轨迹。
What happens to the car behind?|制动会给后车带来什么影响？
Compare front and rear collision outcomes with binary and staged braking.|比较二档制动与分级制动的前后碰撞结果。
Jump to slide|跳转到幻灯片
Presentation slide|答辩幻灯片
Live Grid|实时九宫格
Case Grid|案例九宫格
Live run ready|实时结果已就绪
Road Replay|道路回放
Nine Fixed Cut-in Cases|9 组固定切入场景
Each tile replays simulated trajectories. The bars count all completed cases.|每张卡回放仿真轨迹，右侧统计所有已完成场景。
Replay nine cases|重播 9 组案例
Outcome counts|结果计数
Batch progress|批量实验进度
Waiting|等待
Waiting for the experiment to start|等待实验启动
Outcomes so far|当前结果
No collision|未碰撞
Replaying|正在回放
{completed} / {total} cases complete|已完成 {completed} / {total} 个场景
{gap} m gap · {speed} m/s|车距 {gap} m · 相对速度 {speed} m/s
Language|语言
Case preset|预设案例
Jump to {system} contact|跳至 {system} 首次接触
{group} · Initial gap {gap} m · Relative speed {speed} m/s|{group} · 初始车距 {gap} m · 相对速度 {speed} m/s
{system} · TTC {threshold} s · False braking {falseBrake}% · Collision {collision}%|{system} · TTC {threshold} s · 误刹 {falseBrake}% · 碰撞 {collision}%
`.trim().split("\n").map((entry) => entry.split("|")));

export function t(message, values = {}) {
  if (typeof message !== "string") return message;
  // Entries keep multi-line labels on one line with a literal "\n".
  const localized = language === "zh-CN"
    ? (chinese.get(message) ?? chinese.get(message.replaceAll("\n", "\\n"))?.replaceAll("\\n", "\n") ?? message)
    : message;
  return localized.replace(/\{(\w+)\}/g, (match, key) => Object.hasOwn(values, key) ? String(values[key]) : match);
}
