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
Could not load the recorded results. {message}|无法加载记录的结果。{message}
Only CV avoids contact|仅 CV 避免碰撞
Both safe · CV brakes gentler|两者都安全 · CV 制动更平缓
Both safe · Reactive brakes gentler|两者都安全 · Reactive 制动更平缓
Loading recorded results…|正在加载记录的结果…
cut-in at {cut} s · lane change {lc} s|{cut} s 切入 · 变道 {lc} s
{gap} m · {rel} m/s · {outcome}|{gap} m · {rel} m/s · {outcome}
x: initial gap (m) · y: relative speed ego − cut-in (m/s) · click a cell to replay it|横轴：初始车距 (m) · 纵轴：自车 − 切入车相对速度 (m/s) · 点击格子即可回放
Replaying {gap} m gap · {rel} m/s · cut-in at {cut} s · lane change {lc} s — {outcome}|回放：车距 {gap} m · {rel} m/s · {cut} s 切入 · 变道 {lc} s — {outcome}
Simulating…|仿真中…
Selected case|所选场景
All {count} synthetic cut-ins, Reactive vs CV|全部 {count} 个合成切入场景：Reactive 对比 CV
Same road, same starting state; each cell compares how the two systems ended.|同一道路、同一初始状态；每个格子比较两个系统的最终结果。
Outcome share|结果占比
Collision rate against false-braking rate for each system and TTC threshold|各系统在不同 TTC 阈值下的碰撞率与误刹率
False-braking rate on benign scenarios|无需制动场景中的误刹率
Collision rate on hazardous scenarios|危险场景中的碰撞率
← better|← 更好
TTC threshold|TTC 阈值
{rate} collide|{rate} 碰撞
collision|碰撞
false braking|误刹
Earlier braking trades collisions for false brakes · {n} scenarios|提前制动用误刹换碰撞 · {n} 个场景
Each line is one system; dots run from TTC threshold {lo} s to {hi} s. {dangerous} hazardous, {benign} benign scenarios.|每条线是一个系统；点从 TTC 阈值 {lo} s 到 {hi} s。危险场景 {dangerous} 个，无需制动场景 {benign} 个。
Where each system still collides|各系统仍会碰撞的区域
Initial gap (x, m) against relative speed (y, m/s) on the cut-in grid. Pick a TTC threshold:|切入网格上的初始车距（横轴，m）与相对速度（纵轴，m/s）。选择 TTC 阈值：
Brakes earlier|更早制动
Median lead when earlier|更早时的中位提前量
CV brakes earlier in {n} of the {total} cut-ins where both systems brake|在两个系统都制动的 {total} 个切入中，CV 有 {n} 个更早制动
Lead time = Reactive first brake − predictive first brake, TTC threshold {threshold} s. The rest brake at the same moment.|提前量 = Reactive 首次制动时刻 − 预测系统首次制动时刻，TTC 阈值 {threshold} s。其余场景同时制动。
…but constant velocity drifts on real cut-ins|……但匀速模型在真实切入中会漂移
Position error against look-ahead on {clips} recorded Waymo cut-ins ({windows} forecasts). The trained model is shown for comparison.|{clips} 段 Waymo 真实切入（{windows} 次预测）上的位置误差随预测时长变化，训练模型作为对照。
Look-ahead (s)|预测时长 (s)
Position error (m)|位置误差 (m)
half a lane · 1.75 m|半个车道 · 1.75 m
At 3 s the CV forecast is off by {mean} m on average and {p90} m in the worst tenth — that is why we train a model on real traffic.|3 s 时 CV 预测平均偏差 {mean} m，最差的 10% 达 {p90} m——这就是我们用真实交通数据训练模型的原因。
Waymo Open Motion Dataset|Waymo 开放运动数据集
WOMD v1.2 training split · {gb} GB processed from {shards} shards|WOMD v1.2 训练集 · 处理 {shards} 个分片，共 {gb} GB
Cut windows|切分窗口
10 history + 40 future frames at 10 Hz · stride 5 · ≤ 256 per scene|10 Hz 下 10 帧历史 + 40 帧未来 · 步长 5 · 每个场景 ≤ 256 个
Keep the relevant vehicles|保留相关车辆
non-ego vehicles within 80 m, ≤ 12 m from the ego road, heading within 45°, moved ≥ 1 m|80 m 内的非自车车辆，距自车道路 ≤ 12 m，航向差 45° 以内，位移 ≥ 1 m
Split by scene|按场景划分
80/20 by scene hash · frozen validation: {windows} windows from {scenes} scenes|按场景哈希 80/20 划分 · 固定验证集：{scenes} 个场景的 {windows} 个窗口
Train|训练
{warm} epochs Smooth-L1, then {nll} epochs Gaussian NLL · batch {batch} · seeds {seeds}|先 {warm} 轮 Smooth-L1，再 {nll} 轮高斯 NLL · batch {batch} · 随机种子 {seeds}
input · 1 s of history|输入 · 1 s 历史
target · 4 s future (x, y) every 0.1 s|目标 · 未来 4 s 每 0.1 s 的 (x, y)
{scenes} scenes|{scenes} 个场景
From raw logs to a training set|从原始日志到训练集
What one sample looks like|一个样本长什么样
Four nested training sets · {pool} windows in the pool|四个嵌套训练集 · 样本池共 {pool} 个窗口
Each size is trained with three seeds; bar length is log-scaled. Largest subset covers {share}% of training scenes.|每个规模用三个随机种子训练；条长为对数刻度。最大子集覆盖 {share}% 的训练场景。
4 s ADE: {value} m at 1M windows, {gain}% below CV|4 s ADE：1M 窗口时 {value} m，比 CV 低 {gain}%
Mean of {seeds} seeds on {windows} frozen validation windows; seed SD ≤ {sd} m.|{seeds} 个种子在 {windows} 个固定验证窗口上的均值；种子标准差 ≤ {sd} m。
Final-point error after 4 s|4 s 终点误差
Uncertainty quality (NLL, lower is better)|不确定度质量（NLL，越低越好）
Forecast with σ ellipses and the inflated collision footprints|带 σ 椭圆和膨胀碰撞框的预测
Uncertainty scale|不确定度系数
UA scale k|UA 系数 k
How NN-UA uses σ|NN-UA 如何使用 σ
The network predicts a mean path and σ_lon, σ_lat for every 0.1 s.|网络每 0.1 s 预测一个均值位置以及 σ_lon、σ_lat。
NN-UA grows the other car's footprint by 2·min(k·σ, 1.5 m) in each direction.|NN-UA 在每个方向上把他车占位框扩大 2·min(k·σ, 1.5 m)。
The swept TTC uses the bigger footprint, so braking starts earlier when the model is unsure.|扫掠 TTC 使用更大的占位框，因此模型越不确定，制动越早。
…but σ is too wide|……但 σ 偏大
At 3 s: σ_lon {lon} m, σ_lat {lat} m → footprint {L} × {W} m instead of 4.8 × 2.0 m (k = {k}).|3 s 时：σ_lon {lon} m，σ_lat {lat} m → 占位框 {L} × {W} m，而非 4.8 × 2.0 m（k = {k}）。
Share of lateral errors inside ±1σ|横向误差落在 ±1σ 内的比例
A calibrated Gaussian puts 68.3% inside ±1σ; ours puts about 89% there.|校准良好的高斯分布应有 68.3% 落在 ±1σ 内；我们的约为 89%。
Training windows|训练窗口数
Coverage|覆盖率
calibrated 68.3%|校准值 68.3%
Too-wide σ means too-big footprints: at 1M windows NN-UA false-brakes on {ua} of benign runs, against {plain} without σ.|σ 过宽意味着占位框过大：1M 窗口时 NN-UA 在 {ua} 的无需制动场景中误刹，不用 σ 时为 {plain}。
Model row|模型行
Braking policy|制动策略
L3 · staged|L3 · 分级
L2 · hysteresis|L2 · 迟滞
Simulation time|仿真时间
Show forecasts|显示预测
Pause at first brakes and contact|首次制动和接触时暂停
Simulating three closed loops…|正在仿真三个闭环…
{system} first brakes|{system} 首次制动
{system} makes contact|{system} 发生接触
{system} closed-loop road view|{system} 闭环道路视图
Speed|速度
1st brake|首次制动
Replay|重播
next|下一个
Next: {time} s · {text}|下一个：{time} s · {text}
No braking or contact in this run.|本次运行没有制动或接触。
Contact|接触
No contact|无接触
Synthetic|合成
Ego speed over time|自车速度随时间变化
Boundary suite · collision rate ({n} hard cut-ins)|边界测试集 · 碰撞率（{n} 个困难切入）
Collision rate|碰撞率
CV {a}/{b}|CV {a}/{b}
Primary suite · false braking ({n} benign runs)|主测试集 · 误刹率（{n} 次无需制动运行）
False-braking rate|误刹率
Forecast error fell {gain}% below CV, yet hard cut-ins still end in contact {rate} of the time — the same as CV — and the σ footprint adds {ua} false brakes. Accuracy is necessary, not sufficient.|预测误差比 CV 低 {gain}%，但困难切入仍有 {rate} 以接触告终——与 CV 相同——σ 占位框还带来 {ua} 的误刹。精度是必要条件，而非充分条件。
Through occlusion: 2D LiDAR replaces perfect tracks|穿透遮挡：用 2D LiDAR 代替完美轨迹
Behind the ego: does hard braking cause rear-end crashes?|自车后方：急刹会引发追尾吗？
Prediction buys braking time.|预测能争取制动时间。
CV brakes earlier in {n} cut-ins (median {lead} s when earlier) and avoids contact where Reactive cannot.|CV 在 {n} 个切入中更早制动（更早时中位提前 {lead} s），并在 Reactive 无法避免时避免接触。
CV and the trained model react while the car is still changing lanes.|CV 和训练模型在对方仍在变道时就会反应。
Real data makes a better forecaster.|真实数据带来更好的预测器。
1M Waymo windows bring 4 s ADE to {ade} m, {gain}% below CV; on our 7 recorded cut-ins the mean 3 s error is {nn} m against {cv} m for CV.|1M 个 Waymo 窗口把 4 s ADE 降到 {ade} m，比 CV 低 {gain}%；在 7 段真实切入上，3 s 平均误差为 {nn} m，CV 为 {cv} m。
A better forecast is not yet a safer car.|更好的预测还不等于更安全的车。
Collision rates on hard cut-ins did not fall with data, and the uncertainty footprint over-brakes because σ is too wide. Calibrate σ and tune the braking operating point next.|困难切入的碰撞率没有随数据量下降，且 σ 过宽导致不确定度占位框过度制动。下一步：校准 σ 并调整制动工作点。
Limits|局限
Controlled synthetic grids and a handful of replayed Waymo clips, not naturalistic crash rates. Seed spread is not traffic uncertainty. Overlapping windows: N is not the number of independent scenes.{extra}|受控的合成网格加少量回放的 Waymo 片段，并非自然驾驶下的事故率。种子间差异不代表交通不确定性。窗口相互重叠：N 不等于独立场景数。{extra}
Earlier thresholds also raise CV false braking to {fb}.|更早的阈值也会把 CV 误刹率推高到 {fb}。
Problem|问题
Automatic emergency braking when a car cuts in|有车切入时的自动紧急制动
Baseline|基线
252 cut-ins: where does prediction change the outcome?|252 个切入：预测在哪里改变了结果？
Reactive braking against a constant-velocity (CV) forecast on the full synthetic grid.|在完整合成网格上比较反应式制动与匀速（CV）预测。
Earlier braking: fewer collisions, more false alarms|更早制动：碰撞更少，误报更多
Full threshold sweep and the collision boundary of every baseline system.|完整阈值扫描与各基线系统的碰撞边界。
CV buys time on synthetic roads, not on real ones|CV 在合成道路上能争取时间，在真实道路上不行
How much earlier CV brakes, and how fast its forecast drifts on recorded Waymo cut-ins.|CV 提前多少制动，以及它的预测在 Waymo 真实切入中漂移得多快。
Neural network|神经网络
One million windows of real traffic|一百万个真实交通窗口
How the Waymo Open Motion Dataset becomes a training set.|Waymo 开放运动数据集如何变成训练集。
A physics-anchored residual network that predicts a path and its uncertainty.|以物理模型为锚点的残差网络，预测轨迹及其不确定度。
More data, better forecasts|数据越多，预测越好
Validation error of four nested training sets, three seeds each.|四个嵌套训练集的验证误差，每个三个随机种子。
From σ to a bigger braking footprint|从 σ 到更大的制动占位框
How the uncertainty-aware assessor (NN-UA) turns predicted σ into earlier braking.|不确定度感知评估器（NN-UA）如何把预测的 σ 变成更早的制动。
Closed loop|闭环
Three cars, one cut-in, live|三辆车，一次切入，实时仿真
Reactive, CV and the trained network each drive the same scene in closed loop.|Reactive、CV 和训练好的网络在同一场景中各自闭环驾驶。
Does the better forecaster brake better?|预测更准，制动就更好吗？
Closed-loop results on the boundary and primary test suites for every training size.|各训练规模在边界测试集和主测试集上的闭环结果。
Extensions|扩展实验
Beyond perfect tracks and a single car|超越完美轨迹与单车场景
LiDAR perception through occlusion, and the vehicle behind the ego.|穿透遮挡的 LiDAR 感知，以及自车后方的车辆。
Wrap-up|总结
What we learned|我们学到了什么
Results, limits and next steps.|结果、局限与下一步。
On our {n} recorded cut-ins: mean 3 s error {nn} m vs {cv} m for CV|在 {n} 段真实切入上：3 s 平均误差 {nn} m，CV 为 {cv} m
Average error over the 3 s forecast, every 0.1 s through each clip. Lowest error per clip: CV {cv}, synthetic NN {nn}, Waymo NN {nw}. Not used in training.|每段片段内每 0.1 s 做一次 3 s 预测的平均误差。各片段误差最低者：CV {cv} 次、合成 NN {nn} 次、Waymo NN {nw} 次。这些片段未用于训练。
Recorded Waymo cut-in|Waymo 真实切入
Mean 3 s ADE (m)|3 s 平均 ADE (m)
Clip {n}|片段 {n}
CV · worst 10%|CV · 最差 10%
NN · Waymo + σ footprint|NN · Waymo + σ 占位框
Faster cutter · benign|切入车更快 · 无需制动
5 m gap · slow merge|5 m 车距 · 慢速并入
5 m gap · faster merge|5 m 车距 · 快速并入
Waymo · Close cut-in|Waymo · 近距离切入
Waymo · Adjacent merge|Waymo · 相邻车道并入
Waymo · Intersection turn|Waymo · 路口转弯
Predictive · CV|预测 · CV
Synthetic cut-in|合成切入
lower-left is better|越靠左下越好
training windows|训练窗口
training scenes|训练场景
of WOMD processed|WOMD 已处理数据
frozen validation windows|固定验证窗口
Each size is trained with three seeds; bar length is log-scaled. Smaller sets are nested inside the larger ones.|每个规模用三个随机种子训练；条长为对数刻度。小数据集嵌套在大数据集中。
Share of lateral errors inside ±1σ. A calibrated Gaussian puts 68.3% there; ours puts about 89%.|横向误差落在 ±1σ 内的比例。校准良好的高斯分布应为 68.3%，我们的约为 89%。
cut-ins where CV brakes earlier|CV 更早制动的切入数
4 s forecast error vs CV (1M windows)|4 s 预测误差相对 CV（1M 窗口）
hard cut-ins still collide (CV: 20%)|困难切入仍发生碰撞（CV：20%）
of errors inside ±1σ (target 68%)|误差落在 ±1σ 内（目标 68%）
NN-UA false braking on benign runs|NN-UA 在无需制动场景中的误刹率
Next steps|下一步
Calibrate σ on held-out data so ±1σ covers about 68% of errors.|在留出数据上校准 σ，使 ±1σ 覆盖约 68% 的误差。
Sweep the σ scale k and TTC threshold together to pick a braking operating point.|联合扫描 σ 系数 k 与 TTC 阈值，选定制动工作点。
Evaluate on more recorded cut-ins, with LiDAR tracks instead of perfect ones.|在更多真实切入上评估，并用 LiDAR 跟踪代替完美轨迹。
NN-UA · Waymo|NN-UA · Waymo
cruise|巡航
hard brake|急刹
soft brake|轻刹
brake|制动
NN-Waymo-UA|NN-Waymo-UA
cut-in {cut} s · lane change {lc} s|{cut} s 切入 · 变道 {lc} s
contact at {t} s|{t} s 发生接触
brakes at {t} s|{t} s 开始制动
never brakes|始终未制动
no contact|无接触
Reactive {rb}, {rv}; CV {cb}, {cv}.|Reactive {rb}，{rv}；CV {cb}，{cv}。
CV starts braking {g} s earlier.|CV 提前 {g} s 开始制动。
Prediction only matters in a narrow band: small gaps and fast cut-ins. There CV alone avoids contact in {ps} cases, Reactive alone in {rs}; {bc} collide either way.|预测只在一个窄带里起作用：车距小、切入快。这里只有 CV 能避免碰撞的有 {ps} 个，只有 Reactive 能避免的有 {rs} 个；{bc} 个无论如何都会碰撞。
{n} of {total} ({p}) end the same for both systems: most cut-ins never need prediction.|{total} 个中有 {n} 个（{p}）两系统结局相同：大多数切入根本用不上预测。
At TTC {th} s, hazardous cells that still collide: {parts}. Even the Oracle collides where the gap is too short to stop.|TTC {th} s 时仍然碰撞的危险格比例：{parts}。车距太短时连 Oracle 也刹不住。
At TTC {th} s, CV cuts collisions from {rc} (Reactive) to {cc}, at the cost of {cf} false brakes. No threshold gets both to zero.|TTC {th} s 时，CV 把碰撞率从 {rc}（Reactive）降到 {cc}，代价是 {cf} 的误刹。没有哪个阈值能让两者同时为零。
When CV brakes earlier it is by about {m} s, roughly {d} m of extra stopping room at 15 m/s; in most cut-ins both brake at the same moment.|CV 更早制动时大约提前 {m} s，按 15 m/s 相当于多出约 {d} m 的制动距离；多数切入中两者同时制动。
WOMD · LiDAR tracks|WOMD · LiDAR 轨迹
Simulator · LiDAR hard cases|仿真器 · LiDAR 难例
highD · German highway|highD · 德国高速
WOMD · clean tracks|WOMD · 干净轨迹
Final model: {n} samples seen through LiDAR|最终模型：{n} 个经 LiDAR 观测的样本
Real 2D LiDAR ray casting + tracking on three sources; split by scene ({scenes} train scenes, 0 overlap with validation or the 12 frozen test clips).|在三个数据源上做真实 2D LiDAR 光线投射 + 跟踪；按场景划分（训练 {scenes} 个场景，与验证集及 12 个冻结测试片段零重叠）。
Same network, new data: training on LiDAR-like noise makes the forecast hold up when perception is imperfect.|同一个网络，换了数据：用 LiDAR 式噪声训练，让感知不完美时预测依然可靠。
Waymo windows · scaling study|Waymo 窗口 · 规模实验
Waymo scenes|Waymo 场景
final model samples (LiDAR)|最终模型样本（LiDAR）
Every 10× more real data still lowers the error, with no plateau yet at 1M windows: {a} m → {b} m.|真实数据每增加 10 倍误差都继续下降，1M 窗口时仍未饱和：{a} m → {b} m。
highD only (bug: absolute labels)|仅 highD（缺陷：绝对坐标标签）
fix: displacement labels|修复：改用位移标签
+ simulator LiDAR hard cases|+ 仿真器 LiDAR 难例
no extra training noise|去掉训练期额外噪声
+ WOMD LiDAR tracks (final)|+ WOMD LiDAR 轨迹（最终）
Change|改动
2 s ADE · synthetic|2 s ADE · 合成
2 s ADE · noisy|2 s ADE · 噪声
Five training runs to the final model|通往最终模型的五轮训练
Same network each time; only the data and labels change.|每轮网络相同，只改变数据和标签。
12 frozen Waymo clips through LiDAR: final model {v} m|12 个冻结 Waymo 片段（LiDAR 观测）：最终模型 {v} m
2 s ADE (m)|2 s ADE (m)
Predictor|预测器
On the same LiDAR-seen clips the final model is {a}% more accurate than CV and {b}% more than the synthetic-trained NN.|在同样经 LiDAR 观测的片段上，最终模型比 CV 准 {a}%，比合成数据训练的 NN 准 {b}%。
σ scale k|σ 系数 k
Final|最终
…but σ is too wide: ~89% of errors fall inside ±1σ (should be 68%)|……但 σ 偏宽：约 89% 的误差落在 ±1σ 内（应为 68%）
For the final model k = 0.5 was chosen: occluded cut-ins end safely in {a} of runs (k = 0: {b}), for more false brakes on half-hidden neighbours ({c} vs {d}).|最终模型选 k = 0.5：遮挡切入有 {a} 安全结束（k = 0 时 {b}），代价是半遮挡邻车旁误刹更多（{c} 对 {d}）。
Waymo recorded|Waymo 实录
Close cut-in|近距离切入
Adjacent merge|相邻车道并入
Intersection turn|路口转弯
LiDAR occlusion|LiDAR 遮挡
Occluded cut-in|遮挡切入
Half-hidden neighbour|半遮挡邻车
Half-hidden car|半遮挡车辆
Waymo close cut-in|Waymo 近距离切入
NN-UA · final|NN-UA · 最终
NN · final|NN · 最终
NN-UA · Waymo 1M|NN-UA · Waymo 1M
Model|模型
Perception|感知输入
Perfect tracks|完美轨迹
2D LiDAR|2D LiDAR
Forecasts|预测轨迹
LiDAR points|LiDAR 点
Pause at events|事件处暂停
LiDAR scenes|LiDAR 场景
docs/plan3_lidar_nn_summary.json is not in this checkout.|当前检出中没有 docs/plan3_lidar_nn_summary.json。
Noisy lead brake|噪声前车急刹
2 s ADE on 12 LiDAR-seen Waymo clips (CV {cv} m)|12 个 LiDAR 观测 Waymo 片段上的 2 s ADE（CV {cv} m）
occluded cut-ins safe (CV {cv})|遮挡切入安全比例（CV {cv}）
front hits on noisy lead brake (CV {cv})|噪声前车急刹中的前碰率（CV {cv}）
Stress tests on LiDAR tracks · 20 seeds each|LiDAR 轨迹压力测试 · 每项 20 个随机种子
Higher is better. First two: no front or rear collision; last: no phantom braking. Synthetic NN-UA uses k = 1, the final NN-UA k = 0.5.|越高越好。前两项：前后都不碰撞；最后一项：没有幽灵刹车。合成 NN-UA 用 k = 1，最终 NN-UA 用 k = 0.5。
Stress test|压力测试
Share of runs|运行占比
Trained on LiDAR noise, the final model keeps the forecast stable when tracks jitter or vanish behind other cars: occluded cut-ins end safely in {a} of runs, against {b} for CV. Phantom braking next to half-hidden cars is still common ({c}).|用 LiDAR 噪声训练后，轨迹抖动或被遮挡消失时最终模型的预测依然稳定：遮挡切入 {a} 安全结束，CV 为 {b}。但在半遮挡车辆旁的幽灵刹车仍然常见（{c}）。
1M Waymo windows bring 4 s ADE to {ade} m, {gain}% below CV. The final model, retrained on LiDAR tracks, reaches {l} m 2 s ADE on 12 LiDAR-seen Waymo clips (CV {cv} m).|1M 个 Waymo 窗口把 4 s ADE 降到 {ade} m，比 CV 低 {gain}%。用 LiDAR 轨迹重训的最终模型，在 12 个 LiDAR 观测的 Waymo 片段上 2 s ADE 为 {l} m（CV {cv} m）。
Cut phantom braking next to half-hidden cars before relying on the LiDAR pipeline.|依赖 LiDAR 管线之前，先降低半遮挡车辆旁的幽灵刹车。
Emergency braking when a car cuts in|有车切入时的紧急制动
252 cut-ins: Reactive vs CV|252 个切入：Reactive 对比 CV
Full synthetic grid, recorded run|完整合成网格，记录结果
Earlier braking has a price|提前制动有代价
Threshold sweep and collision boundary|阈值扫描与碰撞边界
CV helps, then drifts|CV 有用，但会漂移
Lead time on synthetic roads, error on real ones|合成道路上的提前量，真实道路上的误差
Training data|训练数据
Waymo clean tracks, then LiDAR tracks|先用 Waymo 干净轨迹，再用 LiDAR 轨迹
The network|网络结构
Physics anchor + learned correction + σ|物理锚点 + 学习修正 + σ
How the final model got there|最终模型是怎么来的
Data scaling and the LiDAR training runs|数据规模与 LiDAR 训练轮次
Live forecast on real cut-ins|真实切入上的实时预测
Open loop: models predict, nobody brakes|开环：模型只预测，没有车制动
From σ to earlier braking|从 σ 到更早制动
Uncertainty grows the collision footprint|不确定度放大碰撞占位框
Three cars, one cut-in|三辆车，一次切入
Live closed loop, L3 staged braking|实时闭环，L3 分级制动
Better forecast, safer car?|预测更准，车就更安全吗？
Closed-loop test suites|闭环测试集
LiDAR and the car behind|LiDAR 与后车
Perception through occlusion · rear-end risk|穿透遮挡的感知 · 追尾风险
LiDAR into the predictor|把 LiDAR 接入预测器
Noise-robust model on LiDAR tracks|基于 LiDAR 轨迹的抗噪声模型
Results, limits, next steps|结果、局限与下一步
A residual network trained on real traffic and LiDAR tracks corrects the constant-velocity forecast and reports its uncertainty σ.|残差网络用真实交通和 LiDAR 轨迹训练，修正匀速预测并给出不确定度 σ。
NN · final (LiDAR-robust)|NN · 最终（抗 LiDAR 噪声）
parameters · 256 wide, 2 residual blocks · same network for every checkpoint|参数量 · 宽 256，2 个残差块 · 所有权重共用同一网络
Waymo windows in the scaling study ({scenes} scenes)|规模实验中的 Waymo 窗口（{scenes} 个场景）
samples for the final model: highD + simulator LiDAR + WOMD LiDAR|最终模型的样本：highD + 仿真器 LiDAR + WOMD LiDAR
4 s ADE of the 1M Waymo model on {count} held-out windows|1M Waymo 模型在 {count} 个留出窗口上的 4 s ADE
2 s ADE of the final model on 12 frozen Waymo clips seen through LiDAR (CV {cv} m)|最终模型在 12 个 LiDAR 观测的冻结 Waymo 片段上的 2 s ADE（CV {cv} m）
Clean recorded tracks: CV {cv} m · Waymo NN {nw} m · final {nl} m|干净实录轨迹：CV {cv} m · Waymo NN {nw} m · 最终 {nl} m
Mean 3 s error on {n} recorded cut-ins with perfect tracks, never used in training. The final model gives up a little here to stay accurate on noisy LiDAR tracks.|{n} 段完美轨迹真实切入上的 3 s 平均误差，未用于训练。最终模型在这里略有让步，换来在含噪 LiDAR 轨迹上的准确。
σ every 0.5 s|每 0.5 s 一个 σ
Recorded Waymo agent · open loop: models only predict; the faded ego does not react|Waymo 实录车辆 · 开环：模型只做预测，半透明的自车不会反应
Synthetic cut-in · open loop: models only predict; the faded ego does not react|合成切入 · 开环：模型只做预测，半透明的自车不会反应
Ego · not reacting (open loop)|自车 · 不反应（开环）
NN-UA · synthetic|NN-UA · 合成
NN · final (LiDAR)|NN · 最终（LiDAR）
Run 3 · no WOMD|Run 3 · 无 WOMD
NN-UA · final (LiDAR)|NN-UA · 最终（LiDAR）
NN-LiDAR|NN-LiDAR
NN-LiDAR-UA|NN-LiDAR-UA
recover|恢复
hold|保持
release|松开
Car behind|后方来车
Rear-end|追尾
Behind|后车
Final ensemble|最终集成模型
{m} networks on Waymo + LiDAR windows (75/25), fine-tuned {w} + {n} epochs from the previous round|{m} 个网络在 Waymo + LiDAR 窗口上训练（75/25），从上一轮检查点继续微调 {w} + {n} 轮
Waymo · clean tracks (scene-safe)|Waymo · 干净轨迹（场景隔离）
WOMD · clean tracks (LiDAR set)|WOMD · 干净轨迹（LiDAR 数据集）
Final ensemble: {n} training windows|最终集成模型：{n} 个训练窗口
75% Waymo, 25% LiDAR-domain windows; scenes are kept apart from validation. Ten networks, each with its own seed and bootstrap sample, trained on {gpu}.|75% Waymo、25% LiDAR 域窗口；场景与验证集隔离。十个网络各用独立随机种子和 Bootstrap 采样，在 {gpu} 上训练。
One model for both worlds: clean recorded traffic and noisy LiDAR tracks.|一个模型同时覆盖两种情况：干净的实录交通与含噪的 LiDAR 轨迹。
LiDAR single (Run 4)|LiDAR 单模型（Run 4）
Ensemble {mix}|集成 {mix}
final|最终
Waymo 4 s ADE|Waymo 4 s ADE
LiDAR 2 s ADE|LiDAR 2 s ADE
LiDAR 4 s ADE|LiDAR 4 s ADE
From one LiDAR network to the final ensemble|从单个 LiDAR 网络到最终集成模型
Waymo/LiDAR = training mix. Waymo: {w} frozen windows · LiDAR: {l} validation windows.|Waymo/LiDAR = 训练配比。Waymo：{w} 个固定窗口 · LiDAR：{l} 个验证窗口。
Frozen Waymo validation, 4 s ADE: final ensemble {v} m|Waymo 固定验证集 4 s ADE：最终集成模型 {v} m
Dashed line: acceptance gate {g} m. The ensemble passes it and stays as accurate as the LiDAR network on LiDAR tracks.|虚线：验收门槛 {g} m。集成模型通过门槛，且在 LiDAR 轨迹上与 LiDAR 单模型一样准。
4 s ADE (m)|4 s ADE (m)
Which σ|使用哪种 σ
Ten networks each predict a path and their own σ for every 0.1 s.|十个网络每 0.1 s 各自预测一条轨迹和自己的 σ。
Epistemic σ = how much the ten paths disagree (the model does not know); total σ also adds each network's own σ (traffic is random).|认知 σ = 十条轨迹的分歧（模型不知道）；总 σ 再加上各网络自己的 σ（交通本身随机）。
NN-UA grows the other car's footprint by 2·min(k·σ, 1.5 m) in each direction, so the swept TTC brakes earlier when σ is large.|NN-UA 在每个方向把他车占位框扩大 2·min(k·σ, 1.5 m)，σ 越大扫掠 TTC 越早触发制动。
Epistemic σ|认知 σ
Total σ|总 σ
epistemic|认知
total|总
At 3 s: total σ_lat {tl} m, epistemic σ_lat {el} m. Using {part} σ: footprint {L} × {W} m instead of 4.8 × 2.0 m (k = {k}).|3 s 时：总 σ_lat {tl} m，认知 σ_lat {el} m。使用{part} σ：占位框 {L} × {W} m，而非 4.8 × 2.0 m（k = {k}）。
LiDAR single|LiDAR 单模型
Ensemble · total σ|集成 · 总 σ
Ensemble · disagreement|集成 · 成员分歧
Braking beside a half-hidden car (no real danger)|半遮挡车辆旁的制动（实际无危险）
Runs that brake|发生制动的比例
Padding with member disagreement instead of total σ cuts these phantom brakes from {a} to {b}, with no front collisions in any stress test.|用成员分歧代替总 σ 来放大占位框，幽灵刹车从 {a} 降到 {b}，且所有压力测试都没有前向碰撞。
NN-UA · final ensemble|NN-UA · 最终集成
NN · final ensemble|NN · 最终集成
NN-UA · LiDAR single|NN-UA · LiDAR 单模型
artifacts/plan3_merged_validation is not in this checkout.|当前检出中没有 artifacts/plan3_merged_validation。
2 s ADE on {n} LiDAR validation windows (LiDAR single {s} m)|{n} 个 LiDAR 验证窗口上的 2 s ADE（LiDAR 单模型 {s} m）
phantom brakes beside a half-hidden car (CV {cv})|半遮挡车辆旁的幽灵刹车（CV {cv}）
Stress tests on LiDAR tracks · 20 runs each|LiDAR 轨迹压力测试 · 每项 20 次
Higher is better. Half-hidden: no phantom brake. Occluded cut-in: no front or rear collision. Noisy lead brake: no front collision.|越高越好。半遮挡：无幽灵刹车。遮挡切入：前后都不碰撞。噪声前车急刹：无前向碰撞。
With LiDAR tracks the final ensemble never hits the car ahead and brakes for nothing less often than CV ({a} vs {b}). Its weak spot: after occluded cut-ins the car behind still hits it in {c} of runs (LiDAR single NN-UA: {d}).|在 LiDAR 轨迹上，最终集成模型从未撞上前车，无谓制动也比 CV 少（{a} 对 {b}）。短板：遮挡切入后仍有 {c} 被后车追尾（LiDAR 单模型 NN-UA：{d}）。
1M Waymo windows bring 4 s ADE to {ade} m, {gain}% below CV. The final ten-network ensemble, trained on Waymo and LiDAR together, keeps {e} m on Waymo and matches the LiDAR network on LiDAR tracks ({l} m at 2 s).|1M 个 Waymo 窗口把 4 s ADE 降到 {ade} m，比 CV 低 {gain}%。最终的十网络集成模型在 Waymo 与 LiDAR 上联合训练，Waymo 上保持 {e} m，LiDAR 轨迹上与 LiDAR 单模型持平（2 s 为 {l} m）。
Collision rates on hard cut-ins did not fall with data, and padding with the full σ over-brakes. Padding with ensemble disagreement brakes less often for nothing, but phantom braking is still at the acceptance limit.|困难切入的碰撞率没有随数据量下降，用总 σ 放大占位框会过度制动。改用集成成员分歧后无谓制动减少，但幽灵刹车仍卡在验收上限。
phantom brakes beside a half-hidden car, final NN-UA (CV {cv})|半遮挡车辆旁的幽灵刹车，最终 NN-UA（CV {cv}）
front collisions in the three LiDAR stress tests (final NN-UA)|三项 LiDAR 压力测试中的前向碰撞（最终 NN-UA）
Cut the remaining phantom braking (55%) beside half-hidden cars and the rear-end risk after occluded cut-ins.|降低半遮挡车辆旁剩余的幽灵刹车（55%），以及遮挡切入后的追尾风险。
Waymo traffic plus LiDAR tracks|Waymo 交通 + LiDAR 轨迹
Data scaling, then a ten-network ensemble|数据规模，然后是十网络集成
The final ensemble on LiDAR tracks|LiDAR 轨迹上的最终集成模型
Trained NN ensemble|训练好的神经网络集成
Ten residual networks trained on Waymo traffic and LiDAR tracks correct the constant-velocity forecast; where they disagree, the car is less sure.|十个残差网络用 Waymo 交通和 LiDAR 轨迹训练，修正匀速预测；它们意见不一时，车辆就更不确定。
NN · LiDAR-trained (single)|NN · LiDAR 训练（单模型）
NN · final ensemble (10 networks)|NN · 最终集成（10 个网络）
NN · LiDAR|NN · LiDAR
parameters per network · 256 wide, 2 residual blocks · every checkpoint uses it|每个网络的参数量 · 宽 256，2 个残差块 · 所有权重共用此结构
networks in the final ensemble, trained on {n} windows (75% Waymo, 25% LiDAR)|最终集成中的网络数，训练窗口 {n} 个（75% Waymo，25% LiDAR）
4 s ADE of the final ensemble on {n} frozen Waymo windows (CV {cv} m)|最终集成在 {n} 个 Waymo 固定窗口上的 4 s ADE（CV {cv} m）
2 s ADE of the final ensemble on {n} LiDAR validation windows|最终集成在 {n} 个 LiDAR 验证窗口上的 2 s ADE
per network forward pass in pure NumPy · final ensemble trained on {gpu}|每个网络纯 NumPy 前向一次的耗时 · 最终集成在 {gpu} 上训练
Clean recorded tracks: CV {cv} m · LiDAR single {nl} m · final ensemble {ne} m|干净实录轨迹：CV {cv} m · LiDAR 单模型 {nl} m · 最终集成 {ne} m
Mean 3 s error on {n} recorded cut-ins with perfect tracks, never used in training. Training on Waymo and LiDAR together brings the ensemble close to the Waymo-only model ({nw} m).|{n} 段完美轨迹真实切入上的 3 s 平均误差，未用于训练。Waymo 与 LiDAR 联合训练让集成模型接近纯 Waymo 模型（{nw} m）。
NN · LiDAR (single)|NN · LiDAR（单模型）
NN-UA · ensemble, total σ|NN-UA · 集成，总 σ
NN-UA · LiDAR (single)|NN-UA · LiDAR（单模型）
NN Ensemble|NN 集成
NN Ensemble-UA|NN 集成-UA
front + rear|前 + 后
Prediction buys time|预测能争取时间
CV brakes about 1 s earlier when it helps and avoids {n} of 252 cut-ins that Reactive cannot.|CV 在有用时约提前 1 s 制动，在 252 个切入中避免了 {n} 个 Reactive 无法避免的碰撞。
Real data, better forecasts|真实数据，更好的预测
4 s error vs CV with 1M Waymo windows; the final ensemble stays accurate on LiDAR tracks too.|用 1M 个 Waymo 窗口训练，4 s 误差相对 CV 的降幅；最终集成在 LiDAR 轨迹上同样准确。
Better forecasts ≠ fewer crashes|预测更准 ≠ 碰撞更少
Hard cut-ins still collide as often as with CV: the car must brake before the cutter moves.|困难切入的碰撞率仍与 CV 相同：车辆必须在对方开始变道前就制动。
Simulated scenarios and a few replayed Waymo clips, not real-world crash rates.|结论来自仿真场景和少量回放的 Waymo 片段，并非真实世界的事故率。
Three takeaways|三点结论
Animated highway: a car cuts in and the ego brakes on the network's forecast|高速公路动画：有车切入，自车依据网络预测提前制动
NN ensemble|NN 集成
braking|制动中
Animated highway with a forecast for every car|高速公路动画：每辆车都有自己的预测轨迹
A forecast for every car · σ grows when a car changes lanes|每辆车都有预测 · 变道时 σ 变大
`.trim().split("\n").map((entry) => entry.split("|")));

export function t(message, values = {}) {
  if (typeof message !== "string") return message;
  // Entries keep multi-line labels on one line with a literal "\n".
  const localized = language === "zh-CN"
    ? (chinese.get(message) ?? chinese.get(message.replaceAll("\n", "\\n"))?.replaceAll("\\n", "\n") ?? message)
    : message;
  return localized.replace(/\{(\w+)\}/g, (match, key) => Object.hasOwn(values, key) ? String(values[key]) : match);
}
