# PER-01A CPU 场景几何

[#19](https://github.com/kkbo99/skill/issues/19) · [双 RGB-D 捕获与标定](PER-01A.md) · [SAM 3.1 审计及历史 CPU 图像证据](PER-01A-SAM31.md)

## 观测与数据边界

复用 AssetRegistry、TableWorkspace、O6 腕台及七个 MuJoCo 桌面场景。几何回放读取 28 份原始对齐 RGB-D，分成 14 个固定视角和腕部视角配对。相机内参、米制光轴深度、有效掩码、光学帧到世界帧的刚体变换、时钟域和纳秒时间戳沿用已有 RGBDFrame / RGBDPair。双路时间最大允许偏差 20 ms。原场景是仿真标定，后续仍需核实真机参数。

[掩码适配](../scripts/perception/sam31_scene_masks.py) 读取已经保存的 SAM 3.1 图像推理结果，检查官方权重 SHA-256、提示、实例 ID 和掩码形状，并逐像素核对其 RGB 与当前观测。适配结果用观测文件 SHA-256 绑定。已使用历史 CPU 结果实际转换同一固定视角的杯、瓶、盘和勺四个掩码。该历史结果缺同刻腕部预测，尚无真实双路模型回放结论。

[Oracle 夹具与评分](../scripts/perception/scene_geometry_fixture.py) 分别写掩码与评估身份表。每视角打乱掩码顺序并重新编号。回放进程只读取 RGB-D、掩码、对象模型类型声明及 TaskSpec。评估身份与仿真部件姿态留在单独文件。Oracle 夹具从命令行显式选择，入口的默认模式是 semantic_prediction。

## 几何、场景图与 ARCH-01

- [场景几何](../dexdemo/perception/scene_geometry.py) 复用米制反投影和法向计算。掩码需要至少 8 个有效深度点和 30% 有效深度覆盖。点至少有 3 个 22 mm 邻域样本，计入本身。缺法向使用 NaN。
- 相同语义类的候选通过共同坐标系中的近邻表面匹配。两向 18 mm 近邻覆盖取较小值，门限 0.16，观测质心距离门限 110 mm。互为最佳且比次优高出 0.08 才接受存在竞争的候选。无匹配的单视角可维持已关联的近期身份，新轨迹需要双视角确认。超过 250 ms 的不可见身份停止参与关联。
- 图节点保存可见表面、质心、观察范围、点云引用、观测时间、轨迹状态和拒绝原因。边只表示可见包围盒间隙低于 60 mm。完整物体外形、真实位姿、表面背面、动力学、支撑与接触未由本实验反推。
- 任务融合复用 TaskReconstruction 和 10 mm 体素。世界坐标体素融合要求显式声明静止场景。实例编号按当前可见几何排序；同类多实例下，默认拒绝目标融合。只有绑定可见轨迹及其修订号后才解除该歧义。目标关联使用图节点 ID，掩码中每视角的本地 ID 无跨视角意义。
- 输出沿用 ARCH-01 的 TaskSpec 和 ObjectState。模型类型来自声明，已验证姿态缺失时使用 source=unknown 并省略 pose，摩擦、质量及关节轴也留空。夹具图可检查 ObjectState 序列化，规划候选列表为空。语义图只输出当前可见候选，是否可用于规划仍由姿态与控制方验证。

## 实验结果

使用七个冻结仿真场景中的 14 对 RGB-D。独立真值有 81 个双视角深度达到阈值的关联机会，正确 80、错配 0、漏配 1。漏配是同类双杯场景第二对观测里的盘子。按独立身份表核对，观测到的轨迹 ID 切换为 0。19 个单视角候选因无足够证据建立轨迹而被拒绝。单杯餐后桌面两帧的任务体素由 283 增至 295。双杯场景两个时间点均报告 ambiguous_task_target，融合体素为零。

配对后的共视表面近邻距离中位数为 1.76 mm。该值以 18 mm 邻域内样本计算。独立的垃圾盒代理表面积测试显示，无模拟噪声的最大 P95 为 0.0057 mm，35% 缺深度加 2 mm 模拟噪声时为 3.07 mm。使用米制可见点和已知盒面，不说明真实物体完整尺寸或姿态误差。每对 CPU 几何 P50/P95 为 59.72/77.33 ms，排除文件读取、可视化和模型推理。

## 复现与工作台

    P=logs/perception-v1
    PY="$P/venv/bin/python"
    CAP="$P/run-03"
    MASKS="$P/scene-fixtures-repro"
    OUT="$P/scene-replay-repro"
    "$PY" -m scripts.perception.scene_geometry_fixture prepare "$CAP" "$MASKS"
    "$PY" -m scripts.perception.scene_replay "$CAP/observations" "$MASKS/masks" "$OUT" \
        --task config/perception/scene-geometry-task.json --kinds config/perception/scene-geometry-kind.json \
        --source oracle_fixture --stationary-scene
    "$PY" -m scripts.perception.scene_geometry_fixture evaluate "$CAP" "$OUT" "$MASKS" "$OUT/metrics.json"

原始捕获可按 [RGB-D 复现说明](PER-01A.md#复现) 重新渲染。打开输出 index.html 查看每对固定／腕部 RGB、深度、掩码、俯视点云、任务体素数、拒绝原因及逐节点 NPZ。原始读数、结果和索引保存在本地 logs/perception-v1/。本轮重放证据为 scene-replay-reviewed/，逐文件校验清单为 evidence/scene-replay-reviewed.sha256。

## GPU 依赖

**SAM 3.1 正式推理、视频跟踪、本地 VLM、GPU 性能测试均为 Blocked — GPU unavailable。** Meta 固定源码对完整 Multiplex 模型做了 1,623 个张量键名和形状的结构核对，三项不匹配计数为零。该检查使用 CPU 结构分析，实际 CUDA 严格加载和推理仍待运行。A100 等卡任务按用户最新指示已恢复，观察到空卡后才启动。已有 CPU 图像实验为历史独立证据。运动安全限制保持。
