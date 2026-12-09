# PER-01A 双 RGB-D 与桌面重建

[任务 #19](https://github.com/kkbo99/skill/issues/19) · [ARCH-01 #18](https://github.com/kkbo99/skill/issues/18)

研发基线为 e5d0833968aea76806ba99daa8fb7510fed4fe77。本阶段复用 L3 感知、AssetRegistry、桌面装配、O6 腕台和 ARCH-01。Control 继续持有 WorldState 和运动授权，功能区域研究归属 [#20](https://github.com/kkbo99/skill/issues/20)。

## 实现和验证

- [观测契约](../dexdemo/perception/rgbd.py) 使用 rectified RGB8、米制光轴深度、有效像素、像素中心内参及 T_base_optical。光学坐标右、下、前。RGB、深度、位姿带纳秒时戳和时钟域。双路共享场景版本及基准坐标系。
- [三维几何](../dexdemo/perception/geometry.py) 使用 p_base = R(z K⁻¹[u,v,1]ᵀ) + t。四邻差分叉积估计朝向相机的法向。缺邻点、跳变超过 25 mm 或退化时保留无效法向。任务增量融合将观测点按米制体素去重，拒绝任务外实例、过期数据、版本冲突和容量超限。
- [采集](../scripts/perception/capture.py) 从 MuJoCo 渲染固定、腕部两相机。腕部相机外参定义在 O6 掌体；两个观察位置使用预设腕台构型。当帧和评估真值同写时，各自保存在独立目录。
- [观测进程](../scripts/perception/reconstruct.py) 校验配对、时差和冻结矩阵，只读观测及可选任务掩码。掩码须带观测 SHA-256、任务实例 ID 和布尔像素阵列。无掩码时仅输出全帧可见几何。带掩码的 TaskSpec 入口已用合成观测测试。实际实例关联等待 SAM。
- [离线评估](../scripts/perception/evaluate.py) 验证相机名、时间、场景版本和原图 SHA-256，再用 Oracle 计算上表面误差和覆盖率，以及离轴勺头椭球的径向误差。掩码评分测试覆盖漏检和顺序稳定性。当前没有模型预测结果可评分。

## 冻结桌面矩阵

[冻结配置](../config/perception/tabletop-v1.json) 包含餐后桌面、杯遮挡、35% 缺深度及 2 mm 光轴噪声、同类双杯、保留碗和不存在概念、低分辨率、带盖桶。每个场景两对相机图，合计 28 幅视图。常规 320 × 240，低分辨率 128 × 96。使用 YCB 杯、碗、瓶、柠檬扫描。盘、勺、垃圾、归置盒和带盖桶是仿真代理，桶盖含被动铰链。抹布、挂架、碎屑及真实垃圾桶资产待补齐。

第一次评估把桌板侧面纳入高度统计，固定相机 P95 出现约 4–5 mm。后续评估由独立真值限定桌面上表面，保留两轮原始记录。当前 Mac 渲染器提示 ARB_clip_control 不可用。全帧有效比例与视角中的背景比例有关。无 Oracle 的独立重渲染与含 Oracle 导出的 28 份观测逐字段一致，Oracle 文件误送观测入口和固定／腕部真值文件互换均有拒绝测试。

| 几何指标 | 固定视角 | 腕部视角 |
| --- | --- | --- |
| 无噪声桌面误差 P95 的最大值 | 0.0073 mm | 0.0047 mm |
| 缺深度及噪声下桌面误差 P95 的最大值 | 2.08 mm | 3.03 mm |
| 缺深度下桌面有效像素覆盖的最小值 | 64.65% | 64.76% |
| 无噪声离轴勺头误差 P95 的最大值 | 0.152 mm | 0.155 mm |
| 缺深度及噪声下离轴勺头误差 P95 的最大值 | 4.76 mm | 5.26 mm |

在餐后桌面观测上另跑一次 TaskSpec 杯子融合诊断。输入掩码由人工选定 RGB 图像窗口，加固定颜色阈值生成，未读取 Oracle 或模型权重。四帧累计可见体素为 210 → 287 → 287 → 339。两路与后续观察增加表面覆盖，重复固定视角不增加体素。该结果只验证观测到任务几何的入口，未评估语义正确率。任务、掩码和融合结果在本地 logs/perception-v1/fusion-demo/，可用 reconstruct 的 --task 和 --masks 参数重放；掩码与原始观测 SHA-256 绑定。

CPU 反投影与法向计算 28 次，P50 5.67 ms、P95 9.02 ms。计时不含渲染、文件读写、可视化及模型推理。误差仅针对仿真上表面和勺头代理。

## 复现

    uv venv logs/perception-v1/venv
    uv pip install --python logs/perception-v1/venv/bin/python -r requirements-perception.txt pytest
    P=logs/perception-v1/venv/bin/python
    M=logs/perception-v1/venv/bin/mjpython
    R=logs/perception-v1/repro
    "$P" scripts/fetch_o6.py
    "$P" -m pytest -q -rs
    OMP_NUM_THREADS=2 "$M" -m scripts.perception.capture "$R" --cache logs/perception-v1/assets --prepared logs/perception-v1/prepared --oracle
    "$P" -m scripts.perception.reconstruct "$R/observations" "$R/reconstruction"
    "$P" -m scripts.perception.evaluate "$R/observations" "$R/reconstruction" "$R/oracle" "$R/evaluation"

在合适的 Linux 图形环境下用 python 替代 mjpython。本机使用 Python 3.11.15、MuJoCo 3.3.7、NumPy 2.4.6 和 OpenCV 5.1.0.95。全量 145 通过、20 跳过。跳过项涉及 ROS2、可选 SDK、历史轨迹及受限七轴资产。旧定向回归 29 通过，1 项因缺少 rclpy 跳过。

## 推理环境与验收边界

预检在隔离的 A100 环境中执行。源码固定在 [Meta SAM 提交 931158e](https://github.com/facebookresearch/sam3/tree/931158ed160467ef343b345a2e7d6a413d61ac45)。已在独立 runtime 验证 PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128、CUDA 12.8 构建和两条官方入口导入。官方包依赖 NumPy <2，和项目的 NumPy 2 环境独立。锁文件 SHA-256 为 2bebdacdefbb1401b48ae3163e07278b58c7020e3313dae4334940e905d052d3。用固定公开 wheel 离线安装并校验散列，额外安装 psutil 7.2.2 和 pycocotools 2.0.11 以满足上游导入。预检禁用 GPU 可见性，未加载权重。SAM 3.1 跟踪入口默认启用 FA3，A100 首次实测使用 use_fa3=False 兼容路径并记录实测结果。权重等待官方 [SAM 3](https://huggingface.co/facebook/sam3) 和 [SAM 3.1](https://huggingface.co/facebook/sam3.1) 授权。

在服务器重跑权重无关预检。

    B=./perception-runtime  # replace with the isolated runtime directory
    CUDA_VISIBLE_DEVICES="" PYTHONPATH="$B/source/pinned/sam3-931158ed160467ef343b345a2e7d6a413d61ac45" "$B/runtime/bin/python" "$B/cache/sam_preflight.py"

官方源码压缩包 SHA-256 为 0abd31a93ca68b4aff41a332c876ea41d9bbd0db030c2d619f051c9ac2cd5f97。远端 evidence/ 保存预检、完整依赖版本和校验记录。四类 YCB 资产与 RoboCasa 微波炉九个文件已在远端 assets-verified/ 校验。服务器直接下载公开资产时发生读取超时，随后通过已校验的公开资产副本完成迁移。微波炉未纳入本次七场景基准。

当前证据覆盖仿真双路观测、可见几何、Oracle 隔离和软件回归。模型准确率、跟踪、目标整物姿态和尺寸、真实非 Oracle 抓取、并发显存及真机标定待验证。共享 GPU 运行等待时段确认。

## 原始证据

本地 logs/perception-v1/run-03/ 保留观测、Oracle、重建点与法向、RGB/Depth/Normal 对照 PNG 和评估 JSON。逐文件校验清单和测试日志位于 logs/perception-v1/evidence/。原始数据位于 Git 忽略目录。文档校验及 MkDocs 严格构建通过。

评估报告 SHA-256 为 bc66f49f39d2c2b1a0a966c5c9187e57c51f76800723040bba5a14511d090477。逐文件清单 run-03.sha256 的 SHA-256 为 599e82479a9f45cf1322cff723f725ca1934effd886da4856e61d40502a003d9。
