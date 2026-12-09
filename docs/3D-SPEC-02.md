# 3D-SPEC-02 任务驱动多视角增量重建

[#36](https://github.com/kkbo99/skill/issues/36) · #35 整改基线 25bca13 · CPU 与 MuJoCo 仿真 · Awaiting Acceptance

## 实现和边界

原 TaskReconstruction 保留 First-Hit 默认值。对照在同一引擎中使用等权均值或选择最接近均值的原测量点，稳定排序避免同源样本因输入次序变化造成代表点分歧。相向薄壁样本的均值可落入空隙，定向测试保留该反例。所有输出仍需独立的接触资格检查。

ReconstructionSession 复用米制 RGB-D、TaskSpec 和 SceneGeometry 的实例与视角映射。任务默认值、对象覆盖值和局部 AABB 可分别配置。会话绑定场景、基准帧、时钟、标定、实例、ROI 和参数，拒绝重复、过期、冲突、缺少静止证据和超预算输入。已观测场景明确运动时使会话失效。几何摘要绑定原观察 ID、掩码散列、相机校准、完整可见几何和融合点。归档结果保存有效法向掩码。持久化检查点以原观测重放并核验摘要，恢复成本随输入量增长。

Open3D 0.19 的 VoxelBlockGrid 原生持续积分与原批量入口共享实现。TSDF 比较 3/5/10 mm 分辨率、9/12/15/30 mm 截断、0.5/1.5 提取门限。持久化摘要前对原生点集排序，以消除哈希遍历顺序差异。点体素比较 1/2/3/5/10 mm。体素变细并不会提高深度测量的物理精度。

策略先评估 5 mm 实测代表点。根据最差单视角覆盖、最近邻测量支持、法向、采样分布、视角基线和一致性选择是否保留。具备视角基线且支持不足时，最多尝试 3 mm、2 mm 和一个 TSDF 候选。候选因覆盖或支持下降可被拒绝。ARCH-01 和 Control 保持原有权威。Oracle 夹具永远标记为离线诊断来源。

## 实验

保留 #35 原始采集索引 121 项和冻结实验索引 336 项。原观察独立比较重跑的 80 个 ICP 拒绝、四组盒面对照点数、覆盖及 P95 一致。盘子漏配及缺深度勺头 10 mm TSDF 仅 1 点、60.37% 覆盖的原负例保留。

四个开发场景和一个新形状未知实例各有 4 个输入机位和 4 个独立高分辨率参考机位，共 40 幅真实 MuJoCo RGB-D 渲染。输入掩码是标记过的几何夹具。无注入噪声的参考单独保管，仍只能检验可见表面。未知新形状在冻结策略后运行，和 #35 的异形代理不同。未知类别、完整物体姿态、摩擦、质量及关节信息保持未知。

| 场景 | 自适应参考覆盖 5 mm，第 2 → 第 4 视角 | 固定 10 mm TSDF，第 4 视角 | 自适应末帧功能区 P95 | 末帧动作 |
| --- | ---: | ---: | ---: | --- |
| 缺深度勺头 | 99.67% → 100.00% | 55.29% | 5.20 mm | 请求补拍 |
| 盘子薄壁 | 93.59% → 99.38% | 68.50% | 1.40 mm | 保留 |
| 杯把局部 | 91.74% → 98.64% | 40.33% | 3.34 mm | 保留 |
| 遮挡杯 | 56.31% → 82.26% | 40.71% | 14.93 mm | 请求补拍 |
| 未知实例 | 76.97% → 99.77% | 42.81% | 2.17 mm | 请求补拍 |

杯把的独立侧视参考有 1,257 个孔洞像素，末帧代表点投影占用其中 15 个。这个量受像素离散与噪声影响。遮挡杯最后一路无新增支持，持续请求补拍。5 mm First-Hit 的正序与倒序的最近邻 P95 为 2.66–3.06 mm。等权质心、实测代表点在四个开发场景倒序对照的点集 P95 为 0。五个场景的持续积分与同序批量 TSDF 两向 P95 均为 0，代表点及 TSDF 检查点均恢复成功。

开发集 16 个阶段有 4 次正确保留、8 次正确补拍和 4 次保守补拍。独立未知实例第二帧发生一次误保留，当时参考覆盖仅 76.97%，另有两次保守补拍。离线充分性采用 5 mm 参考覆盖至少 90%、3 mm 实测支持至少 95%、功能区 P95 至多 5 mm 以及至少 20 点。误保留仍需后续解决，当前证据不足以用于操作授权。

相对固定 5 mm 实测代表点，20 个阶段在 2/3/5/10/15 mm 的参考覆盖均无下降。2 mm 和 3 mm 方案在个别阶段被选用。TSDF 候选参与比较且均未获选。开发集 CPU 自适应阶段 P50/P95 为 24.58/154.10 ms，独立集为 73.50/201.75 ms。时间由策略路径实际积分耗时及选择开销相加。比较进程峰值内存分别为 311.17 MiB 和 274.27 MiB，包含并存的实验后端。逐阶段 JSON 保留双向最近邻、五档覆盖、测量支持率、有效法向、输出点数、功能区误差、拒绝及后端开销。该实验没有真实传感器、正式 SAM 3.1、动态场景及真机证据。

## 复现

在研究工作树使用已经校验的仿真资产。macOS 用 mjpython 渲染。R 指向新的输出位置。

    P=logs/perception-v1
    R="$(mktemp -d)/spec36"
    PY="$P/venv/bin/python"
    export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    mkdir "$R"
    for split in development holdout; do
      "$P/venv/bin/mjpython" -m scripts.perception.spec36_capture "$R/$split" \
        --cache "$P/assets" --prepared "$P/prepared" --split "$split"
      "$PY" -m scripts.perception.spec36_benchmark "$R/$split" "$R/$split-geometry"
      "$PY" -m scripts.perception.spec36_evaluate "$R/$split" "$R/$split-geometry" "$R/$split-evaluation.json"
      "$PY" -m scripts.perception.spec36_consistency "$R/$split" "$R/$split-geometry" "$R/$split-consistency.json"
    done
    "$PY" -m pytest -vv -ra tests/test_spec36_reconstruction.py tests/test_perception_v1.py tests/test_open3d_geometry.py tests/test_scene_geometry.py tests/test_arch_01.py
    "$PY" -m pytest -vv -ra

定向 62 项通过，全量 196 项通过、20 项跳过。跳过项沿用缺失的 ROS2、可选 SDK、授权七轴资产和历史材料。MuJoCo 渲染器报告 OpenGL 缺 ARB_clip_control，深度精度受限。原始采集和逐项结果仅保留在私有证据包。

源码见 [点体素](../dexdemo/perception/geometry.py)、[原生 TSDF](../dexdemo/perception/open3d_geometry.py)、[会话与策略](../dexdemo/perception/reconstruction.py)、[冻结配置](../config/perception/spec36.json)。
