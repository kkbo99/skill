# 3D-SPEC-01 双 RGB-D 米制几何审计

[#35](https://github.com/kkbo99/skill/issues/35) · [PER-01A 场景几何](PER-01A-Scene-Geometry.md) · [ARCH-01 #18](https://github.com/kkbo99/skill/issues/18)

开工基线是 feature/perception-v1 的 68603c7，包含 8364a15。冻结矩阵文件与基线逐字节相同。原始 28 份 RGB-D 的逐文件校验通过。实验使用 macOS arm64、Python 3.11.15、Open3D 0.19.0、NumPy 2.4.6、SciPy 1.17.1、MuJoCo 3.3.7；依赖一致性检查通过。Open3D 为可选 CPU 路径，默认场景回放仍使用 NumPy/SciPy。

## 源码与数据流

| 路径 | 实现和适用范围 |
| --- | --- |
| [capture.py](../scripts/perception/capture.py) → [rgbd.py](../dexdemo/perception/rgbd.py) | MuJoCo 固定／腕部 RGB 和光轴深度，内参、采样时间和变换绑定。RGBDPair 核对同一基准、时钟域、场景和 20 ms 同步上限 |
| [geometry.py](../dexdemo/perception/geometry.py) | 自主 NumPy 反投影、图像四邻差分法向、深度断裂拒绝、TaskSpec 目标体素。深度缺失留空 |
| [scene_geometry.py](../dexdemo/perception/scene_geometry.py) | 自主关联和场景图。SciPy cKDTree 支撑半径邻域与双向近邻。倒序重复、目标歧义及静止场景条件仍由该层处理 |
| [open3d_geometry.py](../dexdemo/perception/open3d_geometry.py) | 可选 Open3D 点云工厂、半径滤波、PCA 法向、点面 ICP、CPU VoxelBlockGrid 局部 TSDF |
| [scene_replay.py](../scripts/perception/scene_replay.py) | 复用同一配对、语义与时效逻辑，切换点云适配器，导出由观测绑定的场景、可见几何及调试页 |
| [scene_geometry_fixture.py](../scripts/perception/scene_geometry_fixture.py) → [spec35_geometry.py](../scripts/perception/spec35_geometry.py) | 独立 Oracle 掩码、身份与几何评估。夹具图的规划候选为空，评估器核验图的来源、后端、场景与时间 |

### Open3D 接口核验

- 米制反投影为 p_base = T_base_optical · [z K⁻¹(u,v,1)ᵀ,1]ᵀ。Open3D legacy 工厂在内部逆转传入的 extrinsic，故适配器传 T_optical_base。Float32 深度输入已是米；UInt16 的旧相机工厂测试证实 600 / 1000 = 0.6 m。CPU tensor TSDF 显式计算 raw / depth_scale，传入 Float32 米深度和 depth_scale=1。Open3D 针孔适配对非零 skew 显式拒绝。 [PointCloudFactory.cpp v0.19.0](https://github.com/isl-org/Open3D/blob/v0.19.0/cpp/open3d/geometry/PointCloudFactory.cpp) · [VoxelBlockGrid.cpp v0.19.0](https://github.com/isl-org/Open3D/blob/v0.19.0/cpp/open3d/t/geometry/VoxelBlockGrid.cpp)
- 适配器的本实验量程为 0.04–3.0 m。无效、遮挡导致的未观测点和量程外点留空；整片无米制支持或支持率低于 30% 的实例拒绝。量程只用于本实验。3 mm 图像深度跳变、PCA 与图像法向相差超过 30°、近邻在参考法向方向跨越 2.5 mm 或支撑不足时拒绝法向。阈值以下双层无法由本测试保证分开。 [EstimateNormals.cpp v0.19.0](https://github.com/isl-org/Open3D/blob/v0.19.0/cpp/open3d/geometry/EstimateNormals.cpp)
- 点面 ICP 为标定基准附近的诊断。20 mm 对应半径，双向近邻覆盖下限 0.35；以目标法向构造局部归一化 6 列雅可比，最小／最大奇异值比至少 0.025。求解后复核覆盖、可观性、中心位移 ≤5 mm、旋转 ≤3° 和残差 ≤6 mm。仅保存通过的相对变换，场景和标定仍沿用采样时刻给出的变换。
- 局部 TSDF 使用 10 mm voxel 和三体素截断带，要求显式确认静止场景。0.19 对 Float32 深度与 RGB8 混合输入会拒绝，故颜色转为匹配的 Float32。仅把有权重且提取出的零交叉作为可见面候选；未观测空间保持未知。 [Open3D 0.19 TSDF 教程](https://www.open3d.org/docs/0.19.0/tutorial/t_reconstruction_system/integration.html)

## 冻结对照与失败

| 指标 | NumPy/SciPy | Open3D |
| --- | ---: | ---: |
| 合格双视角机会 | 81 | 81 |
| 正确、错配、漏配 | 80、0、1 | 80、0、1 |
| 每对 CPU 几何 P50／P95 | 60.95／84.29 ms | 159.85／208.18 ms |
| 勺头功能区域保留点／Oracle 像素 | 4,865／5,153 | 4,861／5,153 |
| 勺头椭球径向误差最大 P95 | 5.26 mm | 5.26 mm |

两种后端均漏配双杯场景第二对观测中的盘子，保留原失败。对共用量程内的 28 幅投影，数值最大差为 4.01×10⁻¹⁶ m；适配器排除了 213,459 个小于 40 mm 的有效原始像素，集中在腕部近场。这是同源数值一致性检验。功能区域指标来自已标注的勺头代理与可见深度，涵盖缺深度与噪声。Open3D 计时包含额外的原 NumPy 支撑校验，两者都排除文件读写、可视化和推理。

80 个冻结对象 ICP 诊断中，28 个偏离标定先验、17 个表面支撑不足、16 个退化、10 个优化后不可观、9 个重叠不足。没有将这些候选应用到场景。三面夹具的已知毫米位移通过；完全重叠但两组面各相差 19 mm 的输入被残差门限拒绝。另覆盖非单位或有倾斜外参、米／毫米单位错误、时间错位、平面、孔洞和近距离薄层误混。

### 局部 TSDF 和点体素

以四组垃圾盒代理两视角作对照。覆盖率为原观测样本到结果 15 mm 内的比例。反向覆盖同时保存，四组结果均为 100%。表面误差以独立盒面计。

| 场景 | 点体素／TSDF 覆盖率 | 点体素／TSDF 表面误差 P95 |
| --- | ---: | ---: |
| 餐后桌面 | 100%／97.9% | 0.0026／6.36 mm |
| 低分辨率 | 100%／91.0% | 0.0056／4.39 mm |
| 35% 缺深度及噪声 | 100%／96.2% | 3.54／2.73 mm |
| 遮挡 | 100%／97.9% | 0.0026／6.36 mm |

TSDF 在此噪声条件下降低误差，同时牺牲一部分观测覆盖；在另外三个场景中误差增加。保留点体素作为默认实现。新增的异形未知实例用单独的两对真实渲染测试，四个视角保留 649–2,917 个可见点。默认类别声明不包含该物体，四次均报告 undeclared_kind。

## ARCH-01 兼容提案与后端边界

提交给 Worker A／视觉架构师的兼容提案是让 ObjectState 继续省略未知整物 pose 和 joint_axis，使用 geometry_version 指向只读证据。证据旁表保留可见范围、未观测边界、坐标帧和时间、有效率、法向支持及配准拒绝原因。后续如需表示不确定性，建议先增加有版本的旁表而不重写共享 schema。ICP 质量与 TSDF 网格仅作为诊断，Control 保有在线状态及授权。

OctoMap 的 BSD 核心库可独立经 CMake 构建。后续只读占据适配可把米制点云和基准坐标系中的传感器原点传给 insertPointCloud，按 free / occupied / unknown 查询并保存快照；对象移动后的清除策略和碰撞代理仍需单独验证。无需为此接入 ROS2 导航栈。DovSG 只参考论文中的受影响区域局部更新思路，未核验到可复用源码许可，未复制代码。 [OctoMap 官方源码](https://github.com/OctoMap/octomap/tree/f1370e911f981bdb06934056a4e35ea8d4e926d5) · [DovSG 论文](https://arxiv.org/abs/2410.11989)

## 复现与证据

    P=logs/perception-v1
    PY="$P/venv/bin/python"
    uv pip install --python "$PY" -r requirements-open3d.txt pytest
    export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    R="$P/spec35-repro"
    CAP="$P/run-03"
    "$PY" -m scripts.perception.scene_geometry_fixture prepare "$CAP" "$R/fixture"
    for backend in numpy open3d; do
      "$PY" -m scripts.perception.scene_replay "$CAP/observations" "$R/fixture/masks" "$R/$backend" \
        --task config/perception/scene-geometry-task.json --kinds config/perception/scene-geometry-kind.json \
        --source oracle_fixture --stationary-scene --backend "$backend"
      "$PY" -m scripts.perception.scene_geometry_fixture evaluate "$CAP" "$R/$backend" "$R/fixture" "$R/$backend/metrics.json"
    done
    "$PY" -m scripts.perception.spec35_geometry "$CAP" "$R/fixture" "$R/open3d" "$R/comparison"
    "$P/venv/bin/mjpython" -m scripts.perception.capture "$R/novel" --matrix config/perception/spec35-novel.json \
        --cache "$P/assets" --prepared "$P/prepared" --oracle
    "$PY" -m pytest -q -rs

原冻结观察的捕获命令见 [PER-01A](PER-01A.md)。对 novel 捕获重复夹具生成、Open3D 回放及独立评估，即可复现未知实例拒绝及四路点云。原始观测、失败案例、评估 JSON、工作台、环境清单、测试日志与 NPZ 校验清单位于 logs/perception-v1/issue35/。原始数据保留在本地权限范围。SAM 3.1 GPU 推理及正式跟踪仍待验收，真机与运动安全权限保持。

验证结果为全量 168 通过、20 跳过。跳过项为 ROS2、可选 SDK、历史证据及受限七轴资产。证据索引 SHA-256 为 c40e9331286e04ad881f26a8c2382500d0df8b246d53ad09e44f88770f49d516，最终独立比较报告 SHA-256 为 aa4badbc864010f56815c4c1dd492800edb1f23a9085e4930ef05ee7266abf1c。
