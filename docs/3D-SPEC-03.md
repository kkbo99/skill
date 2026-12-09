# 3D-SPEC-03 动态三维占据证据

[#38](https://github.com/kkbo99/skill/issues/38) · #36 整改基线 8b63bb1 · Awaiting Acceptance

## 实现

[OccupancyMap](../dexdemo/perception/occupancy.py) 用完整 RGB-D 的实际时间外参和米制深度生成射线。NumPy DDA 独立覆盖测试。标准组通过 OctoMap 的 computeUpdate 建立同一扫描的空闲和占据集合，占据优先。动态组复用 computeRayKeys，在深度误差边界与半体素对角线前截断，并以同一相机对体素中心复核可见深度。老占据在后方遮挡时保留。新发生遮挡且没有任何相机更新支持时，旧空闲证据退为过期。缺深度、量程异常和排除掩码不会生成空闲证据。相邻观测出现显著深度边界时停止该像素的清除。对机器人、已持物体或被传感器拒绝的反光像素，输入可以携带显式排除掩码。数值有效但实际错误的镜面深度仍可能污染地图。

同相机在同一扫描内占据优先。不同相机的相反证据进入冲突态。正常输出另含空闲、占据、未知、过期及待验证。OctoMap 副本原生执行 updateNode、updateInnerOccupancy、prune 和 search，之后与 Python 证据状态一起发布。原生变化检测计数与发布层状态变化计数分别报告。复核快照需要绑定当前版本，调用方可提供同一观测时钟的 now_ns 再检查时效。相机标定或场景 epoch 发生冲突后撤销当前版本，历史版可用于审计。

[SceneGeometry](../dexdemo/perception/scene_geometry.py) 仍负责实例。旁表只接受和本次投影输入逐相机摘要一致的当前节点，保留其 revision 和 geometry_version。过期、遮挡、单纯未观察、冲突和待验证是独立状态。已有时序轨迹同时出现同类多实例时，几何线索不足以确认不可见交换，旁表保守标记冲突并撤销重建可用性。此门控不修改原冻结关联引擎，也不生成新身份。[重建会话](../dexdemo/perception/reconstruction.py) 可消费当前已验证建议并撤销被改变实例的现行几何。事件或地图状态无法授权机器人动作。

### 执行事件兼容提案

给 Worker A/Control 的本地只读提案包含事件 ID、递增序号、观测时钟时刻、场景 epoch、候选实例、基准系 AABB、阶段和执行反馈。重复、旧序号、错场景及晚于扫描时刻的事件被拒绝或推迟。序号漏项记录，空间状态只能由实际新观察支持。失败或成功事件同样只能把相关证据标为待验证，时刻不晚于事件的扫描不能恢复区域。当最新视角证据不足时不发布操作级结果。ARCH-01、Control、公共运动接口及锁定机制沿用原约定。联机事件传输格式和授权由 Worker A/Control 审阅。

## 构建与冻结

可选原生依赖固定为 OctoMap v1.10.0，提交 007a0b5b6e4d3bb6c54f2c65a12234e03adcd72f，BSD 3-Clause。Apple Silicon CPU 已从官方固定源码编译并运行原生测试，依赖 Git、POSIX shell、C++17 编译器和系统 C++ 库。Linux 构建路径具备实现，尚未验证。当前试验未使用 ROS2、CMake、OpenMP 或 GPU。[原生适配与依赖锁定](../scripts/perception/octomap/README.md) · [上游许可证](https://github.com/OctoMap/octomap/blob/v1.10.0/octomap/LICENSE.txt)

#35 两个冻结索引共 457 项、#36 原审查包 594 项均已核对，未改写冻结指标。开发 8 场景及独立未知动态形状共 9 场景、27 对、54 幅真实 MuJoCo RGB-D。每对重放静态累积、标准 OctoMap、动态事件组，共 81 份地图。在固定开发参数后采集独立形状。原观测与模拟标注掩码分离。在线重放没有读取离线解析实体参考。机器人、夹爪、布料和桶盖采用仿真代理，通过受控设定位姿构造观测变化。布料是铰接条带，机器人是通用夹具，结果只覆盖视觉及占据更新。

## 实测

地图分辨率为 20 mm，深度边界门限 50 mm，测量余量 12 mm，最大射线长度 2 m。下表以 25,600 格的工作区实体中心为分母来源。错误空闲以真实实体体素计，错误占据允许参考表面的离散容差，严格指标也在 JSON 中。残影针对历史目标离开后实际腾空的位置。未知仅统计未建立证据的状态，冲突、过期和待验证另报。

| 数据 | 方法 | 错误空闲 | 错误占据 | 历史残影 | 空闲覆盖 | 未知 | CPU P50/P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 开发 | 静态累积 | 1.552% | 0.201% | 53.186% | 50.583% | 46.279% | 143.32/166.51 ms |
| 开发 | 标准 OctoMap | 1.552% | 0.201% | 53.186% | 50.583% | 46.279% | 152.77/169.77 ms |
| 开发 | 动态证据 | 0/36,151 | 0.010% | 6.787% | 42.333% | 53.767% | 135.62/155.44 ms |
| 留出 | 静态累积 | 0.971% | 0.326% | 60.377% | 50.649% | 46.090% | 154.12/162.63 ms |
| 留出 | 标准 OctoMap | 0.971% | 0.326% | 60.377% | 50.649% | 46.090% | 156.54/161.21 ms |
| 留出 | 动态证据 | 0/4,427 | 0.029% | 8.491% | 43.092% | 53.380% | 138.00/139.63 ms |

留出延迟只含 3 次更新。开发回放进程峰值 RSS 为 112.83 MiB，留出为 108.09 MiB，包含三组地图和评估前归档。开发动态组的原生树峰值为 7,584 节点、6,248 叶子。目标局部区域累计有 4,614 次状态变化，单帧最多 367。历史残影的改善伴随空闲覆盖下降。静态与标准组在这组短轨迹上的格点结果相同，JSON 保留两组各自运行时证据。

屏障遮挡及缺深度两组的 48 个旧址格均无新空闲，各维持 32 未知和 16 待验证。遮挡解除后 48 个格更新为空闲，缺深度恢复后 46 个更新为空闲。失败执行后的目标仍为 42 占据及 18 未知。早期版本在布料代理上出现擦过体素边缘而发布空闲、以及已被遮挡的历史空闲残留。保留修正前的报告和负例，最终布料两帧在两相机遮挡后的 23 和 20 个旧址格均无空闲。这些结果只支持当前仿真网格及参数的安全边界检查。

原场景图在开发集确认 27 个双视角关联，双视角错配 0，同类身份切换 2，重新编号 7。切换发生的多同类轨迹在新旁表标为冲突，保留失败样例。留出集确认 3 个双视角关联，错配和身份切换均为 0，重新编号 2。45 条旧版本、乱序、时间不一致及标定冲突探针均被拒绝。81 份快照的版本链已重算，修改证据的 81 项对照均导致摘要不一致。

## 复现

    P=logs/perception-v1
    PY="$P/venv/bin/python"
    OUT="$(mktemp -d)/spec38"
    mkdir "$OUT"
    export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    scripts/perception/octomap/build.sh
    for split in development holdout; do
      "$P/venv/bin/mjpython" -m scripts.perception.spec38_capture "$OUT/$split" --split "$split"
      "$PY" -m scripts.perception.spec38_benchmark replay "$OUT/$split" "$OUT/map-$split"
      "$PY" -m scripts.perception.spec38_benchmark evaluate "$OUT/$split/oracle" "$OUT/map-$split" \
        "$OUT/$split-report.json" --observations "$OUT/$split/observations"
    done
    "$PY" -m pytest -q tests/test_occupancy.py tests/test_octomap_backend.py tests/test_spec38_capture.py
    "$PY" -m pytest -vv -ra

定向测试 29 项通过。全量回归 237 项通过、20 项跳过。macOS 渲染报告 ARB_clip_control 不可用，深度精度受限。场景配置见 [冻结矩阵](../config/perception/spec38.json)。实际原图、深度、夹具、地图、逐项复算与拒绝记录随私有证据包交接。没有测真实传感器、柔性材料动力学、真机运动或规划可用性。
