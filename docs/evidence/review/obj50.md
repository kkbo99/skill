# OBJ-SPEC-01 阶段研究记录

公开起点为 main `335763e`。本轮覆盖 Worker B 的观察建模和消费验证。阶段一的表面归属与阶段二的柔性物理自由边均有开放条件。各批为历史回归或诊断，独立布局留出待 Worker C 提供。对应 [#50](https://github.com/kkbo99/skill/issues/50)、[协议记录](../../architecture/adr/10-observed-object-model.md) 及 [#47](https://github.com/kkbo99/skill/issues/47)。

## 第一阶段：对象、部件与局部参考系

同一实例可保留观测、运动类型 unknown 和可撤销假设。既有规划入口拒绝未知类型。部件旁表绑定父实例修订、语义摘要及可见像素。参考关节参数与多状态估计走两条独立来源，当前仅有合成夹具。单次盖面观测不能发布机构轴、行程或开启方向。

输入为 #46 的 1280×720 双相机 RGB-D 及两组冻结的真实 SAM 3.1 结果。8 个提示 × 顶视、斜视、双视共 24 个请求，含缺失及拒绝。表面诊断规则使用独立视点、标定误差、完整掩膜外侧的米制深度和跨视角回投影；未按本批真值调参。

| 勺子双视角，每像素每视图计一次 | 原 SAM 掩膜正确 / 全部 | 模型支撑正确 / 全部 | 模型支撑错收 |
| --- | ---: | ---: | ---: |
| 顶视 | 733 / 814 | 453 / 453 | 0 |
| 斜视 | 293 / 332 | 198 / 199 | 1 |
| 合计 | 1026 / 1146 | 651 / 652 | 1 |

对这一实例减少 119 个错误像素，同时损失 375 个正确像素。唯一错收在斜视轮廓，内部 488/488 正确。1/24 个请求能诊断消费，23/24 个因缺失或歧义等原因无输出，正式的 `visible_surface` 消费为 0/24。要求正式表面的调用会收到 `unqualified_object_surface` 或缺少观测量。没有独立资产级泛化估计。每个请求包含读取、校验冻结材料、场景更新及相应的发布/消费。本次 P50/P95 约 0.165/0.356 秒，进程峰值 435 MiB，24 项合计 CPU 4.89 秒。使用既有推理结果，不含模型启动、GPU 推理、采集和排队。

E 侧 `AffordancePublication.from_plan_request()` 和 `in_base()` 在有实测完整变换时转换点与法向，复核实例、部件、来源和版本，进入 `estimate_region → consume → assess_pose`。A 侧实际求解入口目前使用固定夹具，缺少可发布的实测区域。#46 仿真提议器正链已重放，勺面局部量可读，勺轴和完整位姿被拒，碗保留身份歧义。旧牛奶盒角点仍为 unknown。当前对象模型没有正式可用的物理自由边、关节部件或 AFF 驱动的整任务执行结果。

## 第二阶段：边界与 C1 采集

D0 保存原始轮廓、深度关系、局部切向和法向；D1 用光轴组织深度及 NaN 执行 PCL 1.15.1 OrganizedEdge；D2 检查跨视角米制一致性和法向。在 Linux A800 主机实际运行上述 CPU 几何。3 mm 与相对深度步长 0.01 用作本批诊断参数。默认规划门槛沿用原协议。

- Amber 320×240，V2 固定视角 215 个轮廓像素中 86 个属于目标。D2 保留 4 个，4 个均属于目标且距独立渲染轮廓至多 1 像素。V5 两视点均无候选。
- Sage 192×144，V2/V5 固定视点各有 116/65 个候选轮廓像素，腕部无候选。两个布局的封闭网格只能评价可见轮廓，缺少材料终止边的独立标签，物理自由边混淆表及有效发布率无法据此估计。
- #46 的 1280×720 批次未检测出布。勺子 D2 得到 19/177 个对应轮廓，其余记录含遮挡、回投影冲突及法向不足等。此批与 SEM44 分母各自独立。D1/D2 为实验路径。

SEM44 C1 为 800×500。诊断先验证冻结 XML、构建清单、相对依赖、颜色干预掩膜及观测摘要，使用 MuJoCo 3.3.7，保持同一状态执行普通 RGB pass 读深度、stock depth 和 segmentation。原 stock 在全部有效像素逐值重现，分割逐值重现。顶视 10,030、斜视 5,661 个颜色掩膜像素原先全部落在 tabletop。单独抬高可视布顶点 50 mm 后 stock 分割仍有 0 个布像素。

在已完成同状态 skin 数据上传后，仅跳过重复上传，保留全部几何和已上传缓冲。颜色掩膜内部顶视 9,628/9,628、斜视 5,237/5,237 恢复为 cloth flex。轮廓带分别为 200/402、323/424，对应独立可视面三角形像素中心射线命中数。两视点内部相对可视面射线的深度绝对误差 P95 分别为 0.00049、0.00426 mm。恢复原上传后错误分割逐值复现。测量只针对 Apple M4、此固定状态；后续需由 C 验证修复后的新采集批次、移动状态及其他 skin。固定状态下跳过上传不能用于动态采集。生产模型不读取分割 ID、三角网格或独立标签。

## 复算

在仓库根目录使用项目感知 Python 环境。原生桥接沿用 PCL 构建入口 `scripts/perception/pcl/build.sh`。下列位置对应有权限的受控输入：POSE 为 #46 整改包的 integration；SEM 为 SEM44 日志根，内含 workerc、capture、verify-flex、portable-inputs、sam/v2、v5；OUT 为新的输出目录。

```sh
python -m scripts.perception.obj50_replay "$POSE" "$OUT/requests"
python -m scripts.perception.obj50_score "$POSE" "$OUT/requests" "$POSE/grading-oracle.npz" "$OUT/grade.json"
python -m scripts.perception.obj50_c1_diagnostic "$SEM/workerc/generated/scene.xml" "$SEM/capture" "$SEM/verify-flex" "$OUT/c1"
python -m scripts.perception.obj50_boundary_replay "$POSE/bundle-objects" "$POSE/predictions-objects" "$OUT/pose46-contours.json" --tolerance-m .003 --relative-step .01
python -m scripts.perception.obj50_sem44_boundaries predict "$SEM" "$OUT/contours.json" --tolerance-m .003 --relative-step .01
python -m scripts.perception.obj50_sem44_boundaries grade "$SEM" "$OUT/contours.json" "$OUT/contours-grade.json"
```

已验证 Python 3.11、NumPy 2.4.6、SciPy 1.17.1、Open3D 0.19.0、OpenCV headless 5.1.0.95、MuJoCo 3.3.7。权重、原始观测与第三方资产使用既有授权位置。补充 L3 压缩包的原始字节尚待核对。Worker A 的消费协议、Worker C 修复和独立留出、SEM-SPEC-05 的正式信任来源均保留外部验收项。

## 回归与可复现性

本机单线程全量 507 passed、34 skipped，另有 4 个子测试通过。跳过项含历史私有夹具、SDK/ROS2 和可选原生环境。Linux A800 节点上指定本次重建的 PCL 动态库及 OrganizedEdge 测试开关，模型、坐标、边界和 Pose 定向回归 68/68 通过。历史三面角点在默认并行设置下有 6/30 次得到不同拟合或拒绝原因；同一测试固定单线程后 30/30 通过。复算使用 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`。完整失败日志随受控包保存。
