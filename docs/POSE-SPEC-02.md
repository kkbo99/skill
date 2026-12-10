# 无 CAD 任务位姿与局部参考系

本阶段已获刚体几何与位姿证据基础设施限定验收。[正式签收与后续接口](evidence/review/pose46-acceptance.md)

[#46 的规格与验收记录](https://github.com/kkbo99/skill/issues/46) · [原生 PCL 构建说明](../scripts/perception/pcl/README.md)

## Worker A 消费约定

调用 `estimate_region(graph, session, atlas, occupancy_version, region, primitive, now_ns=...)`。调用者提供由当前允许接触的 AffordanceRegion 导出的 TaskRegion，以及操作所需的几何基元。入口复核当前 SceneGeometry 实例、修订、已接纳 RGB-D、观测时刻外参、标定发布、占据快照和 SPEC-03/04 时效。几何支持取自 ReconstructionSession 的区域内点。容差为已传播的区域最大点标准差的三倍。相邻视角的既有 Open3D 局部 ICP 提供重叠率、残差和退化原因。拟合点沿用采样时的标定坐标。

`PoseEvidence.consume(graph, session, atlas, region, now_ns=...)` 在消费时核对内容摘要、证据版本与时效，并返回 JSON 记录。记录包含观测标识、坐标系、任务区域、米制误差预算、方法、参数、独立重算的内点距离、支持数和重采样稳定性。姿态方向按无向轴消费。圆的圆心和法向、圆柱轴线与半径属于对称等价模型；沿轴位置、绕轴角度和法向符号按模型保留歧义。平面、边缘、角点和单面盒体可输出局部参考。证据不足返回 unknown；接口保留 full 类别，当前基元均不能证明一个具有唯一物体系的六维变换。

Worker A 应通过 `assess_pose(..., required_observables=(...), now_ns=...)` 声明消费所需的量。例如圆心任务传入 `("circle_center", "unoriented_normal")`。几何不充分会进入 SPEC-04 的视角评分、预算与过期校验。没有合适视角时返回 insufficient_evidence。PoseEvidence 与 ARCH-01 ObjectState 通过 instance、revision、geometry_version 对应。局部结果仅供规划评估；Control 仍独立持有运动授权。此交付提供供双方验证的消费接口，实机动作与 Worker A 的外部签收不在当前实验数据中。

## 环境与复算

本机运行 Open3D 0.19.0（MIT）、SciPy 1.17.1（BSD）、NumPy 2.4.6（BSD 及打包组件许可）、OpenCV 5.1.0（Apache-2.0）、MuJoCo 3.3.7（Apache-2.0）。Linux x86_64 另测 Open3D CPU 0.19.0、SciPy 1.17.1、NumPy 1.26.4 与 OpenCV 4.11.0。PCL 1.15.1 的构建、链接、运行环境及许可证见原生适配说明。

`scripts/perception/pose46_capture.py` 按冻结布局生成米制 RGB-D 和独立评价真值。`pose46_fixture.py` 从渲染深度及明确标记的 Oracle 掩码建立任务区域；`pose46_predict.py` 仅接收观测点与基元类型，`pose46_evaluate.py` 在预测结束后读取独立真值。所有阈值及仿真尺寸单位见 [矩阵配置](../config/perception/pose46-matrix.json)。局部拟合的正确率在有任务区域输入的条件下计算。

原冻结桌面数据先经 [场景回放](PER-01A-Scene-Geometry.md) 生成带摘要的图节点。以下命令分别对标记来源的节点云运行同一 B4 可见平面诊断。3 mm 是该诊断采用的仿真容差。几何发布中的拒绝和漏检单独计数。原冻结桌面图没有逐个平面姿态真值，该诊断衡量输出覆盖率。

```sh
python -m scripts.perception.pose_replay logs/pose46/frozen-oracle logs/pose46/oracle-plane.json --source oracle_fixture --tolerance-m .003
python -m scripts.perception.pose_replay logs/pose46/sam-holdout logs/pose46/sam-plane.json --source semantic_prediction --tolerance-m .003
python -m pytest -q tests/test_pose_geometry.py tests/test_pose_pcl.py tests/test_pose_evidence.py
```

## 真实 SAM 3.1 语义输入

在 Linux A800 80 GB 上使用已冻结 SEM-SPEC-01 留出策略、官方权重与原始标定重跑 2 个布局的 8 幅 MuJoCo 图像，72 个提示条目。独立分割评价得到 TP 23、FP 4、FN 33，精确率 85.2%、召回率 41.1%、匹配掩码平均 IoU 0.969。冷加载 15.52 秒，提示延迟 P50/P95 为 53.94/60.10 ms，峰值 CUDA 已分配 5.52 GiB。缺失实例会减少下游位姿覆盖。原始预测与逐项评分位于受控工作树的 logs/pose46/gpu-holdout 与 grade-gpu.json。

```sh
python -m scripts.perception.sem42_predict predict config/perception/sem42-holdout.json "$CAP/observations" "$RUN" --checkpoint "$CKPT" --frozen-policy "$FROZEN/sem42-holdout.json" --calibration "sim-rgbd-matrix-$(sha256sum "$CAP/matrix.json" | cut -d' ' -f1)" --max-memory-gib 32
python -m scripts.perception.evaluate_sem42 config/perception/sem42-holdout.json "$RUN" "$CAP" "$OUT/grade-gpu.json"
```

CAP、RUN、CKPT、FROZEN、OUT 分别为已冻结捕获目录、新推理目录、受控权重、冻结策略目录和评价输出目录。复现语义图时使用同一标定、语义清单与预测目录。

冻结桌面 Oracle 的 14 对图像产生了 80 个节点，其中 40 个可输出局部平面。真实 SAM 开发集的 14 对图像产生 14 个节点，5 个可输出。A800 重新推理的留出集 4 对图像产生 3 个节点，1 个可输出。统计单位是各帧的节点，包括重复出现的实例；三组任务输入及物体数量不同。

## Linux 实测与独立评价

Linux 的 42 个留出观测条件中，B4 输出 24 次，22 次通过独立几何评分。两次错误接受来自同一个纸盒角点的单视角及双视角估计。角点位置误差约 18.7 mm，超过冻结的 12 mm 门限，同时拟合内点 RMS 低于 2 mm。8 个预先指定必须拒绝的条目全部拒绝。两种错误率的分母不同。Linux 单线程 B4 进程 CPU 时间 P50/P95 为 9.75/46.72 ms，冷启动至首个估计为 427 ms，进程峰值 RSS 为 254.5 MiB。

同一重建会话每种基元仅保留最近一次已发布结果。消费时同时核验发布版本和当前语义、重建、占据状态；同一基元重新估计会取代旧结果。姿态可观测性以所需输出量检查；真实机器人执行及抓取任务完成率尚无测量。

[完整几何矩阵、误差及耗时](evidence/review/pose46-matrix.md) 包含五条基线、留出像素独立残差、冻结文件摘要及 B2 归因复核。冻结后仅修正 B2 的角点后端归属，并逐字段比对 B4 的全部 82 个预测。Linux 的 PCL 最小夹具与混合管线均实际运行，本机全量回归为 360 项通过、35 项因 ROS2、可选资产、SDK 或历史实验记录缺失跳过。Linux 最终定向测试为 33 项通过。

## 独立复审整改

`c1b42ee` 的冻结矩阵作为阶段基线保留。当前物理角点需要独立边界支撑；柔性边缘以未知和完整掩码边界观测提交给 Object Modeling。五组原始评价结果、完整性反例、整改后的输出覆盖和对接记录见 [独立复审整改](evidence/review/pose46-remediation.md)。
