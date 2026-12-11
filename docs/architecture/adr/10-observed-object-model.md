# ADR 10 · 运动类型未知的实例与观测模型

状态为 Proposed。Worker B 的实现基线为 `335763e`。Worker A 对局部量及容差的确认、Worker C 的独立评价和真实机构验证仍待记录。[#18](https://github.com/kkbo99/skill/issues/18) · [#47](https://github.com/kkbo99/skill/issues/47) · [#50](https://github.com/kkbo99/skill/issues/50)

## 数据兼容

旧阻断位于 SceneGeometry 的类别声明检查、基于类别字典构建 ObjectState、ObjectState 的 Kind 字面值和 PlanRequest 的目标校验。SPEC-38 诊断脚本还曾将未知夹具默认标为刚体。已有 SPEC-35 静态历史报告保留当时的 `undeclared_kind` 结果。

| 输入 | 新观测入口 `read_observed_state` | ARCH-01 1.0 |
| --- | --- | --- |
| 既有 ObjectState，已声明 kind | 返回原 ObjectState | 延续原校验 |
| `schema_version="observed-state-1"`，`kind="unknown"` | 返回 UnknownMotionState，绑定 instance、revision、geometry_version、observed_at_s，pose 为空 | ObjectState / PlanRequest 拒绝此负载，`as_planning_state()` 返回 unknown_motion_kind 错误 |
| 原格式携带未知 kind 或额外字段，新格式携带额外字段、错误 kind 或未知版本 | 拒绝 | 拒绝 |

SceneGeometry 保留缺少类别声明的双视角匹配实例。单视角新实例、关联歧义和深度不足仍走原拒绝路径。`observed_states()` 校验占据与时效，返回当前观测候选。`planning_states()` 仅输出既有 ObjectState。未确认模型通过 `revise_motion_hypothesis(instance, revision=..., kind=..., evidence=...)` 变更。evidence 引用来源材料的 SHA256。该操作递增实例修订，撤回旧图，修订后的规划发现排除该实例。对 kind 提交 unknown 可撤销先前的类型假设。初始 kinds 配置中的声明在模型记录中标为 declared_hypothesis。

## 基础表面与部件

`publish_object_model(graph, session, now_ns=..., primitive=...)` 使用同一当前场景修订的完整采集、语义绑定和经标定的噪声。生产组合层通过 `semantic_observation(ObservationBinding)` 返回独立核验过的 SemanticObservation。发布器再次按采样帧、local_id、掩膜和标签校验。缺失获准 recipe 的生产者须拒绝解析。输入可以没有 AFF 或完整物体系。原始表面坐标以基座米制表达，`supported_uv` 可在原帧、原掩膜和 ReconstructionSession 中复算。

`foreground-peer-r0` 使用完整 Mask 外最近实测背景与前景的深度差，排除同像素竞争对象，并检查另一相机的投影深度。阈值采用全部入选采样点最大传播标准差的三倍。视野边缘、测距范围、未知背景、单视角和缺少位移基线会损失覆盖。这一方法的像素归属仍有错误，发布记录固化 `qualification="research_only"`，正式 `observable=[]`。显式传入 `diagnostic=True` 才能按 `diagnostic_observable` 读取研究量。默认消费者对所需表面返回 `unqualified_object_surface`，对缺少的量返回 `missing_observables`。已声明实例的既有 #46 有限验收范围保持原样，未知运动实例在原任务 Pose 路径返回 `unknown_motion_surface_unqualified`。

`primitive` 可选 plane、line、circle、cylinder，复用 #46 B4 的支撑、残差、稳定性、对称和退化输出。部件关系要求原图子 Mask 包含于唯一候选父 Mask，且有相应三维候选像素。记录具体父实例、版本、子观测局部 ID、相机与摘要。跨相机记录分别保留。部件接触、机构身份、不可见区域和完整物体系没有由这项检验证实。

## 关节来源

`joint_parameters(evidence, graph, session, (camera, local_part_id), source=..., now_ns=...)` 在读取时复核表面与当前部件。组合层用 `joint_artifact(PartBinding, source)` 解析授权材料与独立登记的 SHA256。当前父部件表面只能传入 `diagnostic=True` 用于研究。reference 输入为 joint-reference-1，输出参考父坐标系内的轴、原点及带单位行程。multi_state 输入为 joint-states-1，需要同一父/子帧、时钟和标定下至少三个不同状态及各自的实测变换、时间、误差和原观察摘要。拟合检查平移或旋转模型的逐状态残差和激励幅度，发布无向轴和实测跨距。机械限位、绝对零位、开启方向仍未知。合成契约夹具不计作实物关节正例。
