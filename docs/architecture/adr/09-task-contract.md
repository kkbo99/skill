# ADR-W09 · 统一任务与规划快照

状态 Proposed。实现和验收见 [ARCH-01 #18](https://github.com/kkbo99/skill/issues/18)。

`dexdemo/core/task_spec.py` 提供严格版本化的 Pydantic 数据。现有 Control 与 WorldState 持有状态和授权。第一条适配链在 `scripts/v04_b1_benchmark.py`，从 MuJoCo fixture 创建标记为 Oracle 的只读快照，经现有七轴 IK、碰撞和时间参数化返回带绑定的候选或失败。仿真前复核请求新鲜度、场景、模型、关节初态和候选内容。旧 Fake HTTP 保留原 schema 与验证。

位姿采用米和单位四元数 xyzw，方向为 `T_parent_child`。旋转与滑动行程分别用弧度与米。关节数组依照请求中的名称顺序。关节轴定义于目标局部坐标。目标未知时省略位姿，仿真假设的摩擦带来源标签。接触区域标签表达候选允许接触区域，物理可行性以仿真验证为准。

后续接入感知、不确定性传播、经验库和泛用功能约束求值。离线 B1 的快照修订值按固定 fixture 使用，不代表已接入可变在线 WorldState。机器人版本包含本次适配中声明的模型与配置摘要，冻结基线另有资产清单。刚体放置、铰链、滑轨、弹性工具的契约例子已有序列化测试，功能操作动力学尚不在本次证据范围。

[算法、实现位置与复现](../../knowledge/general/task-snapshot.md)
