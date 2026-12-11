# 项目状态

集成分支 SYS-INT-01 已将受控比赛仿真接入 OpenRUA，包含七轴双台方块与独立 O6 牛奶盒腕台。限定范围及当前 C1 失效条件见 [集成验收记录](../SYS-INT-01.md)。

本页记录已经验证的技术能力与适用范围。开发任务的实时进度和验收状态见 [GitHub Issues](https://github.com/kkbo99/skill/issues)，协作流程见 [#1](https://github.com/kkbo99/skill/issues/1)，远程仿真部署见 [INF-01 #2](https://github.com/kkbo99/skill/issues/2)，工程工作台验收见 [ENG-001 #3](https://github.com/kkbo99/skill/issues/3)。

本审查分支包含 P0–P3 软件基线、P4 机器人仿真专题和已完成的 V0.4 增量。架构来源见 [现有架构](../architecture/current.md)，发布范围见 [交接](HANDOFF.md)。

| 层 | 可验证进展 | 能力边界 |
| --- | --- | --- |
| 软件 | Agent/Registry/Control/Mock 回归；Fake 回环协议 | 上层运动权仍属于 Control；GPU 服务和 Hindsight 尚未接入 |
| A | 5/5 名义腕台物体，13 个动力学回合重积分；已有验收标签 | 已知几何和受控支撑 |
| B0 | 同预算两组冻结扰动，40 个主矩阵回合与 6 个倾斜补充回合重积分 | 持续倾斜 0/6；正式确认待记录 |
| B1 | 两个规定初态的名义方块通过；11 回合重积分 | 取镊碰轨；真实臂、跨布局及功能任务未验收 |
| 硬件 | O6 仿真映射、SDK 独立只读，以及 ROS2 接入模板 | 六自由度为手部边界；真实机械臂自由度/映射/标定/急停验收未齐；真机取镊和电池动作锁定 |

[模块注册表](../architecture/module-registry.md) · [历史任务快照](TASKS.md) · [路线图](ROADMAP.md) · [根历史状态](../../DEVELOPMENT_STATUS.md)

## 真实资产增量

真实资产注册表固定四类 YCB 扫描与一个微波炉资产的来源、版本和校验值。腕部台架的柠檬抓取通过，门铰链通过被动验证，真实网格七轴抓取仍未通过。 [实验范围及证据](../V0.4_Real_Assets.md)

## ARCH-01 契约接入

四类目标可表达。七轴名义方块仿真已走通任务快照绑定和过期拒绝。在线 WorldState、生产规划服务及功能任务物理验收仍待接入。[Issue #18](https://github.com/kkbo99/skill/issues/18) · [重放摘要](../evidence/review/arch-01.md)

## 三维感知基础设施

3D-SPEC-01 至 04 已通过基础设施阶段验收，范围包括米制几何、多视角增量重建、动态占据、测量不确定性与主动重观测。任务加权和不确定性策略的保守退出保留在后续算法研究。真实语义和硬件标定仍在 PER-01 范围内。[验收证据与边界](../3D-SPEC-Acceptance.md)

[#46](https://github.com/kkbo99/skill/issues/46) 已获刚体几何及位姿证据基础设施限定验收，适用对象、Unknown 及后续任务见 [独立验收](../evidence/review/pose46-acceptance.md)。

OBJ-SPEC-01 已在模拟 RGB-D 和真实 SAM 输出上复核研究旁表。勺面支撑仍有 1 个像素错误，正式表面请求拒绝；柔性边只有可见轮廓证据。见 [逐批结果](../evidence/review/obj50.md)。
