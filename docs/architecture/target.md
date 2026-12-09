# 目标架构

继承 [V0.3 规范](../V0.3_Architecture_and_Refactoring_Specification.md) 与 [V0.4 增量规范](../V0.4_Incremental_Specification.md)。箭头描述目标流程，实施范围由阶段任务和证据确定。

实施目标能力时，在对应条目链接 [GitHub Issue](https://github.com/kkbo99/skill/issues)，并在 Issue 记录范围、阶段依赖与验收条件。

Diagram: Proposed

```mermaid
flowchart LR
    Agent[OpenRUA / Agent] -->|TaskSpec 与 Skill 请求| Control[Control / Skill Runtime]
    Control -->|版本化请求与预算| Planner[认证 Planning Service]
    Planner -->|绑定快照的候选与证据| Control
    Planner <-->|检索与适配| Library[Verified Experience Library]
    Control -->|独立复核后交门控| Robot[仿真或经授权的机器人]
    Robot -->|实时观测| Control
    Control -->|结构化 episode| Library
    Library -.->|有限语义摘要| Memory[可选 Hindsight]
    Memory -.->|假设和候选索引| Agent
```

| 能力 | 实现状态 | 实施边界 |
| --- | --- | --- |
| OpenRUA 会话、工具发现快照、Unix IPC | 已实现 | Mock 垂直链路见现有架构，E 扩展到统一规划闭环 |
| 独立规划服务协议 | 部分实现 | Fake 服务可运行；生产物理/GPU 后端待开发 |
| MoveIt 规划后端契约 | 仅有接口 | `MoveItBackend` Protocol。另有 ROS2 adapter 的 Cartesian service 路径 |
| 功能约束 | 部分实现 | 已有镊子几何和验证专项，B2–B4 增加共用约束 |
| 结构化操作证据与检索 | 部分实现 | SQLite、NPZ/JSON 和 A3 专项库存在；C/D 建立通用经验和适配 |
| Hindsight 适配及远程生产部署 | 待开发 | 真实部署须先确认权限、数据边界、认证和网络隔离 |
| 已废弃模块登记 | 无确认条目 | V0.2 入口仍属于兼容路径，见仓库 README |

[ADR 索引](adr/index.md) 记录决策来源与审批状态。[路线图](../project/ROADMAP.md) 记录阶段依赖。
