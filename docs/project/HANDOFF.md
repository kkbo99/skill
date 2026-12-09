# ChatGPT / Codex 交接

从 [README](../../README.md) 进入。先读 [状态](STATUS.md)、[架构与数据流](../architecture/current.md) 和 [模块索引](../architecture/module-registry.md)，再按 [验收证据索引](reports.md) 打开各阶段报告。检查当前分支和工作区状态后运行 [文档校验](maintenance.md)。

- 机器人基线包含 V0.4 A、B0、B1、真实资产和工程工作台。原始本地参考为 `7fca148`（机器人源码）与 `525f90c`（工作台交接）。本分支公开源码提交为 `299fb5681f5cfc1e5593fde99f0d8878e81ce1ad`。
- [调度器审查](https://github.com/kkbo99/skill/pull/24) 独立评审 Issue #17、#23。
- [ARCH-01 审查分支](https://github.com/kkbo99/skill/tree/review/arch-01) 展示统一任务契约及其七轴仿真接入，跟踪 [#18](https://github.com/kkbo99/skill/issues/18)。
- B0、B1、真实资产与工作台待验收。七轴连续取镊、真实网格抓取、微波炉主动开门仍是开放项。
- 运动权限属于 Control。真机取镊和电池动作继续锁定。证据以 Mock、仿真、只读反馈及真机运动等级分别记录。

## 本分支 ARCH-01

本分支接入 B1 数据契约，源码提交为 `07f667623b56a32a83550e9f6859eb81bea1e0c8`。原始实现 `0a729f4` 和原始交接 `69bf26a` 保留在本地，公开审查继承等内容契约 `cf26f0e` 并补上 benchmark 接入和重放报告。[决策记录](../architecture/adr/09-task-contract.md) · [复现和验收](../evidence/review/arch-01.md)
