# 项目协作规范

本项目以被动镊子为首个应用，构建可迁移的灵巧手工具操作框架。采用 Training-Free 路线，使用预训练 LLM/VLM 推理、已知几何、数值优化、仿真与硬件标定。禁止采集人类示范来训练策略，以及引入 VLA、RL 或模仿学习训练。

## 开工

1. 按需求检查可用 skills，在开始前简述实际使用的技能及用途。先读 [HANDOFF](docs/project/HANDOFF.md)，核对其 Git 基线与 `git rev-parse HEAD`、`git status --short`，再读 [STATUS](docs/project/STATUS.md) 和 [ROADMAP](docs/project/ROADMAP.md)。
2. 读 [现有架构](docs/architecture/current.md)、[模块注册表](docs/architecture/module-registry.md)、[目标架构](docs/architecture/target.md) 与相关阶段报告。沿用 [V0.3 规范](docs/V0.3_Architecture_and_Refactoring_Specification.md) 和 [V0.4 增量规范](docs/V0.4_Incremental_Specification.md)。
3. 实现和进度以源码、测试和实验为准。开发目标或安全规范发生冲突时，提交用户确认。保留用户已有改动及历史证据。
4. 每次开发开始前，在 [GitHub Issues](https://github.com/kkbo99/skill/issues) 查找并关联 `kkbo99/skill#编号`。没有对应项时按允许公开的范围建 Issue。开始时记录本轮范围和验收条件；如提交代码，在提交说明或 PR 中用 `Refs #编号` 建立关联。

## 职责和边界

- **Agent** 通过 OpenRUA 管理会话并发出结构化 Skill 请求。**Planning Service** 求解并返回候选；当前独立 HTTP 服务是 Fake，O6 物理规划通过另行运行的实验脚本完成。**Control Service** 持有世界状态、运动授权和安全门控，独立验证执行结果。
- Mock 三轴平台和六轴手用于软件流程。MuJoCo 的 O6 右手、腕部试验台和七轴臂覆盖报告列出的仿真布局。O6 SDK 有只读反馈路径。真实手模板确认 6 DoF，臂维度、映射和动作标定仍缺资料。事实与范围见 [状态](docs/project/STATUS.md) 和 [硬件接入](HARDWARE_INTEGRATION.md)。
- 禁止虚假物理验证、硬编码成功、把 Fake/Mock 或模型文本当物理结果，以及解除真机取镊和电池运动限制。所有运动遵循现有独立授权、急停和限位。

## 验证和交接

- 按任务验收条件运行定向及回归测试。物理结论必须保存成功、失败、负对照、参数、环境及可复算证据。明确 Mock、仿真、只读反馈和真机运动证据等级，记录跳过项。
- 每次开发结束都在关联 Issue 更新进度、修改范围、验证结果、失败或阻塞和验收证据。证据尚未获准公开时，用经审核的摘要记录结果，原始材料留在有权限的存储位置。
- 代码与测试完成后进入 `Awaiting Acceptance`。获得用户或审查者的可追溯验收确认后方可记录 `Accepted` 并关闭。提交说明和 PR 避免使用自动关闭语法。参阅 [Issue 工作流](docs/project/maintenance.md#github-issues) 和 [历史验收](docs/ACCEPTANCE.md)。
- [HANDOFF](docs/project/HANDOFF.md)、状态、架构、变更记录及 [知识库](docs/knowledge/index.md) 记录技术事实和 Issue 链接。任务状态统一在 Issue 更新。教学任务先只读分析，默认只改知识库。
- 仓库与 Issues 均公开。禁止上传密钥、私有硬件资料、受限制资产及未经批准公开的原始实验数据。
- 本仓库开发使用 [文档与校验命令](docs/project/maintenance.md) 维护工作台。
