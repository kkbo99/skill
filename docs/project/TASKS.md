# 历史任务快照

本表保留切换前的状态、稳定 ID、模块引用和验收证据。后续开发、进度与验收统一登记在 [GitHub Issues](https://github.com/kkbo99/skill/issues)。迁移工作见 [#1](https://github.com/kkbo99/skill/issues/1)。破折号表示快照中无对应记录。commit 列指向可公开检出的源码快照，原实验提交保留在各阶段报告。阶段结论只覆盖验收条件里的场景。

| id | scope | status | depends | modules | criteria | evidence | commit | blocker | approval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| POSE-SPEC-02 | 刚体几何与位姿证据基础设施（限定范围） | Accepted | — | POSE | 冻结矩阵、物理角点及证据门控、只读语义联调 | [验收证据](../evidence/review/pose46-acceptance.md) | 8dabcff53406b8c73d2a46ad7124640241183ad3 | — | [用户确认](../evidence/review/pose46-acceptance.md) |
| V04-A | 五类名义物体的 O6 几何候选与腕台抓取 | Accepted | — | GRASP, WRIST | 五类经相同管线通过分离、接近、闭合、抬升和保持，含开手和障碍负例 | [公开验收摘要](../evidence/review/robot-v04.md) | 299fb5681f5cfc1e5593fde99f0d8878e81ce1ad | — | [B0 报告所载阶段 A 验收](../V0.4_B0.md) |
| V04-B0 | 冻结矩阵对比竖直与多方向候选并审计 A | Awaiting Acceptance | V04-A | GRASP, WRIST | 固定预算记录两组 14 场景、持续倾斜对照、失败和重积分 | [公开验收摘要](../evidence/review/robot-v04.md) | 299fb5681f5cfc1e5593fde99f0d8878e81ce1ad | — | — |
| V04-B1 | 七轴和 O6 在名义方块布局通过联合抓取 | Awaiting Acceptance | V04-A, V04-B0 | ARM, ARM-SIM | 两初态抓取、开手和障碍负例、可复算轨迹。分别记取镊失败 | [公开验收摘要](../evidence/review/robot-v04.md) | 299fb5681f5cfc1e5593fde99f0d8878e81ce1ad | — | — |
| V04-ASSETS | 真实扫描及关节资产、桌面和采集链 | Awaiting Acceptance | V04-A | ASSETS | 五项按需导入，冻结来源和散列；归档几何、动力学、Oracle RGB-D 及失败 | [报告](../V0.4_Real_Assets.md) · [公开验收摘要](../evidence/review/robot-v04.md) | 299fb5681f5cfc1e5593fde99f0d8878e81ce1ad | 微波炉开门及真实网格七轴抓取仍待验收 | — |
| V04-B1-TW | 七轴连续取镊 | Backlog | V04-B1 | ARM, ARM-SIM | 真实力接触、分离取镊、零承力禁碰、抬升保持和开手负例 | [公开验收摘要](../evidence/review/robot-v04.md) | — | B1 样例与轨接触 | — |
| V04-B2 | 刚体搬放功能约束 | Backlog | V04-B1 | FUNCTION | 指定目标区完成搬放并证明释放后稳定，归档失败及对照 | — | — | — | — |
| V04-B3 | 铰链箱盖与抽屉功能约束 | Backlog | V04-B1 | FUNCTION | 验证功能区域、关节轴/限位与全程碰撞，分别保留任务证据 | — | — | — | — |
| V04-B4 | 弹性镊子的功能操作 | Backlog | V04-B1-TW | FUNCTION | 验证取镊、压合、搬放和释放，记录力、位移及消融 | — | — | — | — |
| V04-C | 生成十种物体相对原子动作 | Backlog | V04-B2, V04-B3, V04-B4 | MEMORY | 保存轨迹、接触模式和独立判定，按结果分类入库 | — | — | — | — |
| V04-D | 可验证经验库检索与适配 | Backlog | V04-C | MEMORY | SE(3) 适配后复核 IK、碰撞、接触和动力学，验证空库回退 | — | — | — | — |
| V04-E | OpenRUA 统一 Skill 闭环 | Backlog | V04-D | AGENT, REG, CONTROL, PLANNER | 结构化失败和有界重试，验证授权和错误隔离 | — | — | — | — |
| V04-F | 固定矩阵评估与消融 | Backlog | V04-E | MEMORY, FUNCTION | 十类固定场景、相同种子和预算、Oracle/视觉分列、B0–B3 消融 | — | — | — | — |
| ENG-001 | 项目工程与知识工作台 | Awaiting Acceptance | — | — | 页面可本地构建，架构可核对，检查器和回归通过，交接有 Git 基线 | [公开验收摘要](../evidence/review/robot-v04.md) | 299fb5681f5cfc1e5593fde99f0d8878e81ce1ad | — | — |

## 快照状态说明

`Backlog` 表示待排期，`Todo` 表示已排期，`In Progress` 表示执行中，`Blocked` 表示有明确阻塞。代码与测试完成且证据已归档后进入 `Awaiting Acceptance`。仅当用户或审查者明确确认范围，且在仓库档案链接到可追溯的确认记录，才更新至 `Accepted`。若确认来自外部审查，记录来源与范围。评审要求修改时更新阻塞或回到执行中。验证脚本只报告结构和证据引用。

阶段证据入口见 [实验报告](reports.md)，后续协作流程见 [Issue 工作流](maintenance.md#github-issues)。

## Issue 对照

- V04-A [#4](https://github.com/kkbo99/skill/issues/4)
- V04-B0 [#5](https://github.com/kkbo99/skill/issues/5)
- V04-B1 [#6](https://github.com/kkbo99/skill/issues/6)
- V04-ASSETS [#7](https://github.com/kkbo99/skill/issues/7)
- V04-B1-TW [#8](https://github.com/kkbo99/skill/issues/8)
- V04-B2 [#9](https://github.com/kkbo99/skill/issues/9)
- V04-B3 [#10](https://github.com/kkbo99/skill/issues/10)
- V04-B4 [#11](https://github.com/kkbo99/skill/issues/11)
- V04-C [#12](https://github.com/kkbo99/skill/issues/12)
- V04-D [#13](https://github.com/kkbo99/skill/issues/13)
- V04-E [#14](https://github.com/kkbo99/skill/issues/14)
- V04-F [#15](https://github.com/kkbo99/skill/issues/15)
- ENG-001 [#3](https://github.com/kkbo99/skill/issues/3)
- INF-01 [#2](https://github.com/kkbo99/skill/issues/2)
