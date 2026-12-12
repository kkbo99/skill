# ChatGPT / Codex 交接

## 手物抓取

分支 `work/hand-grasp` 已合入统一控制接口，在生活任务框架上接入杯、碗、奶盒抓姿和持物放置，杯与碗在 C1 连续取放通过。见 [抓取记录](../HAND_GRASP.md) 和 [#29](https://github.com/kkbo99/skill/issues/29)。

## LIFE-00 生活任务框架

分支 `feature/life-framework` 见 [#57](https://github.com/kkbo99/skill/pull/57)。整任务编排、Mock 后端和 C1 后端入口见 [生活任务框架](../LIFE-00.md)，进度见 [#29](https://github.com/kkbo99/skill/issues/29)。C1 中牛奶盒已能先判断到达性、移动底座再抓取；下一步是其余物品的抓姿、持物放置和开盖。

牛奶盒感知在工作分支 `work/life-perception-shadow`，结果与限制见 [牛奶盒感知](../LIFE-00-carton-perception.md)。同分支的固定双 D1 左抓右接仿真见 [双 D1 左抓右接](../LIFE-00-d1-handoff.md)；下一步是抹布交接和餐具。

## HW-D1-01 D1 真机只读接入

新增 `dexdemo/adapters/d1.py`，注入已初始化的 D1 SDK 对象，只读臂、头关节和手的归一化值，不调用任何运动接口。真机是 D1 Plus（教育版产品线），限位默认按教育版 URDF；双 D1 仿真仍用普通版几何。证据等级仅 Mock。真机读数、运动授权、RealSense 与标定待做。见 [只读接入](../HW-D1-01.md) 和 [#63](https://github.com/kkbo99/skill/issues/63)。

## SYS-INT-01 集成分支

工作分支 `integration/sys-int-01` 基于公开主线 `335763e`，合入 Worker A R7 的仿真与规划实现，并沿用主线的 Worker B 位姿契约。复现命令、输入、按任务拆分的验证结果与限制见 [运行与验收记录](../SYS-INT-01.md)。正式验收见 [#56](https://github.com/kkbo99/skill/issues/56)。

## SEM-SPEC-04 G2-R1 交接

冻结 C1 在 30/20 mm 两组测试凭据回放中导出同一只读盘子候选。原始占据冲突保留；表面覆盖与边界损失已独立量化。G1 外部批准、G3 在线时效待交接。[复算报告](../SEM-SPEC-04-G2-R1.md) · [#45](https://github.com/kkbo99/skill/issues/45)

## SEM-SPEC-04 离线联调交接

#45 已生成 22 条正式契约制品，在测试凭据下形成双视角盘子点云。占据冲突阻止规划导出，外部限定用途批准待交接。[复现命令和已知限制](../SEM-SPEC-04-Integration.md) · [Issue #45](https://github.com/kkbo99/skill/issues/45)

## SEM-SPEC-06 实例关联交接

原分区 Astra Box + SAM 3.1 经确定性实例关联，在旧 C1 保留 24 个正确 Mask、剔除 9 个额外候选。通用对照为 22/3/2，独立布局仍待验证。本轮实验、复算命令与失败边界见[实例回放报告](../SEM-SPEC-06-Instances.md)。状态以 [#53](https://github.com/kkbo99/skill/issues/53) 为准。

## SEM-SPEC-06 首批 C1 交接

Astra 的直接点、框定位和七个同候选复核已完成。Astra 框送入官方 SAM 3.1 后，24 个目标出现次数全部匹配，另有 9 个误检。精确率 72.7%，当前保留研究用途。公开实现继承 PR #52，受控包及费用凭据由 Worker B 保管，验收状态以 Issue 为准。[模块报告](../SEM-SPEC-06.md) · [Issue #53](https://github.com/kkbo99/skill/issues/53)


从 [README](../../README.md) 进入。先读 [状态](STATUS.md)、[架构与数据流](../architecture/current.md) 和 [模块索引](../architecture/module-registry.md)，再按 [验收证据索引](reports.md) 打开各阶段报告。检查当前分支和工作区状态后运行 [文档校验](maintenance.md)。

- 机器人基线包含 V0.4 A、B0、B1、真实资产和工程工作台。原始本地参考为 `7fca148`（机器人源码）与 `525f90c`（工作台交接）。本分支公开源码提交为 `299fb5681f5cfc1e5593fde99f0d8878e81ce1ad`。
- [调度器审查](https://github.com/kkbo99/skill/pull/24) 独立评审 Issue #17、#23。
- [ARCH-01 审查分支](https://github.com/kkbo99/skill/tree/review/arch-01) 展示统一任务契约及其七轴仿真接入，跟踪 [#18](https://github.com/kkbo99/skill/issues/18)。
- B0、B1、真实资产与工作台待验收。七轴连续取镊、真实网格抓取、微波炉主动开门仍是开放项。
- 运动权限属于 Control。真机取镊和电池动作继续锁定。证据以 Mock、仿真、只读反馈及真机运动等级分别记录。

## 本分支 ARCH-01

本分支接入 B1 数据契约，源码提交为 `07f667623b56a32a83550e9f6859eb81bea1e0c8`。原始实现 `0a729f4` 和原始交接 `69bf26a` 保留在本地，公开审查继承等内容契约 `cf26f0e` 并补上 benchmark 接入和重放报告。[决策记录](../architecture/adr/09-task-contract.md) · [复现和验收](../evidence/review/arch-01.md)

## PER-01A Worker B

feature/perception-v1 从本分支研究基线开始。双 RGB-D、冻结桌面矩阵、可见面几何与独立 Oracle 评估见 [PER-01A 报告](../PER-01A.md)。A100 隔离环境通过权重无关入口预检。模型权重与真实规划消费入口按 [#19](https://github.com/kkbo99/skill/issues/19) 跟踪。

SAM 3.1 本地 checkpoint 来源与完整性已核验。图像实验、参数差异和待验证入口见 [SAM 3.1 实验](../PER-01A-SAM31.md)。

CPU 场景几何增量完成双视角关联、任务体素、ObjectState 边界与离线工作台。原始 RGB-D 和 Oracle 夹具评估分别留存，详见 [CPU 场景几何](../PER-01A-Scene-Geometry.md)。正式模型与 GPU 项等待可用卡。

3D-SPEC-01 [#35](https://github.com/kkbo99/skill/issues/35) 复用冻结双 RGB-D，验证可选 Open3D 0.19 CPU 投影、法向、ICP 拒绝与局部 TSDF。现有场景图的默认几何后端保留。复现、失败和 ARCH-01 旁表提案见 [3D-SPEC-01 报告](../3D-SPEC-01.md)。

#35 独立审查整改覆盖双后端共享米制量程和完整派生几何版本。新证据置于审查增量包，原冻结矩阵与审查材料保留。兼容范围及复现命令见 [3D-SPEC-01 整改](../3D-SPEC-01-Remediation.md)。

3D-SPEC-02 [#36](https://github.com/kkbo99/skill/issues/36) 新增任务点体素、局部可恢复 TSDF 会话与观测充分性策略。保留未知实例提前保留的失败。原始仿真、逐项指标及日志在独立私有证据包。复现见 [3D-SPEC-02](../3D-SPEC-02.md)。

#36 二轮复审整改覆盖逐视角输入证据和会话失效隔离。冻结策略与负例保留。严格恢复的跨环境边界和复现见 [3D-SPEC-02 整改](../3D-SPEC-02-Remediation.md)。

3D-SPEC-01 至 04 的基础设施阶段已验收。研究基线为 `68c76d1`。追加的动态占据地图、主动观察和审查负例见 [3D-SPEC 验收与边界](../3D-SPEC-Acceptance.md)。下一阶段在 [#19](https://github.com/kkbo99/skill/issues/19) 联调真实语义、标定和三维感知。

## POSE-SPEC-02

研究基线 `7524a04` 的刚体几何算法和位姿证据基础设施获限定验收。八组历史和整改矩阵、公开分支复算边界及对接事项见 [签收记录](../evidence/review/pose46-acceptance.md)。OBJ/AFF、Worker A 与 Worker C 联调在 [#47](https://github.com/kkbo99/skill/issues/47) 跟踪。

## OBJ-SPEC-01

[#50](https://github.com/kkbo99/skill/issues/50) 的 [阶段研究记录与可运行复算命令](../evidence/review/obj50.md) 覆盖未知运动类型、表面与部件旁表、AFF 坐标适配、原生边界对照及冻结 C1 诊断。正式表面资格及柔性自由边仍待独立验证。Worker A/C 对接见 [#47](https://github.com/kkbo99/skill/issues/47)。
