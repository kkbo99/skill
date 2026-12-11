# 工程变更记录

## 2026-12-11 · SYS-INT-01

源码 `2ccce3d` 接入 Worker A 工具箱、Worker B 双视角证据消费与 Worker C 持续仿真。OpenRUA 新增逐轮任务裁决，Mock-only MCP 在开始任务前检查模式。注册清单、失败证据与运行方式见 [集成记录](../SYS-INT-01.md) 和 [#56](https://github.com/kkbo99/skill/issues/56)。

## 2026-12-09 · ENG-001

建立仓库协作规范、实际/目标架构、源码模块注册表、静态依赖图、任务与交接、ADR、知识索引、MkDocs 本地站及文档校验。现有机器人算法、配置、证据和安全门控均沿用原版本。

## 导入的阶段记录

- `7a64b98` / `v0.4-a-accepted`，[A](../V0.4_Phase_A.md) 名义腕台抓取。
- `1052513`，[B0](../V0.4_B0.md) 冻结扰动对比与 A 重积分，矩阵冻结为 `0600765`、倾斜补充冻结为 `5eae3bf`。
- `f4e957c`，[B1](../V0.4_B1.md) 七轴名义方块和负例。验收状态见 [TASKS](TASKS.md)。

- `7fca148`，[真实资产增量](../V0.4_Real_Assets.md) 登记、按需下载、场景装配与远端动力学验收。

## POSE-SPEC-02

公开刚体几何候选、局部位姿证据验证、完整 Mask 边界观测和严格矩阵复算。已确认的限定范围见 [#46](https://github.com/kkbo99/skill/issues/46)。
