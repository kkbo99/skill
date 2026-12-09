# ADR-W03 · 独立 GPU Planning Service

## 状态

Accepted（V0.3 ADR-03 职责边界）

## 背景

求解依赖和运行负担与 Control 的确定性执行不同。

## 备选方案

把 GPU 求解放进 Control；允许规划服务直接执行；独立服务返回候选。

## 最终选择

规划进程输出候选，Control 独立复核并持有运动权限。现基线只有 Fake 回环协议；GPU 生产后端待开发。

## 选择原因

隔离依赖和权限，维持候选绑定与可审计。

## 技术代价

需管理认证、版本、陈旧快照、队列和部署。

## 影响范围

Planning API、Control 验证和候选模型。

## 关联源码与实验

[Fake 协议](../../PLANNING.md) · [服务端](../../../planning_service/server.py) · [P3 探针](../../evidence/P3-probe.log)
