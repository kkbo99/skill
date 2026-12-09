# ADR-W06 · 可验证仿真经验检索

## 状态

Accepted（V0.3 ADR-08 分层；D 阶段实现待验收）

## 背景

仿真回合产生较昂贵的候选、接触数据和可迁移经验。

## 备选方案

每次在线规划；只用 LLM 摘要检索；结构化库 + 可选 Hindsight。

## 最终选择

结构化物理证据持久化；检索候选经 SE(3) 适配后复核；语义摘要仅提供假设。

## 选择原因

区分物理事实和建议，候选可追溯与失效。

## 技术代价

维护兼容过滤、证据版本、重验证和缺失回退。

## 影响范围

OperationStore、A3 专项库、C/D 及未来 Memory。

## 关联源码与实验

[P4 仿真摘要](../../evidence/review/robot-v04.md) · [专项库](../../../scripts/p4a3/library.py) · [操作存储](../../../dexdemo/core/operation_store.py)
