# ADR-W01 · Training-Free 技术路线

## 状态

Accepted（V0.3 ADR-06）

## 背景

项目要在无演示数据设备的条件下做通用抓取与工具操作。

## 备选方案

采集示范进行模仿学习；训练 VLA/RL；用预训练模型推理加几何、优化与仿真。

## 最终选择

使用预训练 LLM/VLM、数值优化和显式物理验证，可做硬件标定。

## 选择原因

复用现有模型与已知资产，保留可复算结果。

## 技术代价

依赖几何、物理模型与参数，跨物体泛化要独立测试。

## 影响范围

Agent、抓取规划与证据门控。

## 关联源码与实验

[V0.3 已确认决策](../../V0.3_Architecture_and_Refactoring_Specification.md) · [A 候选实现](../../../dexdemo/planning/dexterous_grasp.py) · [A 实验](../../V0.4_Phase_A.md)
