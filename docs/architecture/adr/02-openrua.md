# ADR-W02 · OpenRUA Agent 会话

## 状态

Accepted（V0.3 保留现有 Agent Harness）

## 背景

项目已有 OpenRUA 的会话、所有者、子进程与 SQLite 日志。

## 备选方案

重写会话运行器；直接让模型持有 ROS；保留 OpenRUA，由 Control 接收技能。

## 最终选择

保留 OpenRUA 会话和 manifest hook，Responses Function Calling 经 Unix IPC 到 Control。

## 选择原因

沿用现有事件与中断语义，Agent 不持有授权。

## 技术代价

保留 stdio、Unix socket 两层协议；跨进程故障要分别处理。

## 影响范围

Agent、Control、MCP。

## 关联源码与实验

[V0.3 基线与非目标](../../V0.3_Architecture_and_Refactoring_Specification.md) · [runner](../../../dexdemo/agent/runner.py) · [Agent 测试](../../../tests/test_agent.py)
