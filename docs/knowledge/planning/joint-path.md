# 七轴路径为什么要逐段检查

## 用户原始问题

原始问题尚未提供。本页依据 B1 的离线路径和验收记录整理。

## 口语化解释

两个姿态都能到达时，从中间经过仍可能撞桌面或手指。规划器要检查起点到终点之间的姿态，当直连受阻时还要寻找中间路点。

## 数学定义及推导

关节边是 $q(t)=(1-t)q_a+tq_b$。若单轴采样间隔最多 $\delta$，均匀离散段数可取 $N=\max(1,\lceil\|q_b-q_a\|_\infty/\delta\rceil)$。每个离散姿态检查限位和碰撞。采样分辨率限制了可检出的碰撞；实际执行还受速度、驱动和接触约束。

## 代码示例

```python
import math

def segments(start, goal, max_step):
    delta = max(abs(b - a) for a, b in zip(start, goal, strict=True))
    return max(1, math.ceil(delta / max_step))
```

## 项目源码与关联实验

[arm_grasp.py](../../../dexdemo/planning/arm_grasp.py) 提供 `edge_free`、`find_path` 与 `time_path`，[B1 测试](../../../tests/test_v04_b1.py) 覆盖绕障分支。[B1 报告](../../V0.4_B1.md) 中两条成功回合的远程接近段走直连。

## 尚未解决的问题

跨布局绕障成功率、连续碰撞保证和七轴取镊需要独立证据。接触判定可参阅 [力旋量笔记](../contact/wrench.md)。

## 参考来源与 commit

[B1](../../V0.4_B1.md)，源码 `f4e957c47062a13614420c61a2b72ee56face3f3`。
