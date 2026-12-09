# 由接触力构造力旋量

## 用户原始问题

原始问题尚未提供。本页整理 A/B0 报告中用于候选筛查的力旋量。

## 口语化解释

夹住物体需要手指合力抵住重力，同时合力矩要防止滚转。接触点离参考点越远，同样大小的力可能产生越大力矩。

## 数学定义及推导

接触点 $p_i$ 相对参考点 $c$ 的力矩为 $(p_i-c)\times f_i$。将库仑锥近似为有限射线 $r_j$，每列用方向和相应力矩组成。用长度 $\ell$ 缩放力矩，用重量归一载荷后求非负系数 $\alpha$。

$$
G_j = \begin{bmatrix}r_j\\(p_i-c)\times r_j/\ell\end{bmatrix},
\qquad \min_{\alpha\ge0}\|G\alpha+w_g\|_2^2.
$$

静态残差刻画给定锥与接触位置下的抗重力近似。动力学需要闭合、驱动、联动和接触过程证据。

## 代码示例

```python
import numpy as np

def wrench_ray(point, center, ray, length):
    return np.concatenate((ray, np.cross(point - center, ray) / length))
```

## 项目源码与关联实验

[contact_balance](../../../dexdemo/planning/dexterous_grasp.py) 筛查候选，[动力学验收器](../../../dexdemo/simulation/grasp_validation.py) 独立处理时序数据。比较 [A](../../V0.4_Phase_A.md) 的负对照与 [B0](../../V0.4_B0.md) 的持续倾斜失败。

## 尚未解决的问题

B0 的后验载荷门槛与带关节力矩约束的求解需要分别核对。持续倾斜仍无完整通过证据。

## 参考来源与 commit

[A 的数学说明](../../V0.4_Phase_A.md) 与 [B0 算法复核](../../V0.4_B0.md)，源码 `f4e957c47062a13614420c61a2b72ee56face3f3`。
