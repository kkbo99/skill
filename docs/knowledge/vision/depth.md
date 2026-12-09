# 像素深度如何变成三维点

## 用户原始问题

原始问题尚未提供。本页依据现有工程源码记录基础术语和可复核关系。

## 口语化解释

像素给出从相机出发的一条射线。测得深度后，才能沿这条射线确定三维点，再通过相机外参把点变换到机器人基座。

## 数学定义及推导

固定针孔相机、零斜切且已去畸变时，投影满足 $u=f_xX/Z+c_x$ 和 $v=f_yY/Z+c_y$。当深度 $z$ 定义为光轴坐标 $Z$ 时，移项得到

$$
p_c = z\begin{bmatrix}(u-c_x)/f_x\\(v-c_y)/f_y\\1\end{bmatrix}, \qquad
p_b = R_{bc}p_c+t_{bc}.
$$

若传感器记录沿射线的距离，需先把射线单位化再乘该距离。

## 代码示例

```python
def camera_point(u, v, z, fx, fy, cx, cy):
    return ((u - cx) * z / fx, (v - cy) * z / fy, z)
```

## 项目源码与关联实验

[相机帧](../../../dexdemo/perception/camera.py)、[视觉](../../../dexdemo/perception/vision.py) 与 [米制视觉测试](../../../tests/test_metric_vision.py) 说明项目如何使用内外参与几何。[A](../../V0.4_Phase_A.md) 直接用已知场景几何作抓取输入。

## 尚未解决的问题

真实相机内外参、时间同步、运动过程中的标定误差仍需硬件证据。

## 参考来源与 commit

[硬件接入](../../../HARDWARE_INTEGRATION.md)，源码 `f4e957c47062a13614420c61a2b72ee56face3f3`。
