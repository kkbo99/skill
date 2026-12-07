# DexUMI / Dex-Retargeting 复用报告

核查于 2026-12-07。DexUMI `acddb8f`（MIT），dex-retargeting `3f56141`（v0.5.0，MIT）。

## 结论

**有公开的镊子操作示范数据；没有找到公开的策略权重。** 第一版只借用动作阶段划分和接触力规律，没有复制代码、数据或关节角度。

## 数据

| 文件（real.stanford.edu/dexumi/dataset/） | 大小 | 内容 |
|---|---|---|
| `inspire/tool_use.zip` | 3.4 GB | 404 个 episode，6 维手部动作 |
| `xhand/tool_use.zip` | 2.9 GB | 440 个 episode，12 维手部动作 |

用 HTTP Range 读取了两个压缩包的目录，并各抽查 1 个 episode 的数值和 12 帧图像，**没有下载全集**。画面内容是机器人手用镊子夹取茶叶。每个 episode 含 `camera_0/rgb`（400×640）、`hand_action`、`proprioception`、`pose`（6 维）、`fsr`。

没有找到数据集的许可证声明（代码的 MIT 不自动覆盖数据），因此不放入仓库或镜像。

### 动作片段（XHand `xhand_tea_3_21_dataset/episode_0`，201 帧，按抽样帧人工划分）

| 帧（约） | 阶段 | 三路指尖力读数（单位未说明） |
|---|---|---|
| 72 | 握住镊子 | 10–13 |
| 90–109 | 保持张开并移动 | 5–9 |
| 109–127 | 手指协同施力 | 升至 14–37 |
| 127–163 | 闭合并搬运茶叶 | 14–66 |
| 181–200 | 释放压力，仍握持镊子 | 0–8 |

对本项目的意义：

1. 闭合时多个手指关节同时小幅运动，不是单一开合量，对应 `smooth_trajectory` 的多关节同步。
2. "张开"仍是有接触的握持姿势，不是松手。
3. 松压后读数可接近 0，只靠力判断"仍握持"余量很小，这是真机首要风险。

## 代码

| 模块 | 判断 |
|---|---|
| `hand_sdk/xhand`、`hand_sdk/inspire` | 只适用于这两款手（12 / 6 维），走厂商接口而非 ROS2；目标手若正是其一可参考 |
| `real_env/common/dexhand.py`、`motor_trajectory_interpolator.py` | 航点插值可参考；控制循环没有限位、急停和状态过期检查，`STOP` 请求是空操作，不采用 |
| `real_env/common/ur5.py`、`eval_policy/` | 面向 UR5 和自训练权重，未深入评估，不采用 |
| 训练与数据处理（SAM2、ProPainter、diffusion policy） | 超出 Demo 范围 |

## 六自由度动作映射复核

[DexUMI 官方项目](https://dex-umi.github.io/)展示了 Inspire Hand 和 XHand。此前抽样的 Inspire 手部动作有六个通道，可以参考阶段和相对变化。六个通道不保证同名、同序或同一物理单位。XHand 的十二通道不能直接截取。数据集中的六维位姿也不能用作手部关节命令。

[Dex-Retargeting 配置源码](https://github.com/dexsuite/dex-retargeting/blob/main/src/dex_retargeting/retargeting_config.py)支持指定目标关节、连杆及 URDF mimic 关系。拿到目标手 URDF 后可离线重定向，按关节名对齐输出，剔除被动关节，按 `hand.actuated_joints` 顺序检查零位、正负方向、量纲、耦合、限位及速度。目标手型号和执行器映射尚未确认，无法验证实际动作等价性。

本版本沿用人工标定握姿和多关节同步插值。未导入示范角度、策略权重或新增在线依赖。接触 effort 用于验证握持，现有接口不提供真机力闭环。
