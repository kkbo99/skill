# V0.2 真机准入

当前版本拒绝真实自主取镊和电池运动，旧版授权不能解除这一限制。下文保留为旧接口的调试参考，人工递镊不属于正常任务。

先核对 URDF/SRDF、规划组、IK、关节及控制器映射、腕部参考系、支架净空、桌面和容器几何。标定预握、获取、稳定握持、开合与卸压姿态，验证六自由度灵巧手的多指联动和持续握持。以现场标定替换感知模板的示例尺寸与高度。接入完整工具碰撞几何、实际腕到尖端变换和经过验证的局部接触对，实测状态过期、停止和撤销授权。独立安全验收及人工授权后，先用无电仿真件验证。真实电池测试前确认尖端绝缘、不会短接两极、压力和防滑条件已验证。

## 旧版适配器参考


在连接机器人的 Linux 机器上操作。先确认 ROS2 版本和 CPU 架构，再构建对应镜像（如 `ROS_DISTRO=humble scripts/build.sh`）。把 `config/real` 复制到自己的目录，并设置 `DEXDEMO_REAL_CONFIG`。

## 需要提供的硬件信息

1. 灵巧手型号；全部反馈关节名和顺序；哪些有独立执行器，哪些联动
2. 手和机械臂的 `FollowJointTrajectory` Action 名称（没有则需写一个转换节点）
3. 每个关节的位置、速度、力矩限位
4. JointState 是否包含 effort，单位是什么
5. 急停状态话题（持续发布的 `std_msgs/Bool`）；可选停止服务
6. 机械臂的 MoveIt 规划组和 `GetCartesianPath` 服务
7. 相机话题、内参、手眼标定（TF 中 base 到光学坐标系）
8. 镊尖中点的 TF 坐标系
9. 桌面高度和安全工作空间

## 分级步骤

每级通过后用 `scripts/calibrate_hand.sh accept <级别> "<证据>"` 记录。运动前用 `authorize <级别>` 授权：默认 10 分钟，最长 1 小时，配置改动后失效。前面的级别没通过，后面的无法授权。

| 级别 | 操作（均为 `scripts/calibrate_hand.sh` 的子命令，另有说明除外） |
|---|---|
| 1 | 运行 `scripts/check_ros2.sh`，据此填写 `controllers.yaml` 和 `robot.yaml` |
| 2 | `read`；对照实物核对每个关节的方向与单位 |
| 3 | `skill inspect_workspace`；在现场光照下调 HSV |
| 4 | 填写全部限位；按下硬件急停，确认 `read` 显示 `e-stop ok: False` |
| 5 | `verified_skills` 加入 `single_joint`；`joint <关节> 0.02` 逐个测试 |
| 6 | 用厂商工具摆好姿势后 `record-pose <名称>`，逐一记录 poses.yaml 列出的全部握姿；标定 `tool_sensing`；加入 `hold_tool`、`release_tool`；`hold` |
| 7 | 加入 `open_tweezer`、`close_tweezer`、`release_pressure`；`cycle 50`，镊子不得滑移 |
| 8 | 加入 `move_tcp`；`pick red --align-only`，只接近和对准，不夹取 |
| 9 | `pick red`：一次完整的有人监督夹取 |
| 10 | `authorize 10`，然后 `scripts/start_real.sh "任务"` |

运行 `calibrate_hand.sh` 的运动命令时，不要同时运行 `control-real`。

## 已知风险

- **镊子接触检测**：默认用关节 effort。DexUMI 示范里，松压但仍握持时指尖力读数只有约 0–8（闭合时最高约 66），effort 可能分辨不出来。若不行，改用指尖触觉并扩展 `HandSkills.tool_held`。
- **精度**：小球约需 1 mm 对准。先测相机在工作距离上的 mm/像素；不够就改用腕部相机或更近的固定相机。
- **镊尖检测**：两个镊尖需贴品红色胶带，同时可见才允许对准。
- **夹持力**：适配器只支持轨迹 Action，不支持力或阻抗控制；闭合力由 `tweezer_closed` 姿势和关节刚度决定。
- **DDS**：如收不到数据，可试 `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`，并与机器人侧保持一致。
