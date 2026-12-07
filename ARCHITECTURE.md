# 架构

```
agent 容器（有 API Key；无 host 网络、无授权目录）      control 容器（连接机器人；无 API Key）
OpenRUA Session / Execution                            技能白名单 skills.py
  └─ dexhand-gpt 插件 → worker.py → OpenAI API          ├─ 视觉 perception/   ├─ 手部技能 hand.py
        └──────── Unix socket：只接受技能名 ────────▶   └─ 安全网关 safety.py → 适配器 Mock | ROS2
```

## 为什么不用 OpenRUA 的原生真机模式

OpenRUA 0.33.3 给 Claude Code / Codex 一个带 shell 的沙箱。真机模式下沙箱加入 host 网络，可以发布任意 ROS2 消息；它的 `docs/your-own-robot.md` 也说明此时沙箱不用于隔离。这违反 Rule 06。

因此只复用它的 Agent 契约、清单注册表、会话日志、执行与中断层。智能体是自定义插件 `dexhand-gpt`，通过 OpenRUA 自带的一致性检查；模型没有 shell、文件和 ROS 工具。没有使用它的仿真、沙箱镜像和终端界面。

## 安全网关

所有运动的唯一入口。

- **动作前**：人工授权、技能已验证、关节名、位置与速度限位、力矩限位已配置、工作空间、末端速度、状态新鲜度、急停反馈。
- **运动中**：通信、状态过期、急停、力矩、工作空间、镊子接触、授权、超时。
- **空闲时**：确认握住镊子后，看门狗继续检查通信、急停、力矩和接触。

触发后停止运动并保持姿势，**不张开手**，锁定到操作员重启 control 为止。配置缺失或反馈未知一律按不安全处理。

这是软件保护，不是安全认证设备。通信中断时取消指令可能送不到，必须有硬件急停和控制器侧超时。

## 决策边界

- GPT 决定下一步调用哪个技能；技能内部是确定性代码，`fine_align` 是本地视觉闭环。
- 抓取次数上限由本地代码执行，不靠 Prompt。
- 任务是否成功以 control 侧的 `verify_placement` 为准，不以 GPT 的说法为准。
- 释放压力（`release_pressure`）与放开镊子（`release_tool`）是两个动作，后者不提供给智能体。
- 单目相机分不清"夹住"和"球还在镊尖正下方"，所以 `lift_target` 抬升后横移一段，再看物体是否跟随。
- 三维位置由像素射线与已知高度平面求交得到；缺内参或外参时返回 `camera_not_calibrated`，不给坐标。

每个技能的前置/后置条件、时限、成功判定、失败原因、能否重试见 `dexdemo/skills.py` 的 `SPECS`。`dexdemo/agent/mcp.py` 让 Codex 等 MCP 客户端驱动同一组技能，仅限 Mock。

## V0.2 取镊与电池任务

控制端只保存一次性取镊计划。用青色握点和两枚品红色尖端标记估计支架平面的方向，沿工具轴采样功能握点。执行前重新观察工具，位置或方向改变就拒绝旧目标。规划时间过长时基于最新状态重新计算。接近、垂直取镊、提起和后续移动逐段检查。握持失败时在支架上松回预握姿，退到上方，再由 Agent 选择是否重试。

MotionPlanner 记录 Mock 起点、目标、偏航、速度、允许接触、场景版本和时间。每段连续检查盒体相交，普通平移受阻时按障碍物高度尝试上跨，精对准和接触段不绕行。执行前重新生成轨迹并检查一致性，再通过 SafetyGateway。镊子握稳后附着，夹住电池后先计入试举碰撞体，横移验证后确认持有。运输终点再次检查，丢失则锁停。放置后只释放压力，抬起镊子并用新图像判定结果。

电池检测按轮廓拟合椭圆，边缘不全时尝试 Hough 圆，按标定尺寸和低饱和度筛选。顶面用于反投影，半厚度平面用于侧缘夹取，尖端按反馈高度投影。圆盘形状和外观不能判定材料、型号或有无电。

真实接入保留 GetCartesianPath 与 FollowJointTrajectory。MoveItBackend 当前是协议预留。现场使用只读 check-ros2 检查规划服务、IK、轨迹 Action、TF 和控制器。根据 [MoveIt Task Constructor 官方示例](https://moveit.picknik.ai/main/doc/tutorials/pick_and_place_with_moveit_task_constructor/pick_and_place_with_moveit_task_constructor.html)，后续可用其串联候选生成、IK、接近、附着和提起，减少阶段间场景传递代码。目前缺少真实规划组、末端模型和场景接口，暂不引入 MTC。手指接触判定、授权和本地视觉闭环继续由控制端负责。

## 六自由度手与机械臂分离

- `robot.hand.dof` 和 `robot.arm.dof` 分别描述手、臂的运动自由度。Mock 为 6 和 3。真实机械臂尚未确认。
- `robot.hand.joints` 描述 JointState 中需要的反馈。独立指令轴由有序的 `robot.hand.actuated_joints` 指定，当前适配器按每独立执行器一个命令关节处理。真实控制器若使用腱驱动矩阵或厂商协同量，还需要专用映射。
- `robot.mock.mimic` 允许为被动反馈设置父关节、倍率和偏置。被动关节不进入握姿目标或 Action。动作空间按名称和宽度校验，安全网关拒绝多余维度、重复轴和被动轴命令。
- 获取、稳定握持、开合及压力释放均使用同一组独立指令轴。获取和闭合允许接触阻挡，释放使用独立握姿并保持多指接触。安全等级编号与关节数量无关。
