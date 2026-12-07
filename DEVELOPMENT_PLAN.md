# V0.2 实施计划与验收

- [x] P0 保留 OpenRUA、Responses、技能白名单、手部轨迹、安全网关、相机、ROS 2 Action 和笛卡尔服务。
- [x] P1–P2 默认空手，按支架观测选择握点，识别仿真电池表面和侧缘。
- [x] P3–P4 在 Mock 中实现规划、场景更新、握持验证、尖端偏移估计和本地精对准。
- [x] P5–P6 集成 Agent 技能和离线替身，构建 V0.2 镜像，执行故障和回归测试。结果见 TEST_REPORT.md。
- [ ] P7 获取真实机器人模型、控制接口和相机标定，完成 MoveIt 场景同步、真实 IK 及工具变换验证。独立验收授权后先用无电仿真件。

## V0.1 历史记录

### 开发计划

起点：空目录；本机没有 ROS2 和 `OPENAI_API_KEY`，Docker 可用。

| 阶段 | 状态 |
|---|---|
| 0 环境检查、上游核查 | 完成 |
| 1 OpenRUA Harness | 代码完成；API Key 路径待验证 |
| 2 DexUMI 分析 | 完成（抽样） |
| 3 手部技能库 | Mock 完成；真机姿势待标定 |
| 4 视觉工具 | Mock 完成；实拍待测 |
| 5 操作技能 | Mock 完成 |
| 6 智能体集成 | Mock 完成 |
| 7 ROS2 适配 | 假机器人上完成；真机未开始 |
| 8 Docker | arm64 完成；目标机架构待定 |
| 9 验收 | 见 TEST_REPORT.md |

下一步：① 填 API Key，运行 `check_api.sh` 和 `start_mock.sh`；② 取得硬件信息，从 HARDWARE_INTEGRATION.md 第 1 级开始。

主要决策：不采用 OpenRUA 原生真机模式；control 与 agent 分进程；保留系统 numpy 1.x 以兼容 rclpy；不用 cv_bridge；Dex-Retargeting、Grounding DINO、SAM2 不进入第一版。
