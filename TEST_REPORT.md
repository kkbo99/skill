# V0.2 六自由度回归报告 · 2026-12-07

| 环境 | 结果 | 范围 |
|---|---|---|
| 本机 Python | 68 通过，1 跳过 | 未安装 rclpy，ROS 2 测试模块在容器执行 |
| Docker Jazzy，arm64，禁用外部网络 | 74 通过 | 含 6 项假 ROS 2 节点测试 |
| 默认 Mock 演示 | 15 次技能调用，1 次夹取，放置验证通过 | 脚本替身经 OpenRUA 调用，未访问真实 GPT |

[运行结果](logs/agent-mock-20261207-073936-4750/result.json) · [逐步记录](logs/agent-mock-20261207-073936-4750/events.jsonl)

回放日志核对了初始空手、无闭合读数、规划与获取、稳定握持、TCP 校正、视觉对准、试举、运输和释放。放置后闭合度为 0，握持证据仍为真。右侧容器中的电池由新图像确认。

维度回归覆盖默认六轴手、三轴模拟平台、不同动作维度、额外被动反馈、错误握姿、轨迹宽度和未标定真机模板。扫描源码、配置、测试和当前说明，未发现旧手部维度或废弃关节名。安全等级 7 和检测半径下界与手部维度无关。

故障回归包括工具缺失、移动和握持失败、更换起点/工具姿态/电池位置、过期或不完整轨迹、场景变化、不可达目标、障碍物绕行、TCP 异常、对准失败、试举及运输丢失、未授权动作和急停。ROS 2 测试使用假服务和轨迹控制器，未运行真实 MoveIt 规划、真实 IK 或真机任务。

## V0.1 历史记录

### 测试报告

2026-12-07，Apple Silicon Mac，Docker 29.6.1（linux/arm64）。**真机测试：未执行。**

## 自动测试（新容器，无网络）

| 镜像 | 结果 |
|---|---|
| `dexterous-demo:v0.1`（Jazzy，arm64） | 38 passed |
| `dexterous-demo:v0.1-humble`（Humble，arm64） | 38 passed |

其中 5 项通过真实 DDS 连接一个**假机器人节点**；轨迹 Action、JointState、TF、相机、笛卡尔规划服务都是模拟的。

| 验收场景 | 状态 | 依据 |
|---|---|---|
| OpenAI API 调用 | **未测试：没有 API Key** | `check_api.sh` 返回 BLOCKED |
| GPT 调用自定义工具 | 通过，经 Codex CLI（见下） | 人工运行 |
| 静态图片识别 | 通过；图片由程序生成，非实拍 | `test_static_image` |
| Mock 状态变化、握持与开合 | 通过 | `test_hand_and_safety.py` |
| 正常夹取 | 通过 | `test_full_pick_and_place`、`test_normal_task` |
| 目标不存在 / 定位失败 | 通过 | `test_target_missing`、`test_uncalibrated_camera_gives_no_3d` |
| 镊子未对准 | 通过 | `test_alignment_is_really_needed`、`test_object_moved_after_alignment_is_misaligned` |
| 有限重试 | 通过 | `test_limited_retry_*`、`test_grasp_attempts_are_limited_locally` |
| 工具滑落 / 通信异常中止 | 通过 | `test_safety_*`、`test_watchdog_*`、`test_fault_cancels_the_goal` |
| 未授权运动被拒绝 | 通过 | `test_unauthorized*`、`test_real_authorization_levels`、`test_level_8_*` |
| 容器内完整 Mock Demo | 通过，离线脚本替代 GPT | 单容器与双容器各运行过 |

`test_agent.py` 使用离线脚本端点，不能证明 GPT 的能力。

## 真实 GPT + Mock 机器人

`gpt-6-astra`，effort medium，经本机已登录的 Codex CLI 0.167.0 和 MCP 入口，Codex 的 shell 已关闭。每个场景只运行 1 次，不代表成功率。**这不是 API Key 路径，也没有经过 `worker.py` 和 OpenRUA 会话。** 运行后又补充了第 9 级抓取授权检查，Mock 行为不受影响。

| 场景 | GPT 行为 | control 侧判定 |
|---|---|---|
| 正常 | 11 次调用完成 | 放置已验证 |
| 首次抓取后掉落 | 验证失败后重新观察、定位、对准，第二次成功 | 放置已验证，抓取 2 次 |
| 没有红球 | 观察后说明未发现，不动作 | 未放置 |
| 抬升时镊子滑落 | 停止调用，报告需人工处理 | 安全停止 `tool_slipped` |

## 测试中发现并修复的缺陷

- 滑落判定还没完成，动作就报告成功。
- rclpy `MultiThreadedExecutor` 使状态间隔最大达 0.85 s，会误触发停止；改单线程后为 0.025 s。
- 动作完成后立即读到在途的旧反馈；增加稳定等待。
- worker 启动失败时 runner 一直等待；现在会结束并停止机器人。
- 中文目录名导致 Docker Compose 无法启动。
- 抓取没有单独要求第 9 级授权。

## 未测试

OpenAI API 路径、amd64 镜像、Linux 宿主机、实拍图像、真实相机、真实 MoveIt、任何真实硬件。
