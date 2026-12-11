# Training-Free 灵巧手工具操作框架 · V0.4 仿真基线

[生活任务框架](docs/LIFE-00.md) · [OpenRUA 比赛仿真入口与验收范围](docs/SYS-INT-01.md)

[工程工作台](docs/index.md) · [项目状态](docs/project/STATUS.md) · [交接](docs/project/HANDOFF.md) · [架构和数据流](docs/architecture/current.md) · [模块索引](docs/architecture/module-registry.md) · [实验与验收](docs/project/reports.md)

项目以被动镊子为首个任务，使用 OpenRUA、已知几何、数值优化和 MuJoCo。Control 持有授权并独立验证动作结果。七轴与 O6 的 V0.4 候选规划运行在离线实验脚本。

后续重构遵循 [V0.3 工程规范](docs/V0.3_Architecture_and_Refactoring_Specification.md)。参阅 [基线审计](docs/BASELINE.md)、[分阶段验收和 acquire_tool 调用](docs/ACCEPTANCE.md)、[Fake HTTP 复现](docs/PLANNING.md)。

已有 V0.2 镜像时，运行 `scripts/verify_workspace.sh demo` 只读挂载当前源码、配置及测试。原版 `scripts/run_tests.sh` 只测镜像内文件。重新打包当前版本时先 `export DEXDEMO_TAG=v0.3`，再运行下方构建、测试和启动命令，保留 V0.2 镜像。新版 Compose 为 Control 日志新增专用卷，需要使用新版构建。Fake 协议探针与 legacy Mock 执行相互独立。真机取镊和电池运动保持禁用。

## ARCH-01 任务契约

七轴 MuJoCo 实验接入任务、Oracle 对象、可供性与候选快照绑定。见 [数据契约](docs/architecture/adr/09-task-contract.md) 和 [配对重放摘要](docs/evidence/review/arch-01.md)。

## V0.4 通用抓取

[增量规范和基线审计](docs/V0.4_Incremental_Specification.md) · [阶段 A 结果及复现](docs/V0.4_Phase_A.md)

审查环境按 [资产版本与校验](docs/project/assets.md) 准备。无资产时可运行软件回归，装入授权资产后运行对应仿真用例。

阶段 A 提供离线 O6 抓取候选生成与 MuJoCo 验证。五种名义物体共用同一规划器，证据来自竖直腕部试验台。

[B0 冻结扰动与审计](docs/V0.4_B0.md) · [B1 七轴与 O6 联合抓取](docs/V0.4_B1.md) · [真实资产与桌面场景](docs/V0.4_Real_Assets.md)

## V0.2 兼容流程

默认从空手启动。机器人通过相机定位支架上的被动镊子，用六自由度灵巧手取镊，测量尖端偏差，再对准、夹取和搬运无电纽扣电池仿真件。默认指定区域为右侧容器，可在 Mock 配置中修改。

> **此兼容流程以 Mock 和假 ROS2 为验收范围。O6 真实硬件证据限于独立只读反馈。** 见 [DEVELOPMENT_STATUS.md](DEVELOPMENT_STATUS.md)。

## 机器人配置

默认 Mock 使用三轴平移平台和六自由度灵巧手。为回归测试，拇指、食指和中指各模拟两个独立动作轴。真机仅确认手部六自由度，机械臂自由度、执行器数量、关节映射与全部握姿均待标定。

`get_robot_status.dimensions` 分别报告手部自由度、机械臂自由度、手部反馈数量和独立动作轴数量。Docker 构建时加载同一套 YAML 并核验握姿维度。更新镜像后请重新创建控制容器。

## 快速开始（Mock）

```bash
scripts/build.sh
scripts/run_tests.sh
scripts/start_mock.sh --scripted
```

`--scripted` 用离线脚本替代 GPT，只检验软件链路。使用真实 GPT：把 `.env.example` 复制为 `.env`，填写 `OPENAI_API_KEY`，然后：

```bash
scripts/check_api.sh
scripts/start_mock.sh "拿起镊子，夹取桌面上的纽扣电池，并将它放到右侧容器。"
```

注入故障（离线）：`scripts/start_mock.sh --scripted --faults '{"grasp_slips": 1}'`。可用故障：`grasp_slips`、`missing_objects`、`tool_slip_at_arm_step`、`comm_loss_at_arm_step`。

本地镜像为 `dexterous-demo:v0.2`。如需离线迁移，运行 `scripts/export_image.sh` 生成当前架构的归档和校验和。

## 可复现实验

```bash
scripts/start_mock.sh --scripted --faults '{"tool_pose":[0.32,0.09,0.35],"battery_xy":[0.45,-0.05],"tool_failures":1}'
scripts/start_mock.sh --scripted --faults '{"transport_slip":true}'
```

第一条应重新选握点并验证放置，第二条应中止。位置单位为米，偏航角单位为弧度。电池直径、厚度、检测阈值和支架平面在 `config/mock/perception.yaml`，起始关节、已知障碍、对准阈值在 `config/mock/robot.yaml`，功能握姿和重试上限在 `config/mock/poses.yaml`。彩球只用于回归。

## 脚本

| 脚本 | 作用 |
|---|---|
| `build.sh` | 构建镜像；可设 `ROS_DISTRO=humble`、`PLATFORM=linux/amd64` |
| `check_api.sh` | 真实检查模型权限、图像输入、工具调用 |
| `start_mock.sh` | Mock 任务 |
| `check_ros2.sh` | 只读 ROS2 诊断，在连接机器人的 Linux 机器上运行 |
| `calibrate_hand.sh` | 人工标定、分级验收、运动授权 |
| `start_real.sh` | 旧版调试入口。V0.2 自主取镊和电池运动在 real 模式下拒绝执行 |
| `run_tests.sh` / `export_image.sh` | 容器内测试 / 导出镜像 |

## 设置

- `DEXDEMO_MODEL`（默认 `gpt-6-astra`）、`DEXDEMO_EFFORT`（`none` 表示不发送该参数）、`OPENAI_BASE_URL`
- `DEXDEMO_REAL_CONFIG`：真机配置目录（默认 `config/real`），挂载使用，改动后无需重建镜像
- 日志在 `logs/`：`agent-*/events.jsonl`、`agent-*/result.json`、`control-*.jsonl`，名称带 `mock` 或 `real`
- 容器以 uid 1000 运行；Linux 上 `logs/` 和真机配置目录需对它可写

本地开发：`uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements-dev.txt`，然后 `.venv/bin/python -m pytest`。

文档：[架构](ARCHITECTURE.md) · [真机接入](HARDWARE_INTEGRATION.md) · [实验与验收索引](docs/project/reports.md)
