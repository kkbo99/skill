# 现有架构

本页以 `ba939728e5ea2273e9f8abe2811ae60b8e1378f0` 的提交树为准。B1 的原始实验基线为 `f4e957c`，随后提交的真实资产增量见 [真实资产报告](../V0.4_Real_Assets.md)。[模块注册表](module-registry.md) 记录实现和验收级别，[目标架构](target.md) 保留演进边界。

更新当前架构时，在受影响的图、模块或说明旁链接对应 Issue 和验证证据。[GitHub Issues](https://github.com/kkbo99/skill/issues) 记录变更和验收流程，图表与证据保留对应源码版本。 [协作流程 #1](https://github.com/kkbo99/skill/issues/1)

ARCH-01 在 B1 仿真链上绑定任务、Oracle 物体、场景和关节初态。候选结果经快照校验再交给 MuJoCo。现有 Control 与独立 Fake HTTP 保留各自的入口。[数据契约 ADR](adr/09-task-contract.md) · [Issue #18](https://github.com/kkbo99/skill/issues/18)

## 功能架构

Source commit: `ba939728e5ea2273e9f8abe2811ae60b8e1378f0`

```mermaid
flowchart LR
    User[用户任务] --> Agent[Agent / OpenRUA runner]
    Agent -->|stdio JSONL| Worker[Responses worker]
    Worker <-->|Function Calling| Model[GPT 或本地脚本替身]
    Worker -->|Unix socket JSON| Control[Control + Runtime]
    Worker -->|比赛工具 IPC| Supervisor[CompetitionControl]
    Supervisor --> Runtime[独立仿真进程 / Registry / Runtime]
    Runtime --> BenchSim[持续 C1 / 七轴双台 / 牛奶盒腕台]
    Runtime --> Observed[Worker B 观测与 Worker A 几何门]
    MCP[Mock-only MCP stdio] -->|同一 Unix socket| Control
    Control --> Registry[Skill Registry + WorldState + SQLite]
    Registry --> Gateway[SafetyGateway]
    Gateway --> Mock[Mock Adapter]
    Gateway --> ROS[ROS2 Adapter / 受人类授权和冻结配置限制]
    Probe[独立 Fake 探针 + Mock 快照] -->|回环认证 HTTP| Fake[Fake Planning Service]
    Bench[V0.4 A / B0 实验脚本] -->|进程内调用| CPU[CPU 候选 / IK / 轨迹]
    B1[B1 benchmark] -->|Oracle 快照| Binding[TaskSpec / PlanRequest]
    Binding -->|现有候选求解| CPU
    CPU -->|PlanResult 与快照复核| Review[独立候选检验]
    Review --> Mujoco
    Assets[独立真实资产实验] -->|固定散列 / 场景组合| CPU
    CPU --> Mujoco[MuJoCo 接触和驱动积分]
    Mujoco --> Evidence[JSON / NPZ / 审计日志]
    Observer[固定与 O6 腕部 MuJoCo 相机] --> RGBD[对齐 RGB-D 观测]
    RGBD --> Reconstruct[CPU 可见点云与任务体素]
    Observer --> Oracle[独立 Oracle 文件]
    Reconstruct --> Evaluation[离线评估]
    Oracle --> Evaluation
```

独立复现入口为 [CLI](../../dexdemo/__main__.py)、[MCP](../../dexdemo/agent/mcp.py)、[Fake 探针](../../scripts/probe_planner.py) 和 [B1 benchmark](../../scripts/v04_b1_benchmark.py)。部署卷与进程权限见 [Compose](../../docker-compose.yml)。

比赛应用从独立入口选择场景和任务，Agent 读取该 Control 的工具目录。每轮绑定任务、目标、证据与裁决。安全停止由父进程处理，可终止执行中的本地仿真进程组。[SYS-INT-01](../SYS-INT-01.md)

## 数据流和运行时绑定

Source commit: `ba939728e5ea2273e9f8abe2811ae60b8e1378f0`

```mermaid
flowchart TD
    Manifest[OpenRUA dexhand-gpt.yaml] --> Hooks[plugin.HOOKS]
    Hooks --> Worker[worker.Brain]
    Specs[legacy SPECS + 显式 register acquire_tool] --> Schema[tool_schemas]
    Schema --> Worker
    Schema --> MCP[Mock-only MCP tools/list]
    Worker -->|op, args, request_id| Runtime[Control.call / Runtime.run]
    Specs --> Runtime
    Runtime -->|插件或 legacy 分派| Skill[Skill / 视觉 / 手部]
    Skill -->|传感器观测| World[Control WorldState]
    Runtime -->|Episode / Evidence| Logs[SQLite 操作日志]
    Snapshot[独立 capture] --> Request[GraspRequest]
    Request --> Server[HTTP job / FakeBackend]
    Server --> Candidate[不可变 GraspPlan]
    Snapshot --> Validate[Control 侧 validator.validate]
    Candidate --> Validate
    Validate --> Verdict[candidate 或拒绝]
```

- OpenRUA 的 Agent manifest 在运行时加载 `HOOKS`。另一套 Registry 在 Python 导入时由 [legacy](../../dexdemo/skills/legacy.py) 显式注册 `acquire_tool`，并保存 legacy 规格。两边进程各自构建相同注册表。工具 schema 在本地生成；`discover_skills` 返回 Control 状态，目录扫描热加载尚未实现。Worker 将 function call ID 对应到模型的工具结果。最终 placement verdict 来源是 Control。
- IPC 有两个层级。OpenRUA 和 worker 用 stdio JSONL，worker/MCP 到 Control 用请求级 Unix socket JSON。ROS2 位于 Control 的适配器侧，接入 JointState、TF、相机、FollowJointTrajectory 和配置允许的 MoveIt Cartesian 服务，细节见 [适配器](../../dexdemo/adapters/ros2.py) 和 [硬件边界](../../HARDWARE_INTEGRATION.md)。
- [Fake 协议](../PLANNING.md) 支持异步 job、轮询、取消和快照绑定。协议成功返回静止候选，probe 复核后仍为候选。当前调用入口是独立探针。A/B0/B1 的 CPU 仿真候选与七轴执行走实验脚本，运行时不经过 Agent/Fake/ROS2。
- [AssetRegistry](../../dexdemo/simulation/asset_registry.py) 在独立实验中按散列获取扫描和关节资产。[场景装配](../../dexdemo/simulation/real_asset_scene.py) 生成碰撞与视觉模型，并供腕台和布局探针使用。此路径与 Control 的 ROS2 视觉分开。
- D1 SDK 遥测（`dexdemo/adapters/d1.py`）同样是只读独立路径，不接 Gateway，限位默认按教育版，见 [D1 只读接入](../HW-D1-01.md)。
- O6 SDK 遥测与 `ROS2RobotAdapter` 是独立路径。实验 O6 资产有 6 主动、11 运动关节和 5 个联动，证据见 [资产来源和校验](../project/assets.md)。历史 [根架构说明](../../ARCHITECTURE.md) 和 [基线](../BASELINE.md) 保留各自快照。

## L3 双 RGB-D 离线观测

PER-01A 从已有腕台与桌面资产渲染固定和腕部相机，记录校准、坐标、米制深度和时间。重建进程从观测生成可见点与法向，离线评估器读取单独的 Oracle 文件。TaskSpec 限定融合目标及有效时长。跨视角几何关联输出可见对象及邻近边，ObjectState 保留未知物体位姿。Oracle 夹具不能进入规划候选。[CPU 场景几何](../PER-01A-Scene-Geometry.md) · [可选 Open3D 对照 #35](../3D-SPEC-01.md)[复现和证据](../PER-01A.md) · [#19](https://github.com/kkbo99/skill/issues/19)

任务重建会话复用场景实例、TaskSpec 和米制观察，以感知旁表绑定局部点体素或原生 TSDF。在线充分性消费可见测量，参考观测仅参与离线复算。[3D-SPEC-02 #36](../3D-SPEC-02.md)

L3 动态占据旁表绑定实际 RGB-D 射线、场景实例和执行事件。主动观察复用该旁表和现有重建，会单独验证测量、任务表面与接近空间。只读观察请求受证据版本和时限约束。 [阶段验收](../3D-SPEC-Acceptance.md)

## 静态依赖

[打开完整 SVG](dependency-graph.svg)。基于提交树的 Python AST 提取 `dexdemo/` 和 `planning_service/` 内部显式 import，包括相对导入、函数内导入和条件导入。边指向被导入模块，外部依赖、隐式包初始化、动态加载、ROS2、HTTP 与 IPC 不在图中。实际调用看 [时序图](sequence-diagrams.md)。

![Python 模块静态 import 关系](dependency-graph.svg)

任务区域位姿从当前 SceneGeometry、ReconstructionSession、占据证据和标定发布生成 PoseEvidence。消费时重新核验版本，并按所需可观测量评估是否需重观测。Control 持有运动授权。[实施范围与接口](../POSE-SPEC-02.md)

OBJ 的观察旁表读取 SceneGeometry 与 ReconstructionSession，校验实时语义和标定来源。面向 L4 的正式表面资格仍为空，读取研究量需显式选择诊断模式。[协议与版本](adr/10-observed-object-model.md) · [#50](https://github.com/kkbo99/skill/issues/50)
