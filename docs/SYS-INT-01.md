# OpenRUA 比赛仿真入口

关联 [SYS-INT-01 #56](https://github.com/kkbo99/skill/issues/56)。从 OpenRUA 的会话与 Responses Worker 发起工具调用，经过 Unix socket 到本地比赛 Control，由既有 Registry、Runtime、MuJoCo 后端执行。每条用户任务在同一会话上建立新的任务 ID，保留对话和物理状态，独立关联操作、失败原因和验证证据。Control 只接收已注册的工具。MCP 接入旧版 Mock 时先只读检查模式。

## 源码与运行输入

| 来源 | 本次使用范围 |
| --- | --- |
| 本地 `525f90c` 与公开 `335763e` | 原有会话、Mock、Control 与工具协议。集成分支从公开提交开始，保留已合并的 3D 感知和位姿实现。 |
| Worker A `c5612ba` | 相对共同基线 `abd91e8` 按模块三路应用规划、动力学、工具箱和验证代码。经本地 refs、公开分支与 #37 记录核对，未找到可绑定的 R8 提交。 |
| Worker B `02ea2d7` | 限定验收的刚体位姿实现已进入公开基线；受控回放输入包括 RGB-D、标定及真实 SAM 预测。对象级专项分支 `74da8a2` 的验收和整分支合并范围另计。 |
| Worker C `c38da1c` | 用授权的本地 C1 场景目录创建持续仿真。方块双台、牛奶盒腕台和 C1 整机场景使用各自的动力学判据。 |

项目 Python 环境需要 OpenRUA、MuJoCo 与已有机器人模型。按既有项目流程提供 O6 与机械臂资产。以下变量由运行主机配置。将候选库复制到本次试验的可写目录，保留冻结原件。

| 变量 | 输入 |
| --- | --- |
| `DEXDEMO_WORKER_C_ROOT` | 含 `generated/scene.xml` 的 C1 根目录 |
| `WA37_V04_ARCHIVE`、`WA37_PHY01_ARCHIVE` | V0.4 A 归档与 PHY-01 results 目录 |
| `WA37_GRASP_RUNS` | 方块使用 R6 frozen-box/library 的副本；C1 牛奶盒使用 R6 carton-confirmation/library 的副本 |
| `SYS_INT_CARTON_INDEX` | R6 carton-confirmation/library/index.json |
| `WORKER_B_BUNDLE`、`WORKER_B_PREDICTIONS` | 通过审查的双视角 RGB-D 导出包与 SAM 预测目录 |
| `WORKER_B_OCTOMAP`、`WORKER_B_REQUEST`、`WORKER_B_PYTHON` | 原生 OctoMap 库、宿主指定的目标与容差 JSON、具备重建依赖的 Python |

## 运行

从集成工作树根目录运行。每个命令使用一个持续会话。多任务命令逐轮返回裁决，任一任务未验证通过时进程以非零状态退出。

```sh
python -m dexdemo --log-dir logs/mock mock-demo --scripted
python -m dexdemo.competition_run --driver scripted --output logs/box box-transfer
python -m dexdemo.competition_run --driver scripted --output logs/repeat box-transfer box-transfer
python -m dexdemo.competition_run --driver scripted --output logs/c1 spoon-observation dry-lid carton-pick carton-place wipe
python -m dexdemo.competition_run --driver scripted --output logs/wrist carton-wrist
```

`--driver scripted` 走本地 Responses 替身，工具标识与执行句柄取自 Control 实际返回。模型参数和场景选择登记在命令中。配置好 Responses 的 `OPENAI_API_KEY` 后，将驱动改为 `--driver astra` 可请求 `gpt-6.2-astra`。记录真实模型调用须核对模型端点和返回的 usage 事件。

## 注册清单与证据

| 场景 | 可调用工具 |
| --- | --- |
| 所有比赛场景 | `safe_stop`，由宿主监督进程锁定并终止当前仿真进程组 |
| 方块与 C1 共享规划 | `generate_grasps`、`retrieve_grasps`、`validate_grasp`、`solve_ik`、`plan_motion`、`check_collision`、`validate_motion`、`plan_articulation`、`plan_coverage` |
| 方块 | `plan_box_transfer`、`execute_box_transfer`、`verify_box_transfer`，依次绑定抓取先验、计划与执行记录 |
| C1 | `observe_competition_target`、`OpenLid`、`PickObject`、`PlaceObject`、`WipeSurface` |
| 牛奶盒腕台 | `verify_carton_wrist` |

比赛 Control 的运行目录保存 `tools.json`、原始计划或轨迹及 SQLite 操作日志。清单 `run.json` 关联 Agent 日志目录、模型驱动和输入来源。Agent 的 `events.jsonl` 保存调用与返回，`turns.jsonl` 保存已结束的每一轮，`result.json` 汇总本次裁决。成功、失败和未知的依据均应追溯至同轮 Control 操作。观测缺失、几何先验和模型替身各自记录。受控素材、轨迹及完整调用日志保留在试验主机。

## 运行结果及验收边界

以下验收使用 CPU MuJoCo 和脚本化 Responses 端点。方块和腕台使用已知几何；勺面使用 Worker C 采集的仿真 RGB-D 与 Worker B 冻结的真实 SAM 输出。脚本替身只选择调用和传递句柄，实际执行与测量由 Control 端完成。本机运行真实 Astra 入口时缺少 Responses 凭据，未获得本轮真实模型结果。

| 任务 | 实际裁决与证据 |
| --- | --- |
| 原有 Mock 空手取镊、夹取电池、放入右侧容器 | 当前轮的相机验证记录确认放置。端到端回归另覆盖首次接触失败、重观察与再次取镊。 |
| 双台七轴方块，固定布局 A | 检索到腕台先验，重新计算进场及搬放路径，执行闭手实步，并对开手条件单独积分。闭手轨迹 20,671 个样本复算最大误差为 0，末段 300 个样本接收台最低支撑力约 0.4905 N，终端最大位置误差约 2.16 mm。开手在接触确认阶段失败，未进入稳定释放阶段。 |
| 不重置物理状态，再次搬同一方块 | 第二轮返回 `FixtureAlreadyMoved`，绑定本轮失败证据；整个多轮命令以 1 退出。 |
| C1 资产牛奶盒，独立 O6 垂直腕台 | 名义与 0.2 mm 扰动条件分别抬升约 59.12 和 59.29 mm，通过持握和支撑释放。张手负对照滑移约 65 mm。三组独立重积分最大误差均为 0。该场景的整机放置裁决为空。 |
| 勺面观测到 Worker A | `ObjectState`、`AffordanceRegion`、`PoseEvidence` 由双视角实际观测生成，规划器获得 52/61 个平面内点，RMS 约 0.73 mm。缺少与请求匹配的世界系变换及父物体位姿，返回 `task_region_binding_mismatch`。没有产生执行目标。 |
| C1 整机连续任务 | 干桶盖峰值约 46.8°，停止时约 45.1°，返回 `IncompleteLidOpening`。取盒、投放、擦拭分别返回 `InitialCollision`、`LidOpeningRequired`、`CleaningPrerequisitesIncomplete`。三项拒绝前后的仿真时间均为 13.939 s，保留上一动作造成的物理状态。 |
| 运行中止 | 在持续 MuJoCo 实步期间，经另一条 IPC 请求停止仿真。回归检查进程组退出、后续动作锁定以及未知状态无法通过验收。 |

正式验收由用户或审查者在 [#56](https://github.com/kkbo99/skill/issues/56) 记录。固定场景中的 C1 整机投放、稳定完全开盖与实际持布擦拭仍需物理能力和标定补齐。真实硬件工作范围沿用 [硬件接入](../HARDWARE_INTEGRATION.md)。

## 回归复核

在集成源码 `2ccce3d35fa667f9245a48268482e7b71a732d09` 使用配置好 Open3D、PCL 与 OctoMap 的本地 Python 环境运行：

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q -rs --tb=line tests scripts
```

同一次全量回归为 **660 passed, 1 skipped, 4 subtests passed**，237.12 s。唯一跳过项为 ROS2 适配器，本机缺少 `rclpy`。文档检查器覆盖 85 个 Markdown 文件，工作台测试 8 项通过，MkDocs 严格构建通过。历史回归和本次集成回归的数字独立保存。
