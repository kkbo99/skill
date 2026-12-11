# 生活任务框架

关联 [LIFE-00 #29](https://github.com/kkbo99/skill/issues/29)。餐后桌面任务以一套技能目录和一条排序规则驱动两个后端，单项失败时重试或跳过，最终由 Control 裁决。

## 运行

在仓库根目录使用装有 OpenRUA 与 MuJoCo 的 Python 环境。Mock 后端无需资产。

```sh
python -m dexdemo.competition_run life-mock --driver scripted --output logs/life
python -m dexdemo.competition_run life-mock --driver scripted --output logs/life --fail PickObject:bowl_1:9
DEXDEMO_WORKER_C_ROOT=/path/to/c1 python -m dexdemo.competition_run life-c1 --driver scripted --output logs/life-c1
```

`--fail 技能:目标:次数[:uncertain]` 仅用于 Mock，可重复。`uncertain` 让手中状态变为未知。擦桌与挂布的目标写技能名。全部目标达成时退出码为 0，否则为 1。运行目录的 `mission.json` 保存最终裁决。

`--goals bowl_1,plate_1` 只要求完成列出的目标，省略时为全部。可选项为各物品、`table_clean` 和 `cloth_hung`，`hand_empty` 始终包含。`--goals` 只改变目标，C1 的擦桌仍要求全部物品先归位。

## 技能与后端

| 技能 | Mock（`life-mock`） | C1 仿真（`life-c1`） |
| --- | --- | --- |
| `ObserveScene` | 状态机 | MuJoCo 真值（Oracle） |
| `OpenLid`、`PickObject`、`PlaceObject`、`WipeSurface` | 状态机 | 既有物理技能与独立判定 |
| `CheckReach` | 状态机 | 逆解与碰撞规划，给出 `ready` 或 `move` |
| `MoveBase` | 状态机 | 位置伺服驱动的仿真底座 |
| `HangCloth` | 状态机 | 返回 `SkillNotImplemented` |
| `SkipItem`、`VerifyMission` | 共用 | 共用 |

- **编排** `dexdemo/life.py` 的 `next_action` 只读最近一次观测，顺序为分类投放、餐具归置、擦桌、挂布。抓取和放置前先 `CheckReach`，够不到则 `MoveBase`。脚本驱动直接使用它；模型驱动看到同一份观测。
- **失败恢复** 同一目标失败两次后跳过。手中状态未知时 Control 只放行 `ObserveScene`。C1 无法自行判定手中状态，未知后任务结束。
- **前置条件** 调用顺序错误不计入失败次数。C1 的 `WipeSurface` 仍要求全部物品归位，跳过不会放宽物理门槛。
- **替换一个物理技能** 在 `dexdemo/simulation/life_c1.py` 覆盖同名方法，保持参数不变。

## 到达层

抓姿只记录手与物体的相对位姿，与机械臂和底座无关。机器人相关部分集中在 `config/life/robot.json`（底座参数）和 `dexdemo/simulation/mobile_base.py`（移动与选位）。更换机械臂还需替换仿真资产与运动限制；更换灵巧手后，抓姿库需重建。

1. 从当前底座做完整抓取规划，成功则直接抓。
2. 失败则在物体周围采样底座位姿，依次过滤底座碰撞和逆解，再由近到远试完整规划，最多六个。
3. 选中后规划无碰撞路线并驱动。行驶中碰到场景即停。
4. 全部失败时返回 `Unreachable`（逆解不可达）或 `NoFeasibleBasePose`（有位置可达，但抓取或路线规划不通过），不视为成功。

手张满会碰到邻近物体时，从部分收拢的姿态开始接近，验证过的最终握姿不变。

底座尺寸、质量和速度均为假设值。场景文件不变，底座只在 `life-c1` 的内存模型中加入，其他入口仍为固定底座。

### 当前结果

在 C1 仿真中，牛奶盒由固定位置够不到，底座移动并转身后抓取、抬升和保持通过，张手负对照未抓住。证据为单一初始状态的一次通过，没有做扰动。

- 杯和碗已连续取放通过，见 [抓取记录](HAND_GRASP.md)。盘、勺、香蕉皮尚无验证过的抓姿，`CheckReach` 返回 `NoValidatedGrasp`。
- 抹布的 `CheckReach` 不做计算，由后续技能报告缺失。
- 持物后会重新判断到达性并选位，路线检查包含手中物体。
- 整任务的 C1 运行尚未跑通，开盖是已知的耗时环节。

## 裁决

裁决由 Control 给出，不使用大模型或视觉。C1 读取 MuJoCo 真值（位置、接触力、速度），因此裁决不受感知误差影响，也不能代表真机上的识别能力。

- **当场测量**：每次查询都重新测量，不沿用之前的 `VerifyMission` 结果，Agent 没有调用它也会得到裁决。
- **归位标准**：物品在容器内、由容器底面支撑、速度不超过 0.01，且没有接触机器人。未满足时给出 `OutsideReceiver`、`Unsupported`、`Moving` 或 `TouchedByRobot`。
- **手空标准**：根据接触判断，不读取技能自己记录的持物状态。
- **逐项结果**：每个目标为完成、未完成或无法判断，附观测原因和最近一次失败的技能、阶段与原因。无法判断不算完成。
- **目标固定**：任务开始时由调用方给出，Agent 不能修改。新任务会清空之前的失败与跳过记录。
- **可复算**：每次裁决在 `verdicts/` 保存测量结果和当时的完整物理状态。

已知限制：挂布没有检测方法，C1 的 `cloth_hung` 固定为无法判断，因此包含它的任务不会通过。仿真被强制停止后，逐项结果不可用。C1 在手中状态未知时仍会结束任务。以上只适用于 `life-mock` 和 `life-c1`，其他任务仍按原有方式裁决。

## 控制接口

`dexdemo/manipulation.py` 的 `Manipulator` 以灵巧手为中心发出动作，分为手、臂和底座三组轨迹，不包含机型信息。所有动作经过 `SafetyGateway`。更换机器人时，需要提供新的适配器、关节限位与到达规划；当前仿真适配器是 `dexdemo/adapters/mujoco.py`。

- **抓取**依次为张手、靠近、合拢、确认、抬升和保持。任一步失败即报告所在阶段，不会松手。
- **只用反馈判断**：抓住与否只看手指驱动力矩，不读仿真真值。没抓住为 `GraspMissed`，缺少反馈或未标定为 `GraspUnconfirmed`，两者都不抬升。抬升之后，力矩消失即停止，移动底座时也一样。
- **真值只用于评判**：仿真另外按原有物理门槛复核每次抓取，两者都通过才算成功。
- **停止后锁定**：断线、反馈过期、急停、缺少急停反馈、超力矩、授权失效或跟踪超差都会触发。手指保持原指令，直到操作员复位。

### 验证

| 项目 | 等级 | 结果 |
| --- | --- | --- |
| 六类故障在抓取七个阶段各注入一次 | Mock | 均停止并锁定，手指指令不变 |
| 授权失效、跟踪超差、未抓住、抬升或移动中丢失物体 | Mock | 停止或不抬升，手指不张开 |
| 牛奶盒经新接口抓取 | 仿真 | 通过。最大滑移 1.62 mm（原执行 1.73 mm），抬升 62.8 mm（原 60.1 mm）；张手负对照未抓住 |
| 抬升途中触发急停 | 仿真 | 停住，两秒后物体仍在手中，下沉约 0.4 mm |

仿真均为单一初始状态，没有做扰动。

### 限制

- 放置、开盖和擦桌仍用原有执行，没有经过新接口。
- 跟踪误差只在每段结束时检查。
- 力矩门槛 0.02 N·m 取自仿真（抓住时不低于 0.04，空手时不高于 0.002），手指速度 2 rad/s 为假设值，都不能用于真机。真机未标定时，抓取一律按无法确认处理。
- 仿真中的急停与连接状态始终正常，这类故障只由测试注入。仿真不要求人工授权，该例外仅限 MuJoCo。

## 证据等级

Mock 位于 `dexdemo/life_mock.py`，没有几何与接触，结果标记为 `mock`，仅验证流程，不能作为物理证据。一次运行只使用一个后端，Mock 结果不会混入物理时间线。真机运动保持锁定。
