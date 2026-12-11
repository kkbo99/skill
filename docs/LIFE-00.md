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

- 牛奶盒之外的五件物品尚无验证过的抓姿，`CheckReach` 返回 `NoValidatedGrasp`。
- 抹布的 `CheckReach` 不做计算，由后续技能报告缺失。
- 持物后的放置沿用当前底座，未做重新选位；持物移动和放置均未验证。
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

## 证据等级

Mock 位于 `dexdemo/life_mock.py`，没有几何与接触，结果标记为 `mock`，仅验证流程，不能作为物理证据。一次运行只使用一个后端，Mock 结果不会混入物理时间线。真机运动保持锁定。
