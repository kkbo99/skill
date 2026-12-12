# GRIP-01 手势选择与 hold 阶段握力闭环

关联 [#65](https://github.com/kkbo99/skill/issues/65)，基于 [#37](https://github.com/kkbo99/skill/issues/37) 的手势库，衔接 [#33](https://github.com/kkbo99/skill/issues/33) 与 [#22](https://github.com/kkbo99/skill/issues/22)。证据等级为 Oracle 腕台 MuJoCo 仿真。“触觉”读数取自仿真接触力与掌系物体位移，不代表 O6 真机传感器；O6 真机能读到哪些反馈尚未确认。真机运动保持锁定，无示范、无训练。

链路分三层：Agent 选手势和握力档位、判断结果、决定换手势；底层控制器在 hold 阶段每 10 ms 读一次反馈并加紧；Control 侧门控拒绝库中没有的手势和实测范围以外的握力。

## 接口

| 位置 | 作用 |
| --- | --- |
| `dexdemo/planning/grip_library.py` | `gestures(object)`：按 `pick_place` 的方式查库（`index_data` 条目、腕台验证、`checked_entry`），用复验报告中的手势键分组，返回承力手指、拇指位置、掌倾角、抓姿 id 和实测握力范围。`check_request` 是请求门控 |
| `dexdemo/simulation/grip_hold.py` | `run_trial` 复刻 `validate_grasp` 的冻结驱动与闭合并接上原释放；`HoldController` 握力闭环；`summarize` 反馈摘要；`replay` 新模型重放 |
| `dexdemo/simulation/grip_session.py` | `GripSession.request`：门控 → 仿真 → 反馈。`next_action` 是 Agent 慢决策的规则替身，只用于测试和演示 |
| `scripts/grip_range_verify.py` | 握力范围扫描 |
| `scripts/grip_loop_compare.py` | 开环与闭环对比，含反馈失灵与张手对照 |

握力以 N·m 表示：手指被物体挡住时，伺服目标前移 Δu 产生 kp·Δu 的额外力矩。O6 驱动增益为 600–2500 N·m/rad，4 N·m 上限只对应几个毫弧度，用弧度表达档位没有意义。拇指侧摆只定位，不参与加紧。档位 `light`、`normal`、`firm` 分别对应实测范围下沿、库中原握力（0）和上沿，也可给范围内的具体数值。

## 握力范围（实测）

对库中每条腕台验证抓姿，在预先登记的网格 −2、−1.5、−1、−0.5、−0.25、0、+0.25、+0.5、+1 N·m 上直接调用 `scripts/hand_grasp_verify.py` 的 `verify`。门槛与入库相同：名义位置与 X、Y 各 ±2 mm 共五处完成抬升、保持和释放；驱动峰值低于 3.6 N·m；张手对照失败；新模型重放逐值一致。抓姿的范围是包含 0 的最长连续通过区间，手势范围是其各抓姿范围的交集。

| 手势 | 范围 N·m | 有范围 / 库中 | 无范围的转角 |
| --- | --- | ---: | --- |
| 碗 拇指+食指+中指，拇指在内，倾角 31° | −0.5 … +0.5 | 8 / 8 | — |
| 碗 拇指+食指+中指，拇指在外，倾角 25° | −0.25 … +0.5 | 3 / 8 | 45°、135°、180°、225°、315° |
| 碗 拇指+食指+小指，拇指在外，倾角 55° | −2 … +1 | 3 / 5 | 135°、270° |
| 碗 拇指+食指+无名指，拇指在外，倾角 59° | −2 … +1 | 6 / 7 | 45° |
| 碗 拇指+中指+小指，拇指在外，倾角 110° | −1 … +1 | 1 / 7 | 45°、90°、135°、180°、225°、315° |
| 盘 拇指+食指，拇指在内，倾角 80° | −2 … +1 | 3 / 4 | 90° |
| 盘 拇指+食指，拇指在外，倾角 80° | 0 … +1 | 2 / 4 | 90°、180° |

43 条 Validated 抓姿中 26 条在库中原握力下通过五位置门槛，17 条不通过。未转动的原抓姿全部通过。原因：8 个转角副本入库时只经过 `wa37_grasp.validate_grasp`（名义位置与 0.2 mm 扰动），没有做 ±2 mm 五位置复验。失败多为 `InitialSeparationOrSupport`（偏移后起始间隙或支撑不满足），其次是释放偏离与滑落，改变握力不能修复。这些抓姿不给范围，门控拒绝对它们下指令。另有 5 条较早的碗抓姿没有手势标签，列为未匹配。

## 开环与闭环对比

起点取每条抓姿的范围下沿和下沿以下两格（模拟 Agent 把握力定得过轻），再加上库中原握力 0。开环保持起点握力；闭环只能在 hold 阶段加紧，且不超过实测上沿。判定与 `hand_grasp_verify` 相同，另要求新模型重放（含释放）逐值一致。“范围内”指起点 ≥ 下沿。

| 版本、条件 | 碗 范围以下 | 碗 范围内 | 盘 范围以下 | 盘 范围内 |
| --- | ---: | ---: | ---: | ---: |
| 开环，五位置 | 41 / 50 | 210 / 210 | 16 / 20 | 40 / 40 |
| v1 闭环，五位置（冻结版本） | 48 / 50 | 206 / 210 | 20 / 20 | 33 / 40 |
| v2 闭环，五位置 | 46 / 50 | 210 / 210 | 20 / 20 | 39 / 40 |
| 开环，留出对角 ±1.4 mm | 28 / 40 | 149 / 168 | 8 / 16 | 29 / 32 |
| v2 闭环，留出对角 ±1.4 mm | 28 / 40 | 152 / 168 | 12 / 16 | 30 / 32 |

所有闭环与开环运行的重放误差均为 0。

**v1 → v2 是看到 v1 结果后的修订，须如此解读。** v1 从抬升开始加紧，驱动读数达到 3.5 N·m 才停止加紧。v1 的失败都来自过度加紧：

- 抬升时物体在手中下沉，即使最终抓住的案例，每 50 ms 也可达 1.8 mm。v1 把这当成滑移，一路加紧到范围上沿。
- 单步加紧后力矩会越过读数，过冲达 0.27 N·m。盘的 7 例峰值因此到 3.61–3.77 N·m。
- 碗有 3 例 hold 中加紧使物体在手内移位，释放后偏离目标超过 5 mm。

hold 阶段中，抓住的案例滑移速度不超过约 0.12 mm / 50 ms，失败的案例为 0.15–0.20。v2 因此只在 hold 阶段加紧，抬升期间仍读传感器并检测故障；加紧前要求所有驱动读数 ≤ 3.0 N·m。滑移阈值、步长、周期等其余常数未改。为检查 v2 是否只适配了这组条件，另跑了 v1 修订时没用过的四个对角偏移。

v2 剩余的回退：盘抓姿 `…74a6e1` 从 −2 N·m、y+2 mm 起步，hold 中加紧 1.3 N·m 后释放未静止（`ReleaseUnsettled`），开环为通过。留出条件中所有超过 3.6 N·m 的峰值，开环中同样出现、且控制器未加紧，属于抬升瞬态。留出条件下范围内也有失败（碗 16/168，盘 2/32），说明按轴向 ±2 mm 验证的抓姿并不保证对角偏移也通过。

## 负对照

- **反馈失灵**：传感器在 hold 开始后 300 ms 起返回 NaN、冻结或缺失，三种各 26 条抓姿，共 78 次。78 次全部锁存 `FeedbackFault`，故障后没有新的加紧，保持最后一个已验证的指令。冻结读数在第 3 个周期判为故障。
- **超出验证范围**：门控拒绝未知手势、无实测范围的手势、范围外数值和非法档位，均在仿真前返回。`HoldController` 拒绝起点高于上沿的配置；加紧碰到上沿、力矩余量或关节限位时记为拒绝而不执行。
- **张手**：26 条抓姿的张手对照全部为 `ObjectSlip`。

## Agent 反馈示例

盘、拇指在外手势、`normal`、y−2 mm。完整记录见服务器 `session-demo.json`。

- 结果：抓住，滑移 4.62 mm（门槛 5 mm）。
- 承力：拇指 31.6 N，食指 33.5 N。
- 驱动峰值 2.93 N·m，距 4 N·m 上限 1.07，距 3.6 门槛 0.67。
- 闭环：hold 中因滑移加紧 10 次共 1.0 N·m，到达范围上沿后停止。

同一请求将握力设为 +1.5 N·m 时，被以 `GripOutsideValidatedRange` 拒绝。传感器冻结时反馈为 `FeedbackFault`，规则替身据此停止，即使物体抓住也不报告完成。

## 冻结项与未改文件

手物摩擦 0.8、物体与桌面 1.0、每驱动 4 N·m、入库门槛与 3.6 N·m 余量均未改动；`wa37_assets.py`、`wa37_grasp.py`、`grasp_scene.py`、`grasp_validation.py`、`wa37_release.py`、`o6_grasp.py` 未修改，库的验证凭据保持有效。测试断言 `CAP_NM`、`DRIVE_MARGIN_NM`、`SHIFTS_M` 与复验脚本一致，并断言无控制器时 `run_trial` 与 `validate_grasp` 的轨迹逐值相同。

## 限制

- 只在腕台上验证，未接 C1 整机或机械臂。换手势是从库中重新抓取，不在保持中换。
- 反馈来自仿真真值，真机传感器的映射、单位、噪声和延迟未知，阈值不能直接用于硬件。
- `next_action` 是规则替身，尚未接入 OpenRUA 工具目录。
- 范围网格较粗，个别抓姿在网格上不单调（例如中间一格失败、两侧通过），范围取包含 0 的连续段，偏保守。

## 复现

服务器目录 `/root/rivermind-data/grip-01`：`code/` 为代码副本，`library/` 为库副本（复制自 more-grasps，原库只读），`out/` 为结果。原始轨迹约 11 GB，未公开。

```sh
export PYTHONPATH=. OMP_NUM_THREADS=1 DEXDEMO_WORKER_C_ROOT=/path/to/c1 WA37_GRASP_RUNS=/path/to/library
V=/path/to/more-grasps/ver/verify
python -m scripts.grip_range_verify bowl_1 out/range --reports $V/bowl_1-s100.json $V/bowl_1-s101.json --workers 30
python -m scripts.grip_loop_compare bowl_1 out/compare-v2 --ranges out/range/bowl_1-grip-ranges.json --reports $V/bowl_1-s100.json $V/bowl_1-s101.json --workers 30
python -m scripts.grip_loop_compare bowl_1 out/compare-v2 --ranges out/range/bowl_1-grip-ranges.json --reports $V/bowl_1-s100.json $V/bowl_1-s101.json --workers 30 --held-out
python -m pytest -q tests/test_grip_hold.py
```

结果文件 SHA-256：

| 文件 | SHA-256 |
| --- | --- |
| `range/bowl_1-grip-ranges.json` | `cbc7692ec10525a0bb5089eff83f193cc17b4c783ddcbed08ed1dca733e2c20d` |
| `range/plate_1-grip-ranges.json` | `d881caa08d9ee9603330e41aaa6e029aa30d9674da54963b2e5b67a820cef481` |
| `compare/bowl_1-loop-compare.json`（v1） | `286be24a3278dd7995cae86b9f45c113aff9cd41de55de54b29bb3c796ba22f1` |
| `compare/plate_1-loop-compare.json`（v1） | `0d7b9678972edadf82601c3c1bfadd87ed1fd820709e3f2140f8422312905558` |
| `compare-v2/bowl_1-loop-compare.json` | `e2317f8de24403746e04c7c0bfcc88e4fe703eeb34d57a88aa2237a1e5491d93` |
| `compare-v2/plate_1-loop-compare.json` | `c23289ed0f4b5cd72b099ea71b741ee0beceb36930307f4f866a30e6c03c57f7` |
| `compare-v2/bowl_1-loop-compare-held-out.json` | `1a389bc44776b2ee050334adb30de66993dedd514717e4f5fd51270b0df0114d` |
| `compare-v2/plate_1-loop-compare-held-out.json` | `6b6c78997f940cdbf23af9772d10fce2c805b5e2d89942be6e4d3716b4965732` |
| `session-demo.json` | `45193d209f869535fa2e8bcfcc63f3fd155bf990eb6d050b10a8d1880b89a633` |

v1 结果由提交 `97d0532` 产生，v2 由 `6d3e12d` 产生。
