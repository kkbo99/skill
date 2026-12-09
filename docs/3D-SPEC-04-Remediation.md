# 3D-SPEC-04 · BUG-07 与 AP-FAIL-01 整改

[#40](https://github.com/kkbo99/skill/issues/40) · 源码 `b9d8256` · Awaiting Acceptance

## BUG-07 功能区与标定证据

旧代码可用直接 ingest 的 RGB-D、未发布的功能区、调用者给的零误差和 calibrated 字符串，在当前语义场景返回就绪。整改后的负例返回 `scene_evidence_required`。正向功能区和标定测试使用明确标记的提供方夹具。真机缺少实际 AFF-01 与标定发布接入时，真实语义路径会拒绝就绪。

- 可信接口由 SceneGeometry 构造时注入。核对当前场景和占据地图后，用既有 TaskSpec 全文、实例和修订、节点几何摘要、相机、分割掩码、观测摘要和时间绑定功能区发布。检查发布的坐标系、动作、接触策略，并按原采样点和边距重算 ROI。
- 重建输入必须通过同一 SceneGeometry 的 ingest_scene_view。核对当时接纳的原始 RGB-D、掩码证据、表面几何和观测记录。至少有一个来自当前节点修订的接纳观测。历史观测也须有相同标定版本及单独的标定证据。仅在配置该接口时保留重建证据，用于复核及传播。
- 标定提供方须核对标定工件来源、内容摘要，以及实际采集的分辨率、内参、位姿与观测摘要。消费端逐项绑定发布记录，用完整的 NoiseModel 和实际深度计算 ROI 测点的最大边缘标准差。零噪声模型、不完整模型、未知硬件标定、过期与替换记录均有拒绝。原调用者字段保留兼容。
- 语义观察请求包含证据版本，使用前重新验证场景、占据、重建及功能区和标定发布。仅变更标定发布摘要也会让旧请求失效。未修改 ARCH-01 消息、Control 与运动锁。

## AP-FAIL-01 三项充分性

| 判据 | 检查 |
| --- | --- |
| 测量充分性 | 当前可用观测、ROI 点数、融合对实测的覆盖、有效法向、视角差异及适用的标定不确定性 |
| 功能表面充分性 | 语义路径以 AFF-01 发布的接触样本核对 5 mm 邻域内的实测点与法向。离线 ROI 代理要求有实际目标占据端点，至少三次有效目标观测，最近一帧新增代表点比例至多 25%，并且至少 65% 实测代表点可由夹角至少 30° 的两次观测支持 |
| 接近空间充分性 | 从接触点沿功能法向核查局部进近段。显式拒绝占据、待验证、冲突或过期体素，并要求离开占据地图的深度与量化保护带后有连续自由证据。离线 ROI 没有指定接触样本，使用相机方向和至少两个不同实测占据端点的局部进近段作为代理 |

空间已知率继续作为可观测上下文的诊断和约束。自由体素既不能提高表面覆盖，也不能替代接触样本。三项同时满足才返回就绪。方向验证是有限视角下的离线代理，对照只评估测量充分性。局部进近段没有机械臂几何、完整轨迹和碰撞验证，实际可行性仍由 Worker A 提供。

## 冻结回归与留出评价

保留原 [3D-SPEC-04](3D-SPEC-04.md) 的冻结报告和私有包。原开发、留出、历史评价独立复算逐字节一致，原冻结策略的 11 个文件摘要与原提交匹配。新留出 `staggered_jaw_bracket` 采用偏置双夹口和新障碍布局。在冻结策略之后才渲染 8 幅 RGB-D。视角读取与独立参考分离，实际分割来源标为 Oracle 夹具。分别沿用原采集矩阵和新采集矩阵冻结各后端。OctoMap 留出策略 SHA-256 为 `b249424cf9e05eb19dfd26b875d338711042c056833bede2ab568d624690ce52`。

下表每格依次为**正确就绪率／误就绪回合率／预算耗尽比例，平均观测次数，平均功能表面覆盖率**。每个策略的开发分母为 4，历史桥形件与新留出各为 1。成功使用到最后一帧不计作预算耗尽。独立参考维持原 5 mm 体素、8 mm 匹配与 80% 覆盖、95% 精确率门槛。全部终止理由可在逐轮 JSON 检查。

| 策略 | 开发集 OctoMap | 原桥形件 OctoMap | 新留出 OctoMap |
| --- | --- | --- | --- |
| 固定单视角 | 0／50／50%，1.00，37.77% | 0／100／0%，1，34.25% | 0／100／0%，1，53.00% |
| 固定双视角 | 50／25／0%，1.75，52.47% | 0／100／0%，2，63.72% | 0／100／0%，2，68.00% |
| 固定多视角 | 75／0／0%，4.00，69.39% | 100／0／0%，5，92.55% | 100／0／0%，5，94.13% |
| 旧停止逻辑 | 25／0／50%，3.25，67.61% | 100／0／0%，5，92.55% | 0／0／100%，5，94.13% |
| 通用增益 | 75／0／0%，2.75，69.16% | 100／0／0%，4，90.04% | 100／0／0%，5，97.80% |
| 遮挡感知 | 75／0／0%，3.00，70.87% | 100／0／0%，4，90.04% | 100／0／0%，4，90.47% |
| 任务加权 | 75／0／0%，3.00，69.82% | 100／0／0%，4，90.04% | 0／0／0%，3，90.27% |
| 不确定性约束 | 75／0／0%，3.00，69.82% | 100／0／0%，4，90.04% | 0／0／0%，3，90.27% |

原桥形件继续复现旧两视角失败的 75% 已知率和 36 个临界未知体素。整改后同一时刻的新增目标表面比例为 48.12%，角度交叉支持为 51.08%，因此继续观测。四种主动策略均在第 4 次采集后正确就绪，独立覆盖 90.04%，精确率 100%。开发禁区场景均在第一次观测后明确退出。

新留出中通用与遮挡策略正确就绪。任务加权与不确定性约束在 3 次观测后都返回功能表面证据不足和零候选增益。它们的离线覆盖已经达 90.27%，因此属于保守退出。退出时最近视角仍有 58.07% 新增代表点，角度交叉支持只有 50.56%，剩余视角经既有射线增益策略无合适候选。新场景单件规模和这个停止局限仍需复核。

NumPy 在原桥形件和新留出的 16 个回合，逐策略复现 OctoMap 的视角顺序、终止状态与理由、功能区覆盖和精确率。两后端各自保留地图版本和回放日志。

## 验证和复现

定向 50 项通过。全量 301 项通过、20 项跳过，跳过项涉及 ROS2、供应商 SDK、受限七轴资产和缺失的 P4 历史记录。增量包包含旧版失败日志、四份新策略冻结、原和新 RGB-D、掩码、逐轮评分、检查清单、源码差异以及复算摘要。

在整改提交和原始私有观测目录可用时执行下列命令。若 NumPy 与 OctoMap 都需重放，各自先冻结策略。新留出目录要在冻结后生成。

    P=logs/perception-v1
    PY="$P/venv/bin/python"
    OUT="$(mktemp -d)"
    M=config/perception/spec40-remediation-capture.json
    export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    scripts/perception/octomap/build.sh
    for B in octomap numpy; do
      "$PY" -m scripts.perception.spec40_benchmark freeze "$OUT/holdout-$B.json" --matrix "$M" --backend "$B"
      "$PY" -m scripts.perception.spec40_benchmark freeze "$OUT/regression-$B.json" --backend "$B"
    done
    "$P/venv/bin/mjpython" -m scripts.perception.spec40_capture "$OUT/holdout" --matrix "$M" --split holdout
    for B in octomap numpy; do
      "$PY" -m scripts.perception.spec40_benchmark replay "$OUT/holdout" "$OUT/new-$B" --split holdout \
        --backend "$B" --matrix "$M" --frozen-policy "$OUT/holdout-$B.json"
      "$PY" -m scripts.perception.spec40_benchmark evaluate "$OUT/holdout" "$OUT/new-$B" "$OUT/new-grade-$B.json"
      "$PY" -m scripts.perception.spec40_benchmark replay "$P/spec40/holdout" "$OUT/bridge-$B" --split holdout \
        --backend "$B" --frozen-policy "$OUT/regression-$B.json"
      "$PY" -m scripts.perception.spec40_benchmark evaluate "$P/spec40/holdout" "$OUT/bridge-$B" "$OUT/bridge-grade-$B.json"
    done
    "$PY" -m scripts.perception.spec40_benchmark replay "$P/spec40/development" "$OUT/development" --split development \
      --backend octomap --frozen-policy "$OUT/regression-octomap.json"
    "$PY" -m scripts.perception.spec40_benchmark evaluate "$P/spec40/development" "$OUT/development" "$OUT/development-grade.json"
    "$PY" -m pytest -q tests/test_active_perception.py tests/test_active_evidence.py tests/test_uncertainty.py \
      tests/test_spec40_capture.py tests/test_spec40_remediation_capture.py tests/test_spec40_benchmark.py
    "$PY" -m pytest -vv -ra
