# S1 概念发现与实例来源

[Issue #49](https://github.com/kkbo99/skill/issues/49) 的 S1 诊断沿用 [#44 模型、阈值和原矩阵](https://github.com/kkbo99/skill/issues/44)。本项包含旧产物离线重评与一次新的 SAM 3.1 实际 GPU 推理。定位输入复用冻结的 Molmo3 原始生成产物。结果适用范围为开发诊断。

## 概念框能够返回哪个实例

实验前固定 [十个开发请求及三个条件](../config/perception/sem49-concept-diagnostic.json)。第一组是同一固定视角的完整八个问法，含部件、同义词及负提示，第二组是双杯场景两个视角的同类请求。改变项为 SAM 提示，分别使用文本、仅正例框、文本加正例框。每个框独立使用一份干净的图像状态，框单独推理调用官方几何接口，由固定版本 SAM 自行使用视觉提示。文本加框显式保留中间文本调用及其原生结果。冻结的框条件遇到空定位列表时保留空行。SAM 使用 1008 输入，原生返回门槛 0.25，诊断保留门槛 0.5，组内 Mask 去重 IoU 为 0.8。

| 提示 | 已评分请求 | TP / FP / FN | Precision / Recall / F1 | 匹配 / 全目标平均 IoU | 对文本新增 / 丢失 TP |
|---|---:|---|---|---|---|
| 文本 | 8 / 10 | 8 / 0 / 1 | 1.000 / 0.889 / 0.941 | 0.977 / 0.869 | 基准 |
| 框 | 8 / 10 | 9 / 0 / 0 | 1.000 / 1.000 / 1.000 | 0.966 / 0.966 | 1 / 0 |
| 文本加框 | 8 / 10 | 9 / 0 / 0 | 1.000 / 1.000 / 1.000 | 0.968 / 0.968 | 1 / 0 |

两种带框条件都找回同一盘子。三组各有一个已评分负提示，均无保留误报，配对新增及移除 FP 均为零。十个请求均执行，两个部件请求缺像素真值，分别保留三个未评分记录。三组共 30 个请求条件，28 个执行 SAM，2 个记录无定位框。43 次 SAM 调用得到 57 个原生返回，其中 42 个进入各自条件的最终筛选，32 个保留、8 个合并和 2 个低分。32 包含缺标签请求以及不同实验条件下对同一目标的重复观测。

在框对应的最终调用中，9 张非空原始 Mask 完全落在输入框外。独立评价器用框中占像素最多且无并列的同类标注识别参照实例，8 张与另一只杯子匹配；这 8 条来源均在去重时并入另一调用的代表 Mask。另一张框外返回来自盘子框，与勺子的 IoU 为 0.918，低于 SAM 保留分数门槛。此证据支持将框外同类候选交给概念发现分支，并在指定实例或部件任务中额外核对身份。S1 仅运行概念发现，部件归属、特定指代和真实部署仍需独立证据。两个布局和三个视角共用目标，有限诊断的比率不能作为统一场景或新留出性能判定。

## 历史 FP 的可证分类

对 V2/V4 各 227 行全部记账，在原有 218 行可评分范围内按原 Hungarian 匹配复算，并逐行与原 FP 数核对。每张保留 Mask 可定位到旧文件与原生数组索引。两组最初均已丢失具体调用组映射，记录中的关联状态统一为 `legacy_mapping_unavailable`。

| FP 类别 | V2 | V4 |
|---|---:|---:|
| 与目标有重叠，IoU 低于 0.5 | 99 | 5 |
| 同一已匹配目标的重复返回 | 7 | 0 |
| 与同视图其他有标注类别 IoU 至少 0.5 | 1 | 1 |
| 负提示、无法定位到已标注表面 | 8 | 2 |
| 其余表面待判定 | 43 | 3 |
| 合计 | 158 | 11 |

分类先核对重复目标和可见父物体，再核对其他有标注类别及目标重叠。此次没有 FP 达到已标注父物体的判定条件。缺部件标签的行维持未评分。无法依据这两张旧表确定哪一个历史定位框导致了某一张 FP。

## 复算与使用

GPU 运行使用 #44 固定的 SAM 环境、权重和源码，按协作约定占用同一设备锁，并检查协调 GPU 空闲。以下路径变量指向审查者有权访问的本地 #44 证据及固定 checkpoint。输出目录必须为新目录。模型执行入口只接收 RGB 请求与原始定位产物，评分命令独立读取 GT。

```sh
python -m scripts.perception.sem49_concept \
  --inputs "$SEM44/frozen/inputs/rows.jsonl" --molmo "$SEM44/molmo/results" \
  --checkpoint "$SAM31_CHECKPOINT" --policy config/perception/sem49-concept-diagnostic.json \
  --output "$REVIEW/lineage/run01"
python -m scripts.perception.evaluate_sem49_concept \
  --baseline "$SEM44" --policy config/perception/sem49-concept-diagnostic.json \
  --run "$REVIEW/lineage/run01" --output "$REVIEW/lineage/scores-final.json"
python -m pytest -q tests/test_sem49_concept_lineage.py tests/test_sem44_evaluation.py \
  tests/test_sem44_joint.py tests/test_grounding_evidence.py
```

评审包的 `lineage/run01/report.json` 固定推理脚本、模型、组件来源、载入审计、模型策略和逐请求记录摘要。`rows.jsonl` 保存原始 Molmo 文本、tokens、grounding、解析与完成状态、查询绑定、SAM 输入与每次返回的原生数组引用、筛选原因和合并来源。评分产物另附冻结观测摘要、query index、可评分状态和逐目标配对结果。原始图像、Mask 和模型输出在受控位置复核。

`resolve_concept_mask` 通过外部固定的报告摘要核对代表 Mask、每个合并来源及 RGB/查询绑定。`resolve_legacy_mask` 提供历史文件及索引的暂存重放。两个入口均用于证据解析，正式用途的 profile 与授权由现有信任入口处理。
