# Astra 与 SAM 3.1 实例对应回放

候选比赛配方由 Astra 给出每个可见实例的框，官方 SAM 3.1 在同一 RGB 上以文本和框生成候选。每条查询独立去重，再将全部候选与每个框比较。仅保留具有唯一空间对应且没有竞争框的原分辨率 Mask。没有匹配、多解和竞争分别记录 no_match、ambiguous、contested。proposal ID 与 SAM 局部 ID 不必相等。输出保留原始分数、Mask 像素、原始调用及所有副本的来源。二维结果使用现有 SemanticDetection；部件的三维父实例仍待验证。正式发布与可信 RGB-D 消费属于 #45。

阈值从历史开发观测的预列网格中选择，10 个查询中 8 个有标签，共 9 个目标。三组阈值均得 9/0/0，因此按预列顺序选取框 IoU ≥ 0.25、框内 Mask 比例 ≥ 0.50、归一化中心距 ≤ 0.50。该小样本缺少误检，对拒绝边界的校准有限。[配置](../config/perception/sem53-association.json)

## 同一冻结 C1 的回归

22 个查询，固定与腕部各 11 个，共 24 次目标出现，按 Mask IoU ≥ 0.50 一对一计分。关联阶段只读 RGB 定位和 SAM 制品，封存后评分器独立读取真值。

| 定位提示与路径 | TP / FP / FN | 精确率 | 召回率 | F1 | 匹配 Mask IoU |
|---|---:|---:|---:|---:|---:|
| 原分区 Box + SAM，全部去重候选 E0 | 24 / 9 / 0 | 72.7% | 100% | 84.2% | 0.943 |
| 原分区 Point，首次点击 E1 | 0 / 0 / 24 | — | 0% | 0% | — |
| 原分区 Point，重复点击诊断 | 18 / 6 / 6 | 75% | 75% | 75% | 0.890 |
| 原分区 Box + 空间关联 E2 | 24 / 0 / 0 | 100% | 100% | 100% | 0.943 |
| 通用 Box + 空间关联 E2 | 22 / 3 / 2 | 88% | 91.7% | 89.8% | 0.929 |

比赛定位 18 条 found、4 条 absent；Unknown、Invalid、Timeout 均为 0。原正确 Mask 保留 24，原误检剔除 9，新增误检及漏检均为 0。完整物体 16/0/0，桶盖 8/0/0。盘子、香蕉皮、抹布、垃圾桶各 4/0/0，平均 IoU 分别为 0.860、0.929、0.973、0.974；桶盖 0.962。负查询均为空。固定视角剔除 6 个误检，腕部剔除 3 个。按目标查询计，垃圾桶剔除 6 个，桶盖剔除 3 个。先验使用原始归档分区提示；新相机配置已离线预检，准确率另待验证。[点提示负例](SEM-SPEC-06-E1.md) · [环境提示版本](SEM-SPEC-06-Zones.md)

历史迁移另复算 V2 与 V4 各 227 条归档请求，各有 218 条可评分。V2 原 115/158/79，关联后 43/87/151；V4 原 137/11/57，关联后 136/11/58。逐查询记录包含旧制品缺少映射等拒绝原因。这是替换定位源的回归，不能据此估计 Astra 在新布局的效果。

## 延迟、成本与选型

22 条原分区框请求的 Astra P50/P95 为 6.390/10.173 秒，SAM 为 0.156/0.336 秒，本次 CPU 关联为 0.75/4.14 毫秒。按同一请求逐条加总后 P50/P95 为 6.606/10.500 秒。未测生产端排队、加载及跨服务发布的完整墙钟。17,396 个输入和 3,200 个输出 token，按归档 usage 估算 0.267168 美元，平均每查询 0.012144 美元，实际结算待账单核对。本轮新增调用与费用均为零。缺少生产时延预算，当前仅适用于异步回放评估。

比赛候选默认采用 E2。该场景已满足既定指标，暂缓 E3 全局分配、E4 点框融合和 E5 二次语义复核。旧七例复核没有验证本轮全部候选。通用模式精确率低于 90%，新布局、独立未知实例、在线时延和可信三维接入仍待验证。

## 复算

工作目录为仓库根目录。PLAN、API、SAM 指向同一原始运行的冻结清单、原始响应目录和原生 SAM 目录；HIST 指向 #49 私有 inputs/historical。通用对照使用原无分区 API 和 sam/box-out。OUT 使用未创建的私有输出目录。

```sh
python -m scripts.perception.sem53_associate --plan "$PLAN" --api "$API" --sam "$SAM" \
  --policy config/perception/sem53-association.json --output "$OUT/pred"
python -m scripts.perception.evaluate_sem53_association --historical "$HIST" --sam "$SAM" \
  --e2 "$OUT/pred" --output "$OUT/score"
python -m scripts.perception.sem53_history_association --historical "$HIST" --qwen "$V2_GROUND_JSONL" \
  --policy config/perception/sem53-association.json --output "$OUT/history"
python -m pytest -q tests/test_sem53*.py tests/test_sem49*.py tests/test_evaluate_sem42.py tests/test_sem42_runner.py tests/test_semantic_observation.py
```

pred/rows.jsonl 保存框、候选、配对度量、保留与拒绝原因及各层摘要。score/rows.json 和 summary.json 分别保存逐查询与汇总评分。score 下的 e0/e2 PNG 为同图、同目标的前后对照。私有审查包与 #49 冻结观测配套使用。
