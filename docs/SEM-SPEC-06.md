# SEM-SPEC-06 · Astra 单帧语义对照

在同一个 C1 桌面布局的两张 800×500 仿真 RGB 上，分别进行 22 次逐查询点定位、22 次逐查询框定位，以及 7 次冻结候选复核。两个定位请求各自建立局部 ID；跨请求、跨视角身份均需单独验证。GT 在独立评分阶段进入。C1 的 24 个目标出现次数含同义提示及不同视角；本次结果适用于已知场景回归。[Issue #53](https://github.com/kkbo99/skill/issues/53)

生产侧仅接收批准的原图、冻结查询、尺寸，复核侧使用已有的 S3a 图像和原提示。图像经文件摘要检查后以内嵌 PNG 发送。API 配置为 gpt-6.2-astra、Responses API、medium reasoning、high detail、标准计价、严格 JSON Schema、每次最多 2048 输出 tokens、90 秒超时、零重试。首批启动前固定 51 个请求和两种坐标域。复核使用相同可见性问题；Astra 的结构化约束和 Qwen 的本地解码实现不同。[模型与计价](https://developers.openai.com/api/docs/models/gpt-6.2-astra)

| API 路径 | 完成 / 请求 | 输入 / 输出 tokens | 其中推理 tokens | P50 / P95 秒 | 估算美元 |
|---|---:|---:|---:|---:|---:|
| Point | 22 / 22 | 15,174 / 4,236 | 1,982 | 6.29 / 33.86 | 0.290832 |
| Box | 22 / 22 | 15,306 / 4,866 | 2,426 | 6.76 / 34.60 | 0.317088 |
| Review | 7 / 7 | 4,718 / 467 | 172 | 4.06 / 9.56 | 0.056424 |
| 合成图冒烟 | 1 / 1 | 53 / 12 | 0 | 7.61 / 7.61 | 0.000904 |

累计估算 0.665248 美元，上限 50 美元。SDK 版本为 2.53.0；服务器响应中的模型为 gpt-6.2-astra。耗时包含客户端等待 HTTP 响应，费用用返回的 usage 重算，推理 tokens 已含在输出 tokens 内。账单以供应商结算为准。

## 复现

从 PR #52 的基线及其受控 S1–S3 包开始，D 为展开的包，OUT 为新的私有目录。已归档的调用直接进入评分即可。再次发出 --live 请求需要相应的预算与图像授权。省略 --live 只验证请求和输入绑定。

```sh
mkdir -p "$OUT"
B="$D/inputs/historical/frozen/inputs"
R="$D/raw/S3/presentations"
python -m scripts.perception.sem53_freeze "$B/batch.json" "$R/requests.jsonl" "$OUT/c1-plan.json"
python -m scripts.perception.sem53_astra --plan "$OUT/c1-plan.json" --images "$B/images" \
  --presentations "$R" --output "$OUT/api" --key-file "$PRIVATE_KEY_FILE" --live
python -m scripts.perception.sem53_workbench "$OUT/c1-plan.json" "$B/images" "$OUT/api" "$OUT/viewer"
python -m scripts.perception.sem53_usage "$OUT/c1-plan.json" "$OUT/api" "$SMOKE_RECEIPT" "$OUT/usage.json"
```

受控移交保留全部请求的本地索引、图像摘要、原始响应和模型提出的可见依据。旧 #44 原压缩档本次未取得，继承依据为已展开的受限制品及 #49 S1–S3 回放材料。保持原布片深度归属负例，正式语义三维消费由 #45 处理。

## 判定与交接

| C1 路径 | TP / FP / FN | Precision | Recall | 观测单位 |
|---|---:|---:|---:|---|
| Astra 直接点定位 | 20 / 4 / 4 | 83.3% | 83.3% | 点落在可见实例的独立标注内 |
| Astra 直接框定位 | 22 / 3 / 2 | 88.0% | 91.7% | 框与标注框 IoU ≥ 0.50 |
| Astra 框 → SAM 文本加框 | 24 / 9 / 0 | 72.7% | 100% | 原图实例 Mask IoU ≥ 0.50 |
| Qwen 框 → 同一 SAM 支路（V2） | 18 / 33 / 6 | 35.3% | 75.0% | 同上 |
| Molmo 原生 Mask 导出框 → 同一 SAM 支路（V4） | 6 / 1 / 18 | 85.7% | 25.0% | 同上 |

Astra 框使 SAM 找回 V4 漏掉的 18 个目标出现次数。盘子、香蕉皮、抹布各有 4 次正确 Mask 且无误检。垃圾桶出现 6 次误检，桶盖出现 3 次误检；概念框可以激活其他相似区域。所有已匹配 Mask 的平均 IoU 为 0.934。最终精确率低于预注册的 90% 门槛，单一布局无法给出新环境的泛化结论。

Astra 在七个旧候选上保留 6/6 个正确 Mask，拒绝唯一误检；同展示的 Qwen S3a 保留 3/6 个正确 Mask 并接受了误检。A3 使用 V4 冻结候选，其结果不能直接推算为 Astra 框支路上 9 个新误检的排除率。

现阶段保留 Astra 作为研究用定位器及按需复核候选。原型中同请求 Box API 加 SAM 实测阶段耗时之和 P50 为 6.91 秒，P95 为 34.88 秒；异步离线运行的阶段和未计入跨机排队、原始数据归档和传输。A4 扩大样本与生产接入留待审查。冻结的 #49 S4 和独立盲测继续按原安排实施。

逐查询点和框、整体与部件、两视角及复核对照详见[独立评分报告](SEM-SPEC-06-Evaluation.md)。固定视角的垃圾桶短提示使模型选中了三块彩色长方体；这张图同时漏掉两个真实桶。复核侧的唯一误检是以盘子为目标时提交的深碗。

官方分割的逐支路成本、重复点诊断及原生输出复现见 [SAM 对照报告](SEM-SPEC-06-SAM.md)。
