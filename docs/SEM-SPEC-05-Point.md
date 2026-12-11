# Molmo 正点与 SAM 3.1 实例交互

[#49](https://github.com/kkbo99/skill/issues/49) 的 S2 使用 #44 原始的 227 个单图查询。固定版本 Molmo3-4B 的 Point 生成共提出 162 个点，其中 153 个有标签，135 个命中不同的查询内目标，覆盖 194 个查询级目标中的 135 个。9 个点所在的旧杯把查询缺少独立真值。

## 预注册单正点实验

从归档的原始生成序列复核图像索引、坐标、模型 manifest、查询和 RGB 摘要。每个点在同一预测器的新推理状态中使用一个 RGB 帧、本地 obj_id 1、正标签及归一化原图坐标调用一次官方交互模型。全部输出的 ID、分数、原图 Mask 和框保存在 NPZ。仅接纳本地指定 ID 且包含原点的非空 Mask。同类多点分别初始化状态。查询为部件时，二维正点本身无法提供已验证的父实例。

三条预先指定的 smoke 查询覆盖空点、单点和两个独立点。三次交互均完成，官方结果都返回空 ID。全矩阵 153 个有点请求中执行了 162 次调用，全部返回空 ID；74 个空点请求保留在账本。218 个可评分查询中，独立点支路得到 0 TP、0 FP、194 FN。加入 V4 后仍为 137 TP、11 FP、57 FN，四类配对增减都为零。C1 中 V4 漏掉且有正确点的 5 个目标均未被救回。依据预注册门槛，冻结的单点补漏策略停用。

固定版本的官方交互实现中，首次正点转入 tracker 并生成局部对象。结果汇总函数在当前帧还没有缓存项时直接返回空字典，随后写入当帧缓存。独立会话的第一次调用因此可能完成推理却向调用者返回空 ID。原生返回受此路径约束，不能由模型内部状态推断是否分对。[官方固定版本的实现](https://github.com/facebookresearch/sam3/blob/931158ed160467ef343b345a2e7d6a413d61ac45/sam3/model/sam3_multiplex_tracking.py#L1241)

整矩阵 SAM 进程加载权重耗时 14.96 s，峰值分配显存约 5.57 GiB。按 227 个请求含空点行计，SAM 点分支阶段 P50/P95 为 139/190 ms。复用已运行的 V4 并累加两次 Molmo、V4 SAM 与单点分支实测阶段，P50/P95 为 1.45/1.91 s。阶段和不含排队、跨进程传输、几何、复核及重观测。分支另存每行定位与分割调用、生成与视觉 token、像素及原始计时；没有请求超出该离线配置的上限。

## 复算

以下命令使用审查者有权读取的私有输入和独立标签。推理进程只读取冻结 RGB 和模型产物。分配一张空闲 GPU，使用 #44 的 BF16 Multiplex 环境和固定 checkpoint。先以单独的输出目录运行 smoke，再运行全矩阵。预测结果回到独立 CPU 评价器后才读取标签。

```sh
python -m scripts.perception.sem49_point --requests "$FROZEN/inputs/rows.jsonl" \
  --molmo "$MOLMO" --checkpoint "$SAM31" --config config/perception/sem49-point.json \
  --policy config/perception/sem49-policy.json --output "$SMOKE" --smoke
python -m scripts.perception.sem49_point --requests "$FROZEN/inputs/rows.jsonl" \
  --molmo "$MOLMO" --checkpoint "$SAM31" --config config/perception/sem49-point.json \
  --policy config/perception/sem49-policy.json --output "$SINGLE"
python -m scripts.perception.evaluate_sem49_point --frozen "$FROZEN" --flex "$FLEX_KEY" \
  --v4 "$V4" --point "$SINGLE" --config config/perception/sem49-point.json \
  --policy config/perception/sem49-policy.json --output "$SCORES"
python -m scripts.perception.sem49_point_usage --weights "$MOLMO_WEIGHTS" --lock "$MOLMO_LOCK" \
  --molmo "$MOLMO" --v4 "$V4" --point "$SINGLE" --policy config/perception/sem49-policy.json --output "$USAGE"
```

原始单正点推理源对应提交 `226c5b8`。实验产物逐行保留输入、调用、退出原因、局部 ID、原生 Mask 和分数。V4 原有掩码按原顺序优先保留，IoU 至少 0.8 的新增重复项保留来源集合。旧 V4 proposal 与原生返回之间的未知映射继续标记为 `legacy_mapping_unavailable`。

## 在同一会话重复原点的独立诊断

在首次空返回之后，以相同 obj_id 和相同坐标再次调用官方接口，设置 clear_old_points=True。输入、合并顺序和评分门限固定。两个原生返回都进入审查包。可用上面的相同命令，将配置替换为 `config/perception/sem49-point-repeat.json`，使用新的输出目录重跑。

重复点支路单独得到 117 TP、36 FP、77 FN。与 V4 合并得到 142 TP、50 FP、52 FN，新增 5 TP、39 FP，原有 TP 和 FP 均保留。每增加一个正确目标同时引入 7.8 个误检，超过开发门槛 0.25。正确点有助于恢复部分轮廓，仍不足以支持默认发布。
