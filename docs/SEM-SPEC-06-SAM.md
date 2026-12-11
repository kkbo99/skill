# C1 的 Astra → SAM 实测

[#53](https://github.com/kkbo99/skill/issues/53) 使用 #49 已见的单一仿真布局、两个原生 800×500 视角、22 个冻结查询和 24 次可评分目标出现。四条负查询保留在分母内。没有独立新布局或真机验证。相同物体在两个视角和不同措辞中可以多次计分。

## 最终实例 Mask

| 输入与 SAM 入口 | TP / FP / FN | 精确率 | 召回率 | F1 | 匹配 IoU 均值 | 漏检计零目标 IoU |
|---|---:|---:|---:|---:|---:|---:|
| Astra 框 + 文本 | 24 / 9 / 0 | 72.7% | 100% | .842 | .934 | .934 |
| Qwen 框 + 文本（V2） | 18 / 33 / 6 | 35.3% | 75.0% | .480 | .915 | .686 |
| Molmo 原生 Mask 导框 + 文本（V4） | 6 / 1 / 18 | 85.7% | 25.0% | .387 | .916 | .229 |
| Astra 单点 | 0 / 0 / 24 | 未定义 | 0% | 0 | 未定义 | 0 |
| Molmo 单点 | 0 / 0 / 24 | 未定义 | 0% | 0 | 未定义 | 0 |
| Qwen 单点 | 0 / 0 / 24 | 未定义 | 0% | 0 | 未定义 | 0 |
| Astra 同点重复 | 14 / 10 / 10 | 58.3% | 58.3% | .583 | .891 | .520 |
| Molmo 同点重复 | 6 / 5 / 18 | 54.5% | 25.0% | .343 | .825 | .206 |
| Qwen 同点重复 | 7 / 19 / 17 | 26.9% | 29.2% | .280 | .923 | .269 |

使用同一 SAM 3.1 multiplex 官方权重、BF16 和 #49 SAM 接口。原生 Mask 分数门 0.50，同支路降序按 IoU ≥ 0.80 去重，独立目标匹配 IoU ≥ 0.50。框支路每个示例框先提交查询文本，再提交框，评分取末次返回。任一示例都可以触发其他位置的同概念目标。点支路每个点创建独立单帧会话，使用局部 obj_id=1。单击与重复两次同一点分别执行；重复支路在同会话第二次提交时清除旧点，并保留第一次原始输出。仅保留指定对象、包含输入点且过分数门的 Mask。没有跨会话身份，也没有接入 reviewer 或深度门。

Astra 的 25 个框产生 50 次有记录的提示返回；24 次独立单点均未返回本地对象，重复实验的 24 次第二次点击均返回该对象。Qwen 26 个点从原始归档重放，未重新运行 Qwen。Molmo 的原生单击与重复输出按上述同一筛选和合并规则回放。点与框的定位任务和 SAM 返回语义不同，V4 使用 Mask 导框，这些差异限制模型归因。

## 分布与配对

表中为 TP / FP / FN。单点支路没有检出，逐类别与逐视角的全部结果见受控评分总账。

| 分层 | Astra 框 | Astra 同点重复 |
|---|---:|---:|
| 固定位 | 12 / 6 / 0 | 6 / 6 / 6 |
| 腕部位 | 12 / 3 / 0 | 8 / 4 / 4 |
| 盘子 | 4 / 0 / 0 | 4 / 0 / 0 |
| 垃圾桶 | 4 / 6 / 0 | 2 / 3 / 2 |
| 桶盖（部件） | 8 / 3 / 0 | 2 / 5 / 6 |
| 香蕉皮 | 4 / 0 / 0 | 2 / 2 / 2 |
| 抹布 | 4 / 0 / 0 | 4 / 0 / 0 |
| 负提示（烤箱手套、剪刀） | 0 / 0 / 0 | 0 / 0 / 0 |

同查询内，TP 按冻结实例标签配对；FP 允许形状改变，采用原图 Mask IoU ≥ 0.50 的一对一最大基数匹配，并以 IoU 总和打破平局。未配对项计入新增或移除。Astra 框相对 V2 新增 6 TP、丢失 0、增加 0 FP、移除 24 FP，另有 9 FP 空间匹配。相对 V4 新增 18 TP、丢失 0、增加 9 FP、移除 1 FP。Astra 重复点相对 Molmo 新增 8 TP、丢失 0、增加 7 FP、移除 2 FP；相对 Qwen 新增 9 TP、丢失 2、增加 8 FP、移除 17 FP。四个重复点误检的最佳对应为目标部件的父物体。框支路 9 个误检均缺少足够的现有标签来指定其表面身份；其中 6 个与其保留下来的代表 Mask 来源示例框零重叠。独立会话的局部 ID 无法用于判断跨视角同类实物交换。

各 Astra 支路的 22 条上游记录均完成，18 条 found、4 条 absent，unknown、invalid、timeout 均为零。复算同时包含 V0、V3、V5、S3a 与 S3b，S3 仅对旧 V4 候选运行，其保留输出按 yes 计。延期及解析状态见 A3 报告。C1 框召回率达到预注册研究目标，精确率距 90% 仍差 17.3 个百分点。

## 时间和证据

| Astra 路径 | SAM CUDA 同步计时总和 | SAM 同步 P50 / P95 | API 加 SAM 墙钟 P50 / P95 |
|---|---:|---:|---:|
| 单点 | 4.26 s | .138 / .410 s | 6.36 / 34.01 s |
| 同点重复 | 3.65 s | .151 / .302 s | 6.37 / 34.03 s |
| 框 + 文本 | 3.80 s | .149 / .355 s | 6.91 / 34.88 s |

测量使用空闲且加锁的 NVIDIA A800。同步时间包括 CUDA 同步边界内的宿主开销；端到端数字是同请求 API 与 SAM 阶段墙钟之和。点两支路复用同一份 API 响应，每个点先跑单击；冷启动的首次调用会影响总和。SAM 模型单独加载耗时约 15–16 秒，未计入请求时间。未测量在线排队和跨机传输。受控目录保留 110 条支路行、150 份原生 NPZ、27 幅 Astra 失败对照图（左为 GT、右为候选）。源文件与权重、模型加载、输入、调用、原生 Mask 及保留项的摘要随制品保存。


point-out, box-out 的执行器对应提交 `4eaba9661c6a5b76bf5ae1c954073b7b8acf6b07`，`scripts/perception/sem53_sam.py` 的 SHA-256 为 `320c0e613f131425ac33b470558104b52ca70095a9e8af5e942bac3691aa1784`。


qwen-out 的执行器对应提交 `b5819bec2390f7e77f830e8b26c46e01dcd7522c`，`scripts/perception/sem53_sam.py` 的 SHA-256 为 `e3f2470fb4836e33e3d67122bd5dc6514dec2fb31d29f455441ec73f7db74138`。

复算需要 #49 S1–S3 受控包和 #53 的三个 SAM 输出目录。以下 D、SAMOUT、A2SCORE 均指向本地有权访问的目录。

```sh
python -m scripts.perception.evaluate_sem53_sam \
  --historical "$D/inputs/historical" --point-root "$D/raw/S2" --review "$D/scores/S3" \
  --sam "$SAMOUT/point-out" "$SAMOUT/box-out" "$SAMOUT/qwen-out" --output "$A2SCORE"
```

如需重放 GPU，使用同一 SAM 环境，在独占协调锁并确认 GPU 空闲后运行。Astra 读取已冻结的 API 返回，Qwen 读取原始归档；输出路径必须尚未存在。

```sh
run_sam() {
  python -m scripts.perception.sem53_sam --api "$API_ARCHIVE" --plan "$C1_PLAN" \
    --requests "$D/inputs/historical/frozen/inputs/rows.jsonl" \
    --point-config config/perception/sem49-point.json --checkpoint "$SAM_CHECKPOINT" "$@"
}
run_sam --output "$SAMOUT/point-out" --arms point point_repeat
run_sam --output "$SAMOUT/box-out" --arms box
run_sam --output "$SAMOUT/qwen-out" --arms point point_repeat \
  --qwen-ground "$SEM44_ARCHIVE/qwen/ground.jsonl"
```
