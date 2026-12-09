# PER-01A SAM 3.1 实验

[Issue #19](https://github.com/kkbo99/skill/issues/19) · [双 RGB-D 基础设施](PER-01A.md)

## 权重与许可

用户提供了本地 sam3.1_multiplex.pt。文件大小为 3,502,755,717 字节，PyTorch ZIP 含 1,629 个记录，逐记录 CRC 无错误。SHA-256 为 0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6。由该 SHA-256、文件大小及标准 Git LFS 指针生成 Git blob ID 88589b6b0bee708b57010d3ed6f413476e4be255，与发布方文件元数据一致。安全加载检查得到 1,623 个张量键，detector 1,166、tracker 457。适用 Meta SAM License。只从显式本地路径加载，实验启动前校验文件大小和 SHA-256。 [Meta 权重发布](https://huggingface.co/facebook/sam3.1/tree/daa63191845a41281374e725f4c9e51c7a824460) · [Meta 许可](https://github.com/facebookresearch/sam3/blob/931158ed160467ef343b345a2e7d6a413d61ac45/LICENSE)

## 接口核对和加载策略

- Meta 固定提交 931158ed160467ef343b345a2e7d6a413d61ac45。单帧用 Multiplex 模型里的 detector 和 Meta Sam3Processor，跟踪用 Meta Multiplex 会话。组装完整模型后检查全部参数再严格加载。上游在组装前对裸 tracker 的预加载被明确跳过，因为本 checkpoint 是完整模型，先验键经完整模型加载和审计。保持离线且关闭 FA3，使用 checkpoint 自带的复数旋转编码。不调用原版 SAM 3 builder。 [官方代码](https://github.com/facebookresearch/sam3/blob/931158ed160467ef343b345a2e7d6a413d61ac45/sam3/model_builder.py)
- Ultralytics 8.4.231，AGPL-3.0，CLIP tokenizer 固定到 7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40。常规加载匹配 1,110 个键，有 8 个缺失、56 个额外、0 个形状冲突，被实验入口拒绝。显式文本图像投影移除上游会裁去的最高层，逐个验证 32 个重新生成的 RoPE buffer 与 checkpoint 相同，并记录排除的视频传播颈与点提示投影参数。投影模型 1,110 个参数严格匹配，剩余差异为零。该路径只用于文本提示图像实验。 [Ultralytics SAM 图像接口](https://docs.ultralytics.com/models/sam-3)

## 真实 CPU 图像结果

在 6 幅 MuJoCo 图片上运行 13 个文本提示，共 12 个提示可用 Oracle 评分。IoU ≥ 0.5 下，9 个真阳性、0 个误检、2 个漏检，precision 1.00，recall 0.818。匹配实例平均 mask IoU 0.968，平均 1 像素容差边界 F 1.000。带盖桶与桶盖各漏检一次。香蕉和订书机均返回零实例。杯把定位可见，缺少部件级真值。两个同类杯的 IoU 为 0.987、0.989，遮挡杯 0.947，128 × 96 勺 0.918。

本机 4 CPU 线程，加载 18.10 s，13 次提示 P50 10.73 s、P95 17.87 s。图像特征编码另计。加载键审计、逐提示原图、掩码、边界框、帧内 ID、报告与离线真值分数都在 logs/perception-v1/sam31-ultra-cpu-projected/。证据索引为 logs/perception-v1/evidence/sam31-ultra-cpu.sha256。

## 可复现入口和边界

实验从 RGB 原图预测。评估进程另外读取绑定到相同 RGB-D 文件 SHA-256 的 Oracle 掩码。杯把在扫描中没有独立部件标签，保留可视结果，IoU 留空。18 帧跟踪素材由双杯场景的预设腕部相机位移生成，对象未主动运动。 [实验配置](../config/perception/sam31-v1.json) · [跟踪场景](../config/perception/sam31-track-v1.json)

    B=logs/perception-v1
    PY="$B/venv/bin/python"
    "$B/venv/bin/mjpython" -m scripts.perception.capture "$B/sam31-sweep" --matrix config/perception/sam31-track-v1.json --cache "$B/assets" --prepared "$B/prepared" --oracle
    "$PY" -m scripts.perception.sam31_experiment config/perception/sam31-v1.json "$B/run-03/observations" "$B/sam31-inputs" --tracking-inputs "$B/sam31-sweep/observations" --export
    EXP="$B/sam31-bootstrap/cpu-env/bin/python"
    "$EXP" -m scripts.perception.sam31_experiment config/perception/sam31-v1.json "$B/sam31-inputs" "$B/sam31-ultra-cpu-repro" --backend ultralytics --project-ultralytics-text --checkpoint "$HOME/Downloads/sam3.1_multiplex.pt"
    "$PY" -m scripts.perception.evaluate_sam31 config/perception/sam31-v1.json "$B/sam31-ultra-cpu-repro" "$B/run-03" "$B/sam31-ultra-cpu-repro/metrics.json"

GPU 实验要求只暴露协调后的单张卡，提供 --device cuda 和 --max-memory-gib。Meta 跟踪用 --backend meta --mode tracking。图片、叠加掩码与框、原始数组、实例 ID、分数、计时、预检和失败日志均保存在 Git 忽略的 logs/perception-v1/ 目录。单图 ID 是帧内索引。跨帧 ID 只由真实跟踪结果给出。跟踪阈值同时用于结果保存时的分数过滤，未宣称改变官方跟踪状态。

更换服务器期间，原节点传输被中止。Mac 原生 Meta 预检在 Triton 导入处失败，该尝试没有加载模型。A100 显存、完整 Meta 模型加载、真实跟踪及 L3/ARCH-01 接线仍待完成。
