# Worker C 双相机端到端回放

[#46 复审](https://github.com/kkbo99/skill/issues/46)。输入是同一个统一生活场景状态的两个第三人称相机画面，均为 1280 × 720。相机名为 third_top 与 third_oblique。重放时钟取单一导出时刻 0。现有双视角接口的两个槽位在本实验中均接第三人称相机。没有腕部运动或第二个时间点。

Worker C 的 RGB、毫米深度、相机内外参进入导入器。覆盖率、对象列表、模拟器部件、坐标、分割渲染留在独立评价侧。导入器对六位小数外参做最近旋转投影。误差传播采用已知数字导出精度，一像素和一毫米量化间隔的方差均取间隔平方除以 12，旋转取保守舍入协方差。此模型适用于固定仿真相机。

A800 上用实际 Meta SAM 3.1 Multiplex 权重分别运行两组四个文本提示。第一次采用餐具词汇，第二次在看到第一组身份歧义后增加家庭物品词汇。两次均在各次推理前冻结提示和 SEM42 现行阈值。共 16 个相机提示组合，只有一个场景。第二组及勺面局部探针属于探索性补测。每组完整保存原始提案、舍弃原因、相机绑定及打分文件。此处没有新留出集准确率。

从已关联的 SAM 实例表面产生区域。局部平面以距离表面坐标中位数最近的实测点为中心，各轴取 ±25 mm。圆环使用已测表面高度的上 12%，圆柱使用中央 20–80% 高度带，长轴使用整段可见表面，后三种区域由实测极值点加 3 mm 余量确定。范围和法向用于本次静态评估的接触区域假设。该入口没有连接控制端，没有生成机器人动作。

| 观察或任务 | 冻结结果 |
| --- | --- |
| 碗口几何 | 双视角绑定一条碗轨迹，顶视还有一枚未确认的同类掩码。保留 ROI 和 ambiguous_task_target，未发布圆模型 |
| 勺轴 | 双视角同一轨迹，独立 OctoMap 占据、重建与三倍标准差门控通过。109 个区域点有 18 个线内点，返回 unknown |
| 另查勺子局部面 | 61 个点中有 52 个面内点，RMS 0.730 mm；仅 visible_origin 与 unoriented_normal 消费为 ready_for_planning。整物中心及旋转返回 insufficient_evidence |
| 其他请求 | 盘、杯、牛奶盒、瓶、布和盒没有获准的双视角目标轨迹。单视角与阈值拒绝均在原始记录中 |

原 30 mm 栅格未覆盖勺身薄区域的体素中心，规划评估返回 task_region_grid_budget。复算将占据分辨率改为 20 mm，保留全部传感器输入并重新构建地图。公开结果仅描述 L3 到只读规划判定，Worker A 的实际应用签收、机器人基座变换、轨迹、接触或抓取成功率均待验证。[Worker A 协调记录](https://github.com/kkbo99/skill/issues/37#issuecomment-7558993512)

独立评价在 MuJoCo 3.3.7 重渲染对应场景。两幅重渲染深度逐像素等于采集深度，RGB 最大通道差为 1。顶视和斜视的碗掩码 IoU 分别为 0.977 和 0.961，勺子分别为 0.896 和 0.867。碗口 ROI 内两幅图分别有 996/996 和 328/328 个预测像素属于碗。勺子局部面 ROI 内分别为 485/523 和 176/195。分母为落在区域内的预测掩码像素。这些比值衡量实例归属。面方向、勺柄功能部位命中率和物理执行结果均无独立真值测量。

## 私有包复算

下列命令的 E 指向归档的 integration 目录。OCTOMAP_LIB 指向已构建的原生 CPU 桥。复算使用全新输出文件名。输入包含 OBS 与 SAM 结果，评分单独读取冻结的模拟器掩码。Worker C 的场景 XML 与第三方网格无需随包分发。

```sh
python -m scripts.perception.pose46_semantic_integration replay "$E/bundle" "$E/predictions" tableware-replay.json --octomap-library "$OCTOMAP_LIB"
python -m scripts.perception.pose46_semantic_integration replay "$E/bundle-objects" "$E/predictions-objects" objects-replay.json --octomap-library "$OCTOMAP_LIB"
python -m scripts.perception.pose46_semantic_grade score "$E/grading-oracle.npz" "$E/worker-c" "$E/predictions" "$E/predictions-objects" "$E/tableware-audit.json" "$E/objects-audit.json" grade-replay.json --oracle-sha256 284658f3e67514d793a387cd1d24717e6299b94f1ce2a9b72e767fb475cb7495
```

重跑推理时先对 Worker C 原导出执行 prepare，使用对应词汇，再运行原 SEM42 预测器。每个包中的 manifest.json、frozen-policy.json 及 calibration.json 的 SHA-256 分别绑定查询、策略和标定。输出索引核验两个相机、场景、预测工件与 SAM 权重。评分核验结果归属的运行报告、掩码工件、原始相机 PNG 与标定、独立掩码文件。替换相机掩码或报告将拒绝评分。

重复回放的餐具组结果逐字节相同。家庭物品组的两条局部 ICP 均方根误差末位浮点差异最多为 1.1×10⁻¹⁷ m，两个内容摘要随之更新。拟合量、内点、决策与原因均相同。对归档结果使用独立掩码重复评分，两个评分 JSON 逐字节一致。
