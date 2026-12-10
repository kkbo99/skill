# #45 冻结 C1 语义至三维交接

## 审查范围

基于 PR #54 的 b91b7a1 建立堆叠分支。开工核对 main 335763e、PR #51 74da8a2；合入顺序为先审 #54，再重定位本 PR。#51 保持独立。公开内容仅含代码与汇总。模型来源、请求级原始响应及受限采集按摘要索引到 #53/#44 私有父包。

## 生产与消费

sem45_publish 逐条复算原始 Astra Box 回包、SAM 原生返回与空间对应，检查冻结计划、相机采集摘要、逐像素 RGB、提示、模型版本和运行参数。发布 22 个标准 SemanticObservation；原分辨率 Mask、frame binding 与全套 lineage 分别保存在 NPZ 和同名 JSON。采集包含米制 Z、K、T、RGB/深度/相机姿态时间戳。逐图内参及外参摘要由 FrameBinding 保存。校准来源是固定的仿真采集，模型配置中的 revision 和权重散列属于 Meta；Astra 内部权重未知。归档各查询保留一条独立评价，同义查询和未确认父实例的部件均不生成额外物理节点。

两次生产的报告摘要相同：`97280dc5e97050673926448228824ffa62e85629594b190ef1e84ffcf525c15c`。22 条 G0 制品全部完成。独立重跑 #53 评分为 24/0/0、匹配 IoU 0.94312。

候选批准用途仅为冻结 C1 两个原始视角的 plate 主查询、非 Oracle 离线几何只读回放。scope 为 `frozen-c1-offline-plate-observation`。独立操作者通过受控存储交付 receipt，字段为 schema（sem45-offline-operator-1）、scope、report_sha256、approval_reference。外部文件的来源由部署操作者把关，与现有 SEM42 离线信任边界一致。生产器仅写待审报告。测试凭据仅用于演练。归档 G1 测试按 load_trusted_semantic_run → load_artifact → to_instance_masks → SceneGeometry 运行。未取得外部批准前，正式消费数为零。

## 测量与失败

- 两个原始视角为 third_top 和 third_oblique。归档逻辑键为 fixed/wrist，后者是仿真斜视相机。它没有验证腕上安装、手眼标定或真实机器人轨迹。
- 两条 plate 主查询经现有双视角关联形成 plate:1，revision 0。默认 NumPy 过滤后共有 3,855 个可见点，3,318 个有法向。已将版本绑定点云交给原几何验证器；保留原始 UV、深度、点、法向及模拟左右 SDK base 下的派生点云。使用冻结 XML 的静态安装变换，两个 SDK 系回变换最大分量误差均低于 3e-16 米。物理相机协方差未知。
- OctoMap 默认动态证据在 49 个实例体素中记录 48 个 occupied、1 个 conflict。NumPy 和现有 Open3D 后端均得到 conflict。planning_states 在采集时返回空集。冻结分母 22 条中，两条进入几何只读测试、形成一个物体，规划导出为 0/22。当前没有经全部几何和规划门控的刚体正例。桶和桶盖的整体运动模型及部件父实例尚待验证；抹布和香蕉皮属于非刚体候选。
- ReconstructionSession 在无静止证据时按预期拒绝累积两视角。原始模拟时间戳均为 0；以采集时刻作为 replay clock，延后 6.61 秒再次调用得到 map_observation_expired。实际动态场景需要同一时刻的新观测、跟踪和独立状态验证；静态场景仍需独立的静止证据。线上长期时延尚未验收。
- 模型推理时间来自原始请求。两条主查询 Astra 分别为 5.677/7.346 秒，SAM 为 172.9/156.7 毫秒。本轮未调用付费 API。timings.json 记录关联和生产耗时，consumption.json 记录几何、导出及本地回放墙钟。在线端到端未测。
- 固定和斜视盘子原始点的背景混入率分别为 2.64%、10.17%，可见目标覆盖率 97.06%、96.56%。云质心相对同帧目标参考的误差为 0.61、2.19 mm，表面最近距 P95 为 0、16.37 mm；原始法向可用率 88.94%、67.42%。参考法向由同一深度在真值实例像素上独立重建，配对 P95 均低于 0.00001 度；这只能衡量分割导致的差异。独立物理法向和标定误差仍未知。
- 四条抹布及同义查询各自实际预测 Mask 的像素全部对应归档深度渲染的 tabletop。几何消费的对象范围在评分前即已锁定，评分器独立读取 Oracle。逐请求记录包含未验证部件、同义项、负查询和超出批准范围的实例。
- 保留 250 ms 场景时效、占据冲突和双视角身份门控。完整测试集在收集七轴 GPU 测试时缺少私有 URDF；定向及相关回归 153 passed、3 skipped，跳过项缺少原 #36 私有留出包。

## 复现

DATA 指向 #53 原始 sem53 目录，PORTABLE 指向 #44 portable-inputs，SCENE 指向其冻结 Worker C generated/scene.xml。DEXDEMO_OCTOMAP_LIBRARY 指向已构建的本机 OctoMap 1.10 桥接库。使用独立输出目录，以下消费命令需要操作者提供外部 RECEIPT。

```sh
python -m scripts.perception.sem45_publish --data "$DATA" --portable "$PORTABLE" --output "$OUT/pred"
python -m scripts.perception.sem45_consume --pred "$OUT/pred" --portable "$PORTABLE" --receipt "$RECEIPT" --scene_xml "$SCENE" --output "$OUT/replay"
python -m scripts.perception.evaluate_sem45 --pred "$OUT/pred" --portable "$PORTABLE" --replay "$OUT/replay" --output "$OUT/score.json"
export SEM45_TEST_PRED="$OUT/pred" SEM45_TEST_CAPTURE="$PORTABLE/captures/worker_c/observations/worker_c_c1"
python -m pytest -q -rs tests/test_sem45_offline.py tests/test_sem53*.py tests/test_semantic_observation.py tests/test_sem42_runner.py tests/test_scene_geometry.py tests/test_occupancy.py tests/test_octomap_backend.py tests/test_spec36_reconstruction.py
```
