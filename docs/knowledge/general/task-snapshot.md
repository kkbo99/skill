# 任务快照与计划绑定

使用列向量时，点变换为 (p_P=R(q)p_C+t)，其中 (q=(x,y,z,w)) 为单位四元数。代码使用 (u=2q_v\times p_C)，再以 (R(q)p_C=p_C+wu+q_v\times u) 计算，无须矩阵构造。

任务目标以谓词和 SI 阈值描述。转轴和滑轴方向使用局部单位向量；角度量为弧度，距离为米。计划绑定是对排序 JSON 快照的 SHA-256，快照含任务、实例、物理来源、场景和机器人版本及带名称的关节起点。观测时间用于单独校验原请求及当前快照的时效，故时间戳不同的同一状态可以比对。候选轨迹使用已有平滑时间参数化和七轴执行验证。散列用于状态一致性校验，信任与执行授权仍属控制层。

源码为 `dexdemo/core/task_spec.py` 与 `scripts/v04_b1_benchmark.py`。接口迁移见 [ADR](../../architecture/adr/09-task-contract.md)。物理阈值、开手对照、IK 与夹持失败的历史解释见 [B1 阶段报告](../../V0.4_B1.md)。

在安装仿真依赖和既有授权素材的工作树运行：

```sh
python -m pytest -q tests/test_arch_01.py tests/test_v04_b1.py tests/test_v04_b.py tests/test_v04_grasp.py
python -m scripts.v04_grasp_benchmark runs/a_repeat --workers 4
python -m scripts.v04_b1_benchmark runs/arch_repeat --workers 1 --phase-a-report runs/a_repeat/report.json
```

本轮 18 项定向测试通过。额外重跑名义方块 start_1 共 11 个候选与预紧组合，其中 8 个规划失败、2 个动力学失败、1 个成功。开手负对照出现接触力不足及滑移。跨场景、真实模型参数、功能目标约束求解和在线感知仍需各自验收。

[ARCH-01 #18](https://github.com/kkbo99/skill/issues/18)
