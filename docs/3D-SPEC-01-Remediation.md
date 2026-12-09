# 3D-SPEC-01 独立审查整改

关联 [#35](https://github.com/kkbo99/skill/issues/35)。审查基线为 ebc3ea9。原报告及盘子漏配、80 条 ICP 诊断和四组 TSDF 证据冻结保存。[原报告](3D-SPEC-01.md)

## BUG-01 双后端米制支持

RGBDFrame 继续接收浮点米制深度和上游像素有效标记。NumPy/SciPy 和可选 Open3D 共享同一入口。它检查相机时间和掩码，保留相机有效、掩码内且在闭区间内的样本。默认区间是 0.04–3 m。完全量程外的有效输入记录 outside_metric_depth。没有有效样本或混合输入可见支持不足，沿用 insufficient_depth。空间滤波的 isolated_depth 仍单独记录。

SceneGeometry.depth_ranges 接受相机 ID 到 DepthRange 的映射。回放 CLI 的 --depth-ranges 可读取以下格式的 JSON，图记录各相机的生效区间。实际部署区间应从相机标定取得。

    {"fixed": {"min_m": 0.04, "max_m": 3.0}, "wrist": {"min_m": 0.06, "max_m": 1.2}}

已声明毫米的输入由采集边界转换一次。几何模块按米使用，量程可拒绝明显的漏转换和重复转换。数值落在相机量程内时，仅凭深度无法推断单位错误。这个策略也无法保证经滤波保留的表面适合操作。

## BUG-02 ARCH-01 兼容旁表

ObjectState.geometry_version 继续使用现有字符串字段。新旁表声明 visible-geometry-2。摘要包含基准帧、时钟、场景版本、观测时刻、掩码深度有效比例，以及全量可见点 XYZ、对应法向和像素 UV、任务融合点。数组形状一并纳入摘要，点与法向按小端 float64、像素按小端 int64 编码，未支持法向的 NaN 归一化。空任务点独立编码。陈旧或不可见的状态清空任务点时，其旁表据此更新摘要。现有候选门控继续排除这些状态和 Oracle 夹具。

验证者从受信场景记录取得版本，使用随附点云重算。它覆盖派生几何，原始 RGB-D、相机标定、掩码和文件来源由各自的文件清单和原观测绑定校验。此处的摘要是完整性检查，无签名或来源认证能力。历史旁表缺少 UV 等数据，按原提交和历史清单核验，原摘要无迁移。新版本的格式供 ARCH-01 与 Worker A 审阅，公共任务、控制接口与运动权限沿用现行实现。

## CPU 回归及复现

    PY=logs/perception-v1/venv/bin/python
    export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    "$PY" -m pytest -vv -ra tests/test_scene_geometry.py tests/test_open3d_geometry.py tests/test_perception_v1.py tests/test_arch_01.py
    "$PY" -m pytest -vv -ra

14×30 配对回归覆盖 0.6 m、600 mm 正确转换、直接把 600 当米、重复转换为 0.0006 m、超量程、混合无效值及相机差异配置。证据回归逐项改动可见点、法向、像素、任务点和时间戳。Open3D 空间滤波输出点数曾有波动，测试在投影层比较精确像素支持，在场景层检查融合、拒绝及保留点的深度。

原数据只读回放的输出写入新目录。双后端各正确关联 80 项、错配 0、漏配 1、身份切换 0。盘子双向重叠为 0%，18 mm 关联门限沿用原值。四组盒面 TSDF 的点数及 P95 与原报告一致。冻结勺头缺深度样例仍保留 1 个 TSDF 点、60.37% 覆盖，作为操作证据不足的负例。10 mm TSDF 保留诊断用途，多分辨率与任务充分性归 3D-SPEC-02。
