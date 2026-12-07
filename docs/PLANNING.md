# Fake Planning Service v1

在仓库根目录使用已安装 requirements-dev.txt 的环境。以下两个进程只使用回环网络。探针自行实例化未授权的 Mock，不连接外部 Control。

```bash
export PLANNING_TOKEN="$(.venv/bin/python -c 'import secrets; print(secrets.token_hex(32))')"
.venv/bin/python -m planning_service.server &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
# 等待服务就绪，使用认证的 GET /ready
.venv/bin/python - <<'PY'
import os, time
from dexdemo.planning.client import Client
c = Client(("127.0.0.1", 8765), os.environ["PLANNING_TOKEN"])
for _ in range(100):
    try:
        print(c.get("/ready"))
        break
    except ConnectionError:
        time.sleep(.05)
else:
    raise SystemExit("planner unavailable")
PY
.venv/bin/python -m scripts.probe_planner
kill "$pid"
wait "$pid" || true
trap - EXIT
unset PLANNING_TOKEN
```

所有请求使用 Authorization Bearer，HTTP 仅限 127.0.0.1:8765。严禁把这个开发服务暴露到公网。无 GPU、真实模型、授权卷或 ROS 节点。共享模型在 dexdemo/planning/contracts.py，调用 GraspRequest.model_json_schema() 和 GraspPlan.model_json_schema() 可导出 JSON Schema，跨字段校验仍须运行 Python 验证器。

| HTTP | 行为 |
|---|---|
| GET /health | 存活 |
| GET /ready、GET /v1/capabilities | 后端 fake，gpu 与 physical_ready 均为 false，无已加载模型哈希 |
| POST /v1/grasp/jobs | JSON GraspRequest，首次 202，重复 200，冲突 409，非法 422 |
| GET /v1/jobs/{job_id} | queued、running、succeeded、failed、cancelled |
| POST /v1/jobs/{job_id}/cancel | 只取消求解，终态不会被迟到结果覆盖 |
| GET /v1/plans/{plan_id} | 返回不可变候选 JSON，未知 ID 为 404 |

默认仅支持 legacy_gantry 三轴与六轴 Mock 手、已知 tweezers_01。请求包含模型和配置摘要、校准、映射、起点、场景盒、时间戳、xyzw、预算与种子。binding 内嵌原请求。短样本轨迹直接随候选传输，artifact_hash 是按键排序的紧凑 JSON actions 的 SHA-256。无图片、任意路径或外部下载。2 个求解线程，最多 16 个待处理或运行中任务，请求体上限 128 KiB。内存最多保留 512 个任务，容量满返回 429，重启会清空 job 及去重记录。Control 操作日志独立持久化。

Fake 返回起点静止样本，仅用于验证协议。六个阶段均标注 no_grasp_solver，未解算的腕姿、T_object_hand 和其他轨迹为 null，无接触证据。succeeded 仅说明完成协议任务。validator.validate 核验摘要、版本、控制端单调时钟、观测时间、最新快照及逐阶段零位移策略，返回值始终是 candidate。即使对位移重新计算哈希仍会拒绝。没有从该服务到 Gateway 的执行转换。真实求解、远程部署、TLS、持久任务、外部资产存储和全身动力学复核超出本轮范围。
