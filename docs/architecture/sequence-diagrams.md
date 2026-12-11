# 调用时序和状态机

## 实际 · OpenRUA 到 Mock Control

Source commit: `b636cac4bb7604b16ee81a9b396b8abd6793375a`

```mermaid
sequenceDiagram
    actor U as 用户
    participant A as OpenRUA runner
    participant W as worker.Brain
    participant L as Responses API
    participant C as Control / Runtime
    participant G as SafetyGateway / Mock
    U->>A: CLI 任务
    A->>C: 只读 _mode
    loop 每一轮任务
    A->>C: _begin_task 绑定目标与新 task_id
    A->>W: stdio submit
    W->>L: 请求 + Registry schemas
    L-->>W: function_call
    W->>C: Unix socket op / args / request_id
    C->>C: 参数检查、去重、分派
    C->>G: 经门控执行经授权动作
    G-->>C: 反馈、观测或拒绝
    C-->>W: 结构化结果
    W->>L: function_call_output
    W-->>A: stdio 事件
    A->>C: Unix socket _verdict
    C-->>A: task_id / evidence_ids / placement / safety_stop
    end
```

## 实际 · 独立 Fake Planning 探针

Source commit: `b636cac4bb7604b16ee81a9b396b8abd6793375a`

```mermaid
sequenceDiagram
    participant P as probe / Control snapshot
    participant S as HTTP Server
    participant F as FakeBackend
    participant V as validator.validate
    P->>P: 读取未授权 Mock 快照
    P->>S: 授权 POST grasp jobs
    S-->>P: job_id
    S->>F: 求解线程生成零移动候选
    P->>S: GET job / GET plan
    S-->>P: GraspPlan
    P->>V: candidate 和当前快照
    V-->>P: candidate 或拒绝
```

## 实际 · B1 仿真链

Source commit: `b636cac4bb7604b16ee81a9b396b8abd6793375a`

```mermaid
sequenceDiagram
    participant B as B1 benchmark
    participant A as A 抓取报告
    participant T as TaskSpec / PlanRequest
    participant P as ArmGraspScene / ArmIK
    participant M as MuJoCo
    participant E as 审计文件
    B->>A: 读取已排序候选
    B->>T: 绑定任务、场景及关节初态
    T->>P: 校验快照并传入候选
    P->>M: IK 和碰撞查询
    P-->>T: 分段计划或拒绝
    T-->>B: PlanResult
    opt 可执行且快照仍匹配
        B->>M: 7 臂驱动 + 6 手驱动积分
        M-->>B: qpos、接触和控制轨迹
    end
    B->>E: 所有计划、拒绝及执行证据
```

## 实际 · Runtime 操作的常规路径

Source commit: `b636cac4bb7604b16ee81a9b396b8abd6793375a`

```mermaid
stateDiagram-v2
    [*] --> Intake
    Intake --> Rejected: 参数无效或另一个操作运行中
    Intake --> Replayed: 已保存同一操作
    Intake --> Reserved: reserve Episode
    Reserved --> Planning: 插件
    Reserved --> Executing: legacy
    Planning --> Validating
    Validating --> Executing
    Executing --> Verifying: 插件
    Executing --> Finished: legacy
    Verifying --> Finished: 保存结果
    Executing --> Cancelled: 活跃操作收到取消
    Executing --> Unfinalized: 运动异常触发安全停止
    Unfinalized --> Unknown: Control 重启发现未完成操作
    Finished --> [*]
    Rejected --> [*]
    Replayed --> [*]
    Cancelled --> [*]
    Unknown --> [*]
```

状态图概括主路径。取消也可在规划或验证过程中请求；完成前由 Runtime 合并取消状态。异常沿 IPC 返回拒绝，操作日志中的未完成操作在重启时标为 unknown。相关实现见 [OperationStore](../../dexdemo/core/operation_store.py) 与 [Runtime](../../dexdemo/core/runtime.py)。
