# V0.3 工程验收

规范以同目录 V0.3_Architecture_and_Refactoring_Specification.md 为准。各阶段在对应 Git 提交运行 scripts/verify_workspace.sh，带 demo 时另外执行离线脚本。evidence 下保留控制台记录。提交索引用 git log --oneline --reverse 查看。无需连接设备、模型 API 或 GPU。

## P0

见 BASELINE.md 和 evidence/P0.log。冻结 93c15ae，审计 4dce212。74/74，脚本 15 步成功。遗留限制包括三轴点规划、规则接触、类别级放置验证、硬件参数缺失。

## P1

- core/contracts 定义 SkillSpec、SkillRequest、SkillResult、RobotSkill、ValidatedPlan。Registry 提供统一 schema 和校验。Control.call、Unix socket、Skills.run 共用 Runtime。原 CLI、函数调用和 MCP 入口保留。旧动作仍按原 Gateway 与动作等级复核。
- 客户端自动生成 request_id，Python 可用 Client.call(name, args, request_id="...") 保留同一请求身份。operation_id 以可信调用来源为前缀。超时返回 unknown，使用 get_operation_status 查询原 operation_id，禁止重发运动。cancel_operation 对活动操作触发锁存，safe_stop 不等待操作锁。任务开始清空目标和计划，保留载荷及变换，无任务归属的载荷禁止运动。
- 服务传入 log_dir 时使用按模式分开的 SQLite episodes/evidence，独占文件锁避免第二个进程抢占日志。无 log_dir 的嵌入式测试实例使用内存库。预写操作、终态和证据同事务落盘，重启时未结束操作标为 unknown。重复结果只回放 JSON，不重传 JPEG。run 之前的非法参数、查询与急停不创建运动 episode。
- .venv/bin/python -m pytest -q tests/test_runtime.py 最初 5 项失败，详见 P1-red.log。增补 owner 和 without_task 两例时复现第二写者和跨任务提举问题，修复后 7/7。首次全量运行期间补充了这两项，以重新启动的 P1-final.log 为验收依据。
- 限制：调用主体区分本机 agent/operator 角色，未实现多租户身份。世界状态来自反馈与旧视觉证据，不具备跨重启载荷识别能力。CLI 以外的人工直接关节命令仍属原 operator 范围。日志锁不替代硬件互斥和急停。未引入 Hindsight。
- scripts/verify_workspace.sh 首次 79 passed，最终 81 passed in 61.09s，含全部 74 项基线。

## P2

- 原 skills.py 迁至 skills/legacy.py，包入口兼容 Skills、SPECS、Spec、tool_schemas 和 spec_table。acquire_tool/ 中的 skill.py 声明约束并编排受限回调，legacy_mock.py 复用原候选、AABB 规划、重观测和网关，verifier.py 独立检查新帧、双尖端、连续 effort、抬升终点和 Mock 离架标志。只允许已注册的固定工具，禁止传入自定义关节。计划绑定当前操作，执行前复核并单次消费，失败清理。
- 入口示例（先启动 Mock Control，使用同一个 DEXDEMO_SOCKET）：
  ```python
  from dexdemo.control import Client
  result = Client().call("acquire_tool", {"tool_id": "tweezers_01", "required_functions": ["stable_hold"]})
  print(result)
  ```
  python -m dexdemo mcp 的 tools/list 和 worker 使用相同 schema。discover_skills 返回注册及当前资格，旧运动的 executable=null 表示还需逐动作检查。安全门控以执行时检查为准。原脚本仍显式走旧接口。
- .venv/bin/python -m pytest -q tests/test_acquire_skill.py 初始 7 项失败（P2-red.log），另补 real 模式拒绝和 discovery，最终 9 项通过。取消时保守锁存，即使尚在规划也不自动恢复。
- 限制：只验证 legacy_mock 的 stable_hold。姿态改变会影响候选，但 yaw 未驱动腕关节，尖端校正是固定朝向偏移。无动力学、真实 IK、开合功能或独立硬件证据。P2 保留原脚本和已门控细粒度入口。
- scripts/verify_workspace.sh demo，90 passed in 62.64s (0:01:02)，脚本 15 步完成，右侧容器放置验证成功，无锁存。见 evidence/P2.log。

## P3

- 旧 planning.py 原样迁至 planning/mock_backend.py，兼容导入，两份文件 Git 基线对比字节相同。新增 planning/contracts、snapshot、client、validator，以及独立 planning_service/server 和 fake。详见 [HTTP 与双进程复现](PLANNING.md)。docker/requirements.txt 将现有传递依赖 pydantic 2.14.4 显式固定，未升级。Dockerfile 包含服务，Compose 分离 Control journal 卷与 Agent 日志；docker compose --profile real --profile operator --profile agent config -q 退出 0。未重新构建镜像或启动 real profile。
- 首轮 tests/test_protocol.py 因缺模块出现 1 项失败和 5 项 setup error，见 P3-red.log。实现后发现本机沙箱阻止 bind，以及桌面坐标 0 转为 0.0 后场景摘要不一致。获准使用回环端口，先规范化浮点再计算摘要。后续补测拒绝错误手轴数、重算摘要后的位移、场景变化、后端异常、服务端超时及客户端取消。Fake 不产生真实抓取、接触或运动方案。
- 追加安全复核发现崩溃恢复后新请求可能看到空载，已将未决运动的载荷和工具置 unknown 并禁止后续运动。保留旧记录，需要人工核查，未提供自动解锁。实测 Unix socket 客户端超时后通过原 ID 查询到成功结果，无重复运动。已处理客户端断开时回写 BrokenPipeError。首次发现上述两项额外问题时，错误手轴数和重启状态测试均失败，修复后通过。
- .venv/bin/python -m pytest tests/test_runtime.py tests/test_protocol.py -q -s 为 20 passed（P3-focus.log）。独立进程 python -m planning_service.server 与 python -m scripts.probe_planner 返回 candidate、physical_verified=false、arm_steps=0（P3-probe.log）。
- .venv/bin/python -m pytest -q -rs 为 97 passed、1 个模块因宿主机缺 rclpy 跳过（P3-host.log）。scripts/verify_workspace.sh demo 为 103 passed in 64.25s，包含 6 项假 ROS2 和原始全部 74 项，离线 15 次调用完成 battery 至 container_right，1 次抓取，未触发急停，退出 0（P3.log）。
- 真机配置、适配器、SafetyGateway、手部控制和原测试保持原文。当前结果限于源码挂载回归和本地 HTTP Fake。未验证新镜像从零构建、真实 OpenAI 调用、GPU、MuJoCo 或真机。P4 前仍缺实际机器人及工具模型、关节映射与标定、硬件安全资料、GPU 环境和上游许可核验。不得从 Mock 推断这些数据。
