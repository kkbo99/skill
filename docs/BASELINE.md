# P0 · V0.2 基线审计

2026-12-07，工作目录 main 最初无 HEAD，git status --porcelain -uall 共 70 项未跟踪。排除 .DS_Store 后原样冻结 69 个文件，提交 93c15aefc1c58dcd2339e47810389da42c6415d2。忽略的 .venv、dist、日志与缓存未入库。见 evidence/V02.sha256（在原提交目录运行 shasum -a 256 -c 清单即可验证）。规范原件 SHA-256 为 9227604a96f7c54b77a444a9d3f8e71d1f4b2fddbf42e707a9c9454a5643b98a。规范所引 25 节文本不在仓库，无法对该文本做逐字比对。

## 实际库存和风险

- 25 个应用 Python 文件、11 个测试 Python 文件均经 AST 解析。CLI 包含 serve/run/mock-demo/check-api/check-ros2/operator/mcp。真实 manifest 指向 plugin.py，WorkerProtocol 使用 hello/ready/submit/interrupt，runner 用 SQLiteStore、StdioTransport 与 Control verdict。worker 从 tool_schemas 构造白名单。MCP stdio 仅 Mock，operator 以 TTY 人工确认标定与分级授权。跨进程 operator/agent 尚无完整所有权仲裁。
- 旧 Skills 的 16 个公开入口含 safe_stop。正常脚本路径为 15 步。begin_task 清除了 holding、tip_offset，Client 超时返回 aborted，旧锁仅覆盖 Control，调用没有持久身份。verify_placement 按类别和容器验收，未绑定初始实例。P1 处理前三项，实例验收留 P8。
- 实际 8 个 YAML 均可解析，Config 加载 robot/controllers/poses/perception，digest 覆盖四个文件。Mock 三平移轴、六手轴，effort 代理接触，彩色标记与射线平面交点，yaw 为元数据，TCP 与 true_tip 有偏差。规划仅点和附件盒连续扫掠，MoveIt 未实现完整场景。手部插值与 Gateway 保留授权、限位、反馈、滑落监测和停止锁存。
- real 仅手 DOF=6，驱动端点、独立轴、反馈、关节限位、握姿和相机标定未齐，verified_skills 为空。旧模板中的尺寸和阈值未实测。ROS2 用 JointState、TF、轨迹 action 和 Cartesian Path，进程内 watchdog 无法覆盖崩溃。未连接设备。
- Dockerfile 基于 ROS Jazzy，Compose 将授权卷与 Agent 隔离，但共用日志目录。8 个 shell 脚本中 run_tests.sh 仅测镜像内代码，本次改用只读源码挂载。依赖见 evidence/local.freeze 与 docker.txt，宿主 Python 3.11 的六个顶层 pin 均匹配。镜像 arm64 Python 3.12.3，系统 numpy 1.26.4、PyYAML 6.0.1，venv 与系统 pytest 共存。未升级依赖，未从零重建镜像。
- 单测覆盖感知、维度、规划、手与安全、取镊、搬运和异常。OpenRUA 集成用本地 scripted endpoint。假 ROS2 有六例，含授权、陈旧反馈、急停、只读诊断和 real 运动拒绝。未验证真实模型、动力学或真机。

## 复现

从本阶段提交运行 scripts/verify_workspace.sh demo，等价于本次 docker run --rm --network none --cap-drop ALL，挂载 dexdemo、tests、config 到 /app 对应目录（ro），关闭 pytest 插件自动加载，执行 python -m pytest -q -p no:cacheprovider && python -m dexdemo mock-demo --scripted。完整标准输出及错误流见 evidence/P0.log。
实测 74 passed in 61.64s，无跳过。脚本 15 次调用、1 次抓取，battery 到 container_right，safety_stop=null，退出 0。
