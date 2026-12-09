# INF-01 用户级 Linux GPU 仿真环境

关联 [INF-01 #2](https://github.com/kkbo99/skill/issues/2)。本环境用于离线规划与渲染验证。机器人执行授权和生产部署沿用各自审批流程。

## 版本与隔离

| 组件 | 实际版本 |
| --- | --- |
| 平台 | Linux x86_64，NVIDIA A100，计算能力 8.0 |
| 宿主驱动（只读核对） | 590.48.01 |
| 用户级 Python 和 CUDA 编译器 | Python 3.12.15，CUDA Toolkit/nvcc 12.8.93 |
| PyTorch | 2.9.1+cu128，目标 A100 上实际执行 |
| 仿真和编码 | MuJoCo 3.3.7、Mesa 25.0.5、FFmpeg 6.1.2 |
| cuRobo 源码 | v0.7.8，`d64c4b005459db10c5dd867d8b30a87d5bda9bdb` |

Conda 将 Python、CUDA 开发库、Mesa 和 FFmpeg 安装到独立 prefix。先以 dry-run 解析并记录每个包的构建号、来源和 SHA-256，再用显式清单安装。pip 依赖在独立目录准备 Linux cp312 wheelhouse，并从带 SHA-256 的锁文件离线安装。PyTorch 及运行时依赖从已验证的同机 cp312 安装逐文件核对 wheel RECORD 并复制到独立 prefix。运行和编译均使用该 prefix，构建、缓存和日志也位于该用户目录。

cuRobo 编译使用相同 CUDA 12.8 工具链、驱动与 A100 目标架构。构建前验证源码 commit 和归档 SHA-256。只从隔离环境读取 Torch 头文件和库。宿主驱动、系统包、系统目录及权限保持原样。

## 验收

- `nvcc` 编译并在 A100 上执行 CUDA 测试内核，结果为 41。PyTorch 的 CUDA 张量运算结果也为 41。
- MuJoCo 从受重力影响的被动物体渲染了 24 帧，OSMesa 软件后端为 Mesa llvmpipe。FFmpeg 编码，`ffprobe` 报告 MPEG-4、320×240、yuv420p、24 帧以及 1 秒时长。
- 另从 Ubuntu 的已签名索引锁定 17 个 EGL 供应商相关包，校验后解包到用户目录。Mesa llvmpipe 通过真实 EGL 路径渲染了同一动力学探针，FFmpeg 和 ffprobe 也复验通过。EGL 硬件设备节点权限保持原样，本次渲染记录为软件 EGL。
- 固定 Franka 仿真模型的 CUDA 规划正例包含 61 个插值点，起终态关节位移范数约 1.251 rad，末端位置误差约 0.006 mm。独立球体与箱体逐点几何复核的最小间隙为 51 mm。使用同样的规划输入加入障碍后，初态间隙为 −27 mm，返回 `INVALID_START_STATE_WORLD_COLLISION`。逐点结果适用于该仿真场景。
- cuRobo wheel 已经构建并校验 SHA-256，`pip check` 通过。安装清单、Cuda 路径与视频及其校验值保留在本地证据目录。
