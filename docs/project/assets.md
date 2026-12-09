# 仿真资产来源与校验

| 资产 | 版本与校验 | 获取方式 |
| --- | --- | --- |
| Linker O6 右手 | [固定 Git 提交和 blob ID](../evidence/o6/assets.json) · [SHA-256 清单](../evidence/o6/assets.sha256) | 在仓库根目录运行 `python scripts/fetch_o6.py`，下载到忽略的 `assets/linker-sim-assets/`。脚本逐文件检查 Git blob ID 并输出 SHA-256 |
| YCB 与 RoboCasa | [注册表](../../config/simulation/real_assets.json)记录来源、许可、单位与 SHA-256。YCB 校验压缩包及成员；RoboCasa 校验读取的成员 | `python -m dexdemo.simulation.asset_registry --cache assets/real ycb_lemon`。替换 ID 可取注册表内其他资产 |
| 七轴 URDF 与网格 | [七轴版本文件 SHA-256](../../config/simulation/seven-axis.sha256) | 从授权来源取得同版资产，放入忽略的 `third_party/7NNaxis_arm/`。从该目录运行 `shasum -a 256 -c ../../config/simulation/seven-axis.sha256` |
| 七轴 SDK 数据 | 经授权的本地版本，限位从 SDK 配置读取并校验范围形状 | B1 需要此归档。用 `DEXDEMO_ARM_SDK_ARCHIVE` 指向授权取得的原始 ZIP，仅读取配置，不加载 SDK 或连接设备 |
| 可选 GPU 实验 | [固定版本获取脚本](../../scripts/o6/fetch_upstream.sh) · [DGN 摘要](../evidence/o6/dgn.sha256) · [Shadow Hand 校验](../evidence/o6/gpu/shadow.sha256) · [上游校验](../evidence/o6/gpu/upstream.sha256) | 在忽略的 `third_party/` 下按固定提交获取实验依赖。运行 GPU 脚本时以 `O6_DATA` 指定本地数据目录 |

仓库提供下载入口和校验元数据。大型网格、模型权重、七轴供应商文件、SDK 工件及真实硬件配置保存在授权工作目录。机器人部署前仍须完成标定、限位、急停和独立运动授权。
