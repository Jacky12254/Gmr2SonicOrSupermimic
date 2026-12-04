# Gmr2SonicOrSupermimic

本项目将人体动捕重定向到 Unitree G1，再将参考动作导出给 GEAR-SONIC 或 SuperMimic，用于 MuJoCo 仿真和动作跟踪训练。

## 上游仓库

本项目汇集了以下上游仓库的 fork 代码和本地改动。表中的提交是导入时各目录的上游基线。各组件沿用目录内的许可证和第三方授权声明。

| 目录 | 用途 | 上游仓库 | 基线提交 |
| --- | --- | --- | --- |
| [`GMR/`](GMR/) | 动捕重定向与 SuperMimic 参考动作转换 | [YanjieZe/GMR](https://github.com/YanjieZe/GMR) | `25f56db` |
| [`GMR_test/`](GMR_test/) | GMR 的测试与对照版本 | [YanjieZe/GMR](https://github.com/YanjieZe/GMR) | `ebbaae3` |
| [`GR00T-WholeBodyControl/`](GR00T-WholeBodyControl/) | GEAR-SONIC 参考动作导出与仿真 | [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) | `1e1ec4f` |
| [`supermimic/`](supermimic/) | 世界模型与动作跟踪策略训练 | [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) | `5fb9229` |

## 动作数据与入口

- [`motions/0710_0714/`](motions/0710_0714/) 存放重定向后的 G1 参考动作（50 Hz NPZ）。如需重新转换，请在本机准备原始 BVH。使用现有 NPZ 时可以跳过转换。
- GEAR-SONIC 路线用 [SONIC 导出脚本](GR00T-WholeBodyControl/gear_sonic/data_process/export_motion_to_deploy.py) 将 GMR 的 PKL 转成部署参考 CSV。字段说明见 [SONIC 参考动作格式](GR00T-WholeBodyControl/docs/source/references/motion_reference.md)。
- SuperMimic 路线用 [GMR 转换脚本](GMR/scripts/gmr_pkl_to_supermimic.py) 将 PKL 转成 NPZ。[训练脚本](supermimic/train_g1_0710_0714.sh) 支持准备动作、检查数据和训练，依赖单独安装的 `mjlab_research`。

克隆前先执行 `git lfs install`，以便同时下载 GR00T 的模型资产。虚拟环境、离线安装包、训练日志和本地权重需在本机准备。MotionBricks 的四个预训练权重可从 [GR00T 上游的 MotionBricks 目录](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/motionbricks) 获取。
