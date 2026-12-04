# Unitree G1 动作工作流

这份指南记录本机如何把同一段 GMR 动作交给 GEAR-SONIC 和 SuperMimic。命令按 `/home/jacky` 下现有的仓库布局编写，范围是 MuJoCo 仿真。

## 1. 四个仓库各做什么

| 仓库                                   | 职责                                                                        | 本例的输入和输出                                                   |
| -------------------------------------- | --------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `/home/jacky/GMR`                    | 将人体动捕重定向到 Unitree G1                                               | 人体动作 → G1 的根位姿和 29 个关节角 → GMR PKL                   |
| `/home/jacky/GR00T-WholeBodyControl` | 用已有的 GEAR-SONIC 策略跟踪参考动作                                        | GMR PKL → SONIC 参考 CSV → TensorRT 策略 → DDS → MuJoCo        |
| `/home/jacky/supermimic`             | 训练世界模型和动作跟踪策略，或回放已有权重                                  | 参考 NPZ → 训练 → `actor.pt`、`world_model.pt` → Viser 回放 |
| `/home/jacky/mjlab_research`         | 为 SuperMimic 提供 G1 模型、参考动作加载、奖励、终止条件和 MuJoCo Warp 环境 | 读取参考 NPZ，计算参考身体状态，并对 Actor 输出的动作推进物理仿真  |

```text
人体动作 → GMR 逆运动学 → 同一个 G1 PKL
                           ├─ SONIC 导出器 → CSV → 已有 SONIC 策略 ↔ DDS ↔ MuJoCo
                           └─ GMR 转换器 → NPZ → mjlab_research ↔ SuperMimic
                                                        ├─ 训练 → 本地权重
                                                        └─ 回放 → Viser 网页
```

GMR 与两个下游的接口都是**离线参考动作文件**。运行下游时可以关闭 GMR。两个导出器都从原始 GMR PKL 开始，各自生成目标仓库需要的格式。仿真中的关节控制量由各自的 Actor 或策略根据当前机器人状态重新计算。

## 2. GMR 重定向与导出

本机 GMR 使用自己的 `.venv`。首次装环境可在 GMR 根目录执行 `uv sync`。已有样例 [g1_sample.pkl](/home/jacky/GMR/retargeting_data/g1_sample.pkl) 可直接用于转换。它有 **240 帧、120 Hz、29 个关节**，两条下游链路都会将它重采样成 **100 帧、50 Hz**。

准备自己的 LAFAN1 BVH 时，先把示例命令中的输入替换成实际文件路径。

```bash
cd /home/jacky/GMR
.venv/bin/python scripts/bvh_to_robot.py \
  --bvh_file /path/to/motion.bvh --format lafan1 \
  --robot unitree_g1 --save_path retargeting_data/my_motion.pkl --rate_limit
```

人体关节先由相应文件加载器读成位置和朝向。GMR 根据机器人比例和 IK 配置把人体关键点映射到机器人部位，再用逆运动学逐帧求出 G1 根位姿和关节角。生成的 PKL 最少需要 `fps`、`root_pos`、`root_rot`、`dof_pos` 四个字段。遇到姿态错位，先检查所选数据格式、人体到机器人部位映射以及比例和旋转偏移。只读取可信来源的 PKL，因为反序列化可以执行代码。[重定向源代码](/home/jacky/GMR/general_motion_retargeting/motion_retarget.py) · [LAFAN1 → G1 的 IK 配置](/home/jacky/GMR/general_motion_retargeting/ik_configs/bvh_lafan1_to_g1.json)

| PKL 来源                                      | 根四元数顺序 | SONIC 参数                | SuperMimic 转换参数   |
| --------------------------------------------- | ------------ | ------------------------- | --------------------- |
| 本机 `g1_sample.pkl`、GMR 的 Xsens BVH 导出 | `wxyz`     | `--gmr-quat-order wxyz` | `--quat-order wxyz` |
| GMR 的 LAFAN1、Nokov、SMPL-X 导出             | `xyzw`     | `--gmr-quat-order xyzw` | `--quat-order xyzw` |

换到自己的 PKL 时，按**生成这个文件的脚本**选四元数顺序。GMR 自带的 `vis_robot_motion.py` 默认按 `xyzw` 读取 PKL。看本机的 `wxyz` 样例时，可以用下面的 SONIC CSV 预览。不同 G1 MJCF 的关节顺序也可能不同，接入时要核对关节名称和顺序。[GMR PKL 加载器](/home/jacky/GMR/general_motion_retargeting/data_loader.py)

## 3. GMR → GEAR-SONIC

### 文件怎么接上策略

1. [SONIC 导出器](/home/jacky/GR00T-WholeBodyControl/gear_sonic/data_process/export_motion_to_deploy.py) 用线性插值处理根平移和关节角，用球面线性插值处理根旋转，再通过 MuJoCo 正运动学得到跟踪部位在世界坐标系中的位姿和速度。关节列会从 G1 MuJoCo 顺序重排到 SONIC 部署参考格式所用的 Isaac Lab 顺序。
2. 每个动作生成一个子目录，包含 `joint_pos.csv`、`joint_vel.csv`、`body_pos.csv`、`body_quat.csv`、`body_lin_vel.csv`、`body_ang_vel.csv` 和 `metadata.txt`。本例有 100 帧、29 个关节和 14 个参考部位。控制器的 `--motion-data` 接收包含这些动作子目录的**父目录**。[SONIC 参考动作格式](/home/jacky/GR00T-WholeBodyControl/docs/source/references/motion_reference.md)
3. C++ 控制器读取 CSV 和观测配置。在 G1 模式下，参考轨迹经过 SONIC 编码器，策略结合仿真状态计算当前关节控制量。MuJoCo 和控制器通过 Unitree DDS 往返传输数据。仿真发布 `rt/lowstate` 和 `rt/secondary_imu`，并接收 `rt/lowcmd`。导出的 CSV 只在控制器侧读取。[SONIC 观测配置](/home/jacky/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/observation_config.yaml) · [仿真 DDS 桥](/home/jacky/GR00T-WholeBodyControl/gear_sonic/utils/mujoco_sim/unitree_sdk2py_bridge.py)

### 从本机样例启动

先在 GR00T 根目录导出。已有的 `.venv_sim` 适用于导出和仿真。首次建立环境走仓库的 `install_scripts/install_mujoco_sim.sh`，部署模型由 `download_from_hf.py` 下载。现有机器的 ONNX 权重和本地 C++ SDK 已准备好。[仿真安装与启动说明](/home/jacky/GR00T-WholeBodyControl/docs/source/getting_started/quickstart.md) · [模型下载说明](/home/jacky/GR00T-WholeBodyControl/docs/source/getting_started/download_models.md)

```bash
cd /home/jacky/GR00T-WholeBodyControl
.venv_sim/bin/python gear_sonic/data_process/export_motion_to_deploy.py \
  /home/jacky/GMR/retargeting_data/g1_sample.pkl \
  --gmr-quat-order wxyz --output-dir data/gmr_demo
```

可选的参考动作预览。它直接显示目标动作，适合确认起始姿态、左右腿、转向和脚底位置。若提示缺 `lxml`，将它安装到 `.venv_sim`。

```bash
cd /home/jacky/GR00T-WholeBodyControl/gear_sonic_deploy
../.venv_sim/bin/python visualize_motion.py --motion_dir ../data/gmr_demo/g1_sample
```

终端一启动 MuJoCo。看到 `MuJoCo and DDS ready` 再启动控制器。

```bash
cd /home/jacky/GR00T-WholeBodyControl
.venv_sim/bin/python gear_sonic/scripts/run_sim_loop.py
```

终端二启动 SONIC。这里显式选键盘输入，两个终端都使用本机仿真模式。

```bash
cd /home/jacky/GR00T-WholeBodyControl/gear_sonic_deploy
source /home/jacky/GR00T-WholeBodyControl/data/sonic_sdk/env.sh
bash deploy.sh --input-type keyboard --motion-data ../data/gmr_demo sim
```

部署脚本提示 `Proceed with deployment? [Y/n]` 时，确认上面显示的是 `sim`，然后按回车。控制器就绪以后，**在终端二按 `]`** 启用策略，**在 MuJoCo 窗口按数字 `9`** 放下悬挂的机器人，**回到终端二按 `T`** 播放当前动作。播完会报告 `g1_sample completed.` 并回到第 0 帧。控制器进程会继续运行。按字母 **`O`** 停止控制并退出，仿真终端用 `Ctrl+C` 结束。[本机成功播放日志](/home/jacky/GR00T-WholeBodyControl/data/sonic_sdk/sonic-gmr-q8z55au_/controller.log) · [键盘处理代码](/home/jacky/GR00T-WholeBodyControl/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/input_interface/keyboard_handler.hpp)

### SONIC 排错

| 看到什么                                                           | 到哪里查                                                                                                                                                                                                                                                                                                                              |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugging Face 报 `Unknown scheme for proxy URL URL('socks://…')` | 下载器先拉取 `config.json`。修正当前终端的代理配置，使用下载客户端与代理服务都支持的协议。网络允许直连时，可以仅对下载命令取消代理变量后重试。                                                                                                                                                                                      |
| STL 报 `Failed to determine STL storage representation`          | 用 `file` 检查报错的 STL。如果识别成 Git LFS 指针文本，在 GR00T 根目录执行 `git lfs pull`，再确认实际网格已取回。如果已经是网格文件，查文件完整性和报错路径。                                                                                                                                                                     |
| CMake 报找不到 `NvInfer.h`                                       | 先加载 [本机 SONIC SDK 环境](/home/jacky/GR00T-WholeBodyControl/data/sonic_sdk/env.sh)，执行 `test -r "$TensorRT_ROOT/include/NvInfer.h"`，再重新配置或重跑部署脚本。CMake 需要含头文件和库的 SDK。本机用的是 TensorRT `10.13.3.9`。[CMake 查找逻辑](/home/jacky/GR00T-WholeBodyControl/gear_sonic_deploy/cmake/FindTensorRT.cmake) |
| `lo is not multicast-capable`                                    | 本机成功的仿真也有这行。后面若有 `MuJoCo and DDS ready` 且控制器收到 LowState，通信已建立。                                                                                                                                                                                                                                         |
| `create domain error` 后退出或段错误                             | 本机曾通过移除仿真入口重复的 DDS 初始化跑通。使用当前本地入口，再检查是否有其他仿真或控制器占用、两端是否都在 `sim` 模式、是否混用了 ROS 与 Unitree 的 DDS 库。可用 `ldd` 核对控制器载入的 `libddsc`。[仿真入口](/home/jacky/GR00T-WholeBodyControl/gear_sonic/scripts/run_sim_loop.py)                                          |
| 一直刷 `Loop timing`，没有 `completed.`                        | `Loop timing` 表示控制循环在跑。确认日志先出现 `Loaded g1_sample`，再出现 `Playing motion …`。若只加载并停在第 0 帧，检查键盘焦点、输入类型和 `]`、`9`、`T` 的顺序。退出键是字母 `O`。                                                                                                                                 |

## 4. GMR → SuperMimic

### 参考动作怎么进入环境

```bash
cd /home/jacky/GMR
.venv/bin/python scripts/gmr_pkl_to_supermimic.py \
  retargeting_data/g1_sample.pkl --quat-order wxyz \
  --output motion_data/supermimic/g1_sample.npz
```

这个 [转换脚本](/home/jacky/GMR/scripts/gmr_pkl_to_supermimic.py) 把轨迹重采样到 **50 Hz**，并输出 `fps`、`joint_names`、`joint_pos`、`joint_vel`、`root_pos_w`、`root_quat_w`、`root_lin_vel_w`、`root_ang_vel_w`。根四元数输出为 `wxyz`，`_w` 表示世界坐标系。目标 G1 的关节顺序不同但名称相同时，可以通过 `--target-g1-xml` 按目标模型重排。

[mjlab 的 MotionLoader](/home/jacky/mjlab_research/src/mjlab/tasks/tracking/mdp/commands.py) 会校验关节名称及顺序、帧率和每段的帧数，并在运行时根据 NPZ 中的根位姿、关节角和速度做正运动学，生成参考部位的状态。以本例为例，每个策略步是 20 ms，由 4 个 5 ms 的物理子步组成。每步推进一个参考帧。相对参考部位的观测、跟踪奖励和终止判断都来自这套环境配置。[跟踪环境配置](/home/jacky/mjlab_research/src/mjlab/tasks/tracking/tracking_env_cfg.py)

### 训练过程

SuperMimic 的 `pyproject.toml` 把 `mjlab` 设成同级目录 `../mjlab_research` 的 editable 依赖，SuperMimic 环境使用 Python 3.13。首次安装时先把两个仓库按同级放好，再从 SuperMimic 根目录执行 `uv sync --frozen --no-dev --python 3.13`。本机已准备好 `.venv`。[项目安装说明](/home/jacky/supermimic/README.md) · [依赖配置](/home/jacky/supermimic/pyproject.toml)

1. **采样。** `train.py` 加载参考动作并创建并行 G1 环境。当前 Actor 根据观测和目标输出关节控制量，MuJoCo Warp 推进环境。Runner 把状态、动作、后续状态等数据写进经验回放缓冲区。
2. **学习世界模型。** 从缓冲区抽取连续片段，让世界模型根据状态和动作预测后续机器人状态，再用 MuJoCo 生成的实际状态监督它。物理环境参数如摩擦和质心偏移也可以作为模型的条件。
3. **更新控制策略。** 从缓冲区取出起点，在可微世界模型里推演多步。Actor 根据预测轨迹的跟踪奖励更新，Critic 学习估计回报。更新后的 Actor 再去 MuJoCo 采样，循环往复。
4. **保存。** 日志里 `Logging to` 指向本次目录。目录中 `runner_config.json` 用于重建网络，`actor.pt` 是控制策略，`world_model.pt` 是状态预测模型，`critic.pt` 是价值网络。两种任务 ID 分别是 `SuperMimic-GenCoord-G1`（广义坐标）和 `SuperMimic-MaxCoord-G1`（以各身体部位状态为基础）。回放的任务 ID 要与权重表示一致。[Runner](/home/jacky/supermimic/src/supermimic/runners/supermimic_runner.py) · [策略更新代码](/home/jacky/supermimic/src/supermimic/learners/policy_learner.py)

本机小规模入口使用 128 个环境和本地动作，默认 W&B 离线。101 个轮次适合检查采样、学习、保存和回放这一整条链路。

```bash
cd /home/jacky/supermimic
source /home/jacky/supermimic/artifacts/gmr_demo/env.sh
set -o pipefail
.venv/bin/python -u artifacts/gmr_demo/train_gmr_demo.py \
  /home/jacky/GMR/motion_data/supermimic/g1_sample.npz --iterations 101 \
  2>&1 | tee "artifacts/gmr_demo/train-$(date +%F_%H-%M-%S).log"
```

要用多段动作训练，改用 [项目训练入口](/home/jacky/supermimic/src/supermimic/scripts/train.py) 的 `--motion-file`，它支持本地 NPZ、带引号的通配符和逗号分隔的文件列表。用 `--num-envs` 和 `--runner.max-iterations` 调整规模，用 `WANDB_MODE=offline` 保留本地记录。比较策略时固定一组评估动作，先看完整跟踪率和提前终止原因，再比较误差。

### 回放过程

```bash
cd /home/jacky/supermimic
source /home/jacky/supermimic/artifacts/gmr_demo/env.sh
set -o pipefail
.venv/bin/python -u src/supermimic/scripts/play.py SuperMimic-GenCoord-G1 \
  --checkpoint-dir /home/jacky/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-01_22-29-59 \
  --motion-file /home/jacky/GMR/motion_data/supermimic/g1_sample.npz \
  --device cuda:0 --viewer viser \
  2>&1 | tee "artifacts/gmr_demo/play-$(date +%F_%H-%M-%S).log"
```

日志出现 `Starting viewer: viser` 后，打开日志里的 HTTP 地址，通常是 [本机 Viser 页面](http://localhost:8080)。页面可暂停、单步，`Steps` 是累计仿真步数。环境会在超时、动作播完或触发终止条件后重置，进程会继续回放。用终端的 `Ctrl+C` 退出。

回放用一个仿真环境，当前本地入口会加载 `actor.pt` 和 `world_model.pt`。Actor 根据参考动作和仿真状态驱动 MuJoCo 里的 G1。同时，Viewer 也会用世界模型独立推演，并把预测画成 `wm_prediction`。可以把网页上的参考姿态、物理仿真姿态和预测姿态分开看。上一版脚本曾只在 W&B 分支加载世界模型，当前本机代码已将权重加载放到了两种回放方式共用的位置。用本地目录回放时，直接给 `--checkpoint-dir` 和 `--motion-file` 即可。[回放权重加载](/home/jacky/supermimic/src/supermimic/scripts/play.py) · [Viewer 的仿真与预测分支](/home/jacky/supermimic/src/supermimic/scripts/viewers.py)

### 看日志与单段评估

```bash
# 检查这次训练结束状态
tail -n 20 /home/jacky/supermimic/wandb/offline-run-20261201_222959-dh0taz1e/logs/debug.log

# 浏览已经保存的回放输出
less /home/jacky/supermimic/artifacts/gmr_demo/viser_check_2026-12-01_22-29-59.log

# 查看单段评估结果
cat /home/jacky/supermimic/artifacts/gmr_demo/tracking_g1_sample_2026-12-01_22-29-59.json
```

在 `less` 里按 `/` 搜索，按 `n` 找下一处，按 `q` 退出。W&B 的 `logs/debug.log` 用于查启动、报错和退出码，离线 `.wandb` 文件保存训练指标。用上面的 `tee` 命令可同时保留终端输出中的 `Loss`、`Mean episode length` 和 `Episode_Termination`。

换了权重以后，用同一段参考动作重新评估。脚本固定从第 0 帧开始，分别跑策略和零动作基线，记录终止前的帧数、关节角 RMSE 和最低躯干锚点高度。

```bash
cd /home/jacky/supermimic
source /home/jacky/supermimic/artifacts/gmr_demo/env.sh
.venv/bin/python artifacts/gmr_demo/verify_gmr_demo.py \
  /home/jacky/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-01_22-29-59 \
  /home/jacky/GMR/motion_data/supermimic/g1_sample.npz \
  --report "artifacts/gmr_demo/tracking-$(date +%F_%H-%M-%S).json"
```

### SuperMimic 排错

| 看到什么                                                                       | 怎么判断和处理                                                                                                                                                                                                                                                                     |
| ------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 安装时找不到 `mjlab` 或 `../mjlab_research`                                | 确认 `supermimic` 和 `mjlab_research` 是同级目录，在 SuperMimic 根目录重建它自己的 Python 3.13 环境。                                                                                                                                                                          |
| `cudaGetDeviceCount` 报错 804                                                | 本机曾出现 NVIDIA 内核驱动 `580.159.03` 与系统用户态库 `580.178.04` 混用。打开独立终端并加载 [SuperMimic 的本地 CUDA 环境](/home/jacky/supermimic/artifacts/gmr_demo/env.sh)。脚本按内核版本选用匹配库。用 `cat /proc/driver/nvidia/version` 和 `nvidia-smi` 检查当前驱动。 |
| `--viewer native` 报 GLX 错或退出时段错误                                    | 本机原生窗口的 OpenGL 有独立问题，GPU 推理和 Viser 回放已验证可用。采用 `--viewer viser`，然后用终端日志里的地址打开浏览器。                                                                                                                                                     |
| `linesearch iterations limit reached` 或 `solver iterations limit reached` | 是物理子步中的求解迭代上限，本机设置分别为 20 次和 10 次。若反复在相同帧发生，先暂停逐帧检查起始高度、脚底穿地和落脚接触，再考虑改迭代数。                                                                                                                                         |
| 动作播一下就重置，网页 `Steps` 仍增加                                        | 看单段评估的 `terminated_early` 和训练日志中的终止项。 `motion_end` 表示参考片段结束，`anchor_pos` 在这个 G1 配置中检查 `torso_link` 的高度偏差，阈值是 0.25 m。`anchor_ori` 则检查锚点朝向。                                                                            |
| 训练末尾显示 `Learning iteration 1/1` 和 `ETA: 23:59:51`                   | 此版本按每 100 个采样轮次记录一次日志，`1/1` 是日志计数，负的剩余秒数会被显示成接近 24 小时。用实际步数、保存文件和退出码核对。128 个环境 × 101 轮共 12,928 步。                                                                                                                |
| 终端提示 `wandb sync`                                                        | 离线运行正常结束时会显示上传提示。继续本地回放直接使用 `--checkpoint-dir`。                                                                                                                                                                                                      |

## 5. 本机已验证的结果

| 验证                               | 实际结果                                                                                                                                                                                                                                               |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 同一 GMR PKL 转给两套系统          | 两个导出命令都用临时目录重跑并与现有样例比对。SONIC 生成 100 帧 CSV，SuperMimic 生成 100 帧 NPZ。                                                                                                                                                      |
| SONIC 仿真                         | 日志记录了从第 0 帧开始播放和 `g1_sample completed.`，说明控制器运行到了参考片段末尾。                                                                                                                                                               |
| SuperMimic `2026-12-01_22-29-59` | 短训练退出码为 0，策略、世界模型和配置均已落盘。CUDA 回放的 Viser 页面返回 HTTP 200，收到 `Ctrl+C` 后正常退出。                                                                                                                                      |
| SuperMimic 单段跟踪                | 同一参考动作从第 0 帧开始评估，短训练策略跟到 **33/100 帧**，零动作基线跟到 **37/100 帧**，两者都提前终止。对应关节角 RMSE 为 **0.467 rad** 和 **0.379 rad**，各自在终止前计算。当前结果证明链路可运行，跟踪能力仍需继续验证。 |

[SONIC 控制器日志](/home/jacky/GR00T-WholeBodyControl/data/sonic_sdk/sonic-gmr-q8z55au_/controller.log) · [SuperMimic 训练退出日志](/home/jacky/supermimic/wandb/offline-run-20261201_222959-dh0taz1e/logs/debug.log) · [SuperMimic 评估报告](/home/jacky/supermimic/artifacts/gmr_demo/tracking_g1_sample_2026-12-01_22-29-59.json)


下载命令

```
(
  set -euo pipefail
  SERVER=root@10.24.1.200
  REMOTE=/workspace/home/supermimic_ws/supermimic
  DEST=/home/jacky/Gmr2SonicOrSupermimic/server_runs
  STAMP=20261202-223237

  FILES=$(ssh -p 31557 "$SERVER" bash -s -- "$STAMP" <<'REMOTE_SCRIPT'
set -eu
cd /workspace/home/supermimic_ws/supermimic

set -- logs/g1-0710-0714-train-"$1"-*.log
if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
  echo "未找到唯一对应的训练日志，请核对 run 时间戳。" >&2
  exit 1
fi

LOG=$1
RUN=$(sed -n 's/^\[INFO\] Logging to //p' "$LOG" | tail -1)
test -n "$RUN"
test -s "$RUN/actor.pt"
test -s "$RUN/world_model.pt"
test -s "$RUN/runner_config.json"
printf '%s\n' "$RUN" "$LOG"

WB=$(sed -n 's/^.*Find logs at: \.\///p' "$LOG" | tail -1)
WB=${WB%/logs}
if [ -n "$WB" ] && [ -d "$WB" ]; then
  printf '%s\n' "$WB"
fi
REMOTE_SCRIPT
  )

  mkdir -p "$DEST"
  SOURCES=()
  while IFS= read -r path; do
    SOURCES+=("$SERVER:$REMOTE/$path")
  done <<< "$FILES"

  scp -P 31557 -r "${SOURCES[@]}" "$DEST/"
)
```
