# 具身任务、场景与评测生态

核对到 2026-12-15。以下基于上游源码、文档和许可，未在本机跑评测。默认希望将来可向外分发，商用需求尚未确定。

**先用现成任务验证平台价值。** 桌面操作先接 robosuite，在 Linux 端以 LeRobot 跑一项 LIBERO 作为外部对照。若重点是服务机器人导航，先做 ROS 2 + Gazebo 闭环，Habitat 单列感知与导航评测。跨引擎先统一实验记录、成功定义和回放入口，每个后端保留原生环境与判定逻辑。

## 最值得先试的三个现成方案

| 目标 | 可复用的实现 | 选型边界 |
|---|---|---|
| 训练、采集、策略评测 | [LeRobot 0.7.1](https://github.com/huggingface/lerobot/blob/v0.7.1/docs/source/simulation.mdx) 可把同一 Gymnasium 环境用于批量评测、遥操作、录制和回放。[EnvHub](https://github.com/huggingface/lerobot/blob/v0.7.1/docs/source/envhub.mdx) 接受本地 `env.py`，也可用 `lerobot-env-server` 在独立容器或远端运行。 | 先测现有服务能否满足吞吐和时延需求。自研部分优先放在 ROS 时钟、传感器同步和失败定位。外部环境代码要审阅并固定提交。 |
| MuJoCo 与 Isaac Sim 交叉验证 | [RoboVerse / MetaSim](https://github.com/RoboVerseOrg/RoboVerse/blob/7056d999cc938a0860b4c9ae6f999b20deea02b5/docs/source/start/evaluate_a_policy.md) 已有 HTTP 策略、观测权限分级、回放与结果校验。 | [公开榜单](https://github.com/RoboVerseOrg/RoboVerse/blob/7056d999cc938a0860b4c9ae6f999b20deea02b5/docs/source/dataset_benchmark/benchmark/leaderboard.md#L357-L389) 将五项桌面任务在 Isaac Sim 6 上的复跑标为临时结果，缺完整复现记录。不同引擎分表。[第三方清单](https://github.com/RoboVerseOrg/RoboVerse/blob/7056d999cc938a0860b4c9ae6f999b20deea02b5/THIRD_PARTY_NOTICES.md#L95-L118) 列有未解决的代码授权问题，不宜整仓打包。 |
| Agent 跨套件评测 | [BenchFlow RoboHub](https://github.com/benchflow-ai/robohub/blob/a03c07ba300a6e88bb3c00bc7ded200d9e52e8d9/README.md) 已将多套任务封装成带版本、独立运行环境、参考解和判分器的任务包，另有空动作对照。 | 可直接试其任务注册与对照测试。改编版由 BenchFlow 发布，未经原作者审核，成绩要标明改编协议。 |

## 场景与任务选择

| 生态 | 可直接利用的内容 | 许可与部署边界 |
|---|---|---|
| robosuite | [单臂抓取、堆叠、开门和双臂协作](https://robosuite.ai/docs/modules/environments.html#task-descriptions)。建议从 `Lift`、`Stack` 开始。 | [代码 MIT，部分 MuJoCo 实现为 Apache-2.0](https://github.com/ARISE-Initiative/robosuite/blob/master/LICENSE)。机器人网格另查来源。 |
| LIBERO | [原版 130 个任务](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/README.md#L28)。[LeRobot 的常用四组](https://github.com/huggingface/lerobot/blob/v0.7.1/docs/source/libero.mdx) 共 40 个，按每项 10 回合算每个种子 400 回合。该集成要求 Linux，复现用硬重置。 | [原仓](https://github.com/Lifelong-Robot-Learning/LIBERO#license) 写代码 MIT、数据 CC BY 4.0，[原作者数据卡](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) 却标 Apache-2.0。具体文件适用许可不确定，澄清前仅提供获取指引。 |
| RoboCasa365 | [365 项任务、2,500 多个厨房场景](https://github.com/robocasa/robocasa/blob/8471065f52d088a0070d310c0d6ed599d099089e/README.md#L5-L9)。可从 [OpenDrawer、PickPlaceCounterToDrawer、PrepareCoffee](https://github.com/robocasa/robocasa/blob/8471065f52d088a0070d310c0d6ed599d099089e/robocasa/utils/dataset_registry.py#L2309-L2366) 逐步验证长程操作。 | [上游声明](https://github.com/robocasa/robocasa#license) 代码 MIT、资产和数据 CC BY 4.0。[下载器](https://github.com/robocasa/robocasa/blob/8471065f52d088a0070d310c0d6ed599d099089e/robocasa/scripts/download_kitchen_assets.py#L54-L58) 含 Objaverse 子集，商用前核对[逐件许可](https://huggingface.co/datasets/allenai/objaverse#license)。 |
| Habitat | [PointNav、ObjectNav 数据与配置](https://github.com/facebookresearch/habitat-lab/blob/main/DATASETS.md) 可作导航对照。室内重排优先试 [ReplicaCAD Interactive](https://aihabitat.org/datasets/replica_cad/index.html)，包含碰撞几何、物性和可动家具。 | [Habitat-Lab](https://github.com/facebookresearch/habitat-lab#license) 与 [Habitat-Sim](https://github.com/facebookresearch/habitat-sim#license) 代码 MIT。ReplicaCAD 标明 CC BY 4.0，[HM3D](https://aihabitat.org/datasets/hm3d/) 限学术非商业研究。 |
| BEHAVIOR-1K / OmniGibson | 借鉴 [BDDL](https://behavior.stanford.edu/getting_started/important_concepts.html) 如何描述家务任务的物体、初始条件和目标条件。 | [代码 MIT](https://github.com/StanfordVL/BEHAVIOR-1K/blob/main/LICENSE)，[场景数据包协议](https://github.com/StanfordVL/BEHAVIOR-1K/blob/a1f5846d61530c7344a1d4fe33bfcb8916de8258/setup.sh#L176-L188) 限在 OmniGibson 内做非商业学术研究，禁止提取、逆向与再分发。另发的 [2026 挑战示范](https://huggingface.co/datasets/behavior-1k/2026-challenge-demos/blob/main/LICENSE) 单列 MIT。 |
| RoboTwin 2.0 | [50 项双臂任务](https://huggingface.co/docs/lerobot/main/en/robotwin)，适合检验场景随机化。LeRobot 集成要求 Linux 和 NVIDIA GPU，宜单设环境。 | [代码](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/LICENSE) 与[原始数据卡](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) 均标 MIT。外部机器人模型仍需逐件确认。 |
| NVIDIA 评测栈 | [RoboLab](https://github.com/NVlabs/RoboLab) 有 120 项操作任务、自动判定、并行执行及结果看板。[Isaac Lab-Arena](https://github.com/isaac-sim/IsaacLab-Arena) 适合组合机器人、场景和任务，v0.4 标为 Alpha。 | RoboLab 要求 RTX，官方建议显存 48 GB 以上。框架 Apache-2.0，[场景、材质与多数机器人资产](https://github.com/NVlabs/RoboLab/blob/364f1b8888b6e15f45a87bc918f815cc5ac845ab/THIRD_PARTY_NOTICES.md#L55-L81) 为 CC BY-NC-SA 4.0。 |

其他可选项包括 [ManiSkill](https://github.com/mani-skill/ManiSkill#license) 的刚体任务和 [InternUtopia](https://github.com/Sage-PhysicalAI/InternUtopia#-license) 的 GRScenes。两者的资产分别标为 CC BY-NC 4.0、CC BY-NC-SA 4.0，均不纳入可商用默认包。

## 第一次集成怎么验收

1. **验证判分。** 对 `Lift` 固定起始状态，分别执行空动作、已知成功轨迹和超时轨迹。[基类的 done](https://github.com/ARISE-Initiative/robosuite/blob/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/robosuite/environments/base.py#L543-L548) 只检查步数上限，[Lift 成功条件](https://github.com/ARISE-Initiative/robosuite/blob/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/robosuite/environments/manipulation/lift.py#L433-L444) 是方块中心高于桌面 4 厘米。适配器分别记录成功、终止、截断，输出 `info["is_success"]`。若另加持续抓稳要求，应另报指标。
2. **验证可复现性。** 记录任务版本、引擎与控制器配置、初始状态、随机种子、相机标定、物理及控制频率、策略权重摘要。用[状态回放](https://github.com/ARISE-Initiative/robosuite/blob/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/docs/algorithms/demonstrations.md#L15-L25)检查记录，用[动作回放](https://github.com/ARISE-Initiative/robosuite/blob/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/robosuite/scripts/playback_demonstrations_from_hdf5.py#L82-L98)找出首个偏离记录的时间步，再看闭环成功率。按[可见信息与引擎](https://github.com/RoboVerseOrg/RoboVerse/blob/7056d999cc938a0860b4c9ae6f999b20deea02b5/docs/source/dataset_benchmark/benchmark/overview.md)分组，回放分数与策略分数分开。展示成功数、总数和区间，少量回合只用来检查流程。
3. **验证数据能复用。** 用 [LeRobotDataset v3](https://huggingface.co/docs/lerobot/main/en/lerobot-dataset-v3) 导出状态、动作、时间戳、视频与回合索引。回读首尾两帧并核对动作和时间戳，保留引擎原始状态供回放。环境分别锁版，[原版 LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/requirements.txt) 锁定 robosuite 1.4.0，[RoboCasa](https://github.com/robocasa/robocasa/blob/8471065f52d088a0070d310c0d6ed599d099089e/setup.py#L34) 锁定 LeRobot 0.3.3，接新版本须按[集成说明](https://github.com/huggingface/lerobot/blob/v0.7.1/docs/source/robocasa.mdx)验证依赖。
4. **验证能否发布。** 每个场景单列代码、模型、纹理、轨迹与权重的来源、版本、哈希、许可和署名。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 内容附来源、许可链接和修改说明。受限资产与许可不明项默认不随镜像分发，使用前核实用途和获取条件。
