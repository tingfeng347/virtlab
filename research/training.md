# 具身仿真训练栈选型

核查日期为 2026-12-15。本文按已发布的版本标签、包依赖和任务源码判断可用性。未在 GPU 上复现训练，吞吐量、显存占用、收敛和跨引擎成功率均不确定。

**建议先用原生 MuJoCo 建立可重复的 CPU 评测，再按目标机器人接一条训练路径。** 有 Linux NVIDIA 节点、主做 Franka 抓取时，优先验证 Isaac Lab 3.0 的现成任务。只有 Mac、又希望先跑通一个带训练器的桌面操作示例时，优先试 Playground 的 SO-101 CPU 路径。若机器人已经选定，不为了迁就示例更换本体。

## 可直接复用的组合

| 已发布组合 | 可复用的能力 | 选型边界 |
|---|---|---|
| [Isaac Lab 2.3.2](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/README.md#L52-L64) | 基于 Isaac Sim 4.5、5.0 或 5.1，适合维护已有任务 | 依赖完整 Sim。新项目建议用 [3.0 正式版](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0) |
| [Isaac Lab 3.0.0](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0) | 默认 Newton，可用 MJWarp。也提供独立 OVPhysX、OVRTX，或选装 Isaac Sim 6.2 使用完整 Kit、ROS 桥、XR 等 | 按任务检查 [物理、渲染和传感器组合](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/docs/source/concepts/backends_and_presets.rst#L43-L112)。无窗口 Newton 训练不要求 RTX，默认 CUDA 13 需 Turing 或更新的 NVIDIA GPU 及相应驱动。[安装要求](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/docs/source/isaaclab/installation.rst#L83-L134) |
| [mjlab 1.6.1](https://github.com/mujocolab/mjlab/blob/v1.6.1/README.md#L13-L58) | MJCF、MJWarp、RSL-RL，已有 G1 速度跟踪和 [YAM 状态、RGB、深度抓取](https://github.com/mujocolab/mjlab/blob/v1.6.1/src/mjlab/tasks/manipulation/config/yam/__init__.py#L15-L44) | NVIDIA 训练，macOS 仅评估。沿用 Isaac Lab 的管理器设计，移植要改配置、资产和场景定义。[迁移指南](https://github.com/mujocolab/mjlab/blob/v1.6.1/docs/source/migration_isaac_lab.rst#L235-L284) |
| [MuJoCo Playground 1.1.0](https://github.com/google-deepmind/mujoco_playground/blob/v1.1.0/README.md#L47-L145) | 基于 [REAF-Sim 和 PyTorch](https://github.com/google-deepmind/reaf-sim/blob/v1.1.0/README.md#L9-L31)，提供 SO101PickCube 的 RSL-RL PPO、CPU 和 CUDA 示例。旧 JAX/MJX/Brax 任务在 `rss2025`，对应 PyPI 最后版本 0.2.0 | [训练默认 Warp](https://github.com/google-deepmind/mujoco_playground/blob/v1.1.0/mujoco_playground/_src/rl/env_registry.py#L59-L76)，[设备支持 CPU/CUDA](https://github.com/google-deepmind/mujoco_playground/blob/v1.1.0/mujoco_playground/_src/xpu.py#L34-L59)，CPU 多环境也走 Warp。[REAF-Sim 1.1.0 原生 C++ 路径](https://github.com/google-deepmind/reaf-sim/blob/v1.1.0/reaf/simulation/torch/_src/core/simulator.py#L62-L75) 限 CPU 单环境 |
| [Genesis 1.5.1](https://github.com/Genesis-Embodied-AI/Genesis/blob/v1.5.1/README.md#L13-L39) | 多物理求解器，提供 [Go2 并行训练示例](https://github.com/Genesis-Embodied-AI/Genesis/blob/v1.5.1/examples/locomotion/go2_train.py#L153-L172)，值得为 Apple Metal 或软体交互做专项对照 | [初始化源码](https://github.com/Genesis-Embodied-AI/Genesis/blob/v1.5.1/genesis/__init__.py#L140-L232) 显示 Metal 要求 PyTorch 2.12 起，禁用双精度。自动选 GPU 时可能回退 CPU，测试需记录实际设备 |
| [ManiSkill 3.0.1](https://github.com/haosulab/ManiSkill/blob/v3.0.1/README.md#L13-L62) 与 [SAPIEN 3.0.3](https://pypi.org/pypi/sapien/3.0.3/json) | PhysX 并行操作、异构物体、视觉采集和 [Panda PickCube-v1](https://github.com/haosulab/ManiSkill/blob/v3.0.1/mani_skill/envs/tasks/tabletop/pick_cube.py#L18-L64) | GPU 物理优先 Linux + NVIDIA，渲染需 Vulkan。[安装文档](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html) 与发行版 README 对 macOS 表述不一，Mac 完整兼容性不确定。[共享物理场景](https://github.com/haosulab/ManiSkill/blob/v3.0.1/docs/source/user_guide/concepts/gpu_simulation.md#L3-L15) 要检查物体越界串扰 |

## 各训练路径的版本约束

下表是源码声明的约束。建议每行独立锁定环境或容器，记录驱动、模型哈希和求解参数，平台只交换任务配置、策略和评测轨迹。

| 路径 | 上游约束 |
|---|---|
| [Isaac Lab 3.0.0](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/pyproject.toml#L412-L421) | Python 3.12、Newton 1.6.1、Warp 1.17.0、MuJoCo 与 MJWarp 3.12.x、RSL-RL 5.5.1。[发布依赖](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/pyproject.toml#L19-L90) |
| [mjlab 1.6.1](https://github.com/mujocolab/mjlab/blob/v1.6.1/pyproject.toml#L31-L49) | MuJoCo 与 MJWarp 3.11.x、RSL-RL 5.4.2 |
| [Playground 1.1.0](https://github.com/google-deepmind/mujoco_playground/blob/v1.1.0/pyproject.toml#L1-L35) | 包元数据标为 Alpha。MuJoCo 与 MJWarp ≥ 4.0.0、Warp ≥ 1.18.0 且 < 1.18.1、RL 扩展使用 RSL-RL 5.4.2 |
| [独立 Newton 1.9.0](https://github.com/newton-physics/newton/blob/v1.9.0/pyproject.toml#L28-L45) | Warp ≥ 1.19.0，`sim` 扩展用 mujoco-core 和 MJWarp 4.1.x。[SolverMuJoCo](https://github.com/newton-physics/newton/blob/v1.9.0/docs/solvers/mujoco.rst#L1199-L1220) 原生 CPU 限单世界，GPU 多世界需要共享拓扑 |

**硬件预算分开估算。** [Isaac Sim 6.2 工作站要求](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html) 列出的最低显存为 16 GB，明确排除无 RT 核的 A100、H100。该限制适用于完整 Isaac Sim。无需渲染时，优先按 Newton 的 CUDA 要求选卡，并用目标任务测算容量。

## 原生 MuJoCo、MJWarp 和 MJX 如何分工

- **CPU 调试和评测**可用 [mujoco-core 4.1.0 的 macOS arm64 包](https://pypi.org/project/mujoco-core/4.1.0/#files)。预先给定控制序列时用 [rollout](https://github.com/google-deepmind/mujoco/blob/4.1.0/python/mujoco/rollout.py#L27-L91)，按步读状态再出动作时可用 [batch.Batch](https://github.com/google-deepmind/mujoco/blob/4.1.0/python/mujoco/batch.py#L15-L55)。后者在 [3.17.0 引入](https://github.com/google-deepmind/mujoco/blob/4.1.0/doc/changelog.rst#L812-L823)，复核对齐 Isaac Lab 的 3.12.x 环境时应改用 `mj_step` 或 `rollout`。
- **大批量刚体仿真**可直接用 [MJWarp 4.1.0](https://github.com/google-deepmind/mujoco_warp/blob/v4.1.0/README.md#L8-L34)，CPU 用于调试，吞吐优先 NVIDIA。[PGS、插件型传感器等有限制](https://github.com/google-deepmind/mujoco_warp/blob/v4.1.0/README.md#L123-L130)，需实测[接触与约束缓冲容量](https://github.com/google-deepmind/mujoco/blob/4.1.0/doc/mjwarp/index.rst#L269-L282)。
- **需要对动力学自动求导**时考虑 [MJX-JAX](https://github.com/google-deepmind/mujoco/blob/4.1.0/doc/mjx.rst#L14-L24)。[MJX-Warp](https://github.com/google-deepmind/mujoco/blob/4.1.0/doc/mjx.rst#L94-L130) 通过 JAX 调用 MJWarp，不支持动力学自动求导。普通 PPO 训练可使用这条路径。

## 本机验证过的观测时序问题

在 macOS arm64、MuJoCo 4.1.0、两个 CPU 环境上实测，滑块第一步的关节位置为 0.01 m，但默认读取的物体位置仍为 0 m。第二步显式刷新后两者同为 0.02 m。[上游实现](https://github.com/google-deepmind/mujoco/blob/4.1.0/python/mujoco/batch.py#L319-L340) 说明默认派生量落后一个物理子步。若策略同时使用关节和末端位置，要统一采样时刻。以下最小测试可复核该行为。

```python
import mujoco as mj
from mujoco import batch

m = mj.MjModel.from_xml_string("""
<mujoco><option gravity="0 0 0" timestep="0.01"/><worldbody><body name="slider">
  <joint type="slide" axis="1 0 0"/><geom type="sphere" size=".01" mass="1"/>
</body></worldbody></mujoco>""")
b = batch.Batch(m, nsim=2, nthread=2)
q, x = b.bind("qpos"), b.bind("xpos")
b.qvel[:] = 1.0
b.step()
print(q[0, 0], x[0, 1, 0])  # 0.01 0.0
b.step(stage=mj.mjtStage.mjSTAGE_VEL)
print(q[0, 0], x[0, 1, 0])  # 0.02 0.02
```

## 建议的首轮验收

1. 在锁定的 Isaac Lab 3.0 源码目录运行 [`uv run isaaclab list_envs --show_presets`](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/docs/source/isaaclab/quickstart.rst#L112-L141)，用 Cartpole 检查安装，再跑已注册的 [`Isaac-Lift-Franka`](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/lift/config/franka/__init__.py#L16-L25)。[该任务默认使用 Newton 碰撞检测和 MJWarp 求解](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/lift/lift_env_cfg.py#L495-L527)，与原生 MuJoCo 的接触结果可能不同。
2. **单独报告纯桌面抓取成功率。** [Franka 的训练和回放配置](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/lift/config/franka/franka_env_cfg.py#L297-L325) 在筛选前以 0.75 概率提议已对准的预抓起点。评测完整抓取时，在初始化前把 `events.conditional_reset.params.terms.reset_object_to_target.params.probability` 设为 0，重建起点集。分开记录物体、初态和失败原因。
3. [按上游迁移指南](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/docs/source/how-to/transfer_policies_between_physx_and_newton.rst#L15-L139) 核对关节顺序、夹爪从动轴、驱动增益、动作保持时间及观测归一化。先用相同初态和动作序列比轨迹，再冻结策略做闭环评测。分别报告冷启动、预热后的环境步每秒、峰值显存和任务成功率，状态与视觉任务分组统计。
