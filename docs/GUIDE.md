# VirtLab 使用与构建指南

[返回首页](../README.md) · [从源码启动](#从源码启动) · [界面预览](PREVIEWS.md)

从 GitHub 克隆仓库后，先按[源码启动说明](#从源码启动)运行。已有本地安装包的用户可直接[打开工作台](#打开工作台)。[C++ 平台核心](平台核心.md)列出本次构建使用的源码、兼容性测试和各平台实测范围。[首版验收](实现与验收.md)保留原始构建记录。

一个能在本机完成机器人仿真、示范采集、训练和对照实验的桌面工作台。当前版本为 **0.1.0**，内置 Franka Panda 桌面抓放和 Unitree Go2 起立实验。

[中文操作指南](../virtlab/desktop/help.md) · [English guide](../virtlab/desktop/help.en.md) · [实现与验收](实现与验收.md) · [PyTorch](PyTorch.md) · [CUDA 和设备选择](硬件适配.md) · [远端实验](远端实验.md) · [训练方法](../virtlab/learning/README.md) · [页面原型](原型图/GUI/README.md)

![VirtLab 调试界面，示范项目停在 4.20 秒](screenshots/debug.zh.dark.webp)

## 打开工作台

安装包和示例归档都在本地生成，不随 Git 源码提交。打包脚本默认写入 `dist/`。以下命令请在实际收到的交付目录中运行，并使用同一目录的校验文件。[首版校验值](验收/SHA256SUMS)只适用于原始构建。

Apple Silicon 版包含 Python、Qt、MuJoCo、PyTorch、本机计算核心、机器人模型和训练过的示例。首次使用不需要联网。已通过本地临时签名校验，尚未使用 Apple Developer ID 签发或公证。

- **直接运行**　双击 `VirtLab.app`，或用下方的 `open` 命令。
- **安装到应用程序目录**　打开 `VirtLab-macOS-arm64.dmg`，把 VirtLab 拖到 Applications。也可解压 `VirtLab-macOS-arm64.zip`，取出同一份应用。两种方式任选一种。
- **跟着示例操作**　`VirtLab-操作演示.mp4` 是带章节的无声操作录像。`VirtLab-松夹纠偏.vlab` 可以通过「文件」中的项目包导入操作在新目录复查放置失败和纠正。
- **在 Python 里试用**　解压 `VirtLab-PyTorch.zip`，里面有两种策略的 .pt 与 JSON 文件、带图像的 EP_006 示范、读取示例和[评分记录](验收/pytorch-example.json)。
- **从键鼠示范学抓放**　导入 `VirtLab-手动示范/Teleop-BC-both.vlab`，比较提前松手的失败示范、参与训练的成功示范和[正式成绩](验收/manual-bc.json)。
- **复核训练结果**　`VirtLab-评测复核.zip` 提供 15 组共 480 次仿真实验的输入、检查点、逐帧轨迹与评分。这 15 组复用同一批 32 个留出布局。见[复核方法和适用范围](实现与验收.md#训练和独立评测)。

```sh
shasum -a 256 -c VirtLab-macOS-arm64.dmg.sha256 VirtLab-macOS-arm64.zip.sha256
open VirtLab.app
```

首次运行会把示例复制到 `~/VirtLab/桌面抓放/`。这个项目可以自由修改。已有同名非项目文件夹时会另取名称。应用默认记住上次打开的项目。要从空白记录开始，使用「文件 → 新建项目」，新项目自带可编辑的 Panda 工作台。

### 先试一次失败复盘

1. 在「调试」里按空格，观察方块如何碰到收纳盒边缘。拖动时间轴返回 **4.20 s**。
2. 点右上角 **Agent**，选择示例问答中的「新建调试分支」。若已经建过对话，直接问“为什么方块碰到了盒沿？”。
3. 核对 **3.80 s** 保存点和 **Y +4 cm**，确认后进入「实验」。再点 Agent 收起对话，拖动同步时间轴，比较原始失败记录与成功分支。原始记录不会被覆盖。
4. 进入「数据集」，选择 **EP_006** 并点右侧标注列表中的「放置」，应跳到 **6.50 s**。切换到英文、打开设置再返回，检查轨迹和时刻是否保留。

以上数字来自[实际生成示例的代码](../virtlab/example.py)和[应用包复验记录](验收/distribution.json)。示例包含八条示范、两次参考运行、一条修正分支、一次 BC 和两次 PPO 的训练历史。示例侧栏首次打开时提供一轮基于本地记录的引导问答。新项目不会预填对话。

### 五个工作区

| 工作区 | 可直接尝试的操作 |
| --- | --- |
| 场景 | 选中收纳盒，手动调整位置，再请 Agent “把盒子加宽 4 厘米，位置别动”。核对差异和三维预览后确认。 |
| 调试 | 检查关节、夹爪、相机和时间轴。在「仿真 → 遥操作示范」中，空格开始或暂停，W/S、A/D 水平移动，Q/E 降低或抬高，C/V 夹紧或松开，回车保存。 |
| 训练 | 新建 BC 或 PPO 任务。可以离开窗口再回来查看进度、暂停、继续和切换检查点。通过「仿真 → 独立评测」对照训练前后或两个兼容任务。 |
| 数据集 | 编辑示范结果、片段、备注及训练选择。导出动作记录，或按间隔同时导出 RGB、米制深度、分割和相机标定。 |
| 实验 | 查看失败原因与保存点，选择左右两条记录，同步回放。导出 JSON 或 CSV。抓放实验还能从保存点手动接管。 |

要测试 Go2，选「文件 → 导入机器人」，通过文件行的下拉菜单选择 Unitree 或 Menagerie 版本。确认预览和映射后导入，按播放键执行起立。换另一个版本重复操作，再在「实验」里选择两条记录比较机身高度。点击「场景」资源库中的 Panda 可切回抓放实验台。外部 MJCF / URDF 采用米制、Z 轴向上，引用文件放在源文件所在目录及其子目录。项目外的文件需要在「设置 → 插件」给相应导入器授权。

## PyTorch 和运行平台

桌面「训练 → 新建」优先选通过计算检查的 NVIDIA CUDA 卡。可选 PyTorch CPU、Apple MPS、AMD ROCm、Intel XPU 或昇腾 NPU，实际可用项由本机 PyTorch 构建、驱动和硬件决定。命令行不传设备时使用 NumPy CPU。显式指定不可用的加速设备会报错。内置训练在所选设备上更新策略，MuJoCo 物理和独立评分留在 CPU。详情见[硬件适配与实测范围](硬件适配.md)。

| 平台 | 使用方式 |
| --- | --- |
| Apple Silicon | 本地应用，可选 MPS 或 PyTorch CPU。 |
| Linux arm64、x86_64 | 解压对应的 `VirtLab-Linux-arm64.tar.gz` 或 `VirtLab-Linux-x86_64.tar.gz`，保留整个目录，执行 `./VirtLab/VirtLab`。两个包内置 CPU 版 PyTorch。构建环境为 Debian trixie，系统须提供可用的 OpenGL、窗口和字体环境。 |
| Linux x86_64 + NVIDIA | 使用本机 Docker 镜像 `virtlab:0.1.0-cu132-amd64` 或在目标工作站按文档构建，或按 [CUDA 安装与验收](硬件适配.md#nvidia-cuda-快速开始)配置桌面源码环境。 |
| Windows x64 | 使用 [Windows 原生构建脚本](../scripts/windows.ps1)或将已有的 ZIP 整包解压到较短的目录。双击 `VirtLab.exe`，或在该目录运行 `.\VirtLab-CLI.exe hardware`。程序未签名。[Windows 11 实测](Windows实测.md)覆盖原生 CPU 和 CUDA 12.6 构建。早期嵌入包 `VirtLab-Windows-x64-PyTorch.zip` 与 `VirtLab-Windows-x64-CUDA-13.2.zip` 另见[硬件适配](硬件适配.md)。 |

有独立 NVIDIA 工作站时，可在 Mac 桌面编辑，使用[远端命令行客户端](远端实验.md)提交指定项目包，取回记录后从保存点继续。连接由用户给定的 Docker context 管理。默认桌面程序只做本地计算。

在已安装相应 PyTorch 版本的环境中运行 `python -m virtlab hardware` 检查图形和训练设备。要接入自己的训练脚本，可用 [DemonstrationDataset 和 TorchPolicy](PyTorch.md) 读取同步样本、执行反向传播与导出权重。桌面版右键训练检查点可以导出 PyTorch 权重，在「仿真 → 加载策略」中重载可信的 VirtLab 权重。

## 数据、权限与恢复

- `project.virtlab` 是本地 SQLite 数据库。场景、规则和机器人引用随每次修改生成版本。训练与历史记录固定引用当时的数据。已导入的模型位于 `assets/`，策略和检查点位于 `jobs/`，已发布技能位于 `skills/`。
- `backups/` 中的自动备份仅含数据库。迁移时应使用「导出轻量项目包」或「导出完整实验包」。轻量包可继续编辑并使用技能。完整包会带上所选记录、相应的训练输入和可用检查点。只在有权分享时附带模型。导入请选空目录。
- 本地和远端共用[项目包上限](../virtlab/bundle_limits.py)。清单也计入总数，最多 110,000 个文件、解压后合计 1 GiB。超限时导出会失败并保留旧文件。只需复查某次运行时可选择按运行导出。
- 用户偏好存放在 `~/.virtlab/preferences.json`。聊天与草稿随项目保存，关闭布局恢复仍会保留它们。导出的项目包不带布局。服务密钥只在当前应用进程中使用。导出会拦截常见密钥字段与令牌形式，仍请避免在名称、备注或对话中粘贴凭据。
- 通过「仿真 → 评测规则」核对观测、时限和稳定时长。研究 Agent 可以提交提议，只有人确认后才会创建正式新版本。已启动的训练保留原条件。示范标签不会改动原始物理评分。
- 默认抓放需双指将方块抬起至少 5 cm，完整放入盒内再松开，在盒底稳定 0.5 秒，全程不能碰到盒沿。提前松夹后仅靠下落进入盒中不算成功，可以重新抓起再正确放置。详见[评分反例](验收/scoring.json)。
- 切换项目保留运行中的训练。退出时会列出本次打开的项目中仍在运行的任务。可在常规设置中选择让训练继续，或请求暂停。续训以已完成的一轮为边界。若最新检查点损坏、模型缺失或版本不兼容，请保留项目原件并查看任务提示和 `jobs/<任务号>/worker.log`。

## 从源码启动

在仓库根目录使用 Python 3.12、uv 和支持 C++20 的本机编译器。下面的命令使用独立的 `.dev` 环境，保留项目原有的 `.venv`。依赖由 [uv.lock](../uv.lock) 固定。构建脚本读取 MuJoCo 和 nlohmann/json 的头文件，后者在开发依赖中。保留默认开发依赖。修改 C++ 源文件、切换版本或更新 MuJoCo 后，请重新编译并重启工作台。

```sh
UV_PROJECT_ENVIRONMENT=.dev uv sync --locked
.dev/bin/python scripts/build_native.py
.dev/bin/python -m virtlab
```

以上为无需 PyTorch 的基础环境。Apple Silicon 上要复现本次含 PyTorch 的发行版，另执行 `uv pip install --python .dev/bin/python -r scripts/requirements-mps.txt`。源码直接首次启动会生成抓放示例。若需要包含三条训练历史的完整示例，可在一个全新目录执行以下两条命令。打包版已经包含训练历史。

```sh
.dev/bin/python -m virtlab -p build/tutorial init --training
.dev/bin/python -m virtlab -p build/tutorial gui
```

### 无界面运行

下面是一轮独立实验。请在新目录初始化一次，之后可以反复查询、评测和导出。已安装 Mac 应用时，也可用 `run_virtlab_cli() { dist/VirtLab.app/Contents/MacOS/VirtLab "$@"; }` 替换第一行。

```sh
run_virtlab_cli() { .dev/bin/python -m virtlab "$@"; }
lab="build/cli-lab"
run_virtlab_cli -p "$lab" init --examples
run_virtlab_cli -p "$lab" status
run_virtlab_cli -p "$lab" edit '{"bin":{"size":[0.28,0.18,0.10]}}' --preview
run_virtlab_cli -p "$lab" branch RUN_002 3.80 --offset 0 0.04
run_virtlab_cli -p "$lab" train bc --iterations 6 --seed 7 --wait
run_virtlab_cli -p "$lab" train ppo --iterations 8 --seed 42 --wait
run_virtlab_cli -p "$lab" evaluate BC_001 --iteration 1 --seeds 20001 20002
run_virtlab_cli -p "$lab" evaluate BC_001 --seeds 20001 20002
run_virtlab_cli -p "$lab" evaluate PPO_002 --seeds 20001 20002
run_virtlab_cli -p "$lab" dataset build/demo.zip EP_006 --stride 50
run_virtlab_cli -p "$lab" pack build/branch.vlab --run BR_002
run_virtlab_cli -p build/restored unpack build/branch.vlab
```

去掉 `--wait` 可独立运行训练进程。使用相同的 `run_virtlab_cli -p "$lab"` 前缀调用 `status`、`metrics PPO_002`、`pause PPO_002`、`resume PPO_002` 和 `stop PPO_002` 管理任务。评测时使用 `--initial` 选训练前策略。用 `inspect go2` 只检查模型，`-p "$lab" import go2` 写入项目，`-p "$lab" robot` 运行已匹配的独立控制器。也可用 `go2_menagerie`、`panda` 和 `mjx_panda`。

### Agent 和插件

内置离线助手按工作区解析一组中英文命令。联网服务可在「设置 → Agent」配置。填入兼容聊天补全服务的基础地址，应用追加 `/models` 或 `/chat/completions`。只接受 HTTPS 或本机回环 HTTP。发送到外部服务前会显示目的地址和受限的工作区上下文。服务返回的动作建议还须通过客户端校验。

外部程序可以使用一行一个 JSON 对象的标准输入输出接口。以下命令只预览一次改动。

```sh
printf '%s\n' '{"id":1,"method":"preview","params":{"changes":{"bin":{"size":[0.28,0.18,0.10]}}}}' | .dev/bin/python -m virtlab -p build/cli-lab agent modeler
```

| 角色 | 只读工具 | 显式增加 `--write` 后可用 |
| --- | --- | --- |
| `modeler` | `scene`、`sources`、`repair`、`preview` | `apply` 需传入预览返回的 `base` 与原改动。冲突会被拒绝。 |
| `robot` | `observe` 读取指定轨迹帧中获准的键 | 无额外写权限 |
| `researcher` | `experiments`、`progress` | `reward`、`propose_protocol`、`train`。训练还要显式授予 `--iterations`。同一会话共享迭代、时间和存储额度。 |

研究会话按申请轮数扣减 `--iterations`，同时只分配一个活动任务。训练耗时由 `--seconds` 控制，默认为 600 秒，训练文件额度为 128 MiB。两项都在整轮完成后累计检查，可能超出最后一轮的开销。若崩溃后无法核实用量，会话拒绝继续分配，人仍可检查进度并手动恢复。见[预算验证](验收/agent.json)。

工具约束见 [agent.py](../virtlab/agent.py) 和 [assistant_bridge.py](../virtlab/assistant_bridge.py)。这套授权控制应用接口。能直接读写项目目录的本机程序仍受操作系统权限管理。

自定义插件支持 JSON 道具与训练预设。以下示例可另存为 `blue-cube.json`，在「设置 → 插件」导入并启用，再从场景树的加号菜单添加。训练预设把 `type` 改为 `training`，将配置替换成 `{"algorithm":"bc","iterations":6,"seed":7}` 并使用独立 ID。插件不会载入任意脚本。

```json
{
  "id": "blue_cube",
  "name": "蓝色方块",
  "version": 1,
  "type": "box",
  "config": {
    "position": [0.20, 0.15, 0.02],
    "size": [0.04, 0.04, 0.04],
    "mass": 0.08,
    "color": "#3978E8"
  }
}
```

## 测试和本地打包

安装 CMake 3.20 或更高版本后，可单独运行 `.dev/bin/python scripts/check_native.py`。它在 `build/native-tests` 编译并加载独立的动态库，生成场景后运行 CTest。独立宿主会验证抓放、复跑、修正分支和双世界并发。测试目录、旧版存档复核及无 Python 构建方法见 [C++ 平台核心](平台核心.md)。

```sh
.dev/bin/python -m pytest -q
.dev/bin/ruff check virtlab scripts tests
.dev/bin/ruff format --check virtlab scripts tests
.dev/bin/python scripts/check_launch.py artifacts/native --native
.dev/bin/python scripts/check_scoring.py --out artifacts/scoring
.dev/bin/python scripts/benchmark.py --out artifacts/benchmark.json
```

下面的命令重建本次 Apple Silicon 版。录制演示需要 `ffmpeg` 和 `ffprobe`。要打包无 PyTorch 的基础版，去掉 `--torch` 和 `--require-device mps` 并跳过示例权重生成。

```sh
uv pip install --python .dev/bin/python -r scripts/requirements-mps.txt
.dev/bin/python scripts/package.py --torch
.dev/bin/python scripts/check_distribution.py --compact --require-device mps
.dev/bin/python scripts/disk_image.py
.dev/bin/python scripts/pytorch_example.py --out dist/VirtLab-PyTorch.zip
.dev/bin/python scripts/walkthrough.py
```

打包器会重新编译核心，生成含完整训练历史的示例。旧的 `build/example` 会保留为带时间戳的目录，`dist/VirtLab` 和 `dist/VirtLab.app` 会由打包器替换。权重 ZIP 要求新路径。发行检查在临时目录解压并核对应用，写出 ZIP、SHA-256 及 `artifacts/distribution/ui/index.html` 原型对照图册，图册使用相对路径关联原始设计。磁盘映像构建后会以只读方式挂载复验并弹出。

[首版方案](首版方案.md)与[界面标注](原型图/GUI/界面标注.md)保留设计时的原文。算法适用范围和依赖来源见[实现与验收](实现与验收.md)。本次实测环境、未覆盖项和复现步骤见[构建和验收结果](平台核心.md#构建和验收结果)。
