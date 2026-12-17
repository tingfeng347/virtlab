# VirtLab

VirtLab 是一款本地机器人仿真工作台。让 Panda 把方块放进收纳盒。碰到盒沿了？回到 3.80 秒，把落点沿 Y 轴挪 4 厘米，再把两次抓放并排播放。

[English](README.en.md) · [界面预览](docs/PREVIEWS.md) · [本地体验](#本地体验) · [操作指南](virtlab/desktop/help.md) · [构建与验收](docs/GUIDE.md)

<a href="docs/PREVIEWS.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/experiments.zh.dark.webp">
  <img src="docs/screenshots/experiments.zh.light.webp" alt="VirtLab · 实验">
</picture>
</a>

## 工作区

| 工作区 | 查看 | 试一试 |
| --- | --- | --- |
| 场景 | 三维场景 | 选中收纳盒，调整它的位置，给机械臂留出落点。 |
| [调试](docs/PREVIEWS.md#调试) | 相机与时间轴 | 拖动时间轴，对照夹爪相机和关节曲线，找到方块碰到盒沿的那一帧。 |
| [训练](docs/PREVIEWS.md#训练) | 策略与检查点 | 用示范训练行为克隆策略，或运行 PPO，查看奖励和成功率曲线。 |
| 数据集 | 示范与标注 | 打开 EP_006，点选放置片段，对照彩色图、深度图和分割图。 |
| [实验](docs/PREVIEWS.md#实验) | 同步回放 | 并排播放原始记录和修正分支，比较两次松开夹爪的时机。 |

## 本地体验

默认安装的[预编译依赖](uv.lock)覆盖 macOS 14+（Apple Silicon）、Linux x86_64（glibc 2.34+）、Linux ARM64（glibc 2.39+）和 Windows x64。

在 macOS 或 Linux 上准备 Python 3.12、uv 和支持 C++20 的编译器。Windows x64 用户可用 [PowerShell 构建脚本](scripts/windows.ps1)。

```sh
git clone https://github.com/tingfeng347/virtlab.git
cd virtlab
UV_PROJECT_ENVIRONMENT=.dev uv sync --locked
.dev/bin/python scripts/build_native.py
.dev/bin/python -m virtlab
```

首次启动会生成抓放示例。打开「调试」，按空格回放，在 4.20 秒附近暂停。点右上角 Agent，选择「新建调试分支」，核对保存点和偏移量后确认。也可以导入宇树 Go2，试试四足机器人起立实验。

[C++20 核心](docs/平台核心.md)负责场景、机器人控制、仿真时钟、实验分支和评分。Python 接入训练算法与 Agent。

Windows 轻量版可从「设置 → 渲染与计算 → 配置 CUDA…」复用已有 Python 环境、按需安装或仅用 CPU。桌面端优先使用通过检测的 NVIDIA CUDA 设备。物理仿真与评分仍在 CPU 上运行。[Windows 11 实机验收](docs/Windows实测.md)覆盖 RTX 3050 Ti Laptop、PyTorch 2.6.0 和 CUDA 12.6。

[PyTorch 接口](docs/PyTorch.md) · [CUDA 与设备选择](docs/硬件适配.md) · [训练方法](virtlab/learning/README.md) · [性能与并行采样](docs/性能与并行仿真实施记录.md) · [验收记录](docs/平台核心.md#构建和验收结果)
