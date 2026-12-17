# VirtLab

VirtLab is a desktop robotics simulator. Guide a Panda arm through a pick-and-place task. Hit the rim of the bin? Branch from 3.80 seconds, shift the target 4 cm along the Y axis, then replay both attempts side by side.

[中文](README.md) · [Screenshots](docs/PREVIEWS.en.md) · [Run locally](#run-locally) · [User guide](virtlab/desktop/help.en.md) · [Build notes (中文)](docs/GUIDE.md)

<a href="docs/PREVIEWS.en.md">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/experiments.en.dark.webp">
  <img src="docs/screenshots/experiments.en.light.webp" alt="VirtLab · Experiments">
</picture>
</a>

## Workspaces

| Workspace | View | Try it |
| --- | --- | --- |
| Scene | 3D scene | Select the bin and move it within reach of the gripper. |
| [Debug](docs/PREVIEWS.en.md#debug) | Camera and timeline | Scrub the timeline and check the wrist camera and joint traces to find the frame where the block hits the rim. |
| [Training](docs/PREVIEWS.en.md#training) | Policies and checkpoints | Train a policy from demonstrations with behavior cloning, or run PPO and track reward and success rate. |
| Datasets | Episodes and labels | Open EP_006 and select the placement segment to compare RGB, depth and segmentation frames. |
| [Experiments](docs/PREVIEWS.en.md#experiments) | Synced playback | Replay the original run and its branch side by side to compare when the gripper opens. |

## Run locally

The [wheels pinned for the default install](uv.lock) cover macOS 14+ on Apple Silicon, Linux x86_64 (glibc 2.34+), Linux ARM64 (glibc 2.39+) and Windows x64.

On macOS or Linux, install Python 3.12, uv and a C++20 compiler. On Windows x64, use the [PowerShell build script](scripts/windows.ps1).

```sh
git clone https://github.com/tingfeng347/virtlab.git
cd virtlab
UV_PROJECT_ENVIRONMENT=.dev uv sync --locked
.dev/bin/python scripts/build_native.py
.dev/bin/python -m virtlab
```

The first launch creates a pick-and-place example. Open Debug, press Space to play, and pause near 4.20 seconds. Open Agent in the top right and choose the example that creates a debug branch. Check the save point and offset before confirming. For a quadruped task, import the Unitree Go2 model and try the stand-up experiment.

The [C++20 core](native/) manages scenes, robot control, simulation time, branching and scoring. Python hosts the training algorithms and Agent integrations. See the [standalone C++ example](tests/integration/native_panda.cpp).

On Windows Lite, open Settings → GPU & display → Set up CUDA to reuse a trusted Python environment, install on demand, or stay on CPU. The desktop app prefers an NVIDIA CUDA device that passes its compute check. Physics and scoring stay on CPU. [Windows 11 hardware validation](docs/Windows实测.md) covers an RTX 3050 Ti Laptop GPU with PyTorch 2.6.0 and CUDA 12.6.

More documentation in Chinese · [PyTorch API](docs/PyTorch.md) · [CUDA and devices](docs/硬件适配.md) · [Training](virtlab/learning/README.md) · [Validation](docs/平台核心.md#构建和验收结果)
