# 从 macOS 构建 Windows x64 离线包

在安装了 Git、curl、uv 和 CPython 3.12 的 Mac 上，从仓库根目录运行。构建会读取 [package.py](../package.py) 生成的发行样例 `build/example` 和图标 `build/VirtLab.png`。只使用已检查过的发行样例，`jobs/` 会随包复制。

```sh
PYTHON="$(uv python find --no-project --no-python-downloads 3.12)"
"$PYTHON" -B scripts/windows_embed/build.py --cuda
```

每次构建只选一种运行环境。

| 选项 | 归档 | 训练设备 |
| --- | --- | --- |
| `--cuda` | `VirtLab-Windows-x64-CUDA-13.2.zip` | PyTorch 2.15.0+cu132，`cuda:0` 或 `torch:cpu` |
| `--torch` | `VirtLab-Windows-x64-PyTorch.zip` | PyTorch 2.15.0+cpu，`torch:cpu` |
| 省略 | `VirtLab-Windows-x64.zip` | NumPy，`cpu` |

CUDA 版随包提供官方 Windows 轮子中的运行库。在有兼容 NVIDIA 显卡和驱动的 Windows 机器上运行 `VirtLab-CLI.exe hardware`，确认列出了 `cuda:0`。[工作台](../../virtlab/desktop/training.py)会优先选中检测通过的 CUDA 设备，保留用户的手动选择。[命令行训练](../../virtlab/jobs.py)默认使用 `cpu`，要在首张 NVIDIA 卡上训练，添加 `--device cuda:0`。实机 CUDA 检查见 [Windows 原生构建脚本](../windows.ps1) 和 [check_cuda.py](../check_cuda.py)。

- `--offline` 复用首次构建留下的 `build/download` 和 `build/cache`。`--source` 可指定另一个 Git 工作区，应用、模型、样例、图标、C++ 源码与 `uv.lock` 均取自该目录。
- 成品在新的 `build/windows-x64-*/` 目录中。解压整个 ZIP 后双击 `VirtLab.exe`，或运行 `VirtLab-CLI.exe hardware`。可用相邻的 `.zip.sha256` 和 `.manifest.json` 检查压缩包与每个文件。

[构建程序](build.py) 固定 [Python 嵌入包](https://www.python.org/downloads/release/python-31210/)、[微软 x64 运行库](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) 和官方 PyTorch 轮子（[CPU](https://download.pytorch.org/whl/cpu/torch/)、[CUDA 13.2](https://download.pytorch.org/whl/cu132/torch/)）的来源与 SHA-256。[tools.lock](tools.lock) 锁定 macOS 构建工具，[torch.lock](torch.lock) 补充 PyTorch 的依赖。更新版本时同步更新哈希和目标 Python 版本，保留包内的许可文件及 `_internal/virtlab/desktop/NOTICE.txt`。公开分发前请核对各组件许可与 Windows 签名要求，CUDA 版还需核对 [CUDA Toolkit](https://docs.nvidia.com/cuda/archive/13.2.2/eula/index.html) 和 [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.26.0/reference/eula.html) 的条款。

构建会核对 PE 架构、启动器、运行时导出、Python 依赖和 ZIP 内容。PyTorch 版还会按官方轮子的 `RECORD` 核对 DLL 与许可文件的哈希。Windows 实机的图形驱动、字体与训练仍需单独验证。请在临时项目上测试，保留原始样例。
