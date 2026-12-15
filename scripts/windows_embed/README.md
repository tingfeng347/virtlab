# 从 macOS 构建 Windows x64 离线包

在安装了 Git、curl、uv 和 CPython 3.12 的 Mac 上，从仓库根目录运行。构建会读取 [package.py](../package.py) 生成的发行样例 `build/example` 和图标 `build/VirtLab.png`。只使用已检查过的发行样例，`jobs/` 会随包复制。

```sh
PYTHON="$(uv python find --no-project --no-python-downloads 3.12)"
"$PYTHON" -B scripts/windows_embed/build.py --torch
```

- `--torch` 包含官方 PyTorch 2.15.0+cpu，训练时选 `torch:cpu`。省略此参数可构建仅使用 NumPy 优化器的版本。NVIDIA 驱动与 CUDA 请用 [Windows 原生构建脚本](../windows.ps1) 验证。
- `--offline` 复用首次构建留下的 `build/download` 和 `build/cache`。`--source` 可指定另一个 Git 工作区，应用、模型、样例、图标、C++ 源码与 `uv.lock` 均取自该目录。
- 成品在新的 `build/windows-x64-*/` 目录中。解压整个 ZIP 后双击 `VirtLab.exe`，或运行 `VirtLab-CLI.exe hardware`。可用相邻的 `.zip.sha256` 和 `.manifest.json` 检查压缩包与每个文件。

[构建程序](build.py) 固定 [Python 嵌入包](https://www.python.org/downloads/release/python-31210/)、[微软 x64 运行库](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) 和 [PyTorch CPU 轮子](https://download.pytorch.org/whl/cpu/torch/) 的来源与 SHA-256。[tools.lock](tools.lock) 锁定 macOS 构建工具，[torch.lock](torch.lock) 补充 PyTorch 的依赖。更新版本时同步更新哈希和目标 Python 版本，保留包内的许可文件及 `_internal/virtlab/desktop/NOTICE.txt`。公开分发前请核对各组件许可与 Windows 签名要求。

构建会核对 PE 架构、启动器、运行时导出、Python 依赖和 ZIP 内容。Windows 实机的图形驱动、字体与训练仍需单独验证。请在临时项目上测试，保留原始样例。
