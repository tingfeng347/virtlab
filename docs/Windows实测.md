# Windows 11 原生验收与设备选择

2026 年 12 月 16 日 · VirtLab 0.1.0 · 基于 `953aca53` 和本次工作区修复 · [测量记录与文件摘要](验收/windows-native-cu126.json)

本文保留性能改造前的 Windows 验收和设备对照。后续范围见[性能与并行仿真计划](性能与并行仿真计划.md)，实际实现、完整原生前后计时、CPU 并行采样及未通过项见[实施记录](性能与并行仿真实施记录.md)；下文“下一步”为当时判断，不代替新记录的现状。

**内置抓放教学优先提供轻量 CPU 包，需要 PyTorch 训练时选 CUDA 包。下一轮先改善双显卡机器的回放。** 在这台机器上，内置训练的三种后端耗时接近，独显渲染对流畅度的影响大得多。两个版本都保留现有选卡行为。桌面训练对话框在探测通过后优先选 CUDA，命令行默认用 NumPy CPU，OpenGL 由系统选择。

## 这台电脑上怎么用

- 先看「设置 → 渲染 → 当前设备」的悬浮提示。两套源码环境正常启动及重开时均显示 Intel Iris Xe。在训练对话框里选择 CUDA 不会切换已经创建的视口。
- 若使用 Iris Xe 且回放吃力，先关闭「设置 → 渲染 → 阴影」，保留高画质和 4× 抗锯齿。此项只影响显示。需要阴影时再打开。
- 下一步优先在设置中直接显示实际渲染器，并对独显和核显分别检查原生窗口的双窗延迟。建议将高画质双窗 P95 低于 33.3 ms 作为目标，同时保持深度标定和逐帧回放测试通过。独显离屏结果已达标，原生窗口还需单独计时。训练加速可先分析 CPU 采样和仿真开销，等有更大的模型或批量工作负载再评估 CUDA 收益。

## 运行与正确性

实测机器为 Windows 11 专业版 x64 10.0.26300，i7-12700H，16 GiB，Iris Xe 和 RTX 3050 Ti Laptop 4 GiB，NVIDIA 驱动 561.09。使用 MSVC 14.44、CPython 3.12.2、MuJoCo 4.1.0、NumPy 2.5.5、PySide6 6.12.1。可选环境使用 PyTorch 2.6.0+cu126。

| 检查 | 结果 |
| --- | --- |
| MSVC Release / CTest | 10/10 通过。Panda 单世界与并行双世界各运行 500 步，原始和重放都碰沿，3.80 秒处分支修正后成功。 |
| 基础环境 pytest | 487 通过，15 跳过，0 失败。缺少可选 PyTorch 或加速器。 |
| PyTorch 环境 pytest | 535 通过，3 跳过，0 失败。跳过项均依赖 Apple MPS。两套 pytest 覆盖有重叠。 |
| 原生桌面 | 源码启动使用 Qt 的 Windows 窗口，150% 缩放，逻辑尺寸 1586 × 848。首开停在 RUN_002 的 4.20 秒，定位到 3.80 秒并输入中文草稿后关闭，重开恢复了时间和草稿。 |
| CUDA 计算 | BC、PPO 的参数、动作、非零梯度均在 `cuda:0`。与参考策略相比，动作最大绝对误差分别为 2.64×10⁻⁷ 和 4.78×10⁻⁸。 |
| 跨进程续训 | 训练种子 42，第 2 轮结束后暂停。PyTorch CPU 和 CUDA 各自与同设备连续训练比较，BC 6 个、PPO 8 个检查点逐字节相同。两种算法均从 0/4 到 4/4。 |
| 自动微分与权重 | 两种 PyTorch 后端都用 2 个 DataLoader 子进程、1,500 条样本、80 步 SGD，保存、CPU 重载及策略交换后从 0/4 到 4/4。CUDA 使用锁页内存，损失从 0.132617 降到 4.66×10⁻⁹。 |

[项目原有的抓放验收](../virtlab/learning/README.md)在基础环境独立执行。参考控制器 32/32，空动作和持续夹持各 0/32。6 份策略训练前各 0/32，训练后各 32/32，与下方对照实验的 6 份 NumPy 策略文件逐字节一致。15 组共 480 场全部通过逐帧重放核验，包含预期失败的场次。核验覆盖仿真状态、控制量、授权观测、策略动作及最终评分。

## 训练对照

[同任务计时脚本](../scripts/compare_devices.py)使用 7、42、113 三个训练种子，每个种子轮换设备顺序。BC 使用相同的三条示范训练 6 轮，PPO 独立训练 8 轮，每轮采样 8 个回合。18 份最终策略全部训练完成后，分别在 20001 至 20032 的同一组 32 个留出布局上评测。每个算法和后端组合有 96 次评测，共用这些布局。结果只适用于该抓放任务。

| 后端 | BC 训练中位数 | PPO 训练中位数 | BC / PPO 成功次数 | 单次 BC / PPO 更新耗时 |
| --- | ---: | ---: | ---: | ---: |
| NumPy CPU，float64 | 0.9005 s | 7.8852 s | 96/96 · 96/96 | 0.0263 / 0.1076 ms |
| PyTorch CPU，float32 | 0.9212 s | 7.9465 s | 96/96 · 96/96 | 0.0634 / 0.4063 ms |
| PyTorch CUDA，float32 | 0.9065 s | 8.0213 s | 96/96 · 96/96 | 0.2436 / 1.7081 ms |

计时在预热后进行，包含训练内仿真和检查点写入，不含进程冷启动、示范生成和留出评测。单次更新另用固定合成输入测量，包含主机与张量转换，每组 40 次，预热一组后取五组均值的中位数。CUDA 只承担内置策略更新，物理、采样及评分仍在 CPU。相对 NumPy，CUDA 整体耗时分别高约 0.7% 和 1.7%。三次测量范围重叠，数据不支持稳定的训练加速结论。

## 回放与物理

[回放基准](../scripts/benchmark.py)使用 Qt 离屏窗口，1586 × 992，高画质。每个场景预热 10 次，再采集 120 次定位、事件处理和绘制，逐次校验帧缓存与目标时刻。下表为单次更新中位数 / P95，单位毫秒。计时不含启动成本及显示器输出延迟，不能直接换算真实窗口帧率。

| 场景 | Iris Xe | RTX 3050 Ti | 逆序复测中位数，Intel / NVIDIA |
| --- | ---: | ---: | ---: |
| Panda 调试，含侧相机 | 76.69 / 82.59 | 13.76 / 16.05 | 78.53 / 13.84 |
| Panda 双窗 | 78.18 / 87.14 | 11.62 / 13.54 | 78.14 / 11.73 |
| Go2 调试 | 68.18 / 75.15 | 9.99 / 11.34 | 69.79 / 11.14 |
| Go2 双窗 | 142.43 / 156.69 | 5.81 / 6.34 | 146.34 / 5.92 |

本机常规启动选择 Intel，在创建 OpenGL 上下文前导入 PyTorch 则选择 NVIDIA。以实际渲染器字符串归组。`--preload-torch` 仅用于复现实验，其他机器可能仍选同一张卡。普通启动、安装 CUDA 包和选择训练设备都不能保证独显渲染。

另做一组核显设置对照，表内为中位数，单位毫秒。最后恢复默认值复测。关闭阴影后 Go2 双窗耗时下降约 56%，单独调低画质或关闭抗锯齿改善有限。

| Iris Xe 视口设置 | Panda 调试 | Panda 双窗 | Go2 调试 | Go2 双窗 |
| --- | ---: | ---: | ---: | ---: |
| 中画质 | 72.90 | 74.58 | 65.24 | 145.91 |
| 低画质 | 72.88 | 73.83 | 62.13 | 140.18 |
| 高画质，关闭阴影 | 58.40 | 38.99 | 37.65 | 62.45 |
| 高画质，关闭抗锯齿 | 79.05 | 76.36 | 65.87 | 141.76 |
| 高画质，两项均关 | 55.46 | 33.31 | 30.99 | 56.35 |
| 恢复高画质、阴影和 4× MSAA | 75.95 | 78.90 | 67.25 | 141.56 |

不含绘制的 CPU 物理计时预热一次，取后七次的中位数。Panda 模拟 10 秒耗时 130.4 ms，Go2 模拟 4 秒耗时 46.3 ms。两者物理步长 2 ms，控制频率 50 Hz。Windows 上未采集进程峰值常驻内存，JSON 中对应值为 null。

## 交付与修复

| 本地未签名目录 | 总大小 | 实际验证 |
| --- | ---: | --- |
| 轻量版，无 PyTorch | 262 MB | 用 `windows.ps1 -Compact` 构建并检查 CPU 后台任务。 |
| PyTorch 2.6.0 + CUDA 12.6 | 4.07 GB | 在隔离源码副本运行 `package.py --torch` 和 `check_portable.py --require-device cuda:0 --compact`。BC、PPO 均从 0/2 到 2/2，重新导入 .pt 后逐场成绩一致，桌面入口启动的任务也实际使用 CUDA。 |

两版都验证了 GUI 和 CLI 入口、UTF-8 往返、四个机器人变体、碰沿分支、传感器、项目迁移和后台任务。每版离屏采集 4 组各 40 个界面状态，含中文 100%、英文 125% 和 820 × 570 紧凑布局。请保留整个程序目录及 `_internal`。原生窗口启动测试单独使用源码运行。

- Windows 虚拟环境启动器与实际工作进程的 PID 不同。[后台任务](../virtlab/jobs.py)现在直接启动基础解释器并保留虚拟环境，让调度器跟踪实际 PID。
- Windows NVIDIA 的多重采样导致一处深度偏差约 0.382 mm，超出 0.05 mm 容差，另有少量 RGB 分量在不同上下文中相差 1。[标定相机](../virtlab/sensors.py)对该组合使用临时模型和单采样。视口的 MSAA 保留，测试容差未改。两张卡的 RGB、深度、分割均通过。
- [构建脚本](../scripts/windows.ps1)按 PATH 顺序选择首个 uv 和 cl。[打包进程](../scripts/package.py)缩小 Windows DLL 搜索范围，避免打入其他环境的 ICU 和 OpenSSL，修复 QtCore 加载失败。
- 本机 Anaconda 3.12.4 加载 MuJoCo 时出现 WinError 1114，同一 DLL 配合 uv 管理的 CPython 3.12.2 通过。CUDA 环境复用本机已有的 torch 文件并另装依赖，`uv pip check` 通过。未更改系统驱动或已有 Conda 环境。

## 复核步骤

从仓库根目录的 x64 Developer PowerShell 7 运行，准备好 uv、托管的 CPython 3.12、MSVC C++20、CMake 和 Ninja。基础环境和 GPU 环境分开，复跑使用新的输出目录。

```powershell
$env:PYTHONUTF8 = '1'
$env:UV_PYTHON_PREFERENCE = 'only-managed'
$env:UV_PROJECT_ENVIRONMENT = '.dev'
$env:CMAKE_GENERATOR = 'Ninja'
$out = 'artifacts/recheck-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
uv sync --locked --group dev --python 3.12
$base = '.dev/Scripts/python.exe'
& $base scripts/build_native.py
& $base scripts/check_native.py --build "$out/native"
& $base -m pytest -q -rs
& $base -m virtlab.learning.verify "$out/acceptance"
& $base -m virtlab.learning.verify "$out/acceptance" --replay
& $base scripts/check_launch.py "$out/desktop-base" --native
```

以下命令沿用本机已验证的 `.venv-cu126`。若另建环境，先为新路径执行上述锁定同步，再在该环境中安装匹配的 Windows x64 PyTorch CUDA 构建。对含额外 PyTorch 的环境重新执行精确同步会移除额外依赖。

```powershell
$py = '.venv-cu126/Scripts/python.exe'
uv pip check --python $py
& $py -m virtlab hardware
& $py -m pytest -q -rs
& $py scripts/check_launch.py "$out/desktop-cu126" --native
& $py scripts/check_cuda.py --device cuda:0 --out "$out/cuda"
& $py scripts/check_accelerator.py --device torch:cpu --out "$out/torch-cpu"
& $py scripts/check_pytorch.py --device cuda:0 --workers 2 --out "$out/autograd-cuda"
& $py scripts/check_pytorch.py --device torch:cpu --workers 2 --out "$out/autograd-cpu"
& $py scripts/compare_devices.py --out "$out/comparison"
& $py scripts/benchmark.py --out "$out/benchmark.json"
& $py scripts/benchmark.py --preload-torch --out "$out/benchmark-torch.json"
& $py scripts/benchmark.py --preload-torch --out "$out/confirm-torch.json"
& $py scripts/benchmark.py --out "$out/confirm.json"
& $py scripts/benchmark.py --quality low --out "$out/low.json"
& $py scripts/benchmark.py --quality medium --out "$out/medium.json"
& $py scripts/benchmark.py --no-shadows --out "$out/no-shadows.json"
& $py scripts/benchmark.py --msaa 0 --out "$out/no-msaa.json"
& $py scripts/benchmark.py --no-shadows --msaa 0 --out "$out/neither.json"
& $py scripts/benchmark.py --out "$out/high-default.json"
```

## 验收边界

本次只覆盖一台机器。未验证原有 CUDA 13.2 ZIP、从全新 wheel 自动构建 CUDA 包、无开发环境的另一台 Windows 机器、中文输入法候选与提交、实体手柄或真实机器人。MSVC 在 `native/world_score.cpp` 第 11、12 行仍有两处 C4805 警告。
