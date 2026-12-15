# 用 PyTorch 处理示范和策略

[设备与安装](硬件适配.md) · [训练与评分](../virtlab/learning/README.md) · [模块实现](../virtlab/pytorch) · [从零训练脚本](../scripts/check_pytorch.py)

以下例子在项目根目录、已安装 PyTorch 且编译本地核心的 Python 3.12 环境执行。已有打包版可以直接用界面和内置命令行交换策略。要在自己的 Python 程序中接入 Dataset 和 Module，请使用源码环境。

## 先运行随附示例

在工作台「仿真 → 加载策略」中选择解压后的 `BC_001.pt` 或 `PPO_003.pt`。基础版可以使用同名 JSON。两份权重都来自内置抓放示例，分别对应 BC 第 6 轮和 PPO 第 14 轮。另附一条示范 `EP_006.zip`，包含 500 对观测动作和 10 对采样图像动作。见[导出记录](验收/pytorch-example.json)。

要用 Python 读取，先在仓库根目录运行 `unzip dist/VirtLab-PyTorch.zip -d dist`。保留 `EP_006.zip` 的压缩形式。下例从第一批数据计算动作，同时检查同步相机通道的尺寸。

```python
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from virtlab.pytorch import DemonstrationDataset, from_policy, load_weights

example = Path("dist/VirtLab-PyTorch")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
data = DemonstrationDataset(example / "EP_006.zip", images=True)
batch = next(iter(DataLoader(data, batch_size=4)))
module = from_policy(load_weights(example / "BC_001.pt")).float().to(device)
predicted = module(batch["observation"].to(device))
print(batch["rgb"].shape, batch["depth"].shape, batch["segmentation"].shape)
print(predicted.detach().cpu())
```

这个例子只将数值观测送入策略。相机数据可以单独用于训练视觉模型。要在 Apple Silicon 上运行这一小段前向计算，可把 `device` 改成 `"mps"`。GPU 可见编号与 VirtLab 的训练设备选择规则见[硬件适配](硬件适配.md)。

## 直接训练并导出

使用新的项目路径。下面用第一张可见的 NVIDIA 卡，Apple Silicon 可把 `cuda:0` 换成 `mps`，无独立加速设备用 `torch:cpu`。如果只使用未装 PyTorch 的轻量环境，可用 `cpu` 跑内置训练、评测和 JSON 策略。

```sh
lab=build/torch-lab
python -m virtlab -p "$lab" init --examples
python -m virtlab -p "$lab" train bc --iterations 6 --seed 7 --device cuda:0 --wait
python -m virtlab -p "$lab" train ppo --iterations 8 --seed 42 --device cuda:0 --wait
python -m virtlab -p "$lab" evaluate BC_001 --initial --seeds 20001 20002
python -m virtlab -p "$lab" evaluate BC_001 --iteration 1 --seeds 20001 20002
python -m virtlab -p "$lab" evaluate BC_001 --seeds 20001 20002
python -m virtlab -p "$lab" torch-export BC_001 build/bc.pt
python -m virtlab -p "$lab" torch-export PPO_002 build/ppo-step1.pt --iteration 1
python -m virtlab torch-import build/bc.pt build/bc.json
python -m virtlab -p "$lab" torch-evaluate build/bc.pt --seeds 20001 20002
python -m virtlab -p "$lab" dataset build/camera.zip EP_006 --stride 50
```

- `torch-export` 默认取最后提交的检查点。完成训练后取已核验的终版，`--initial` 和 `--iteration N` 分别取训练前策略和指定轮。校验失败会拒绝导出。
- `torch-import` 把 VirtLab 的张量文件转成可移植的 JSON 策略，目标文件必须是新文件。使用 `run --policy build/bc.json` 创建调试记录。界面也可由「仿真 → 加载策略」直接打开可信的 `.pt` 或 `.json`。
- `torch-evaluate` 按当前项目的场景和协议生成独立评测记录，`evaluate` 使用原训练任务保存的场景和协议。若改动过场景，先核对两者是否具备可比性。种子不能重复。
- 在桌面「训练」页右键选中的检查点，可导出对应轮的 PyTorch 权重。要恢复优化器、随机状态和训练进度，请迁移完整实验包。

## 在自己的训练代码中使用

可直接取出已选示范，用 [DataLoader](https://docs.pytorch.org/docs/2.15/data.html) 拼批，再在主进程传给 [torch.nn.Module](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html)。下面演示一次微调和参数往返。实际训练可参考下一节的完整实验。

```python
import torch
from torch.utils.data import DataLoader

from virtlab.project import Project
from virtlab.pytorch import DemonstrationDataset, from_policy, load_weights, save_weights


def main():
    dataset = DemonstrationDataset(Project("build/torch-lab"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(
        dataset, batch_size=256, shuffle=True, num_workers=2,
        multiprocessing_context="spawn", pin_memory=device.type == "cuda",
    )
    original = load_weights("build/bc.pt")
    model = from_policy(original).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    batch = next(iter(loader))
    x = batch["observation"].to(device, non_blocking=True)
    y = batch["action"].to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    optimizer.step()
    torch.save(model.state_dict(), "build/parameters.pt")

    restored = from_policy(original).float()
    restored.load_state_dict(torch.load("build/parameters.pt", map_location="cpu", weights_only=True))
    save_weights(restored, "build/finetuned.pt")
    print(len(dataset), dataset.episode_ids, loss.item())


if __name__ == "__main__":
    main()
```

在 macOS 上可把设备改为 `torch.device("mps")`。需要多进程时请把例子另存为文件，从项目根目录执行，保留 `__main__` 保护。用交互式解释器时可将 `num_workers` 设为 0 并去掉 `multiprocessing_context`。

### 数据约定

`DemonstrationDataset(project)` 默认读取项目中「参与训练」的示范，显式传 `run_ids=["EP_006"]` 可以指定示范与顺序。`DemonstrationDataset("build/camera.zip", images=True)` 从带图像的导出包按原始时间索引取样。数据集只读取示范，拒绝正式评测记录。项目模式检查当前规则和录制时规则，压缩包检查每条示范携带的规则。只有带后续动作的帧才形成训练样本。导出包内的末帧保留用于核对轨迹。

| 字段 | 单样本内容 |
| --- | --- |
| `observation` | float32 [7]，依次为秒、初始抓点 XYZ、放置点 XYZ。坐标单位米，Z 向上，使用获准的带噪测量。 |
| `action` | float32 [4]，末端目标 XYZ 与手指间距，单位米。 |
| `episode`、`id`、`index` | 批次来源的回合序号、轨迹编号和回合内原始帧号。 |
| `time`、`effective` | 控制命令发出和生效时的仿真时间，单位秒。 |
| `rgb`、`depth`、`segmentation` | 图像模式返回 uint8 [3,H,W]、float32 [H,W] 米、int32 [2,H,W] 对象编号与类型。原始对象映射见 ZIP 清单的 `segmentation_labels`。 |

`TorchPolicy` 接收任意批次维度的 `[..., 7]` 观测，输出 `[..., 4]` 动作。默认 CPU float64 用于无损交换。前向计算和梯度所在设备由模型与输入共同决定。张量策略支持普通 `state_dict`，重新加载需相同结构与时长。修改参数或转换精度导致内容变化时，`to_policy()` 会清除旧训练任务身份和轮次。

### 两种 .pt 文件

`torch.save(model.state_dict(), ...)` 只保存标准参数，供使用相同模型定义的 Python 代码读写。`save_weights` 写出供 VirtLab 使用的交换文件，包含 `weights` 和 `metadata` 两个张量，后者记录算法、接口、时长和策略摘要。导入会检查文件和解压大小、形状、有限值、元数据与摘要，使用 [torch.load](https://docs.pytorch.org/docs/2.15/generated/torch.load.html) 的 `weights_only=True` 和 `map_location="cpu"`。仍请只加载可信文件，摘要不能证明来源。这里不接受任意 Python 对象、TorchScript 或未知网络结构。

## 独立复验 PyTorch 训练

```sh
python scripts/check_pytorch.py --device torch:cpu --workers 2 --out artifacts/my-torch-test
```

脚本从三个真实仿真回合读取 1,500 对样本，以全零 BC 参数为起点，使用 DataLoader、SGD 和自动微分更新 80 次。除动作均方误差外，还拟合沿抓放方向的进度以及未经物理限幅的开度，两个训练目标均只来自示范动作和授权观测。这样可以区分搬运进度与固定偏移，并让闭合到限位的夹爪学会张开。输出目录保留原项目、损失曲线、标准参数字典、交换文件、JSON 及四个留出布局的训练前后成绩。

[CPU 记录](验收/autograd-cpu.json)与 [MPS 记录](验收/autograd-mps.json)均从 0/4 提升到 4/4。该实验单独验证 PyTorch 接口，和[内置算法的 480 回合复核](验收/trials.log)分开统计。
