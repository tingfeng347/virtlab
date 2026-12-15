"""Package checked PyTorch weights and a camera demonstration from the built-in example."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

GUIDE = """# VirtLab · PyTorch

Mac 桌面版在「仿真 → 加载策略」里直接选 BC_001.pt 或 PPO_003.pt。
使用未安装 PyTorch 的基础版时可选同名 JSON。请保留全部项目记录以便继续训练。
这两个策略都来自内置的 Panda 桌面抓放示例。成绩在 summary.json，使用相同的 4 个留出布局。
它们是演示用的小型控制器，不能用于真实机器人。

已导出的示范 EP_006.zip 含数值、动作、标注、彩色、深度和分割。
每 50 个控制周期采样一次图像并保留末帧。最后一帧没有后续动作。
在 VirtLab 项目根目录和已安装 PyTorch 的环境里运行下列代码，把 example 改为解压路径。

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

完整的可重复实验见仓库 docs/PyTorch.md 和 scripts/check_pytorch.py。
"""


def build(sample, out):
    from virtlab import graphics

    graphics.configure()
    import torch
    from torch.utils.data import DataLoader

    from virtlab import jobs, runs
    from virtlab.learning import load_policy
    from virtlab.project import Project
    from virtlab.pytorch import DemonstrationDataset, from_policy, load_weights, save_weights
    from virtlab.sensors import export_dataset

    if out.exists():
        raise FileExistsError(f"Choose a new archive path: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        project = Project(shutil.copytree(sample, Path(tmp) / "project"))
        folder = Path(tmp) / "VirtLab-PyTorch"
        folder.mkdir()
        path = folder / "EP_006.zip"
        export_dataset(project, ["EP_006"], path, image_stride=50)
        images = DemonstrationDataset(path, images=True)
        dataset = DemonstrationDataset(path)
        batch = next(iter(DataLoader(images, batch_size=len(images))))
        actions = next(iter(DataLoader(dataset, batch_size=len(dataset))))
        if not torch.equal(batch["observation"], actions["observation"][batch["index"]]):
            raise RuntimeError("Image timing mismatch")
        seeds = [20001, 20002, 20003, 20004]
        report = dict(
            torch=str(torch.__version__),
            camera="camera",
            demonstration=images.episode_ids,
            samples=len(dataset),
            image_action_pairs=len(images),
            test_seeds=seeds,
            policies={},
        )
        for job in ("BC_001", "PPO_003"):
            policy, state, source = jobs.snapshot(project, job)
            save_weights(policy, folder / f"{job}.pt")
            policy.save(folder / f"{job}.json")
            loaded = load_weights(folder / f"{job}.pt")
            if (
                loaded.sha256 != policy.sha256
                or load_policy(folder / f"{job}.json").sha256 != policy.sha256
            ):
                raise RuntimeError(f"Changed policy: {job}")
            module = from_policy(loaded).float()
            predicted = module(actions["observation"])
            if predicted.shape != actions["action"].shape or not torch.isfinite(predicted).all():
                raise RuntimeError(f"Invalid output: {job}")
            scores = runs.evaluate(project, loaded.as_dict(), seeds, state=state)
            if not all(row["success"] for row in scores):
                raise RuntimeError(f"Expected successful sample: {job}")
            report["policies"][job] = {**source, "results": [r["reason"] for r in scores]}
        (folder / "README.md").write_text(GUIDE, encoding="utf-8")
        (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        with ZipFile(out, "x", compression=ZIP_DEFLATED) as archive:
            for file in sorted(folder.iterdir()):
                archive.write(file, f"{folder.name}/{file.name}")
        with ZipFile(out) as archive:
            if archive.testzip():
                raise RuntimeError("ZIP verification failed")
        with out.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        out.with_suffix(out.suffix + ".sha256").write_text(f"{sha}  {out.name}\n", encoding="ascii")
        print(json.dumps({**report, "sha256": sha}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/VirtLab-PyTorch.zip")
    args = parser.parse_args()
    build(ROOT / "build/example", args.out)
