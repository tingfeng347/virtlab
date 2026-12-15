"""Train the Panda time-knot policy from raw demonstrations using standard PyTorch.

Example: python scripts/check_pytorch.py --device cuda:0 --out artifacts/torch-cuda
This intentionally takes the public Dataset -> DataLoader -> nn.Module ->
autograd -> state_dict route, independently of the built-in BC optimizer.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from virtlab import compute, runs
from virtlab.learning import Policy, randomized_scene
from virtlab.learning.policy import KNOTS
from virtlab.project import Project
from virtlab.storage import atomic, encode

TRAIN = (7, 42, 113)
TEST = (20001, 20002, 20003, 20004)


def collect(project):
    for seed in TRAIN:
        state = project.state()
        state["scene"] = randomized_scene(state["scene"], seed, split="train")
        rid = runs.Episode(project, kind="demo", state=state, seed=seed).finish()
        if not project.run(rid)["result"]["success"]:
            raise RuntimeError(f"Demonstration {rid} failed")
        project.annotate(rid, selected=True)


def check(root, requested, workers):
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    if requested == "cpu":
        raise ValueError("For PyTorch on CPU use --device torch:cpu")
    choice = compute.select(requested)
    if choice["device"] == "cpu":
        choice = compute.select("torch:cpu")
    import torch
    from torch.utils.data import DataLoader

    from virtlab.pytorch import DemonstrationDataset, from_policy, load_weights, save_weights

    torch.manual_seed(42)
    key = choice["device"]
    if key.startswith("npu:"):
        import torch_npu  # noqa: F401

    device = torch.device(key.replace("rocm:", "cuda:").removeprefix("torch:"))
    if device.type in {"cuda", "xpu", "npu"}:
        getattr(torch, device.type).set_device(device)
    project = Project.create(root / "project")
    collect(project)
    dataset = DemonstrationDataset(project)
    # A single full batch of labeled actions fits on the device throughout optimization.
    loader = DataLoader(
        dataset,
        batch_size=len(dataset),
        num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
        pin_memory=device.type == "cuda",
    )
    batch = next(iter(loader))
    observation = batch["observation"].to(device, non_blocking=True)
    action = batch["action"].to(device, non_blocking=True)
    initial = Policy("bc", np.zeros((KNOTS, 5)))
    model = from_policy(initial).float().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=KNOTS, momentum=0.5)
    # Separate progress towards the measured destination from the spatial
    # residual. With only action MSE the model can memorize a fixed XY offset.
    movement = action[:, :2] - observation[:, 1:3]
    direction = observation[:, 4:6] - observation[:, 1:3]
    denom = direction.square().sum(dim=1).clamp_min(1e-10)
    progress = ((movement * direction).sum(dim=1) / denom).clamp(0, 1)
    mse = torch.nn.functional.mse_loss
    history = []
    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(observation)
        values = model.bc_components(observation[:, 0])
        loss = mse(prediction, action) + 0.25 * (
            mse(values[:, 0], progress) + mse(values[:, 4], action[:, 3])
        )
        loss.backward()
        if model.weights.grad is None or any(
            t.device != model.weights.device
            for t in (action, observation, prediction, model.weights.grad)
        ):
            raise RuntimeError("Unexpected forward or gradient device")
        optimizer.step()
        history.append(loss.item())
    if not np.isfinite(history).all() or history[-1] >= history[0]:
        raise RuntimeError("Autograd did not improve the training loss")

    # Recover in a fresh module on CPU with just its standard parameter dictionary.
    state_file = root / "state_dict.pt"
    torch.save(model.state_dict(), state_file)
    copy = from_policy(initial).float()
    copy.load_state_dict(torch.load(state_file, map_location="cpu", weights_only=True))
    save_weights(copy, root / "policy.pt")
    learned = load_weights(root / "policy.pt")
    if learned.sha256 != model.to_policy().sha256:
        raise RuntimeError("Weights changed during transfer")
    learned.save(root / "policy.json")
    scores = {}
    for name, policy in (("before", initial), ("after", learned)):
        trials = runs.evaluate(project, policy.as_dict(), TEST)
        scores[name] = {
            "successes": sum(r["success"] for r in trials),
            "reasons": {r["seed"]: r["reason"] for r in trials},
            "policy_sha256": policy.sha256,
        }
    report = {
        "passed": scores["after"]["successes"] > scores["before"]["successes"],
        "system": platform.platform(),
        "compute": choice,
        "gradient_device": str(model.weights.grad.device),
        "pinned_observations": batch["observation"].is_pinned(),
        "workers": workers,
        "train_seeds": TRAIN,
        "episodes": dataset.episode_ids,
        "samples": len(dataset),
        "updates": len(history),
        "loss_first": history[0],
        "loss_last": history[-1],
        "test_seeds": TEST,
        **scores,
    }
    atomic(root / "loss.json", encode(history))
    atomic(root / "summary.json", json.dumps(report, indent=2, allow_nan=False).encode())
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["passed"]:
        raise RuntimeError("No improvement in held-out physical evaluations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="auto", help="auto, torch:cpu, mps, cuda:N, rocm:N, xpu:N or npu:N"
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("Use a non-negative number of workers")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Choose an empty or new output directory")
    args.out.mkdir(exist_ok=True, parents=True)
    try:
        check(args.out, args.device, args.workers)
    except (RuntimeError, ValueError, ImportError, OSError) as exc:
        parser.exit(1, f"PyTorch: {exc}\n")


if __name__ == "__main__":
    main()
