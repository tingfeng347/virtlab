"""Compare built-in CPU and CUDA training on the same Panda demonstrations and layouts."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from virtlab import compute
from virtlab.learning import algorithms, evaluate, tensor, train
from virtlab.learning.episodes import Episodes
from virtlab.learning.policy import KNOTS
from virtlab.learning.verify import CONFIG
from virtlab.physics import expert_action

DEVICES = ("cpu", "torch:cpu", "cuda:0")
SEEDS = (7, 42, 113)
LAYOUTS = range(20001, 20033)


def update_times():
    """Time full update calls, including conversions to and from host arrays."""
    rng = np.random.default_rng(42)
    inputs = {
        "bc": (np.zeros((KNOTS, 5)), rng.normal(size=(3, KNOTS, 5))),
        "ppo": (np.zeros(2), 0.8, rng.normal(size=(8, 2)), rng.normal(size=8)),
    }
    result = {}
    for algorithm, args in inputs.items():
        lr = 0.5 if algorithm == "bc" else 0.18
        for device in DEVICES:
            module = algorithms if device == "cpu" else tensor
            update = getattr(module, f"{algorithm}_update")
            kwargs = {} if device == "cpu" else {"device": device}
            samples = []
            for block in range(6):
                start = time.perf_counter()
                for _ in range(40):
                    update(*args, {}, lr, **kwargs)
                if block:
                    samples.append((time.perf_counter() - start) * 1000 / 40)
            result[f"{algorithm}/{device}"] = round(statistics.median(samples), 4)
    return result


def compare(out):
    devices = [compute.select(device) for device in DEVICES]
    out.mkdir(parents=True, exist_ok=False)
    report = {"devices": devices, "update_ms": update_times(), "layouts": list(LAYOUTS), "runs": []}
    for i, seed in enumerate(SEEDS):
        world = Episodes(config=CONFIG)
        demos = []
        for j in range(3):
            trial = world.run(expert_action, seed * 100 + j, split="train", record=True)
            demos.append([{"obs": f["obs"], "action": f["action"]} for f in trial["frames"]])
        for algorithm in ("bc", "ppo"):
            for device in DEVICES[i:] + DEVICES[:i]:
                path = f"{algorithm}/{seed}/{device.replace(':', '-')}"
                start = time.perf_counter()
                last = train(
                    algorithm,
                    out / path,
                    config=CONFIG,
                    seed=seed,
                    options={"device": device},
                    demos=demos if algorithm == "bc" else None,
                )
                elapsed = time.perf_counter() - start
                if last.get("device", "cpu") != device:
                    raise RuntimeError(f"Unexpected backend for {path}")
                row = dict(
                    algorithm=algorithm, seed=seed, device=device, path=path, seconds=round(elapsed, 4)
                )
                report["runs"].append(row)
                print(path, row["seconds"], flush=True)
    # Finish training every policy before evaluating any held-out layout.
    for row in report["runs"]:
        result = evaluate(out / row["path"] / "policy.json", config=CONFIG, seeds=LAYOUTS, record=False)
        row.update(
            successes=result["successes"],
            failed_seeds=[t["seed"] for t in result["trials"] if not t["success"]],
            policy_sha256=result["policy_sha256"],
        )
        print(row["path"], row["successes"], "/", len(LAYOUTS), flush=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for results and policies")
    compare(parser.parse_args().out.resolve())
