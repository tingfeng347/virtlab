"""Run python scripts/check_accelerator.py --device mps --out artifacts/mps."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from virtlab import __version__, compute
from virtlab.learning import benchmark, randomized_scene, train
from virtlab.learning.episodes import Episodes
from virtlab.learning.policy import INTERFACE
from virtlab.learning.storage import read
from virtlab.learning.verify import CONFIG
from virtlab.physics import expert_action
from virtlab.storage import digest, now

TRAIN_SEED, DEMO_SEED, PAUSE = 42, 7, 2
SEEDS = [20001, 20002, 20003, 20004]
ROUNDS = {"bc": 6, "ppo": 8}
SETTINGS = {**CONFIG, "observations": INTERFACE["observations"]}


def learn(root, device, phase):
    """Stop at a committed update boundary without shortening the planned job."""
    demo = read(root / "demo.json")["frames"]
    for algorithm, total in ROUNDS.items():
        result = train(
            algorithm,
            root / algorithm / ("full" if phase == "full" else "resumed"),
            config=SETTINGS,
            seed=TRAIN_SEED,
            options={"device": device},
            iterations=total,
            demos=[demo] if algorithm == "bc" else None,
            callback=(lambda row: row["iteration"] < PAUSE) if phase == "pause" else None,
            resume=phase == "resume",
        )
        expected = PAUSE if phase == "pause" else total
        if result["iteration"] != expected or result.get("device") != device:
            raise RuntimeError(f"{phase}/{algorithm}: expected iteration {expected} on {device}")


def check(root, algorithm, scenes):
    full, resumed = root / algorithm / "full", root / algorithm / "resumed"
    count = ROUNDS[algorithm]
    paths = [f"checkpoints/step_{i:06d}.json" for i in range(1, count + 1)]
    for path in ["initial.json", "policy.json", *paths]:
        if (full / path).read_bytes() != (resumed / path).read_bytes():
            raise RuntimeError(f"{algorithm}: resumed {path} differs from uninterrupted training")
    result = {
        "identical_checkpoints": count,
        "last_checkpoint_sha256": hashlib.sha256((resumed / paths[-1]).read_bytes()).hexdigest(),
    }
    for stage, scores in benchmark(resumed, config=SETTINGS, seeds=SEEDS, record=False).items():
        trials = scores["trials"]
        if {t["seed"]: t["scene_sha256"] for t in trials} != scenes:
            raise RuntimeError(f"{algorithm}/{stage}: test scenes changed")
        result[stage] = {k: scores[k] for k in ("policy_sha256", "successes", "total")}
        result[stage]["reasons"] = {t["seed"]: t["reason"] for t in trials}
        print(f"{algorithm} {stage}: {scores['successes']}/{scores['total']}", flush=True)
    return result


def verify(root, device):
    start = time.perf_counter()
    started = now()
    try:
        canonical = compute.canonical(device)
    except ValueError:
        canonical = None
    if device in ("cpu", "auto") or canonical != device:
        raise ValueError("Select torch:cpu, mps or an explicit cuda:N, rocm:N, xpu:N or npu:N")
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError(f"Expected a new or empty output directory: {root}")
    if device == "mps":
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    meta = compute.select(device)
    if meta["device"] != device or meta["engine"] != "torch":
        raise RuntimeError(f"Expected PyTorch on {device}, got {meta}")
    root.mkdir(parents=True, exist_ok=True)
    demo = Episodes(config=SETTINGS).run(expert_action, DEMO_SEED, split="train", record=True)
    if not demo["success"]:
        raise RuntimeError(f"Reference demonstration failed: {demo['reason']}")
    frames = [{"obs": f["obs"], "action": f["action"]} for f in demo["frames"]]
    with (root / "demo.json").open("x", encoding="utf-8") as f:
        json.dump({"seed": DEMO_SEED, "scene_sha256": demo["scene_sha256"], "frames": frames}, f)

    phases = {}
    for phase in ("full", "pause", "resume"):
        print(f"{device} · {phase}", flush=True)
        tick = time.perf_counter()
        process = multiprocessing.get_context("spawn").Process(target=learn, args=(root, device, phase))
        process.start()
        process.join()
        if process.exitcode:
            raise RuntimeError(f"{phase} process exited with status {process.exitcode}")
        phases[phase] = {"pid": process.pid, "seconds": round(time.perf_counter() - tick, 3)}

    scenes = {seed: digest(randomized_scene(None, seed)) for seed in SEEDS}
    results = {algorithm: check(root, algorithm, scenes) for algorithm in ROUNDS}
    failures = [
        f"{name}: held-out success count did not increase"
        for name, scores in results.items()
        if scores["after"]["successes"] <= scores["before"]["successes"]
    ]
    report = {
        "passed": not failures,
        "failures": failures,
        "virtlab": __version__,
        "compute": meta,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "mujoco": mujoco.__version__,
        "started_utc": started,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "settings": SETTINGS,
        "training_seed": TRAIN_SEED,
        "bc_demo_seed": DEMO_SEED,
        "paused_after": PAUSE,
        "processes": phases,
        "test_scene_sha256": scenes,
        "results": results,
        "limits": [
            "Only policy updates run on the selected device. Physics and evaluation use the CPU.",
            "One training seed and four held-out scenes on this host. Timings include process startup.",
            "Resume is checked at an update boundary, not during a partial rollout.",
        ],
    }
    with (root / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(root / "summary.json", flush=True)
    if failures:
        raise RuntimeError("; ".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, help="torch:cpu, mps, cuda:0, rocm:0, xpu:0 or npu:0")
    parser.add_argument("--out", required=True, type=Path, help="New or empty output directory")
    args = parser.parse_args()
    try:
        verify(args.out.expanduser().resolve(), args.device)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"check_accelerator: {error}\n")
