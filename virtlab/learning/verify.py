"""Reproducible CPU acceptance run. Use python -m virtlab.learning.verify DIR."""

import argparse
import gzip
import hashlib
import json
import platform
from pathlib import Path

import mujoco
import numpy as np

from .._native import library
from ..physics import PandaWorld, default_scene, expert_action
from ..project import DEFAULT_SIM, PROTOCOL
from ..storage import atomic, child, digest, encode
from .episodes import Episodes, evaluate, randomized_scene
from .policy import load_policy
from .storage import read, write
from .train import train

CONFIG = {**DEFAULT_SIM, **{k: v for k, v in PROTOCOL.items() if k != "version"}}


def _record(root, key, trial):
    data = gzip.compress(encode(trial), compresslevel=2, mtime=0)
    path = f"traces/{key}/{trial['seed']}.json.gz"
    atomic(child(root, path), data)
    return {
        "path": path,
        "sha256": hashlib.sha256(data).hexdigest(),
        "seed": trial["seed"],
        "scene_sha256": trial["scene_sha256"],
        "score": trial["score"],
    }


def _test(root, key, policy, seeds):
    result = evaluate(policy, config=CONFIG, seeds=seeds)
    result["trials"] = [_record(root, key, t) for t in result["trials"]]
    write(root / key / "evaluation.json", result)
    print(f"{key}: {result['successes']}/{result['total']}", flush=True)
    return {k: v for k, v in result.items() if k != "trials"}


def _no_release(obs):
    action = expert_action(obs)
    if obs["time"] > 6.9:
        action[3] = 0.0
    return action


def _provenance():
    """Identify the host bindings and the loaded binary as well as its build inputs."""
    packages = Path(__file__).resolve().parents[1]
    native = packages.parent / "native"
    runtime = library()
    hashes = {
        path.relative_to(packages).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for subdir, pattern in (
            ("", "*.py"),
            ("physics", "*.py"),
            ("learning", "*.py"),
            ("robots", "*.py"),
            ("models/panda", "**/*"),
        )
        for path in sorted((packages / subdir).glob(pattern))
        if path.is_file()
    }
    inputs = [
        "CMakeLists.txt",
        "scripts/build_native.py",
        "uv.lock",
        *(
            f"native/{path.name}"
            for path in sorted(native.iterdir())
            if path.suffix in (".cpp", ".h", ".hpp", ".map")
        ),
    ]
    return {
        "files_sha256": hashes,
        "build_sha256": {
            name: hashlib.sha256((packages.parent / name).read_bytes()).hexdigest() for name in inputs
        },
        "runtime": {
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "machine": platform.machine(),
            "platform": platform.platform(),
            "native_abi": runtime.vl_platform_abi(),
            "native_sha256": hashlib.sha256(Path(runtime._name).read_bytes()).hexdigest(),
        },
    }


def verify(root: Path, cases=32, training_seeds=(7, 42, 113)):
    """Freeze inputs before learning, then keep every test episode, including failures."""
    if not 1 <= cases <= 1024 or not training_seeds or len(set(training_seeds)) != len(training_seeds):
        raise ValueError("Choose 1..1024 cases and distinct training seeds")
    root.mkdir(parents=True, exist_ok=False)
    seeds = list(range(20001, 20001 + cases))
    write(
        root / "inputs.json",
        {
            "scene": default_scene(),
            "protocol": PROTOCOL,
            "simulation": DEFAULT_SIM,
            "training_seeds": list(training_seeds),
            "test_seeds": seeds,
            **_provenance(),
        },
    )
    summary = {}
    for seed in training_seeds:
        # Three scripted demonstrations per seed. No screening or filtering
        # by outcomes and no expert data passed to independent episodic PPO.
        demo_runner = Episodes(config=CONFIG)
        demos, sources = [], []
        for i in range(3):
            trial = demo_runner.run(expert_action, seed * 100 + i, split="train", record=True)
            for frame in trial["frames"]:
                frame["purpose"] = "demonstration"
            demos.append(trial["frames"])
            sources.append(_record(root, f"demonstrations/{seed}", trial))
        write(root / f"demonstrations/{seed}/sources.json", {"controller": "expert", "trials": sources})
        for algorithm in ("bc", "ppo"):
            key = f"{algorithm}/{seed}"
            history = []
            train(
                algorithm,
                root / key,
                seed=seed,
                config=CONFIG,
                callback=history.append,
                demos=demos if algorithm == "bc" else None,
            )
            write(root / key / "metrics.json", {"history": history})
    # Freeze *all* policies before the first holdout trial.
    for key, policy in {
        "expert": expert_action,
        "idle": lambda obs: [*obs["ee"], 0.075],
        "no_release": _no_release,
    }.items():
        summary[key] = _test(root, key, policy, seeds)
    for seed in training_seeds:
        for algorithm in ("bc", "ppo"):
            for stage, filename in (("before", "initial.json"), ("after", "policy.json")):
                key = f"{algorithm}/{seed}"
                policy = load_policy(root / key / filename)
                group = f"{key}/{stage}"
                summary[group] = _test(root, group, policy, seeds)
    report = {
        "test_seeds": seeds,
        "training_seeds": list(training_seeds),
        "results": summary,
        "inputs_sha256": digest(read(root / "inputs.json")),
    }
    atomic(root / "summary.json", json.dumps(report, indent=2, allow_nan=False).encode())
    return report


def replay(root: Path):
    """Re-run recorded actions in clean worlds and check every state and final score."""
    report = read(root / "summary.json")
    if digest(read(root / "inputs.json")) != report["inputs_sha256"]:
        raise ValueError("Experiment inputs changed")
    checked = 0
    world = None
    for key, summary in report["results"].items():
        data = read(child(root, f"{key}/evaluation.json"))
        trials = data.pop("trials")
        if data != summary or [t["seed"] for t in trials] != report["test_seeds"]:
            raise ValueError(f"Summary mismatch for {key}")
        if sum(t["score"]["success"] for t in trials) != summary["successes"] or summary["total"] != len(
            trials
        ):
            raise ValueError(f"Incorrect success count for {key}")
        policy = None
        if summary["policy_sha256"]:
            run, stage = key.rsplit("/", 1)
            filename = "initial.json" if stage == "before" else "policy.json"
            policy = load_policy(child(root, f"{run}/{filename}"))
            if policy.sha256 != summary["policy_sha256"]:
                raise ValueError(f"Policy mismatch for {key}")
        for source in trials:
            path = source["path"]
            raw = child(root, path).read_bytes()
            if hashlib.sha256(raw).hexdigest() != source["sha256"]:
                raise ValueError(f"Trace checksum mismatch for {path}")
            t = json.loads(gzip.decompress(raw))
            if (
                digest(t["scene"]) != source["scene_sha256"]
                or t["seed"] != source["seed"]
                or randomized_scene(default_scene(), t["seed"], split="test") != t["scene"]
            ):
                raise ValueError(f"Scene mismatch for {path}")
            if world is None:
                world = PandaWorld(scene=t["scene"], seed=t["seed"], config=CONFIG)
            else:
                world.reset(scene=t["scene"], seed=t["seed"])
            for i, f in enumerate(t["frames"]):
                obs = world.observe()
                if (
                    world.time != f["time"]
                    or any(getattr(world.data, k).tolist() != f[k] for k in ("qpos", "qvel", "ctrl"))
                    or {k: obs[k] for k in summary["observations"]} != f["obs"]
                ):
                    raise ValueError(f"First replay divergence for {path} at step {i}")
                if f["action"] is not None:
                    if policy and list(policy(f["obs"])) != f["action"]:
                        raise ValueError(f"Policy output mismatch for {path} at step {i}")
                    world.step(f["action"])
            if world.score() != source["score"]:
                raise ValueError(f"Score mismatch for {path}")
            checked += 1
        print(f"Replayed {key}: {len(trials)}", flush=True)
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cases", type=int, default=32)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.replay:
        print(f"Verified {replay(args.directory)} trials")
    else:
        verify(args.directory, args.cases)
