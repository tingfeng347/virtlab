"""Headless training. Each update ends at a restartable episode boundary."""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import mujoco
import numpy as np

from ..physics import default_scene
from ..storage import digest
from . import tensor
from .algorithms import bc_update, encode_demos, explore, ppo_update
from .episodes import Episodes, reward_weights, training_reward
from .policy import CHECKPOINT, KNOTS, Policy, load_policy
from .storage import read, write

DEFAULTS = {
    "bc": {"learning_rate": 0.5, "batch_size": 8},
    "ppo": {"learning_rate": 0.18, "batch_size": 8, "reward": {}},
}


def _options(algorithm, options):
    if algorithm not in DEFAULTS:
        raise ValueError("Algorithm must be 'bc' or 'ppo'")
    unknown = set(options or {}) - DEFAULTS[algorithm].keys() - {"device"}
    if unknown:
        raise ValueError(f"Unsupported {algorithm} options: {unknown}")
    values = {**DEFAULTS[algorithm], **(options or {})}
    device = values.pop("device", "cpu")
    tensor._validate_device(device)
    # Preserve legacy NumPy fingerprints and distinguish every tensor backend.
    if device != "cpu":
        values["device"] = device
    size = values["batch_size"]
    if not isinstance(size, int) or not (1 if algorithm == "bc" else 2) <= size <= 4096:
        raise ValueError("Invalid training batch size")
    if not 0 < values["learning_rate"] <= 1:
        raise ValueError("Expected learning_rate in (0, 1]")
    if algorithm == "ppo":
        values["reward"] = reward_weights(values["reward"])
    return values


def _bc_inputs(demos, timeout, latest=None):
    """Identify the exact source samples, independent of native interpolation rounding."""
    fingerprints = []
    targets, duration = encode_demos(demos, timeout, fingerprints=fingerprints)
    version = read(latest).get("bc_input_schema", 1) if latest else 2
    if version == 1:
        # An existing job must keep its original target-based identity.
        return targets, duration, targets
    if version != 2:
        raise ValueError("Unknown demonstration input schema")
    return targets, duration, {"schema": version, "knots": KNOTS, "samples_sha256": fingerprints}


def _training_id(algorithm, scene, config, options, seed, targets, duration):
    settings = dict(config)
    # Preserve the trainer identity of legacy jobs, whose saved settings did
    # not distinguish release above the bin from release inside the bin.
    if settings.get("release_in_bin") is False:
        del settings["release_in_bin"]
    path = settings.pop("model_path", None)
    path = Path(path) if path else Path(__file__).parents[1] / "models/panda/panda.xml"
    return digest(
        {
            "format": CHECKPOINT,
            "algorithm": algorithm,
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "scene": scene,
            "config": settings,
            "options": options,
            "seed": seed,
            "targets": targets,
            "duration": duration,
        }
    )


def _load_latest(checkpoints, training_id):
    if not checkpoints:
        raise ValueError("Cannot resume from weights only: no trainer checkpoint")
    state = read(checkpoints[-1])
    if state.get("format") != CHECKPOINT or state.pop("digest", None) != digest(state):
        raise ValueError("Incomplete or corrupt trainer state")
    policy = load_policy(state)
    if policy.training_id != training_id:
        raise ValueError("Scene, inputs, engine, seed or trainer settings changed since checkpoint")
    return state, policy


def _batch_ppo(episodes, policy, rng, options, optimizer, update):
    # One latent pair is held for the whole rollout. Keep exploration stable
    # across restarts and taper only by completed updates, not by planned length.
    std = max(0.42, 0.96**policy.iteration)
    samples = explore(policy.weights, std, options["batch_size"], rng)
    rollouts = []
    trial_seeds = rng.integers(0, 2**31, size=(len(samples) + 1) // 2)
    for i, latent in enumerate(samples):
        # Pair antithetic samples on the same geometry and detector seed.
        trial = episodes.run(
            Policy("ppo", latent), int(trial_seeds[i % len(trial_seeds)]), split="train"
        )
        rollouts.append(
            {
                "steps": trial["steps"],
                "reward": training_reward(trial["score"], options["reward"]),
                "success": trial["success"],
            }
        )
    returns = np.array([row["reward"] for row in rollouts])
    weights, loss = update(policy.weights, std, samples, returns, optimizer, options["learning_rate"])
    return weights, loss, rollouts


def train(
    algorithm,
    directory,
    *,
    scene=None,
    config=None,
    demos=None,
    seed=0,
    iterations=None,
    resume=False,
    callback=None,
    options=None,
):
    """Train or continue to an absolute update count, saving before callbacks.

    Pass the original training inputs on resume. At each completed update no
    trajectories or live worlds remain in the learner. A process killed in the
    middle of an update repeats it deterministically from the previous file.
    """
    options = _options(algorithm, options)
    iterations = (6 if algorithm == "bc" else 8) if iterations is None else iterations
    if not isinstance(iterations, int) or not 1 <= iterations <= 100_000:
        raise ValueError("Invalid iteration count")
    scene = scene if scene is not None else default_scene()
    config = dict(config or {})
    episodes = Episodes(scene, config)
    root = Path(directory)
    checkpoints = sorted((root / "checkpoints").glob("step_??????.json"))
    if algorithm == "bc":
        latest = checkpoints[-1] if resume and checkpoints else None
        targets, duration, identity = _bc_inputs(demos or [], episodes.timeout, latest)
        weights = np.tile([0, 0, 0, 0.155, 0.075], (KNOTS, 1))
    else:
        if demos:
            raise ValueError("Independent PPO does not consume demonstrations")
        identity, duration, weights = None, episodes.timeout, np.zeros(2)
    training_id = _training_id(algorithm, scene, config, options, seed, identity, duration)
    rng = np.random.default_rng(seed)
    if resume:
        state, policy = _load_latest(checkpoints, training_id)
        rng.bit_generator.state = state["rng"]
        optimizer = state["optimizer"]
        metrics = state["metrics"]
        steps = metrics["steps"]
        policy.save(root / "policy.json")
        if policy.iteration >= iterations:
            if callback:
                callback(metrics.copy())
            return metrics
    else:
        if checkpoints or (root / "policy.json").exists():
            raise FileExistsError("Choose a new job directory or resume the existing run")
        optimizer, steps = {}, 0
        policy = Policy(algorithm, weights, duration, 0, training_id)
        policy.save(root / "initial.json")

    device = options.get("device")
    if device:
        update = partial(tensor.bc_update if algorithm == "bc" else tensor.ppo_update, device=device)
    else:
        update = bc_update if algorithm == "bc" else ppo_update
    while policy.iteration < iterations:
        iteration = policy.iteration + 1
        if algorithm == "bc":
            size = min(options["batch_size"], len(targets))
            batch = rng.choice(len(targets), size, replace=False)
            weights, loss = update(policy.weights, targets[batch], optimizer, options["learning_rate"])
            steps += size * KNOTS
        else:
            weights, loss, rollouts = _batch_ppo(episodes, policy, rng, options, optimizer, update)
            steps += sum(row["steps"] for row in rollouts)
        policy = Policy(algorithm, weights, duration, iteration, training_id)
        if algorithm == "bc":
            trial = episodes.run(policy, int(rng.integers(2**31)), split="train")
            rollouts = [
                {
                    "reward": training_reward(trial["score"], reward_weights()),
                    "success": trial["success"],
                }
            ]

        relative = f"checkpoints/step_{iteration:06d}.json"
        metrics = {
            "algorithm": algorithm,
            "iteration": iteration,
            "iterations": iterations,
            "steps": steps,
            "step_unit": "samples" if algorithm == "bc" else "controls",
            "reward": float(np.mean([row["reward"] for row in rollouts])),
            "success_rate": float(np.mean([row["success"] for row in rollouts])),
            "episodes": len(rollouts),
            "loss": loss,
            "checkpoint": relative,
            "policy_sha256": policy.sha256,
        }
        if device:
            metrics["device"] = device
        if algorithm == "ppo":
            metrics["rollouts"] = rollouts
        state = {
            "format": CHECKPOINT,
            "policy": policy.as_dict(),
            "optimizer": optimizer,
            "rng": rng.bit_generator.state,
            "metrics": metrics,
            "options": options,
            "seed": seed,
        }
        if isinstance(identity, dict):
            state["bc_input_schema"] = identity["schema"]
        write(root / relative, {**state, "digest": digest(state)})
        policy.save(root / "policy.json")
        if callback and callback(metrics.copy()) is False:
            break
    return metrics
