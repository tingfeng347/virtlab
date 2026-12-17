"""Independent episode runner. Reward shaping never determines a formal score."""

from collections import Counter
from concurrent.futures import CancelledError
from contextlib import nullcontext
from copy import copy, deepcopy
from pathlib import Path

import numpy as np

from .._experiments import rollout, rollout_limit
from ..physics import default_scene
from ..project import OBSERVATIONS
from ..storage import digest
from .policy import INTERFACE, Policy, load_policy

DEFAULT_TEST_SEEDS = (131, 151, 173, 197, 211)
DEFAULT_REWARD = {
    "touch": 1.0,
    "height": 2.0,
    "lift": 2.0,
    "inside": 4.0,
    "release": 1.0,
    "accuracy": 1.0,
    "collision": -1.5,
}


def randomized_scene(scene, seed, *, split="test"):
    """Return an independent scene, leaving the project and formal run untouched.

    The training offsets fall in a 2 cm L-infinity ball. At least one test offset
    is outside the training ball, up to 3 cm. An additional RNG namespace keeps
    simulator seeds separate from the placement function.
    """
    if split not in ("train", "test"):
        raise ValueError("Expected split='train' or split='test'")
    scene = deepcopy(scene) if scene is not None else default_scene()
    rng = np.random.default_rng([int(seed), 0x564C, int(split == "test")])
    offsets = rng.uniform(-0.02, 0.02, 4)
    if split == "test":
        offsets[rng.integers(4)] = rng.choice([-1, 1]) * rng.uniform(0.0201, 0.03)
    for key, (x, y) in zip(("cube", "bin"), offsets.reshape(2, 2), strict=True):
        px, py, pz = scene[key]["position"]
        scene[key]["position"] = [float(px + x), float(py + y), pz]
    return scene


def reward_weights(custom=None):
    if custom and set(custom) - DEFAULT_REWARD.keys():
        raise ValueError(f"Unknown reward terms: {set(custom) - DEFAULT_REWARD.keys()}")
    weights = {**DEFAULT_REWARD, **(custom or {})}
    if not all(
        isinstance(x, (int, float)) and np.isfinite(x) and abs(x) <= 1e6 for x in weights.values()
    ):
        raise ValueError("Expected finite reward weights")
    return weights


def training_reward(score, weights):
    """Terminal shaped return. Only the training loop obtains these values."""
    terms = {
        "touch": score["touch"],
        "height": min(1.0, max(0.0, score["peak_height"] / 0.155)),
        "lift": score["lifted"],
        "inside": score["inside"],
        "release": score["released"] and score["inside"],
        "accuracy": np.exp(-score["position_error"] / 0.06),
        "collision": score["collision"],
    }
    return float(sum(weights[key] * x for key, x in terms.items()))


def observations(config, required=()):
    allowed = tuple(config.get("observations", OBSERVATIONS))
    unknown = set(allowed) - set(OBSERVATIONS)
    missing = set(required) - set(allowed)
    if unknown:
        raise PermissionError(f"Unauthorised observations: {sorted(unknown)}")
    if missing:
        raise PermissionError(f"Missing authorised observations: {sorted(missing)}")
    return allowed


def world_factory(scene, seed, config):
    from ..physics import PandaWorld

    physics = {k: v for k, v in config.items() if k not in ("model_path", "observations")}
    return PandaWorld(scene=scene, seed=seed, config=physics, model_path=config.get("model_path"))


class Episodes:
    """Reuse a compiled world while resetting *all* random and physical state."""

    def __init__(self, scene=None, config=None):
        self.scene = scene
        self.config = dict(config or {})
        self.allowed = observations(self.config, INTERFACE["observations"])
        self.world = None
        self.timeout = float(self.config.get("timeout", 10.0))
        self.limit = rollout_limit(self.timeout, self.config.get("frequency", 50))

    def run(self, policy, seed, *, split, record=False, profile=None, cancel=None):
        measure = profile.measure if profile else lambda _stage: nullcontext()
        with measure("randomize"):
            scene = randomized_scene(self.scene, seed, split=split)
        with measure("world_compile" if self.world is None else "reset"):
            if self.world is None:
                self.world = world_factory(scene, seed, self.config)
            else:
                self.world.reset(scene=scene, seed=seed)
        world = self.world
        frames = []
        with measure("initial_observation"):
            sample = world.frame() if record else world.observe()

        def channels():
            # Authorized channels are scalars or flat vectors. Keep copies
            # isolated both from mutable policy inputs and from frame fields.
            return {key: copy(sample[key]) for key in self.allowed}

        def advance():
            nonlocal sample
            if cancel and cancel():
                raise CancelledError("CPU sampling cancelled")
            with measure("control_inference"):
                action = list(policy(channels()))
            with measure("world_step"):
                if record:
                    sample.update(obs=channels(), action=action, purpose="evaluation")
                    frames.append(sample)
                    sample = world.step_frame(action)
                    frames[-1]["effective"] = sample["time"]
                else:
                    sample = world.step(action)
            return sample["time"]

        steps = rollout(sample["time"], self.timeout, self.limit, advance)
        if record:
            sample.update(obs=channels(), action=None, purpose="evaluation")
            frames.append(sample)
        with measure("scoring"):
            score = world.score()
        return {
            "seed": seed,
            "scene": scene,
            "scene_sha256": digest(scene),
            "steps": steps,
            "frames": frames,
            "score": score,
            "success": bool(score["success"]),
            "reason": score["reason"],
        }


def evaluate(policy, *, scene=None, config=None, seeds=DEFAULT_TEST_SEEDS, record=True):
    """Evaluate frozen weights on the hold-out split without training callbacks."""
    if isinstance(policy, (str, Path, dict)):
        policy = load_policy(policy)
    seeds = [int(x) for x in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation requires distinct test seeds")
    episodes = Episodes(scene, config)
    trials = [episodes.run(policy, seed, split="test", record=record) for seed in seeds]
    n = sum(t["success"] for t in trials)
    times = [t["score"]["completion_time"] for t in trials if t["success"]]
    return {
        "policy_sha256": policy.sha256 if isinstance(policy, Policy) else None,
        "successes": n,
        "total": len(trials),
        "success_rate": n / len(trials),
        "mean_success_time": float(np.mean(times)) if times else None,
        "mean_energy": float(np.mean([t["score"]["energy"] for t in trials])),
        "failures": dict(Counter(t["reason"] for t in trials if not t["success"])),
        "observations": list(episodes.allowed),
        "split": "test",
        "trials": trials,
    }


def benchmark(directory, **kwargs):
    """Replay the same test conditions before and after training."""
    directory = Path(directory)
    if "seeds" in kwargs:
        kwargs["seeds"] = list(kwargs["seeds"])
    return {
        name: evaluate(directory / file, **kwargs)
        for name, file in [("before", "initial.json"), ("after", "policy.json")]
    }
