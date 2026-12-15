"""Portable, data-only tabletop policies.

Only time and the two initial *measured* landmarks enter either controller.
No policy receives a simulator handle, a terminal score or an object pose.
"""

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..storage import digest
from .storage import read, write

SCHEMA = "virtlab.panda-policy.v1"
CHECKPOINT = "virtlab.training-checkpoint.v1"
INTERFACE = {
    "robot": "panda",
    "frame": "world-z-up",
    "observations": ["time", "pick", "place"],
    "action": ["tool_x_m", "tool_y_m", "tool_z_m", "finger_gap_m"],
    "task": "pick-place",
    "gripper": "parallel-0.08m",
}
KNOTS = 201


def _s(t, start, end):
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u * u * (3 - 2 * u)


def primitive_action(weights, t, pick, place):
    """Task-space template with two learned Gaussian latent coordinates.

    Timing and pointing at the detector targets are a supplied motion prior.
    The gripper and obstacle clearance are learned solely from physics rewards.
    The unsquashed normal is the PPO action. Bounds belong to the actuator map.
    """
    width = min(0.075, max(0.0, 0.047 + 0.026 * float(weights[0])))
    clearance = min(0.224, max(0.056, 0.117 + 0.054 * float(weights[1])))
    descend = _s(t, 0.42, 2.22)
    close = _s(t, 2.46, 2.78)
    lift = _s(t, 3.03, 4.17)
    traverse = _s(t, 4.22, 5.92)
    lower = _s(t, 6.02, 6.88)
    reopen = _s(t, 7.07, 7.36)
    withdraw = _s(t, 7.63, 8.97)
    x, y, z = pick
    bx, by, bz = place
    height = z + 0.155 * (1 - descend) + clearance * lift
    height += (bz + 0.012 - z - clearance) * (lower - withdraw)
    return [
        x + (bx - x) * traverse,
        y + (by - y) * traverse,
        height,
        0.075 - (0.075 - width) * (close - reopen),
    ]


def _interpolate(weights, t: float, duration: float, pick, place):
    # The fifth coordinate is the aperture. The first is a learned blend
    # between the two landmarks, followed by residuals in metres.
    u = min(1.0, max(0.0, t / duration)) * (len(weights) - 1)
    i = min(int(u), len(weights) - 2)
    r = u - i
    a, dx, dy, dz, gap = (1.0 - r) * weights[i] + r * weights[i + 1]
    return [
        float(pick[j] + a * (place[j] - pick[j]) + delta) for j, delta in enumerate((dx, dy, dz))
    ] + [min(0.08, max(0.0, float(gap)))]


@dataclass(frozen=True)
class Policy:
    algorithm: str
    weights: np.ndarray = field(repr=False)
    duration: float = 10.0
    iteration: int = 0
    training_id: str = ""

    def __post_init__(self):
        shape = {"bc": (KNOTS, 5), "ppo": (2,)}.get(self.algorithm)
        w = np.array(self.weights, dtype=np.float64, copy=True)
        if w.shape != shape or not np.isfinite(w).all() or (np.abs(w) > 100).any():
            raise ValueError(f"Invalid {self.algorithm} weights, expected {shape}")
        if not 0.0 < self.duration <= 3600:
            raise ValueError("Invalid policy time scale")
        if not isinstance(self.iteration, int) or self.iteration < 0:
            raise ValueError("Invalid policy iteration")
        w.setflags(write=False)
        object.__setattr__(self, "weights", w)

    def __call__(self, obs: dict) -> list[float]:
        t, pick, place = float(obs["time"]), obs["pick"], obs["place"]
        if self.algorithm == "bc":
            return _interpolate(self.weights, t, self.duration, pick, place)
        return primitive_action(self.weights, t, pick, place)

    def as_dict(self) -> dict:
        return {
            "format": SCHEMA,
            "interface": deepcopy(INTERFACE),
            "algorithm": self.algorithm,
            "weights": self.weights.tolist(),
            "duration": self.duration,
            "iteration": self.iteration,
            "training_id": self.training_id,
        }

    @property
    def sha256(self) -> str:
        return digest(self.as_dict())

    def save(self, path):
        write(Path(path), self.as_dict())


def policy_from_data(data: dict) -> Policy:
    if data.get("format") != SCHEMA or data.get("interface") != INTERFACE:
        raise ValueError("Incompatible policy format or robot interface")
    try:
        return Policy(
            data["algorithm"],
            data["weights"],
            data["duration"],
            data["iteration"],
            data["training_id"],
        )
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed policy") from exc


def load_policy(path) -> Policy:
    """Load final weights or inspect an intermediate training checkpoint."""
    if isinstance(path, dict):
        data = path
    else:
        path = Path(path)
        data = read(path / "policy.json" if path.is_dir() else path)
    if data.get("format") == CHECKPOINT:
        if digest(data.get("policy")) != data.get("metrics", {}).get("policy_sha256"):
            raise ValueError("Checkpoint policy digest mismatch")
        data = data["policy"]
    return policy_from_data(data)
