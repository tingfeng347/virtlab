"""CPU optimisers for task-space behaviour cloning and episodic PPO-Clip."""

import hashlib

import numpy as np

from .policy import KNOTS


def _trajectory(frames, fingerprints=None):
    samples = []
    for frame in frames:
        if frame.get("action") is None:
            continue
        if frame.get("purpose") in ("evaluation", "test", "formal"):
            raise ValueError("Formal evaluation records cannot be trained on")
        obs = frame["obs"]
        samples.append((obs["time"], *obs["pick"], *obs["place"], *frame["action"]))
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 11 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("A demonstration needs at least two finite timed actions")
    if fingerprints is not None:
        # Hash every authorised time, landmark and action before interpolation.
        # Float64 in a prescribed byte order preserves even a one-bit edit.
        fingerprints.append(hashlib.sha256(x.astype("<f8", copy=False).tobytes()).hexdigest())
    times = x[:, 0] - x[0, 0]
    if (np.diff(times) <= 0).any():
        raise ValueError("Demonstration timestamps must increase strictly")
    pick, place = x[:, 1:4], x[:, 4:7]
    movement, gap = x[:, 7:10] - pick, x[:, 10]
    if (gap < -1e-8).any() or (gap > 0.0800001).any():
        raise ValueError("Finger gap must be in metres in [0, 0.08]")

    # Decompose each action into progress along the measured tabletop segment
    # and its exact 3-D residual. A shift in either landmark retargets the path.
    direction = place - pick
    numerator = (movement[:, :2] * direction[:, :2]).sum(axis=1)
    denom = (direction[:, :2] ** 2).sum(axis=1)
    progress = (numerator / np.maximum(denom, 1e-10)).clip(0, 1)
    residual = movement - direction * progress[:, None]
    y = np.column_stack((progress, residual, gap))

    # Align demonstrations by observed gripper transitions when present.
    closed = np.flatnonzero(gap < 0.04)
    if len(closed) and 0 < closed[0] < closed[-1] < len(times) - 1:
        anchors = times[[0, closed[0], closed[-1], -1]]
    else:
        anchors = np.linspace(0, times[-1], 4)
    return times, y, anchors


def encode_demos(demos, timeout, *, fingerprints=None):
    """Register selected episodes in time and space, without simulator state."""
    trajectories = [_trajectory(frames, fingerprints) for frames in demos]
    if not trajectories:
        raise ValueError("BC requires selected demonstrations")
    template = np.median([a for _, _, a in trajectories], axis=0)
    duration = min(float(template[-1]), timeout)
    knots = np.linspace(0, template[-1], KNOTS)
    targets = []
    for times, y, anchors in trajectories:
        query = np.interp(knots, template, anchors)
        targets.append(np.column_stack([np.interp(query, times, v) for v in y.T]))
    return np.array(targets), duration


def bc_update(weights, targets, optimizer, lr):
    """One momentum SGD update on demonstration mean squared error."""
    error = targets - weights
    velocity = 0.15 * np.asarray(optimizer.get("velocity", 0.0)) + error.mean(axis=0)
    optimizer["velocity"] = velocity.tolist()
    return weights + lr * velocity, float(np.mean(error**2))


def explore(mean, std, count, rng):
    """Antithetic samples have the same Gaussian marginals at lower variance."""
    noise = rng.normal(size=((count + 1) // 2, 2))
    return mean + std * np.concatenate((noise, -noise), axis=0)[:count]


def _ppo_clip(mean, old, std, samples, advantages, eps=0.2):
    """The unclipped branch is active unless clipping lowers the surrogate.

    See Schulman et al. 2017, Eq. 7, https://arxiv.org/abs/1707.06347 .
    """
    ratio = np.exp(
        (((samples - old) ** 2 - (samples - mean) ** 2) / (2 * std**2)).sum(axis=1).clip(-40, 40)
    )
    active = np.where(advantages >= 0, ratio <= 1 + eps, ratio >= 1 - eps)
    surrogate = np.minimum(ratio * advantages, ratio.clip(1 - eps, 1 + eps) * advantages)
    grad = (active * ratio * advantages) @ (samples - mean) / (len(samples) * std**2)
    return float(surrogate.mean()), grad


def ppo_update(mean, std, samples, returns, optimizer, lr):
    """One high-level decision per episode, so advantage is centered return.

    Reuse the on-policy batch for up to three clipped-surrogate Adam steps.
    The standard deviation stays fixed inside each update.
    """
    advantages = returns - np.mean(returns)
    advantages /= max(1e-6, np.std(returns))
    old = mean.copy()
    m, v = np.asarray(optimizer.get("m", 0.0)), np.asarray(optimizer.get("v", 0.0))
    step = optimizer.get("step", 0)
    for _ in range(3):
        objective, gradient = _ppo_clip(mean, old, std, samples, advantages)
        if np.linalg.norm(gradient) < 1e-8:
            break
        step += 1
        m, v = 0.9 * m + 0.1 * gradient, 0.999 * v + 0.001 * gradient**2
        update = (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        mean = (mean + lr * update).clip(-3.0, 3.0)
        if np.sum((mean - old) ** 2) / (2 * std**2) > 0.08:
            break
    optimizer.update(m=m.tolist(), v=v.tolist(), step=step)
    objective, _ = _ppo_clip(mean, old, std, samples, advantages)
    return mean, -objective
