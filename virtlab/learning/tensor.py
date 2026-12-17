"""Optional float32 implementations of the two tabletop policy updates.

Only the optimizer runs on this device. MuJoCo rollouts, random sampling and
portable policies stay on the host. No tensor survives an update boundary.
"""

import re
from functools import partial
from importlib import import_module


def _validate_device(device):
    if not isinstance(device, str) or not re.fullmatch(
        r"(?:torch:)?cpu|mps|(?:cuda|rocm|xpu|npu):(?:0|[1-9][0-9]*)", device
    ):
        raise ValueError("Expected training device cpu, torch:cpu, mps, cuda:N, rocm:N, xpu:N or npu:N")


def _factory(device):
    """Import only for tensor updates, never when loading a portable policy."""
    _validate_device(device)
    backend, _, index = ("cpu" if device == "torch:cpu" else device).partition(":")
    try:
        torch = import_module("torch")
        if backend == "npu":
            import_module("torch_npu")
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"Cannot load PyTorch backend {device}: {exc}") from exc

    # PyTorch exposes both NVIDIA and AMD GPUs via the cuda device string.
    if backend in ("cuda", "rocm"):
        if bool(torch.version.hip) != (backend == "rocm"):
            raise RuntimeError(f"PyTorch build does not match {device}")
        backend = "cuda"
    target = torch.device(backend, int(index)) if index else torch.device(backend)
    # Some builds narrow large ordinal values to an 8-bit device index.
    if index and target.index != int(index):
        raise ValueError(f"Device index out of range: {device}")
    return partial(torch.tensor, dtype=torch.float32, device=target)


def bc_update(weights, targets, optimizer, lr, *, device):
    """Momentum SGD on the demonstrated motion, with host-side JSON state."""
    tensor = _factory(device)
    current = tensor(weights)
    error = tensor(targets) - current
    velocity = 0.15 * tensor(optimizer.get("velocity", 0.0)) + error.mean(dim=0)
    result = current + lr * velocity
    loss = error.square().mean().item()
    optimizer["velocity"] = velocity.cpu().tolist()
    return result.cpu().numpy(), loss


def ppo_update(mean, std, samples, returns, optimizer, lr, *, device):
    """PPO-Clip with the same analytic gradient, Adam and KL limit as NumPy."""
    tensor = _factory(device)
    old = current = tensor(mean)
    samples = tensor(samples)
    returns = tensor(returns)
    # Subtract a common offset first so a constant batch has *exactly* zero
    # advantage even when the float32 reduction would round its mean.
    shifted = returns - returns[0]
    centered = shifted - shifted.mean()
    advantages = centered / centered.square().mean().sqrt().clamp_min(1e-6)
    variance = std**2
    prior = (samples - old).square()

    def ratios():
        delta = prior - (samples - current).square()
        return (delta / (2 * variance)).sum(dim=1).clamp(-40, 40).exp()

    m, v = tensor(optimizer.get("m", 0.0)), tensor(optimizer.get("v", 0.0))
    step = optimizer.get("step", 0)
    for _ in range(3):
        ratio = ratios()
        active = (ratio <= 1.2).where(advantages >= 0, ratio >= 0.8)
        scale = (ratio * advantages * active).unsqueeze(1)
        gradient = (scale * (samples - current)).sum(dim=0) / (len(samples) * variance)
        if gradient.square().sum().item() < 1e-16:
            break
        step += 1
        m, v = 0.9 * m + 0.1 * gradient, 0.999 * v + 0.001 * gradient.square()
        update = (m / (1 - 0.9**step)) / ((v / (1 - 0.999**step)).sqrt() + 1e-8)
        current = (current + lr * update).clamp(-3.0, 3.0)
        if (current - old).square().sum().item() / (2 * variance) > 0.08:
            break
    ratio = ratios()
    objective = (ratio * advantages).minimum(ratio.clamp(0.8, 1.2) * advantages)
    loss = -objective.mean().item()
    optimizer.update(m=m.cpu().tolist(), v=v.cpu().tolist(), step=step)
    return current.cpu().numpy(), loss


def _serve():
    """Private, data-only optimizer protocol for the optional Windows environment."""
    import json
    import site
    import sys

    # Isolated mode ignores PYTHONPATH and the working directory. Standalone
    # Python installs can still have packages installed with pip --user.
    if sys.prefix == sys.base_prefix:
        site.addsitedir(site.getusersitepackages())
    try:
        import torch
    except (ImportError, OSError) as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        return

    cards = []
    if torch.version.cuda and not torch.version.hip and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            cards.append(torch.cuda.get_device_name(i))
    print(json.dumps([torch.__version__, torch.version.cuda, cards]), flush=True)
    for line in sys.stdin:
        try:
            algorithm, args, optimizer, rate, device = json.loads(line)
            update = {"bc": bc_update, "ppo": ppo_update}[algorithm]
            weights, loss = update(*args, optimizer, rate, device=device)
            response = json.dumps([weights.tolist(), loss, optimizer], allow_nan=False)
        except Exception as exc:
            response = json.dumps({"error": str(exc)[:500]})
        print(response, flush=True)


if __name__ == "__main__":
    _serve()
