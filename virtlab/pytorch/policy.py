"""Differentiable Panda policies and a bounded, tensor-only PyTorch exchange format."""

from __future__ import annotations

import io
import json
from pathlib import Path
from pickle import UnpicklingError
from zipfile import BadZipFile, ZipFile

import torch
from torch import nn

from ..learning.policy import KNOTS, Policy, policy_from_data
from ..storage import atomic, encode

_MAX_FILE = 64 * 1024
_MAX_METADATA = 4096


def _smooth(t, start, end):
    u = ((t - start) / (end - start)).clamp(0, 1)
    return u * u * (3 - 2 * u)


class TorchPolicy(nn.Module):
    """A trainable parameter tensor, initially float64 on CPU.

    Construct with the same algorithm and duration when loading a state_dict.
    The portable file helpers below also carry those architecture settings.
    """

    def __init__(self, policy: Policy):
        super().__init__()
        if not isinstance(policy, Policy):
            raise TypeError("Expected a VirtLab Policy")
        self.algorithm, self.duration = policy.algorithm, policy.duration
        self.weights = nn.Parameter(torch.tensor(policy.weights, dtype=torch.float64, device="cpu"))
        self._source = policy.sha256, policy.iteration, policy.training_id

    @classmethod
    def from_policy(cls, policy: Policy) -> TorchPolicy:
        return cls(policy)

    def to_policy(self) -> Policy:
        """Only unchanged weights and architecture retain their training provenance."""
        sha, iteration, training_id = self._source
        weights = self.weights.detach().cpu().double().numpy()
        policy = Policy(self.algorithm, weights, self.duration, iteration, training_id)
        if policy.sha256 != sha:
            return Policy(self.algorithm, weights, self.duration)
        return policy

    def bc_components(self, times: torch.Tensor) -> torch.Tensor:
        """Interpolate progress, spatial residual and raw aperture at times in seconds.

        These pre-clamp outputs allow training the gripper at its physical stops.
        Input shape [...] gives output shape [..., 5].
        """
        if self.algorithm != "bc":
            raise ValueError("Only BC has time-knot components")
        if not isinstance(times, torch.Tensor) or not times.is_floating_point():
            raise ValueError("Expected floating-point times")
        if times.device != self.weights.device:
            raise ValueError("Times and policy must be on the same device")
        u = (times.to(dtype=self.weights.dtype) / self.duration).clamp(0, 1) * (KNOTS - 1)
        i = u.long().clamp(0, KNOTS - 2)
        r = (u - i).unsqueeze(-1)
        return (1 - r) * self.weights[i] + r * self.weights[i + 1]

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """Map [..., time + pick_xyz + place_xyz] to [..., tool_xyz + finger_gap]."""
        if (
            not isinstance(observation, torch.Tensor)
            or not observation.is_floating_point()
            or observation.layout != torch.strided
            or observation.shape[-1:] != (7,)
        ):
            raise ValueError("Expected a floating-point observation tensor of shape [..., 7]")
        if observation.device != self.weights.device:
            raise ValueError("Observation and policy must be on the same device")
        x = observation.to(dtype=self.weights.dtype)
        if not torch.isfinite(x).all():
            raise ValueError("Expected finite observations")
        t, pick, place = x[..., :1], x[..., 1:4], x[..., 4:]
        if self.algorithm == "bc":
            knots = self.bc_components(t.squeeze(-1))
            xyz = pick + knots[..., :1] * (place - pick) + knots[..., 1:4]
            # Choose the inward subgradient at a physical stop so that a closed
            # gripper can learn to open from an all-zero initialization.
            gap = knots[..., 4:]
            gap = torch.where((gap >= 0) & (gap <= 0.08), gap, gap.clamp(0, 0.08))
            return torch.cat((xyz, gap), dim=-1)

        width = (0.047 + 0.026 * self.weights[0]).clamp(0, 0.075)
        clearance = (0.117 + 0.054 * self.weights[1]).clamp(0.056, 0.224)
        xy = pick[..., :2] + (place[..., :2] - pick[..., :2]) * _smooth(t, 4.22, 5.92)
        z = pick[..., 2:]
        height = z + 0.155 * (1 - _smooth(t, 0.42, 2.22)) + clearance * _smooth(t, 3.03, 4.17)
        height = height + (place[..., 2:] + 0.012 - z - clearance) * (
            _smooth(t, 6.02, 6.88) - _smooth(t, 7.63, 8.97)
        )
        gap = 0.075 - (0.075 - width) * (_smooth(t, 2.46, 2.78) - _smooth(t, 7.07, 7.36))
        return torch.cat((xy, height, gap), dim=-1)


from_policy = TorchPolicy.from_policy


def _metadata(policy):
    if (
        type(policy.iteration) is not int
        or policy.iteration > 100_000
        or type(policy.duration) not in (float, int)
        or not isinstance(policy.training_id, str)
        or len(policy.training_id) > 128
        or not policy.training_id.isprintable()
    ):
        raise ValueError("Invalid policy metadata")
    data = policy.as_dict()
    del data["weights"]
    return encode({**data, "sha256": policy.sha256})


def save_weights(policy: Policy | TorchPolicy, path) -> None:
    """Export a portable inference policy, without optimizer state or executable code."""
    if isinstance(policy, TorchPolicy):
        policy = policy.to_policy()
    if not isinstance(policy, Policy):
        raise TypeError("Expected a Policy or TorchPolicy")
    payload = {
        "weights": torch.tensor(policy.weights, dtype=torch.float64, device="cpu"),
        "metadata": torch.tensor(list(_metadata(policy)), dtype=torch.uint8, device="cpu"),
    }
    stream = io.BytesIO()
    torch.save(payload, stream)
    atomic(Path(path), stream.getvalue())


def load_weights(path) -> Policy:
    """Only accept small PyTorch tensor archives produced by save_weights."""
    with Path(path).open("rb") as f:
        raw = f.read(_MAX_FILE + 1)
    if len(raw) > _MAX_FILE:
        raise ValueError("Policy archive is too large")
    try:
        with ZipFile(io.BytesIO(raw)) as archive:
            files = archive.infolist()
            if sum(item.file_size for item in files) > _MAX_FILE or any(
                item.filename.endswith("/constants.pkl") or "/code/" in item.filename for item in files
            ):
                raise ValueError("Expected a small tensor archive without executable code")
        data = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    except (BadZipFile, UnpicklingError, RuntimeError, EOFError, IndexError, KeyError, TypeError) as exc:
        raise ValueError("Invalid PyTorch tensor archive") from exc
    if (
        type(data) is not dict
        or data.keys() != {"weights", "metadata"}
        or any(
            type(v) is not torch.Tensor or v.device.type != "cpu" or v.layout != torch.strided
            for v in data.values()
        )
    ):
        raise ValueError("Expected only weights and metadata tensors")
    weights, metadata = data["weights"], data["metadata"]
    if (
        weights.dtype not in (torch.float32, torch.float64)
        or weights.shape not in ((KNOTS, 5), (2,))
        or metadata.dtype != torch.uint8
        or metadata.ndim != 1
        or not 0 < metadata.numel() <= _MAX_METADATA
    ):
        raise ValueError("Invalid policy tensor dtype or shape")
    payload = bytes(metadata.tolist())
    info = json.loads(payload)
    if not isinstance(info, dict):
        raise ValueError("Invalid policy metadata")
    policy = policy_from_data({**info, "weights": weights.detach().numpy()})
    if payload != _metadata(policy):
        raise ValueError("Policy metadata or checksum mismatch")
    return policy
