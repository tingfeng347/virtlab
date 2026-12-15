"""Real PyTorch forward, backward and data-only policy interchange."""

import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from virtlab.learning.policy import KNOTS, Policy

torch = pytest.importorskip("torch")

from virtlab.pytorch.policy import TorchPolicy, from_policy, load_weights, save_weights  # noqa: E402


def _source(algorithm):
    if algorithm == "bc":
        u = np.linspace(0, 1, KNOTS)
        weights = np.stack((u, -0.02 * u, u * 0.04, np.sin(u) * 0.1, 0.1 - u * 0.12), axis=-1)
    else:
        weights = [-0.52, 0.37]
    return Policy(algorithm, weights, duration=9.15, iteration=5, training_id="a" * 64)


@pytest.mark.parametrize("algorithm", ["bc", "ppo"])
@pytest.mark.parametrize(
    "device,dtype",
    [
        ("cpu", torch.float64),
        ("cpu", torch.float32),
        ("mps", torch.float32),
        ("cuda:0", torch.float64),
        ("cuda:0", torch.float32),
    ],
)
def test_actions_gradients_and_standard_optimizers(algorithm, device, dtype):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("No MPS")
    if device == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("No CUDA runtime")
    original = _source(algorithm)
    module = TorchPolicy.from_policy(original).to(device=device, dtype=dtype)
    assert isinstance(module, torch.nn.Module)
    times = [-1.0, 0, 0.51, 2.62, 3.85, 5.42, 6.2, 7.2, 8.1, 8.97, original.duration, 11]
    samples = [[t, 0.38 + i / 500, 0.01, 0.02, 0.5, -0.2, 0.028] for i, t in enumerate(times)]
    expected = np.array(
        [original({"time": x[0], "pick": x[1:4], "place": x[4:]}) for x in samples]
    ).reshape(2, 2, 3, 4)
    x = torch.tensor(samples, dtype=dtype, device=device).reshape(2, 2, 3, 7)
    actual = module(x)
    assert actual.device == x.device and actual.dtype == x.dtype
    assert actual.shape == (2, 2, 3, 4) and module(x[0, 0, 0]).shape == (4,)
    torch.testing.assert_close(module(x[0, 0, 1]), actual[0, 0, 1])
    torch.testing.assert_close(module(x.transpose(1, 2)), actual.transpose(1, 2))
    tolerance = 2e-6 if dtype == torch.float32 else 1e-13
    np.testing.assert_allclose(actual.detach().cpu(), expected, rtol=0, atol=tolerance)

    optimizer = torch.optim.SGD(module.parameters(), lr=0.005)
    optimizer.zero_grad()
    loss = actual.square().mean()
    loss.backward()
    assert torch.isfinite(module.weights.grad).all() and module.weights.grad.abs().sum() > 0
    optimizer.step()
    assert module(x).square().mean() < loss
    fitted = module.to_policy()
    assert not fitted.training_id and fitted.iteration == 0
    assert (fitted.algorithm, fitted.duration) == (algorithm, original.duration)
    assert fitted.sha256 != original.sha256
    other = from_policy(original).to(device=device, dtype=dtype)
    other.load_state_dict(module.state_dict(), strict=True)
    assert other.to_policy().sha256 == fitted.sha256


@pytest.mark.parametrize("algorithm", ["bc", "ppo"])
def test_portable_roundtrip_preserves_exact_source_until_parameters_change(tmp_path, algorithm):
    original = _source(algorithm)
    model = from_policy(original)
    assert model.weights.dtype == torch.float64 and model.weights.device.type == "cpu"
    assert model.to_policy().sha256 == original.sha256
    path = tmp_path / "策略.pt"
    save_weights(original, path)
    tensors = torch.load(path, map_location="cpu", weights_only=True)
    assert set(tensors) == {"weights", "metadata"}
    assert all(type(t) is torch.Tensor and t.device.type == "cpu" for t in tensors.values())
    assert load_weights(path).sha256 == original.sha256
    assert from_policy(load_weights(path)).to_policy().as_dict() == original.as_dict()
    with torch.no_grad():
        model.weights.add_(0.01)
    save_weights(model, path)
    updated = load_weights(path)
    assert updated.sha256 == model.to_policy().sha256 != original.sha256
    assert updated.training_id == "" and updated.iteration == 0


def test_bad_observations_and_updated_weights_are_rejected():
    model = from_policy(_source("ppo"))
    for bad in [
        [0.0] * 7,
        torch.ones(()),
        torch.ones(4, 6),
        torch.ones(7, dtype=torch.long),
        torch.full((7,), float("nan")),
        torch.full((7,), float("inf")),
    ]:
        with pytest.raises(ValueError):
            model(bad)
    with torch.no_grad():
        model.weights[0] = float("nan")
    with pytest.raises(ValueError):
        model.to_policy()


def test_reject_invalid_or_unbounded_archives(tmp_path):
    path = tmp_path / "weights.pt"
    save_weights(_source("ppo"), path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    for bad in (
        {"extra": 123},
        {"weights": [0.0, 1.0]},
        {"weights": torch.ones(2, dtype=torch.long)},
        {"weights": torch.tensor([float("nan"), 1.0])},
        {"weights": torch.tensor([101.0, 0.0])},
        {"weights": torch.zeros(1, 2)},
        {"weights": data["weights"] + 0.01},
        {"metadata": torch.zeros(5000, dtype=torch.uint8)},
        {"metadata": "ppo"},
    ):
        torch.save({**data, **bad}, path)
        with pytest.raises(ValueError):
            load_weights(path)
    info = json.loads(bytes(data["metadata"].tolist()))
    for fields in ({"algorithm": "bc"}, {"iteration": -1}, {"duration": 0}, {"training_id": None}):
        meta = json.dumps({**info, **fields}).encode()
        torch.save({**data, "metadata": torch.tensor(list(meta), dtype=torch.uint8)}, path)
        with pytest.raises(ValueError):
            load_weights(path)
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("archive/data.pkl", bytes(100000))
    with pytest.raises(ValueError):
        load_weights(path)
    torch.save(torch.nn.Linear(7, 4), path)
    with pytest.raises(ValueError):
        load_weights(path)
    with ZipFile(path, "w") as archive:
        archive.writestr("archive/constants.pkl", b"")
    with pytest.raises(ValueError, match="executable"):
        load_weights(path)
    for invalid in (bytes(100000), b"not a checkpoint"):
        path.write_bytes(invalid)
        with pytest.raises(ValueError):
            load_weights(path)


def test_gripper_learns_from_both_physical_stops():
    raw = np.zeros((KNOTS, 5))
    raw[-1, 4] = 0.08
    module = from_policy(Policy("bc", raw))
    observations = torch.zeros(2, 7)
    observations[1, 0] = 10
    aperture = module(observations)[:, 3]
    assert aperture.tolist() == [0.0, 0.08]
    (aperture - 0.04).square().sum().backward()
    assert module.weights.grad[0, 4] < 0 < module.weights.grad[-1, 4]
    times = torch.tensor([[0.0, 5.0], [9.9, 10.0]])
    assert module.bc_components(times).shape == (2, 2, 5)
    with pytest.raises(ValueError, match="Only BC"):
        from_policy(_source("ppo")).bc_components(times)
