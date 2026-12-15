"""Optional tensor optimizers, portability and real physics continuation."""

import json
import sys
from importlib.util import find_spec

import numpy as np
import pytest

from virtlab.learning import algorithms, load_policy, tensor, train
from virtlab.learning.policy import KNOTS
from virtlab.learning.train import _options
from virtlab.physics import PandaWorld


def test_canonical_device_selection_keeps_old_cpu_options():
    for algorithm in ("bc", "ppo"):
        assert _options(algorithm, {"device": "cpu"}) == _options(algorithm, None)
        assert "device" not in _options(algorithm, None)
        for device in ("torch:cpu", "mps", "cuda:0", "rocm:3", "xpu:1", "npu:12"):
            assert _options(algorithm, {"device": device})["device"] == device
        for device in ("", "auto", "cpu:0", "mps:0", "cuda", "rocm:01", "xpu:-1", "npu:１", 0, None):
            with pytest.raises(ValueError, match="device"):
                _options(algorithm, {"device": device})


def test_unavailable_torch_never_falls_back_or_breaks_cpu_jobs(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    args = dict(iterations=1, config={"timeout": 0.2}, seed=42)
    source = train("ppo", tmp_path / "old", **args)
    cpu = train("ppo", tmp_path / "cpu", options={"device": "cpu"}, **args)
    assert source == cpu and "device" not in cpu
    with pytest.raises(RuntimeError, match="mps"):
        train("ppo", tmp_path / "missing", options={"device": "mps"}, **args)
    assert not (tmp_path / "missing" / "policy.json").exists()


@pytest.fixture(scope="module")
def accelerators():
    torch = pytest.importorskip("torch")
    available = []
    if torch.backends.mps.is_available():
        available.append("mps")
    if torch.cuda.is_available():
        available.append("rocm:0" if torch.version.hip else "cuda:0")
    if getattr(torch, "xpu", None) and torch.xpu.is_available():
        available.append("xpu:0")
    if find_spec("torch_npu"):
        import torch_npu  # noqa: F401  # registers the torch.npu backend

        if torch.npu.is_available():
            available.append("npu:0")
    return available


def test_cuda_and_rocm_are_not_interchangeable():
    torch = pytest.importorskip("torch")
    incompatible = "cuda:0" if torch.version.hip else "rocm:0"
    with pytest.raises(RuntimeError, match=incompatible):
        tensor.bc_update(np.zeros(2), np.ones((2, 2)), {}, 0.5, device=incompatible)


def test_float32_updates_match_numpy_including_optimizer_state(accelerators):
    for device in ["torch:cpu", *accelerators]:
        rng = np.random.default_rng(42)
        reference = actual = np.zeros((KNOTS, 5))
        expected_state, state = {}, {}
        for _ in range(2):
            targets = rng.normal(size=(3, KNOTS, 5))
            reference, loss = algorithms.bc_update(reference, targets, expected_state, 0.5)
            actual, result = tensor.bc_update(actual, targets, state, 0.5, device=device)
            assert result == pytest.approx(loss, abs=2e-6)
            assert actual.dtype == np.float32
            np.testing.assert_allclose(actual, reference, atol=2e-6)
            np.testing.assert_allclose(state["velocity"], expected_state["velocity"], atol=2e-6)

        reference = actual = np.zeros(2)
        expected_state, state = {}, {}
        for std, lr in ((1.0, 0.12), (0.7, 0.5), (0.42, 0.1)):
            samples = algorithms.explore(reference, std, 8, rng)
            rewards = rng.normal(size=len(samples))
            reference, loss = algorithms.ppo_update(reference, std, samples, rewards, expected_state, lr)
            actual, result = tensor.ppo_update(actual, std, samples, rewards, state, lr, device=device)
            assert actual.dtype == np.float32
            np.testing.assert_allclose(actual, reference, atol=2e-6)
            assert result == pytest.approx(loss, abs=2e-6)
            assert state["step"] == expected_state["step"]
            for moment in ("m", "v"):
                np.testing.assert_allclose(state[moment], expected_state[moment], atol=2e-6)

        # No new evidence must not advance Adam, even with existing momentum.
        frozen = state.copy()
        new, loss = tensor.ppo_update(
            actual, std, samples[:7], np.full(7, 0.7), state, lr, device=device
        )
        np.testing.assert_array_equal(new, actual)
        assert state == frozen and loss == 0


@pytest.mark.integration
@pytest.mark.parametrize("algorithm", ["bc", "ppo"])
def test_hardware_checkpoint_survives_resume_and_rejects_cpu(algorithm, accelerators, tmp_path):
    if not accelerators:
        pytest.skip("No tensor accelerator available")
    demos = None
    if algorithm == "bc":
        world, frames = PandaWorld(), []
        while world.time < 10 - 1e-8:
            action = world.expert()
            frames.append({"obs": world.observe(), "action": action})
            world.step(action)
        assert world.score()["success"]
        demos = [frames]

    for device in accelerators:
        root = tmp_path / device.replace(":", "-")
        full, paused = root / "full", root / "paused"
        args = dict(seed=42, iterations=2, demos=demos)
        options = {"device": device, "batch_size": 4}
        baseline = train(algorithm, full, options=options, **args)
        first = train(algorithm, paused, options=options, callback=lambda _: False, **args)
        checkpoint = json.loads((paused / first["checkpoint"]).read_text())
        assert checkpoint["options"]["device"] == first["device"] == device
        assert first["iteration"] == 1
        with pytest.raises(ValueError, match="changed"):
            train(algorithm, paused, options={"batch_size": 4}, resume=True, **args)
        resumed = train(algorithm, paused, resume=True, options=options, **args)
        assert resumed == baseline and load_policy(paused).sha256 == baseline["policy_sha256"]
        assert (paused / resumed["checkpoint"]).read_bytes() == (
            full / baseline["checkpoint"]
        ).read_bytes()
