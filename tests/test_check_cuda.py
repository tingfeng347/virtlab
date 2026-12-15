"""Never claim NVIDIA verification from CPU, ROCm or a silently redirected update."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import check_cuda

COMMAND = [sys.executable, str(Path(check_cuda.__file__))]


@pytest.mark.parametrize(
    "device", ["cpu", "auto", "mps", "rocm:0", "cuda", "cuda:01", "cuda:-1", "cuda:０"]
)
def test_cuda_acceptance_requires_explicit_nvidia_ordinal(tmp_path, device):
    out = tmp_path / "evidence"
    assert check_cuda.main(["--device", device, "--out", str(out)]) == 1
    report = json.loads((out / "summary.json").read_bytes())
    assert report["passed"] is False and report["stage"] == "selection"
    assert "cuda:N" in report["error"]
    assert not (out / "training").exists()


def test_existing_output_is_never_overwritten(tmp_path):
    prior = tmp_path / "summary.json"
    prior.write_bytes(b"prior evidence")
    with pytest.raises(SystemExit) as caught:
        check_cuda.main(["--device", "cuda:0", "--out", str(tmp_path)])
    assert caught.value.code and prior.read_bytes() == b"prior evidence"
    assert list(tmp_path.iterdir()) == [prior]


def test_no_visible_cuda_device_is_a_real_cli_failure(tmp_path):
    # Also runs on a CUDA-equipped host without touching its global settings.
    result = subprocess.run(
        [*COMMAND, "--device", "cuda:0", "--out", str(tmp_path)],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
        capture_output=True,
        text=True,
        timeout=150,
    )
    report = json.loads((tmp_path / "summary.json").read_bytes())
    assert result.returncode == 1 and not report["passed"]
    assert report["stage"] == "runtime" and "CUDA" in report["error"]
    assert json.loads(result.stdout) == report
    assert not (tmp_path / "training").exists()


@pytest.mark.parametrize(
    "cuda, hip, available, index, error",
    [
        (None, None, False, 0, "no NVIDIA CUDA runtime"),
        (None, "6.3", True, 0, "ROCm/HIP"),
        ("12.8", None, False, 0, "CUDA unavailable"),
        ("12.8", None, True, 3, "visible device range"),
    ],
)
def test_incompatible_runtime_or_ordinal_cannot_start_training(cuda, hip, available, index, error):
    runtime = SimpleNamespace(
        __version__="test",
        version=SimpleNamespace(cuda=cuda, hip=hip),
        cuda=SimpleNamespace(is_available=lambda: available, device_count=lambda: int(available)),
    )
    with pytest.raises(RuntimeError, match=error):
        check_cuda.hardware(runtime, index, {})


@pytest.mark.parametrize("algorithm", ["bc", "ppo"])
def test_real_dispatch_checks_the_intermediate_device_and_reference(monkeypatch, algorithm):
    pytest.importorskip("torch")
    from virtlab.learning import tensor

    observed = check_cuda.trace_update(algorithm, "cpu")
    assert observed["float32_ops"]["mean"] and observed["max_weight_error"] < 1e-5
    module = observed["module"]
    assert module["gradient_l1"] > 0 and module["max_action_error"] < 1e-5
    assert module["action_device"] == module["parameter_device"] == module["gradient_device"] == "cpu"
    # Identical arithmetic and weights are insufficient if they were computed
    # on the wrong backend. Redirect the factory without requiring a GPU.
    factory = tensor._factory
    monkeypatch.setattr(tensor, "_factory", lambda _: factory("cpu"))
    with pytest.raises(RuntimeError, match="expected float32 storage on cuda:0, got cpu"):
        check_cuda.trace_update(algorithm, "cuda:0")


def test_numpy_only_math_is_not_an_accelerator_pass(monkeypatch):
    pytest.importorskip("torch")
    from virtlab.learning import algorithms, tensor

    monkeypatch.setattr(tensor, "bc_update", lambda *args, device: algorithms.bc_update(*args))
    with pytest.raises(RuntimeError, match="missing operations"):
        check_cuda.trace_update("bc", "cuda:0")


def test_detached_module_output_is_rejected_even_when_actions_are_correct(monkeypatch):
    pytest.importorskip("torch")
    from virtlab.pytorch.policy import TorchPolicy

    forward = TorchPolicy.forward
    monkeypatch.setattr(
        TorchPolicy, "forward", lambda self, x: forward(self, x).detach().requires_grad_()
    )
    with pytest.raises(RuntimeError, match="backward did not produce a gradient"):
        check_cuda.check_policy("ppo", [0.0, 0.0], "cpu")


@pytest.mark.integration
def test_real_nvidia_device_runs_complete_acceptance(tmp_path):
    torch = pytest.importorskip("torch")
    if torch.version.hip or not torch.version.cuda or not torch.cuda.is_available():
        pytest.skip("No NVIDIA CUDA device")
    outcome = subprocess.run(
        [*COMMAND, "--device", "cuda:0", "--out", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert outcome.returncode == 0, outcome.stdout + outcome.stderr
    report = json.loads((tmp_path / "summary.json").read_bytes())
    assert report["passed"] and report["stage"] == "complete"
    assert report["runtime"]["capability"] == list(torch.cuda.get_device_capability(0))
    assert report["runtime"]["name"] == torch.cuda.get_device_name(0)
    for experiment in ("tensor", "bc", "ppo"):
        observed = report["runtime"][experiment]
        assert observed["peak_additional_bytes"] > 0 and observed["event_span_ms"] >= 0
    for algorithm, count in (("bc", 6), ("ppo", 8)):
        assert report["runtime"][algorithm]["float32_ops"]["mean"]
        module = report["runtime"][algorithm]["module"]
        assert module["gradient_l1"] > 0 and module["max_action_error"] < 1e-5
        assert (
            module["action_device"]
            == module["parameter_device"]
            == module["gradient_device"]
            == "cuda:0"
        )
        results = report["training"][algorithm]
        assert results["identical_checkpoints"] == count
        assert results["after"] > results["before"]
