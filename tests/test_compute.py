"""Portable training, explicit backend selection and driver fault isolation."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from virtlab import compute, jobs
from virtlab.__main__ import execute, parser
from virtlab.project import Project


def test_explicit_device_does_not_silently_fall_back(tmp_path, monkeypatch):
    report = compute._cpu_only("No runtime")
    monkeypatch.setattr(compute, "devices", lambda: report)
    project = Project.create(tmp_path / "cpu")
    project.configure(protocol={"timeout": 1})
    cli = parser()
    for key in ("mps", "cuda", "rocm", "xpu:0", "npu:2"):
        with pytest.raises(ValueError, match="No runtime"):
            execute(cli.parse_args(["-p", str(project.root), "train", "ppo", "--device", key]))
    for key in ("gpu", "mps:0", "cuda:-1", "xpu:000", "rocm:4:1", None, {}, False):
        with pytest.raises(ValueError):
            compute.select(key)
    assert not jobs.jobs(project)
    job = execute(
        cli.parse_args(
            [
                "-p",
                str(project.root),
                "train",
                "ppo",
                "--device",
                "auto",
                "--iterations",
                "1",
                "--options",
                '{"batch_size":2}',
                "--wait",
            ]
        )
    )
    task = jobs.get_job(project, job)
    assert task["status"] == "completed"
    assert task["definition"]["compute"] == {**compute.CPU, "requested": "auto"}
    assert "device" not in task["definition"]["options"]
    with pytest.raises(ValueError, match="device once"):
        execute(
            cli.parse_args(
                [
                    "-p",
                    str(project.root),
                    "train",
                    "ppo",
                    "--device",
                    "auto",
                    "--options",
                    '{"device":"cpu"}',
                ]
            )
        )


def test_backends_use_verified_ordinals_and_exclude_broken_kernels(monkeypatch):
    api = SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 2, get_device_name=lambda i: f"GPU {i}"
    )
    torch = SimpleNamespace(
        cuda=api,
        version=SimpleNamespace(hip="6.4", cuda=None),
        xpu=api,
        backends=SimpleNamespace(),
        __version__="2.8",
    )
    monkeypatch.setattr(compute.importlib, "import_module", lambda module: torch)
    monkeypatch.setattr(compute.importlib.util, "find_spec", lambda key: None)

    def check(key):
        if key.endswith(":0"):
            raise RuntimeError("Bad kernel")

    monkeypatch.setattr(compute, "_check_updates", check)
    report = compute.probe()
    monkeypatch.setattr(compute, "devices", lambda: report)
    assert [d["device"] for d in report["devices"]] == ["cpu", "rocm:1", "xpu:1", "torch:cpu"]
    assert compute.select("auto")["device"] == "rocm:1"
    with pytest.raises(ValueError, match="Bad kernel"):
        compute.select("rocm")
    with pytest.raises(ValueError, match="index"):
        compute.select("rocm:256")
    torch.version.hip, torch.version.cuda = None, "12.6"
    assert list(compute._candidates(torch, "rocm")) == []
    assert list(compute._candidates(torch, "cuda"))[-1][:2] == ("cuda:1", "GPU 1")


def test_auto_prioritizes_nvidia_and_preserves_numpy_baseline(monkeypatch):
    report = {"devices": [compute.CPU, {"device": "torch:cpu"}], "unavailable": {}}
    monkeypatch.setattr(compute, "devices", lambda: report)
    assert compute.select("auto")["engine"] == "numpy"
    assert compute.select("torch:cpu")["device"] == "torch:cpu"
    report["devices"].extend([{"device": "xpu:0"}, {"device": "cuda:1"}])
    assert compute.select("auto")["device"] == "cuda:1"


def test_missing_cuda_name_does_not_disqualify_other_devices(monkeypatch):
    def name(index):
        if index in (0, 2):
            raise RuntimeError("Properties unavailable")
        return "Card 1"

    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 3, get_device_name=name),
        version=SimpleNamespace(hip=None, cuda="13.2"),
        backends=SimpleNamespace(),
        __version__="2.15.0",
    )
    monkeypatch.setattr(compute.importlib, "import_module", lambda module: torch)
    monkeypatch.setattr(compute.importlib.util, "find_spec", lambda key: None)

    def check(key):
        if key == "cuda:0":
            raise RuntimeError("Cannot execute on this card")

    monkeypatch.setattr(compute, "_check_updates", check)
    report = compute.probe()
    monkeypatch.setattr(compute, "devices", lambda: report)
    assert compute.select("auto")["device"] == "cuda:1"
    assert compute.select("cuda:1")["name"] == "Card 1"
    assert compute.select("cuda:2")["name"] == "CUDA 2"
    with pytest.raises(ValueError, match="Cannot execute"):
        compute.select("cuda:0")


def test_pinned_runtime_and_portable_cpu(monkeypatch):
    report = compute._cpu_only("No runtime")
    gpu = dict(device="npu:0", name="NPU", engine="torch", precision="float32", torch="2", runtime="2")
    report["devices"].append(gpu)
    monkeypatch.setattr(compute, "devices", lambda: report)
    definition = {"options": {"device": "npu:0"}, "compute": compute.select("npu")}
    compute.validate(definition)
    gpu["torch"] = "3"
    with pytest.raises(ValueError, match="differs"):
        compute.validate(definition)
    with pytest.raises(ValueError, match="pinned"):
        compute.validate({"options": {"device": "npu:0"}})
    monkeypatch.setattr(compute, "devices", lambda: pytest.fail("CPU should not probe drivers"))
    compute.validate({"options": {}})


@pytest.mark.parametrize("exit_code", [0, 1, -6])
def test_isolate_native_driver_output(monkeypatch, exit_code):
    report = {"available": True}

    def run(command, **kw):
        assert kw["timeout"] > 0 and command[-3:] == ["hardware", "--probe", "graphics"]
        return SimpleNamespace(
            returncode=exit_code,
            stdout="info\nVIRTLAB_PROBE=" + json.dumps(report) + "\ndriver cleanup\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", run)
    assert compute._isolated("graphics")["available"] == (exit_code == 0)


def test_unresponsive_driver_keeps_cpu_option(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("probe", 1)

    monkeypatch.setattr(subprocess, "run", timeout)
    assert compute._isolated("compute")["devices"] == [compute.CPU]
