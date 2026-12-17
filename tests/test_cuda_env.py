"""External acceleration remains optional and independent of project contents."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from virtlab import compute, cuda_env


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(cuda_env, "home", lambda: tmp_path / "settings")
    monkeypatch.setattr(cuda_env, "supported", lambda: True)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setattr(cuda_env.os, "get_exec_path", lambda: [])
    monkeypatch.setattr(cuda_env, "_registered_pythons", lambda: [])
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    compute.devices.cache_clear()
    yield tmp_path
    compute.devices.cache_clear()


def test_discovery_tries_path_and_registered_python_and_respects_cpu(runtime, monkeypatch):
    default = runtime / "default/python.exe"
    registered = runtime / "registered/python.exe"
    for exe in (default, registered):
        exe.parent.mkdir()
        exe.touch()
    monkeypatch.chdir(default.parent)
    monkeypatch.setattr(cuda_env.os, "get_exec_path", lambda: [".", str(default.parent)])
    monkeypatch.setattr(cuda_env, "_registered_pythons", lambda: [default, registered])
    checks = []

    def probe(path):
        checks.append(path)
        if path == default:
            return compute._cpu_only("CPU-only PyTorch")
        return {"devices": [compute.CPU, {"device": "cuda:0"}], "unavailable": {}}

    monkeypatch.setattr(cuda_env, "probe", probe)
    assert cuda_env.discover()["python"] == str(registered)
    assert checks == [default, registered]
    assert not (cuda_env.home() / "python.json").exists()
    cuda_env.save(None)
    assert len(cuda_env.discover()["devices"]) == 1
    assert checks == [default, registered]
    assert cuda_env.detect()["python"] == str(registered)
    assert json.loads((cuda_env.home() / "python.json").read_text()) == str(registered)


def test_failed_setup_keeps_last_good_selection(runtime, monkeypatch):
    first = runtime / "python.exe"
    first.touch()
    cuda_env.save(first)
    bad = runtime / "broken/python.exe"
    bad.parent.mkdir()
    bad.touch()
    monkeypatch.setattr(cuda_env, "probe", lambda path: compute._cpu_only("failed kernels"))
    with pytest.raises(ValueError, match="failed kernels"):
        cuda_env.choose(bad)
    assert next(cuda_env._candidates()) == first
    with pytest.raises(ValueError, match="python.exe"):
        cuda_env.choose(runtime / "other.exe")


def test_broken_driver_auto_only_falls_back_for_new_jobs(runtime, monkeypatch):
    monkeypatch.setattr(compute.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(cuda_env, "nvidia", lambda: "NVIDIA")
    assert compute.select("auto")["device"] == "cpu"
    assert compute.devices()["nvidia"] == "NVIDIA"
    with pytest.raises(ValueError, match="cuda:0"):
        compute.validate({"options": {"device": "cuda:0"}, "compute": {"device": "cuda:0"}})


def test_install_targets_private_venv_and_verifies_before_saving(runtime, monkeypatch):
    calls = []
    monkeypatch.setattr(cuda_env, "_uv", lambda directory: directory / "uv.exe")
    exe = cuda_env.interpreter(cuda_env.home() / "cu126")

    def run(cmd, **kwargs):
        calls.append(cmd)
        if "venv" in cmd:
            assert Path(cmd[-1]) == exe.parents[1]
            exe.parent.mkdir(parents=True)
            exe.touch()
            (exe.parents[1] / "pyvenv.cfg").touch()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cuda_env.subprocess, "run", run)
    monkeypatch.setattr(cuda_env, "probe", lambda path: compute._cpu_only("invalid"))
    with pytest.raises(ValueError, match="invalid"):
        cuda_env.install()
    assert not (cuda_env.home() / "python.json").exists()
    assert all(str(exe) in cmd for cmd in calls[1:])
    assert cuda_env.INDEX in calls[-1]
    assert "torch==2.6.0+cu126" in calls[-1]


def test_update_protocol_preserves_optimizer_state():
    import io

    import numpy as np

    process = SimpleNamespace(
        stdin=io.StringIO(),
        stdout=io.StringIO('["2","12.6",["NVIDIA"]]\n[[0.3,0.1],0.1,{"step":3}]\n'),
        kill=lambda: None,
    )
    client = cuda_env.Client(process)
    optimizer = {"step": 2}
    weights, loss = client.update("ppo", np.zeros(2), optimizer, 0.15, device="cuda:0")
    assert json.loads(process.stdin.getvalue()) == ["ppo", [[0, 0]], {"step": 2}, 0.15, "cuda:0"]
    assert optimizer["step"] == 3 and loss == 0.1
    np.testing.assert_allclose(weights, [0.3, 0.1])


def test_setup_requires_explicit_install_and_cpu_is_persistent(runtime, qtbot, monkeypatch):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton, QWidget

    from virtlab.desktop import cuda_setup

    parent = QWidget()
    qtbot.addWidget(parent)
    calls = []
    monkeypatch.setattr(cuda_env, "nvidia", lambda: "NVIDIA")
    monkeypatch.setattr(cuda_env, "install", lambda: calls.append("install"))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.No)

    def choose():
        modal = QApplication.activeModalWidget()
        buttons = modal.findChildren(QPushButton)
        try:
            next(b for b in buttons if "install CUDA" in b.text()).click()
            next(b for b in buttons if "CPU only" in b.text()).click()
        finally:
            if modal.isVisible():
                modal.reject()

    QTimer.singleShot(100, choose)
    assert cuda_setup.configure(parent, lambda zh, en: en)
    assert not calls
    assert json.loads((cuda_env.home() / "python.json").read_text()) == "cpu"
