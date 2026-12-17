"""Windows console routing, non-UTF-8 hosts and portable project manifests."""

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from virtlab import __main__ as cli
from virtlab import compute, jobs
from virtlab.project import Project


def test_windows_physics_benchmark_without_unix_resource(monkeypatch, capsys):
    from scripts import benchmark

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "resource", None)
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--one", "panda", "physics"])
    monkeypatch.setattr(benchmark, "physics", lambda robot: {"robot": robot, "repeats": 7})
    benchmark.main()
    row = json.loads(capsys.readouterr().out)
    assert row["robot"] == "panda" and row["repeats"] == 7
    assert row["peak_rss_mib"] is None


@pytest.mark.parametrize(
    "system, frozen, executable, target",
    [
        ("win32", True, "VirtLab.exe", "VirtLab-CLI.exe"),
        ("win32", True, "VirtLab-CLI.exe", "VirtLab-CLI.exe"),
        ("win32", False, "pythonw.exe", "python.exe"),
        ("win32", False, "python.exe", "python.exe"),
        ("linux", True, "VirtLab", "VirtLab"),
        ("darwin", False, "python3", "python3"),
    ],
)
def test_probe_and_worker_use_console_sibling(tmp_path, monkeypatch, system, frozen, executable, target):
    folder = tmp_path / "工具 01"
    project = Project.create(tmp_path / "实验 02")
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    monkeypatch.setattr(sys, "executable", str(folder / executable))
    monkeypatch.setattr(sys, "prefix", str(folder))
    monkeypatch.setattr(sys, "_base_executable", str(tmp_path / executable))
    commands = []

    def launch(command, **options):
        commands.append(command)
        assert options["env"]["PYINSTALLER_RESET_ENVIRONMENT"] == "1"
        if system == "win32" and not frozen and "worker" in command:
            assert options["executable"] == str(tmp_path / "python.exe")
            assert options["env"]["__PYVENV_LAUNCHER__"] == str(folder / target)
        else:
            assert "executable" not in options
        return SimpleNamespace(returncode=0, stdout='VIRTLAB_PROBE={"available":true}\n')

    monkeypatch.setattr(subprocess, "run", launch)
    monkeypatch.setattr(subprocess, "Popen", launch)
    assert compute._isolated("graphics") == {"available": True}
    jobs._spawn(project, "BC_001")
    prefix = [str(folder / target)] + ([] if frozen else ["-m", "virtlab"])
    assert commands == [
        [*prefix, "hardware", "--probe", "graphics"],
        [*prefix, "--project", str(project.root), "worker", "BC_001"],
    ]


@pytest.mark.parametrize("failure", [False, True])
def test_cli_redirected_streams_use_utf8_even_on_a_legacy_codepage(monkeypatch, failure):
    streams = {
        name: io.TextIOWrapper(io.BytesIO(data), encoding="cp1252")
        for name, data in (("stdin", "试验 01".encode()), ("stdout", b""), ("stderr", b""))
    }
    monkeypatch.setattr(sys, "platform", "win32")
    for name, stream in streams.items():
        monkeypatch.setattr(sys, name, stream)
    monkeypatch.setattr(sys, "argv", ["VirtLab-CLI.exe", "hardware"])

    def execute(args):
        if failure:
            raise ValueError("不可用")
        value = sys.stdin.read()
        assert value == "试验 01"
        return {"echo": value}

    monkeypatch.setattr(cli, "execute", execute)
    assert cli.main() == int(failure)
    if failure:
        streams["stderr"].flush()
        assert "不可用" in streams["stderr"].buffer.getvalue().decode()
    else:
        streams["stdout"].flush()
        assert json.loads(streams["stdout"].buffer.getvalue()) == {"echo": "试验 01"}


def test_windowed_entry_does_not_require_console_streams(monkeypatch):
    runtime = SimpleNamespace(platform="win32", stdin=None, stdout=None, stderr=None)
    monkeypatch.setattr(cli, "sys", runtime)
    monkeypatch.setattr(sys, "argv", ["VirtLab.exe", "gui"])
    monkeypatch.setattr(cli, "execute", lambda args: "GUI")
    assert cli.main() == 0


def test_model_references_use_portable_separators(tmp_path):
    project = Project.create(tmp_path / "中文 目录")
    digest = "b" * 64
    model = project.root / "assets" / digest / "机器人.xml"
    project.set_robot({"path": str(model), "name": "演示", "digest": digest})
    assert project.state()["robot"]["path"] == f"assets/{digest}/机器人.xml"


def test_bundled_models_match_the_original_bytes_after_checkout():
    # An autocrlf checkout must not change a model's identity or its mesh hashes.
    root = Path(__file__).resolve().parents[1] / "virtlab/models"
    sources = json.loads((root / "sources.json").read_bytes())
    for name, metadata in sources.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == metadata["sha256"], name
