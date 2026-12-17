"""Optional Windows CUDA environment. Never resolve an interpreter from project data."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

UV_URL = (
    "https://files.pythonhosted.org/packages/80/b2/1370049596c6ff7fa1fe22fccf86a093982eac81017b8c8aff541d7263b2/"
    "uv-0.10.0-py3-none-win_amd64.whl"
)
UV_SHA = "edd469425cd62bcd8c8cc0226c5f9043a94e37ed869da8268c80fdbfd3e5015e"
INDEX = "https://download.pytorch.org/whl/cu126"
FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def supported():
    return sys.platform == "win32" and importlib.util.find_spec("torch") is None


def home():
    return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "VirtLab" / "runtime"


def interpreter(folder):
    return Path(folder) / "Scripts" / "python.exe"


def _registered_pythons():
    if sys.platform != "win32":
        return
    import winreg

    def children(key):
        for index in range(winreg.QueryInfoKey(key)[0]):
            yield winreg.EnumKey(key, index)

    for root, view in (
        (winreg.HKEY_CURRENT_USER, 0),
        (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_64KEY),
        (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_32KEY),
    ):
        access = winreg.KEY_READ | view
        try:
            with winreg.OpenKey(root, "Software\\Python", access=access) as companies:
                for company in children(companies):
                    with winreg.OpenKey(companies, company, access=access) as tags:
                        for tag in children(tags):
                            try:
                                with winreg.OpenKey(
                                    tags, tag + "\\InstallPath", access=access
                                ) as install:
                                    try:
                                        path, _ = winreg.QueryValueEx(install, "ExecutablePath")
                                    except FileNotFoundError:
                                        folder, _ = winreg.QueryValueEx(install, "")
                                        path = Path(folder) / "python.exe"
                                    yield Path(path)
                            except (OSError, TypeError):
                                continue
        except OSError:
            continue


def _candidates(*, automatic=False):
    try:
        value = json.loads((home() / "python.json").read_text(encoding="utf-8"))
        if value == "cpu" and not automatic:
            return
        if isinstance(value, str):
            yield Path(value)
    except (OSError, ValueError):
        pass
    for folder in (home() / "cu126", os.environ.get("VIRTUAL_ENV"), os.environ.get("CONDA_PREFIX")):
        if folder and Path(folder).is_absolute():
            yield interpreter(folder)
            yield Path(folder) / "python.exe"
    for entry in os.get_exec_path():
        folder = Path(entry.strip('"'))
        if folder.is_absolute() and folder.name.casefold() != "windowsapps":
            yield folder / "python.exe"
    yield from _registered_pythons()
    try:
        environments = (Path.home() / ".conda/environments.txt").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return
    for folder in environments.splitlines():
        path = Path(folder.strip())
        if path.is_absolute():
            yield path / "python.exe"


def save(exe):
    from . import compute

    home().mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=home(), mode="w", delete=False, encoding="utf-8") as f:
        json.dump(str(exe) if exe else "cpu", f)
    Path(f.name).replace(home() / "python.json")
    compute.devices.cache_clear()


def nvidia():
    path = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/nvidia-smi.exe"
    try:
        return subprocess.check_output(
            [str(path), "--query-gpu=name", "--format=csv,noheader"],
            creationflags=FLAGS,
            timeout=5,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


class Client:
    def __init__(self, process):
        self.process = process
        self.version, self.runtime, self.cards = self.receive()

    def receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("CUDA helper exited. Check Python, PyTorch, NumPy and the NVIDIA driver.")
        value = json.loads(line)
        if isinstance(value, dict):
            raise RuntimeError(value["error"])
        return value

    def update(self, algorithm, *values, device):
        import numpy as np

        *args, optimizer, rate = values
        data = [algorithm, args, optimizer, rate, device]
        timer = threading.Timer(90, self.process.kill)
        timer.start()
        try:
            self.process.stdin.write(
                json.dumps(data, default=lambda v: v.tolist(), allow_nan=False) + "\n"
            )
            self.process.stdin.flush()
            weights, loss, state = self.receive()
        finally:
            timer.cancel()
        optimizer.update(state)
        return np.asarray(weights, dtype=np.float32), loss


@contextmanager
def session(exe):
    exe = Path(exe)
    script = Path(__file__).parent / "learning" / "tensor.py"
    conda_libraries = exe.parent / "Library" / "bin"
    env = None
    if (exe.parent / "conda-meta").is_dir() and conda_libraries.is_dir():
        env = {**os.environ, "PATH": os.pathsep.join((str(conda_libraries), os.defpath))}
    with subprocess.Popen(
        [str(exe), "-I", str(script)],
        cwd=script.parent,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        env=env,
        creationflags=FLAGS,
    ) as process:
        timer = threading.Timer(45, process.kill)
        timer.start()
        try:
            client = Client(process)
            timer.cancel()
            yield client
        finally:
            timer.cancel()
            try:
                process.stdin.close()
                process.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                process.kill()


def probe(exe):
    from . import compute

    report = {"devices": [dict(compute.CPU)], "unavailable": {}}
    try:
        with session(exe) as client:
            for i, name in enumerate(client.cards):
                key = f"cuda:{i}"
                try:
                    compute._check_updates(key, client.update)
                except Exception as error:
                    report["unavailable"][key] = compute._reason(error)
                else:
                    report["devices"].append(
                        dict(
                            device=key,
                            name=name,
                            engine="torch",
                            precision="float32",
                            torch=client.version,
                            runtime=client.runtime,
                        )
                    )
    except Exception as error:
        return compute._cpu_only(compute._reason(error))
    if len(report["devices"]) == 1:
        report["unavailable"].setdefault("cuda", "No usable CUDA device")
    return report


def choose(path):
    exe = Path(path).absolute()
    if exe.name.lower() != "python.exe" or not exe.is_file():
        raise ValueError("Select python.exe")
    report = probe(exe)
    if len(report["devices"]) == 1:
        raise ValueError(next(iter(report["unavailable"].values())))
    save(exe)
    return {**report, "python": str(exe)}


def discover(*, automatic=False):
    from . import compute

    checked = set()
    failures = []
    for exe in _candidates(automatic=automatic):
        if not exe.is_absolute() or exe.name.casefold() != "python.exe" or not exe.is_file():
            continue
        key = os.path.normcase(str(exe))
        if key in checked:
            continue
        checked.add(key)
        report = probe(exe)
        if len(report["devices"]) > 1:
            return {**report, "python": str(exe)}
        failures.append(f"{exe} · {next(iter(report['unavailable'].values()))}")
    reason = "\n".join(failures[:4]) or "No Python environment found"
    return compute._cpu_only(reason)


def detect():
    report = discover(automatic=True)
    if "python" not in report:
        raise ValueError(report["unavailable"]["cuda"])
    save(report["python"])
    return report


def _uv(directory):
    import urllib.request
    import zipfile

    # Do not run an executable found in the working directory.
    for entry in os.get_exec_path():
        if Path(entry).is_absolute() and (Path(entry) / "uv.exe").is_file():
            return Path(entry) / "uv.exe"
    wheel = directory / "uv.whl"
    with urllib.request.urlopen(UV_URL, timeout=90) as response:
        payload = response.read(50_000_000)
    if hashlib.sha256(payload).hexdigest() != UV_SHA:
        raise ValueError("uv download checksum mismatch")
    wheel.write_bytes(payload)
    exe = directory / "uv.exe"
    with zipfile.ZipFile(wheel) as archive:
        exe.write_bytes(archive.read("uv-0.10.0.data/scripts/uv.exe"))
    return exe


def install():
    if not supported():
        raise ValueError("Requires the lightweight Windows build")
    dest = home() / "cu126"
    home().mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=home()) as tmp:
        uv = _uv(Path(tmp))

        def run(*args):
            result = subprocess.run(
                [str(uv), "--no-config", *args],
                cwd=tmp,
                creationflags=FLAGS,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=3600,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.strip()[-600:] or "uv failed")

        python = interpreter(dest)
        if not python.exists():
            run("venv", "--no-project", "--python", "3.12", str(dest))
        if not (dest / "pyvenv.cfg").is_file() or not python.is_file():
            raise ValueError("Invalid VirtLab environment")
        run("pip", "install", "--python", str(python), "--only-binary", ":all:", "numpy>=2.2,<3")
        run(
            "pip",
            "install",
            "--python",
            str(python),
            "--only-binary",
            ":all:",
            "--index",
            INDEX,
            "torch==2.6.0+cu126",
        )
    return choose(python)
