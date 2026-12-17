"""Select a verified training device, independently of the OpenGL display.

Ordinary CPU jobs never import PyTorch. Driver discovery runs in a short-lived
process, so a broken optional runtime cannot take down the workbench.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ACCELERATORS = ("cuda", "rocm", "xpu", "mps", "npu")
BACKENDS = (*ACCELERATORS, "torch:cpu")
CPU = {"device": "cpu", "name": "CPU", "precision": "float64", "engine": "numpy"}


def canonical(value):
    if value in ("cpu", "torch:cpu", "mps", "auto"):
        return value
    if isinstance(value, str) and re.fullmatch(r"(cuda|rocm|xpu|npu)(?::(?:0|[1-9][0-9]{0,2}))?", value):
        return value if ":" in value else value + ":0"
    raise ValueError(
        "Expected training device cpu, torch:cpu, auto, mps, cuda[:N], rocm[:N], xpu[:N] or npu[:N]"
    )


def _reason(error):
    return " ".join(str(error).split())[:300] or type(error).__name__


def _check_updates(device, remote=None):
    """Check both optimizer kernels and device-to-host transfer, not just a driver flag."""
    import numpy as np

    from .learning import algorithms, tensor

    bc = (np.zeros((201, 5)), np.ones((2, 201, 5)) * 0.25)
    ppo = (np.zeros(2), 0.8, np.array([[0.1, -0.1], [-0.1, 0.1]]), np.array([0.3, 0.1]))
    for name, args in (("bc_update", bc), ("ppo_update", ppo)):
        reference, loss = getattr(algorithms, name)(*args, {}, 0.15)
        if remote:
            result, observed = remote(name.removesuffix("_update"), *args, {}, 0.15, device=device)
        else:
            result, observed = getattr(tensor, name)(*args, {}, 0.15, device=device)
        if not np.allclose(result, reference, rtol=1e-4, atol=1e-5) or not np.isclose(
            observed, loss, rtol=1e-4, atol=1e-5
        ):
            raise RuntimeError(f"{name} did not match the CPU reference")


def _candidates(torch, backend):
    if backend == "torch:cpu":
        yield "torch:cpu", "PyTorch CPU", "CPU"
        return
    if backend == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            yield "mps", "Apple Metal", "MPS"
        return
    version = ""
    if backend in ("cuda", "rocm"):
        hip = getattr(torch.version, "hip", None)
        version = hip if backend == "rocm" else getattr(torch.version, "cuda", None)
        if not version or (backend == "cuda" and hip):
            return
        api = torch.cuda
    else:
        if backend == "npu":
            if importlib.util.find_spec("torch_npu") is None:
                return
            version = getattr(importlib.import_module("torch_npu"), "__version__", "torch_npu")
        api = getattr(torch, backend, None)
    if api and api.is_available():
        for i in range(api.device_count()):
            # A missing display name must not discard other cards. Each ordinal
            # still has to pass both optimizer checks before it can be selected.
            try:
                name = str(api.get_device_name(i))
            except Exception:
                name = f"{backend.upper()} {i}"
            yield f"{backend}:{i}", name, str(version or backend)


def _cpu_only(reason):
    return {"devices": [dict(CPU)], "unavailable": {key: reason for key in BACKENDS}}


def probe():
    """Child process entry point. Optional libraries never enter the normal GUI."""
    try:
        torch = importlib.import_module("torch")
    except Exception as error:
        return _cpu_only(_reason(error))
    report = {"devices": [dict(CPU)], "unavailable": {}}
    for backend in BACKENDS:
        try:
            candidates = list(_candidates(torch, backend))
            if not candidates:
                report["unavailable"][backend] = "No compatible runtime or device"
            for device, name, runtime in candidates:
                try:
                    _check_updates(device)
                except Exception as error:
                    report["unavailable"][device] = _reason(error)
                else:
                    report["devices"].append(
                        dict(
                            device=device,
                            name=name,
                            engine="torch",
                            precision="float32",
                            torch=str(torch.__version__),
                            runtime=runtime,
                        )
                    )
        except Exception as error:
            report["unavailable"][backend] = _reason(error)
    return report


def cli_command(*args):
    """Windowed Windows launchers do not provide Python standard streams."""
    executable = Path(sys.executable)
    frozen = getattr(sys, "frozen", False)
    if sys.platform == "win32":
        if frozen:
            executable = executable.with_name("VirtLab-CLI.exe")
        elif executable.name.lower() == "pythonw.exe":
            executable = executable.with_name("python.exe")
    prefix = [str(executable)] if frozen else [str(executable), "-m", "virtlab"]
    return [*prefix, *args]


def _isolated(component):
    cmd = cli_command("hardware", "--probe", component)
    env = {**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        result = subprocess.run(
            cmd,
            cwd=Path(__file__).resolve().parent.parent,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5 if component == "gamepad" else 45,
            env=env,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if result.returncode:
            raise RuntimeError(
                result.stderr.strip().splitlines()[-1]
                if result.stderr.strip()
                else f"Driver probe exited with status {result.returncode}"
            )
        # Driver libraries sometimes print informational messages on stdout.
        value = json.loads(result.stdout.rsplit("VIRTLAB_PROBE=", 1)[-1].splitlines()[0])
        if not isinstance(value, dict):
            raise ValueError("Unexpected driver probe response")
        return value
    except (OSError, ValueError, RuntimeError, IndexError, subprocess.TimeoutExpired) as error:
        if component in ("graphics", "gamepad"):
            return {"available": False, "error": _reason(error)}
        return _cpu_only(_reason(error))


def gamepad_ready():
    """Guard the optional GLFW input driver before it can affect the Qt process."""
    from .graphics import on_wayland

    return not on_wayland() or _isolated("gamepad").get("available") is True


@lru_cache(maxsize=1)
def devices():
    if importlib.util.find_spec("torch") is None:
        from . import cuda_env

        if cuda_env.supported():
            report = cuda_env.discover()
            report["nvidia"] = cuda_env.nvidia()
            return report
        return _cpu_only("Optional PyTorch runtime is not installed")
    return _isolated("compute")


def hardware():
    return {
        "system": platform.system(),
        "architecture": platform.machine(),
        "physics": "MuJoCo · CPU",
        "graphics": _isolated("graphics"),
        "training": devices(),
    }


def preferred(report):
    """Choose verified accelerators in priority order, retaining the CPU baseline on other hosts."""
    for backend in ACCELERATORS:
        for device in report["devices"]:
            if device["device"].split(":")[0] == backend:
                return device
    return CPU


def select(requested):
    key = canonical(requested)
    if key == "cpu":
        return {**CPU, "requested": key}
    report = devices()
    choices = {item["device"]: item for item in report["devices"]}
    if key == "auto":
        return {**preferred(report), "requested": key}
    if key not in choices:
        reason = report["unavailable"]
        detail = reason.get(key) or reason.get(key.split(":")[0]) or "Device index is unavailable"
        raise ValueError(f"{key} · {detail}. Check 'virtlab hardware' or use CPU.")
    return {**choices[key], "requested": key}


def validate(definition):
    """Never silently move a checkpoint to a different optimizer implementation."""
    key = definition["options"].get("device", "cpu")
    actual = select(key)
    pinned = definition.get("compute")
    if pinned is not None and not isinstance(pinned, dict):
        raise ValueError("Invalid pinned training device")
    if key == "auto" or (key != "cpu" and not pinned):
        raise ValueError("Missing pinned training device")
    if pinned and any(
        actual.get(k) != pinned.get(k) for k in ("device", "engine", "precision", "torch", "runtime")
    ):
        raise ValueError(f"{key} · Training device or runtime differs from the original job")
