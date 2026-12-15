"""Exercise a built Windows or Linux one-directory bundle, without touching user projects."""

from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import time
import tomllib
from copy import copy
from pathlib import Path

from check_distribution import ROOT, Check, require


class PortableCheck(Check):
    def __init__(self, app: Path, directory: Path, out: Path):
        super().__init__(app, directory, out)
        windows = os.name == "nt"
        self.executable = app / ("VirtLab-CLI.exe" if windows else "VirtLab")
        self.gui = app / ("VirtLab.exe" if windows else "VirtLab")
        self.example = app / "_internal/virtlab/desktop/example"
        for path in (self.executable, self.gui, self.example / "project.virtlab"):
            require(path.is_file(), f"Bundle file missing: {path}")

        # Do not depend on the build venv, Qt installation or an activated compiler.
        # Preserve driver selection, display access and Windows system DLL lookup.
        keep = {
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "PROGRAMDATA",
            "PROGRAMFILES",
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "XAUTHORITY",
            "XDG_RUNTIME_DIR",
            "MUJOCO_GL",
            "PYOPENGL_PLATFORM",
            "EGL_PLATFORM",
            "ONEAPI_DEVICE_SELECTOR",
        }
        prefixes = ("CUDA_", "NVIDIA_", "HIP_", "ROCR_", "ZE_", "LIBGL_", "MESA_", "__GL_")
        env = {k: v for k, v in os.environ.items() if k in keep or k.startswith(prefixes)}
        home = Path(self.env["HOME"])
        if windows:
            win = Path(os.environ["SystemRoot"])
            env.update(
                PATH=os.pathsep.join((str(win / "System32"), str(win))),
                USERPROFILE=str(home),
                APPDATA=str(home / "Roaming"),
                LOCALAPPDATA=str(home / "Local"),
            )
        else:
            env.update(PATH=os.defpath, LANG="C.UTF-8")
        self.env = {
            **env,
            "HOME": str(home),
            "TMPDIR": str(directory),
            "TMP": str(directory),
            "TEMP": str(directory),
            "QT_QPA_PLATFORM": "offscreen",
        }

    def check_entrypoint(self, device):
        # Test a windowed bootloader too. It has no stdout, so verify the on-disk
        # results via the console entry point and the independent worker's status.
        window = copy(self)
        window.executable = self.gui
        if self.gui != self.executable:
            folder = self.out / "window"
            window.run("review", folder, "--pages", "debug", "rendering")
            views = json.loads((folder / "geometry.json").read_bytes())
            require(len(views) == 6, "Incomplete windowed desktop review")
        before = self.cli("status")
        marker = "输入输出 · Test 01"
        reply = self.cli(
            "agent",
            "modeler",
            request=json.dumps({"id": marker, "method": "scene"}, ensure_ascii=False) + "\n",
        )
        require(reply["id"] == marker and "cube" in reply["result"], "UTF-8 JSON round trip failed")

        window.run("train", "bc", "--iterations", "1", "--device", device, project=self.project)
        limit = time.monotonic() + 180
        while True:
            tasks = self.cli("status")["jobs"]
            require(len(tasks) == len(before["jobs"]) + 1, "No new job from desktop entry point")
            task = tasks[-1]
            if task["status"] == "completed":
                break
            require(
                task["status"] in ("queued", "running") and time.monotonic() < limit,
                f"Desktop worker {task['status']}: {task['error']}",
            )
            time.sleep(0.5)
        history = self.cli("metrics", task["id"])
        require(task["compute"]["device"] == device, "Unexpected worker device")
        require(len(history) == 1 and history[0].get("device", "cpu") == device, "Unexpected update")
        self.report["desktop_worker"] = {"id": task["id"], "device": device, "updates": len(history)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True, help="Directory containing the executable(s)")
    parser.add_argument("--out", type=Path, required=True, help="New or empty report directory")
    parser.add_argument("--require-device", help="Require a verified optimizer, e.g. cuda:0 or xpu:0")
    parser.add_argument("--compact", action="store_true", help="Also test laptop and compact layouts")
    args = parser.parse_args()
    app, out = args.app.resolve(), args.out.resolve()
    if out.is_relative_to(app) or out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Choose a new or empty report directory outside the app")
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="virtlab-") as temp:
        check = PortableCheck(app, Path(temp).resolve(), out)
        version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "version"
        ]
        require(check.run("--version") == version, "Version mismatch")
        check.report.update(
            version=version, platform=platform.platform(), executable=check.executable.name
        )
        check.check_sample()
        check.check_experiment()
        check.check_hardware(args.require_device if args.require_device != "cpu" else None)
        check.check_entrypoint(args.require_device or "cpu")
        check.check_robots()
        check.check_views(args.compact)
        output = (out / "commands.log").read_text(encoding="utf-8")
        check.report["depth_warnings"] = output.count("ARB_clip_control unavailable")
        report = out / "distribution.json"
        report.write_text(
            json.dumps(check.report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(report, flush=True)


if __name__ == "__main__":
    main()
