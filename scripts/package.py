"""Build a self-contained local desktop app using the pinned development environment."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

from build_native import build

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
sys.path.insert(0, str(ROOT))


def app_icon():
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter

    image = QImage(1024, 1024, QImage.Format_ARGB32)
    image.fill(Qt.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#1d1f24"))
    p.drawRoundedRect(QRectF(65, 65, 894, 894), 203, 203)
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QPolygon

    for color, points in [
        ("#ad5115", [(154, 291), (326, 291), (533, 608), (440, 744)]),
        ("#f78721", [(440, 744), (602, 744), (885, 291), (711, 291)]),
    ]:
        p.setBrush(QColor(color))
        p.drawPolygon(QPolygon([QPoint(*v) for v in points]))
    p.end()
    f = BUILD / "VirtLab.png"
    image.save(str(f))
    return f


def notices(include_torch=False):
    path = BUILD / "NOTICE.txt"
    rows = [
        "VirtLab · third-party components in the local build",
        "JSON for Modern C++ 3.12.0 · https://github.com/nlohmann/json",
        (ROOT / "native/JSON-LICENSE.txt").read_text(encoding="utf-8"),
    ]
    for package in (
        "numpy",
        "mujoco",
        "mujoco-core",
        "PySide6-Essentials",
        "shiboken6",
        "glfw",
        "pillow",
        "gymnasium",
        "cloudpickle",
        "PyOpenGL",
        "pyinstaller",
        *(
            ("torch", "mpmath", "sympy", "networkx", "fsspec", "filelock", "Jinja2", "MarkupSafe")
            if include_torch
            else ()
        ),
    ):
        dist = metadata.distribution(package)
        rows.append(
            f"\n{dist.name} {dist.version}   https://pypi.org/project/{dist.name}/{dist.version}/"
        )
        for f in dist.files or ():
            if "dist-info" in str(f) and ("license" in f.name.lower() or "copying" in f.name.lower()):
                rows.append(f.locate().read_text(encoding="utf-8", errors="replace"))
    license_file = Path(os.__file__).parent / "LICENSE.txt"
    if license_file.exists():
        rows.append(license_file.read_text(encoding="utf-8"))
    path.write_text("\n".join(rows), encoding="utf-8")
    return path


def _generate(directory):
    from virtlab import jobs
    from virtlab.example import populate
    from virtlab.project import Project

    project = Project.create(directory)
    ids = populate(project, training=True)
    assert project.run(ids["original"])["result"]["reason"] == "rim_collision"
    assert project.run(ids["branch"])["result"]["success"]
    if any(job["status"] != "completed" for job in jobs.jobs(project)):
        raise RuntimeError("The bundled training jobs did not complete")
    with project.connect() as db:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def prepare():
    """Build in isolation. Never remove an existing development project."""
    directory = BUILD / "example"
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        candidate = Path(temp) / "candidate"
        _generate(candidate)
        if directory.exists() or directory.is_symlink():
            previous = BUILD / f"example-{time.time_ns()}"
            directory.rename(previous)
            print(f"Previous sample retained at {previous}", flush=True)
        candidate.rename(directory)
    return directory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-sample", action="store_true")
    parser.add_argument("--torch", action="store_true", help="Bundle the installed PyTorch runtime")
    args = parser.parse_args()
    os.chdir(ROOT)
    BUILD.mkdir(exist_ok=True)
    build()
    if not args.reuse_sample or not (BUILD / "example" / "project.virtlab").is_file():
        prepare()
    app_icon()
    notices(args.torch)
    env = {**os.environ, "VIRTLAB_BUNDLE_TORCH": "1" if args.torch else "0"}
    if sys.platform == "win32":
        # Keep unrelated toolchains' ICU and OpenSSL DLLs out of the frozen app.
        windows = Path(os.environ["SystemRoot"])
        base = Path(sys.base_prefix)
        env["PATH"] = os.pathsep.join(
            map(str, (Path(sys.executable).parent, base / "DLLs", base, windows / "System32", windows))
        )
    subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--noconfirm", "scripts/VirtLab.spec"],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
