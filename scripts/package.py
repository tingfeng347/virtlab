"""Build a self-contained local desktop app using the pinned development environment."""

from __future__ import annotations

import argparse
from importlib import metadata
from pathlib import Path
import os
import shutil
import subprocess
import sys

from build_native import build

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
sys.path.insert(0, str(ROOT))


def app_icon():
    from PySide6.QtGui import QImage, QPainter, QColor
    from PySide6.QtCore import QRectF, Qt

    image = QImage(1024, 1024, QImage.Format_ARGB32)
    image.fill(Qt.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#1d1f24"))
    p.drawRoundedRect(QRectF(65, 65, 894, 894), 203, 203)
    from PySide6.QtGui import QPolygon
    from PySide6.QtCore import QPoint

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


def notices():
    path = BUILD / "NOTICE.txt"
    rows = ["VirtLab · third-party components in the local build"]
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
    ):
        dist = metadata.distribution(package)
        rows.append(
            f"\n{dist.name} {dist.version}   https://pypi.org/project/{dist.name}/{dist.version}/"
        )
        for f in dist.files or ():
            if "dist-info" in str(f) and ("license" in f.name.lower() or "copying" in f.name.lower()):
                rows.append(f.locate().read_text(errors="replace"))
    license_file = Path(os.__file__).parent / "LICENSE.txt"
    if license_file.exists():
        rows.append(license_file.read_text())
    path.write_text("\n".join(rows))
    return path


def prepare():
    from virtlab.project import Project
    from virtlab.example import populate
    from virtlab import jobs

    directory = BUILD / "example"
    if directory.exists():
        shutil.rmtree(directory)
    project = Project.create(directory)
    ids = populate(project)
    assert project.run(ids["original"])["result"]["reason"] == "rim_collision"
    assert project.run(ids["branch"])["result"]["success"]
    for a, n, seed in (("bc", 6, 7), ("ppo", 6, 7), ("ppo", 14, 42)):
        jobs.submit(project, a, iterations=n, seed=seed, detached=False)
    with project.connect() as db:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return directory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-sample", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    BUILD.mkdir(exist_ok=True)
    native = build()
    sample = BUILD / "example"
    if not args.reuse_sample or not sample.is_dir():
        sample = prepare()
    import mujoco

    dist = Path(mujoco.__file__).parent
    args = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onedir",
        "--windowed",
        "--name",
        "VirtLab",
        "--paths",
        str(ROOT),
        "--specpath",
        str(BUILD),
        "--icon",
        str(app_icon()),
        "--exclude-module",
        "scipy",
        "--exclude-module",
        "matplotlib",
        "--exclude-module",
        "torch",
        "--exclude-module",
        "mujoco.studio",
        "--exclude-module",
        "PySide6.QtWebEngineCore",
        "--exclude-module",
        "pytest",
        "--exclude-module",
        "tkinter",
    ]
    if sys.platform == "darwin":
        args.extend(["--osx-bundle-identifier", "org.virtlab.workbench"])
    for src, dst in [
        (native, "virtlab/physics"),
        *[
            (f, "mujoco")
            for f in dist.glob("*mujoco*")
            if f.suffix in (".dylib", ".dll") or ".so" in f.name
        ],
    ]:
        args.extend(["--add-binary", f"{src}{os.pathsep}{dst}"])
    args.extend(["--collect-binaries", "glfw"])
    desktop = ROOT / "virtlab" / "desktop"
    for src, dst in [
        (ROOT / "virtlab" / "models", "virtlab/models"),
        (desktop / "thumbs", "virtlab/desktop/thumbs"),
        (notices(), "virtlab/desktop"),
        (sample, "virtlab/desktop/example"),
        *[
            (f, "virtlab/desktop")
            for f in desktop.iterdir()
            if f.suffix in (".json", ".md", ".lucide", ".svg")
        ],
    ]:
        args.extend(["--add-data", f"{src}{os.pathsep}{dst}"])
    args.append(str(ROOT / "scripts" / "app_entry.py"))
    subprocess.run(args, check=True)


if __name__ == "__main__":
    main()
