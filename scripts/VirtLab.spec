# -*- mode: python ; coding: utf-8 -*-
"""Package data explicitly. Keep private projects, preferences and tests out of the app."""

import platform
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs

import mujoco

root = Path(SPECPATH).parent.resolve()
build = root / "build"
desktop = root / "virtlab" / "desktop"
mujoco_dir = Path(mujoco.__file__).parent
suffix = {"Windows": ".dll", "Darwin": ".dylib"}.get(platform.system(), ".so")
native = root / "virtlab" / "physics" / ("virtlab_runtime" + suffix)
icon = str(build / "VirtLab.png")

binaries = [(str(native), "virtlab/physics"), *collect_dynamic_libs("glfw")]
binaries += [
    (str(f), "mujoco")
    for f in mujoco_dir.glob("*mujoco*")
    if f.suffix in (".dylib", ".dll") or ".so" in f.name
]
data = [
    (str(root / "virtlab" / "models"), "virtlab/models"),
    (str(desktop / "thumbs"), "virtlab/desktop/thumbs"),
    (str(build / "NOTICE.txt"), "virtlab/desktop"),
    (str(build / "example"), "virtlab/desktop/example"),
    *(
        (str(p), "virtlab/desktop")
        for p in desktop.iterdir()
        if p.suffix in (".json", ".md", ".lucide", ".svg")
    ),
]
a = Analysis(
    [str(root / "scripts/app_entry.py")],
    pathex=[str(root)],
    binaries=binaries,
    datas=data,
    excludes=[
        "scipy",
        "matplotlib",
        "torch",
        "mujoco.studio",
        "PySide6.QtWebEngineCore",
        "pytest",
        "tkinter",
    ],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VirtLab",
    console=False,
    icon=[icon],
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="VirtLab")
if platform.system() == "Darwin":
    from virtlab import __version__

    app = BUNDLE(
        coll,
        name="VirtLab.app",
        icon=icon,
        bundle_identifier="org.virtlab.workbench",
        version=__version__,
        info_plist={
            "CFBundleVersion": __version__,
            "LSApplicationCategoryType": "public.app-category.education",
        },
    )
