"""Qt desktop entry point. No GUI modules are imported by headless jobs."""

from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
import traceback
from pathlib import Path


def startup_project(path, config, *, sample=None):
    """Keep new projects and the editable tutorial outside the application bundle."""
    from ..project import Project

    if path is not None:
        path = Path(path).expanduser()
        if path.name == "project.virtlab" and path.is_file():
            path = path.parent
        return Project(path)

    root = Path(config["project_dir"]).expanduser()
    if not root.is_absolute():
        raise ValueError("请选择完整的项目目录 · Choose an absolute project folder")
    if config["startup"] == "new":
        i = 1
        while (path := root / f"Project_{i:03}").exists() or path.is_symlink():
            i += 1
        return Project.create(path, path.name, simulation=config["simulation"])

    last = config.get("last_project")
    if last and (Path(last) / "project.virtlab").is_file():
        return Project(last)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "桌面抓放"
    i = 1
    while path.exists() or path.is_symlink():
        if (path / "project.virtlab").is_file():
            return Project(path)
        # Leave an unrelated directory, a regular file or a broken symlink alone.
        i += 1
        path = root / f"桌面抓放 ({i})"
    sample = Path(sample) if sample is not None else Path(__file__).with_name("example")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / "project"
        if sample.is_dir():
            shutil.copytree(sample, staged)
        else:
            from ..example import populate

            populate(Project.create(staged))
        trial = Project(staged)
        trial.state()
        trial.run(trial.get("example")["debug"])
        staged.rename(path)
    return Project(path)


def load_preferences(prefs):
    """Merge new preference keys and reject damaged files before creating widgets."""
    import re

    from ..project import simulation_defaults
    from .prefs_defaults import defaults

    raw = prefs.read()
    if not isinstance(raw, dict):
        raise ValueError("Invalid preferences")
    config = defaults()
    for key, value in raw.items():
        if key in config:
            default = config[key]
            if isinstance(default, float):
                if type(value) not in (int, float):
                    raise ValueError(key)
            elif not isinstance(value, type(default)):
                raise ValueError(key)
            if isinstance(default, dict):
                value = {**default, **value}
        config[key] = value
    config["simulation"] = simulation_defaults(config["simulation"])
    if not (
        re.fullmatch("#[0-9a-fA-F]{6}", config["accent"])
        and config["theme"] in ("light", "dark", "system")
        and config["lang"] in ("zh", "en")
        and 50 <= config["scale"] <= 200
        and 0 < config["speed"] <= 10
        and 0 < config["resolution"] <= 200
        and all(isinstance(grant, dict) for grant in config["plugins"].values())
        and isinstance(config.get("last_project", ""), str)
    ):
        raise ValueError("Invalid preferences")
    return config


def launch(path=None):
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    from ..access import Preferences
    from .prefs_defaults import defaults
    from .window import Workbench

    app = QApplication.instance() or QApplication(["VirtLab"])
    app.setApplicationName("VirtLab")
    app.setStyle("Fusion")
    prefs = Preferences()
    try:
        config = load_preferences(prefs)
    except (ValueError, TypeError, OSError):
        if (
            QMessageBox.question(
                None,
                "VirtLab",
                f"无法读取设置。保留原文件副本并使用默认设置？\n"
                f"Keep a copy of the damaged settings and use defaults?\n{prefs.file}",
            )
            != QMessageBox.Yes
        ):
            return 1
        try:
            with tempfile.NamedTemporaryFile(
                prefix="preferences-", suffix=".bak", dir=prefs.directory, delete=False
            ) as backup:
                backup.write(prefs.file.read_bytes())
        except OSError as exc:
            QMessageBox.warning(None, "VirtLab", str(exc))
            return 1
        config = defaults()

    def errors(typ, exc, tb):
        if sys.stderr:
            traceback.print_exception(typ, exc, tb)
        QMessageBox.warning(app.activeWindow(), "VirtLab", str(exc))

    original = sys.excepthook
    sys.excepthook = errors
    try:
        while True:
            try:
                project = startup_project(path, config)
                window = Workbench(project, config, prefs)
                break
            except (ValueError, KeyError, OSError, RuntimeError, TypeError, sqlite3.Error) as exc:
                if (
                    QMessageBox.question(
                        None,
                        "VirtLab",
                        f"项目无法打开。选择其他项目目录？\nOpen another project folder?\n\n{exc}",
                    )
                    != QMessageBox.Yes
                ):
                    return 1
                path = QFileDialog.getExistingDirectory(None, "VirtLab")
                if not path:
                    return 1
        screen = app.primaryScreen().availableGeometry()
        window.resize(min(1586, screen.width() - 36), min(992, screen.height() - 64))
        window.show()
        return app.exec()
    finally:
        sys.excepthook = original
