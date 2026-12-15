"""Qt desktop entry point. No GUI modules are imported by headless jobs."""

from __future__ import annotations


def launch(path=None):
    import shutil
    import sys
    import traceback
    from pathlib import Path

    from PySide6.QtWidgets import QApplication, QMessageBox

    from ..access import Preferences
    from ..project import Project
    from .prefs_defaults import defaults
    from .window import Workbench

    app = QApplication.instance() or QApplication(["VirtLab"])
    app.setApplicationName("VirtLab")
    app.setStyle("Fusion")
    prefs = Preferences()
    config = {**defaults(), **prefs.read()}
    if path is None:
        last = config.get("last_project")
        if config["startup"] == "recent" and last and (Path(last) / "project.virtlab").exists():
            path = Path(last)
        else:
            root = Path(config["project_dir"]).expanduser()
            path = root / "桌面抓放"
            if config["startup"] == "new":
                i = 1
                while (root / f"Project_{i:03}").exists():
                    i += 1
                path = root / f"Project_{i:03}"
                Project.create(path, path.name)
            elif not (path / "project.virtlab").exists():
                from ..example import populate

                sample = Path(__file__).with_name("example")
                if sample.is_dir() and not path.exists():
                    shutil.copytree(sample, path)
                else:
                    populate(Project.create(path))
    path = Path(path)
    if path.name == "project.virtlab" and path.is_file():
        path = path.parent

    def errors(typ, exc, tb):
        if sys.stderr:
            traceback.print_exception(typ, exc, tb)
        QMessageBox.warning(app.activeWindow(), "VirtLab", str(exc))

    sys.excepthook = errors
    window = Workbench(Project(path), config, prefs)
    screen = app.primaryScreen().availableGeometry()
    window.resize(min(1586, screen.width() - 36), min(992, screen.height() - 64))
    window.show()
    return app.exec()
