"""Reproducible visual checks using an isolated copy of a project, never a real user profile."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from ..access import Preferences
from ..project import Project
from ..storage import atomic, encode

PAGES = {
    "scene": "01-场景",
    "debug": "02-调试",
    "training": "03-训练",
    "datasets": "04-数据集",
    "experiments": "05-实验",
}
DIALOGS = {
    "import": "06-导入Go2",
    "appearance": "07-设置外观",
    "general": "08-设置常规",
    "shortcuts": "09-设置快捷键",
    "simulation": "10-设置仿真",
    "rendering": "11-设置渲染",
    "agent": "12-设置Agent",
    "plugins": "13-设置插件",
    "about": "14-设置关于",
    "picker": "15-自定义配色",
}


def _wait_for_thumbnails(strip, *, require_images, timeout_ms=10000):
    """Process the strip's single-shot timer until every visible slot is ready."""
    from PySide6.QtCore import QElapsedTimer
    from PySide6.QtTest import QTest

    if not strip.rid or not strip.isVisible():
        return
    elapsed = QElapsedTimer()
    elapsed.start()
    while len(strip.images) < strip.thumbnail_count:
        if elapsed.elapsed() >= timeout_ms:
            raise RuntimeError(
                f"Dataset thumbnails incomplete ({len(strip.images)}/{strip.thumbnail_count})"
            )
        QTest.qWait(10)
    if require_images and any(image.isNull() for image in strip.images):
        raise RuntimeError("Missing dataset thumbnail")


def review(out, project=None, *, size=(1586, 992), lang="zh", scale=100, pages=None):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, Qt, QTimer
    from PySide6.QtGui import QFontMetrics, QImage, QPainter
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from . import load_preferences, startup_project
    from .common import menu_arrow
    from .import_dialog import ImportDialog
    from .settings import Settings
    from .window import Workbench

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = Path(project) if project else Path(__file__).with_name("example")
    if not source.is_dir():
        raise ValueError("Provide a closed example project with -p, or use the packaged app.")
    if size[0] < 820 or size[1] < 570:
        raise ValueError("Minimum review size is 820 × 570")
    app = QApplication.instance() or QApplication(["VirtLab"])
    app.setStyle("Fusion")
    report = []
    failures = []

    with tempfile.TemporaryDirectory() as tmp:
        prefs = Preferences(Path(tmp) / "prefs")
        config = load_preferences(prefs)
        config.update(
            confirm_exit=False,
            restore_layout=False,
            lang=lang,
            scale=scale,
            project_dir=str(Path(tmp) / "projects"),
        )
        p = (
            Project(shutil.copytree(source, Path(tmp) / "project"))
            if project
            else startup_project(None, config, sample=source)
        )
        w = Workbench(p, config, prefs)
        metrics = QFontMetrics(app.font())
        sample = "VirtLab 0123" + menu_arrow() + ("场景调试训练数据集实验" if lang == "zh" else "")
        if not all(metrics.inFontUcs4(ord(c)) for c in sample):
            raise RuntimeError(f"Missing interface glyphs for {lang}")
        w.resize(*size)
        w.move(app.primaryScreen().availableGeometry().center() - w.rect().center())
        w.show()

        def snap(key, *top):
            QTest.qWait(150)
            if w.mode == "datasets":
                _wait_for_thumbnails(w.page.strip, require_images=not project)
            image = QImage(w.size(), QImage.Format_RGB32)
            image.fill(Qt.transparent)
            painter = QPainter(image)
            try:
                for widget in (w, *top):
                    widget.render(painter, widget.mapToGlobal(QPoint()) - w.mapToGlobal(QPoint()))
            finally:
                painter.end()
            if not image.save(str(out / (key + ".png"))):
                raise OSError("Failed writing screenshot")
            row = {
                "file": key + ".png",
                "width": w.width(),
                "height": w.height(),
                "workspace": w.mode,
                "time": w.current_time(),
                "agent": bool(w.chat),
                "theme": w.prefs["theme"],
                "language": lang,
            }
            for name in ("left", "center", "right", "bottom"):
                panel = getattr(w.page, name)
                row[name] = None if panel.isHidden() else panel.geometry().getRect()
            if top:
                row["modal"] = [layer.geometry().getRect() for layer in top]
            if w.chat:
                row["input"] = w.chat.input.geometry().getRect()
                assert w.chat.input.isVisible() and w.chat.input.width() >= 100
            if w.mode in ("scene", "debug") and w.page.center.error:
                raise RuntimeError(w.page.center.error)
            if not project:
                if w.mode in ("scene", "debug") and w.page.center.image.isNull():
                    raise RuntimeError("The workbench has no rendered scene")
                if w.mode == "experiments" and any(
                    pane.error or pane.image.isNull() for pane in w.page.panes
                ):
                    raise RuntimeError("Experiment replay unavailable")
                if w.mode == "datasets" and any(view.frame.isNull() for view in w.page.views):
                    raise RuntimeError("Missing sensor image")
                if w.mode == "training" and not w.page.history:
                    raise RuntimeError("Training sample unavailable")
                if w.mode == "training" and w.page.preview.isVisible() and w.page.preview.frame.isNull():
                    raise RuntimeError("Training preview unavailable")
            assert (w.width(), w.height()) == tuple(size), row
            report.append(row)
            print(key, flush=True)

        def modal(key, category):
            if category == "import":
                dialog = ImportDialog(w)
            else:
                dialog = Settings(w, "appearance" if category == "picker" else category)

            def inspect():
                try:
                    assert w.active_dialog is dialog and w.overlay.isVisible()
                    if category == "import":
                        r = dialog.report
                        if not (
                            r.get("verified")
                            and r.get("kind") == "go2"
                            and len(r["joints"]) == len(r["actuators"]) == 12
                            and dialog.apply_btn.isEnabled()
                            and dialog.mapping.count() >= 4
                        ):
                            raise RuntimeError(f"Go2 preview failed: {r.get('errors')}")
                        if dialog.image.error or not dialog.image.renderer:
                            raise RuntimeError(dialog.image.error or "Go2 renderer unavailable")
                    if category == "picker":
                        dialog._set_color("#3978E8")
                        QTest.qWait(180)
                        dialog.open_picker()
                        snap(key, dialog, dialog._picker)
                    else:
                        snap(key, dialog)
                except BaseException as e:
                    failures.append(e)
                finally:
                    if category == "picker" and dialog._picker:
                        dialog._picker.reject()
                    if category == "import":
                        dialog.reject()
                    else:
                        dialog.cancel()

            QTimer.singleShot(75, inspect)
            w.modal(dialog)
            QTest.qWait(20)
            if failures:
                raise failures[0]

        try:
            for theme, suffix in (("dark", "暗色"), ("light", "亮色")):
                if w.prefs["theme"] != theme:
                    w.toggle_theme()
                for mode, name in PAGES.items():
                    if pages and mode not in pages:
                        continue
                    w.switch(mode)
                    QTest.qWait(160)
                    snap(name + "-" + suffix)
                    before = w.page.center.geometry()
                    w.toggle_agent()
                    snap(name + "-" + suffix + "-Agent")
                    if size[0] >= 1120 and before != w.page.center.geometry():
                        raise AssertionError("Agent shifted the viewport")
                    w.toggle_agent()
                for category, name in DIALOGS.items():
                    if pages and category not in pages:
                        continue
                    mode = "scene" if category == "import" else "debug"
                    if w.mode != mode:
                        w.switch(mode)
                    modal(name + "-" + suffix, category)
                    if w.prefs["accent"] != "#F78721":
                        raise AssertionError("Appearance leaked out of a cancelled dialog")
            if not pages and len(report) != 40:
                raise RuntimeError("Incomplete review")
            atomic(out / "geometry.json", encode(report))
        finally:
            w.close()
        if not project:
            config = load_preferences(prefs)
            config["restore_layout"] = True
            reopened = startup_project(None, config)
            assert p.root == reopened.root
            window = Workbench(reopened, config, prefs)
            window.show()
            try:
                QTest.qWait(200)
                assert window.mode == w.mode and window.prefs["lang"] == lang
                assert window.ui["debug"] == "RUN_002" and window.ui["branch"] == "BR_001"
            finally:
                window.close()
    return {"screens": len(report), "output": str(out)}
