"""Folder indicators, library selection and responsive thumbnail alignment."""

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QLabel, QToolButton

from virtlab.access import Preferences
from virtlab.desktop.window import Workbench
from virtlab.project import Project


def _pixel(widget, point):
    image = widget.grab().toImage()
    return image.pixelColor(point * image.devicePixelRatio()).name().upper()


@pytest.mark.parametrize("lang,theme", [("zh", "dark"), ("en", "light")])
def test_folder_markers_and_library_tab(qtbot, tmp_path, lang, theme):
    settings = {"lang": lang, "theme": theme, "confirm_exit": False}
    w = Workbench(Project.create(tmp_path / "bench"), settings, Preferences(tmp_path / "cfg"))
    qtbot.addWidget(w)
    w.show()
    qtbot.waitExposed(w)

    def folders(parent):
        rows = {}
        for button in parent.findChildren(QToolButton):
            if not button.text().strip():
                continue
            marker = button.findChild(QLabel)
            assert marker is not None and marker.isVisible()
            point = marker.geometry().center()
            assert button.childAt(point) is None
            assert _pixel(button, point) == w.colors["muted"]
            rows[button.text().strip()] = button, point
        assert len(rows) == 3
        return rows

    scenes, point = folders(w.page.tree.categories)[w.t("场景", "Scenes")]
    qtbot.mouseClick(scenes, Qt.LeftButton, pos=point)
    qtbot.waitUntil(lambda: w.mode == "scene" and w.page.tree.categories.isVisible())
    folders(w.page.tree.categories)
    dock = w.page.bottom
    title = next(b for b in dock.findChildren(QLabel) if b.text().strip() == w.t("资源库", "Assets"))
    for offset in (1, 2, 3):
        assert _pixel(title, QPoint(title.width() // 2, title.height() - offset)) == w.colors["active"]
    robots, point = folders(dock)[w.t("机器人", "Robots")]
    bin_button = next(
        b for b in dock.findChildren(QToolButton) if b.accessibleName() == w.t("收纳盒", "Bin")
    )
    qtbot.mouseClick(robots, Qt.LeftButton, pos=point)
    assert not bin_button.isVisible()
    qtbot.mouseClick(robots, Qt.LeftButton, pos=robots.rect().center())
    assert bin_button.isVisible() and w.selection == "bin"
    w.resize(850, 600)
    w.toggle_agent()
    qtbot.waitUntil(lambda: not robots.isVisible())
    assert title.isVisible() and bin_button.isVisible()
    w.close()


@pytest.mark.parametrize("lang,scale", [("zh", 100), ("en", 125)])
def test_library_thumbnail_centres_survive_filtering_and_resizing(
    qtbot, tmp_path, monkeypatch, lang, scale
):
    settings = {"lang": lang, "scale": scale, "confirm_exit": False}
    w = Workbench(Project.create(tmp_path / "bench"), settings, Preferences(tmp_path / "cfg"))
    qtbot.addWidget(w)
    w.show()
    w.switch("scene")
    qtbot.waitExposed(w)
    dock = w.page.bottom
    buttons = [b for b in dock.findChildren(QToolButton) if b.accessibleName()]
    assert len(buttons) == 6

    def centres():
        positions = []
        for button in buttons:
            if not button.isVisible():
                continue
            caption = button.parentWidget().findChild(QLabel)
            top = button.mapTo(dock, button.rect().center())
            bottom = caption.mapTo(dock, caption.rect().center())
            assert abs(top.x() - bottom.x()) <= 1
            assert caption.width() >= caption.fontMetrics().horizontalAdvance(caption.text())
            assert dock.rect().contains(button.mapTo(dock, button.rect().topLeft()))
            assert dock.rect().contains(caption.mapTo(dock, caption.rect().bottomRight()))
            positions.append(top.x())
        return positions

    assert centres() == pytest.approx([319, 508, 698, 887, 1076, 1266], abs=3)
    assert all((b.width(), b.height()) == (166, 114) for b in buttons)
    selected = []
    monkeypatch.setattr(w, "asset", selected.append)
    qtbot.mouseClick(buttons[2], Qt.LeftButton)
    assert selected == ["table"]

    w.toggle_agent()
    qtbot.waitUntil(lambda: dock.width() < 1300 and len(centres()) == 6)
    positions = centres()
    if scale == 100:
        assert positions == pytest.approx([323, 487, 652, 815, 979, 1142], abs=3)
    # Scaling enlarges the Agent panel, leaving narrower columns for the same six assets.
    steps = [b - a for a, b in zip(positions, positions[1:])]
    assert min(steps) > buttons[0].width() and max(steps) - min(steps) <= 1
    assert all((b.width(), b.height()) == (126, 89) for b in buttons)
    props = next(b for b in dock.findChildren(QToolButton) if b.text().strip() == w.t("道具", "Props"))
    qtbot.mouseClick(props, Qt.LeftButton)
    qtbot.waitUntil(lambda: centres() == positions[:4])
    w.resize(850, 600)
    qtbot.waitUntil(lambda: dock.width() < 760 and len(centres()) == 6)
    w.close()
