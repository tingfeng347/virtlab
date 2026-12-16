"""Resource arrows share the folder click targets in both desktop docks."""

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
