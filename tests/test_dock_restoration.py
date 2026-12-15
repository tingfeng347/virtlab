"""Research docks keep the reviewer's place during Agent and appearance changes."""

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QScrollArea, QToolButton

from virtlab.access import Preferences
from virtlab.desktop.window import Workbench
from virtlab.project import Project
from virtlab.runs import Episode


@pytest.fixture
def workbench(tmp_path, qtbot):
    QApplication.instance().setStyle("Fusion")
    project = Project.create(tmp_path / "lab")
    demo = Episode(project, kind="demo").finish()
    project.put("example", {"demo": demo})
    w = Workbench(project, {"confirm_exit": False}, Preferences(tmp_path / "profile"))
    qtbot.addWidget(w)
    w.show()
    w.activateWindow()
    qtbot.waitExposed(w)
    yield w
    w.close()


def click(qtbot, button):
    qtbot.mouseClick(button, Qt.LeftButton)
    qtbot.wait(45)


def toolbar(w, tip):
    return next(
        b for group in w.header_bars[0] for b in group.findChildren(QToolButton) if b.toolTip() == tip
    )


def sidebar(w):
    dock = w.page.right
    area = dock if isinstance(dock, QScrollArea) else dock.findChild(QScrollArea)
    return area.verticalScrollBar()


def test_research_docks_wait_until_visible_before_restoring_scroll(workbench, qtbot):
    w = workbench
    rid = Episode(w.project, interval=0.2).finish()
    Episode.branch(w.project, rid, 3.8, offset=(0, 0.04)).finish()
    w.resize(1280, 600)
    for mode in ("training", "datasets", "experiments"):
        w.switch(mode)
        qtbot.wait(45)
        bar = sidebar(w)
        position = bar.maximum() - 5
        assert position > 0
        bar.setValue(position)
        click(qtbot, w.agent_button)
        assert not w.page.right.isVisible()
        click(qtbot, toolbar(w, "切换主题"))
        click(qtbot, w.agent_button)
        assert w.page.right.isVisible()
        assert sidebar(w).value() == position


def test_episode_label_focus_after_language_preview_and_dialog_close(workbench, qtbot):
    w = workbench
    click(qtbot, w.tabs[3])
    labels = w.page.labels
    marker = labels.item(3)
    qtbot.mouseClick(labels.viewport(), Qt.LeftButton, pos=labels.visualItemRect(marker).center())
    demo = w.ui["demo"]

    def check():
        assert w.focusWidget() == w.page.labels
        assert w.page.labels.currentItem().data(Qt.UserRole) == "3"
        assert w.ui["demo"] == demo and w.current_time() == 6.5

    check()
    click(qtbot, toolbar(w, "切换语言"))
    check()
    assert w.page.labels.currentItem().text() == "Place"

    def close_settings():
        qtbot.keyClick(w.active_dialog, Qt.Key_Escape)

    def preview_then_cancel():
        dialog = w.active_dialog
        dialog.tiles["light"].click()
        qtbot.wait(40)
        dialog.cancel()

    for action in (close_settings, preview_then_cancel):
        QTimer.singleShot(25, action)
        click(qtbot, toolbar(w, "Settings"))
        check()


def test_appearance_changes_preserve_focused_draft(workbench, qtbot):
    w = workbench
    click(qtbot, w.agent_button)
    qtbot.keyClicks(w.chat.input, "draft")
    click(qtbot, toolbar(w, "切换主题"))
    assert w.focusWidget() == w.chat.input
    qtbot.keyClick(w.chat.input, Qt.Key_Space)
    assert not w.playing and w.chat.input.toPlainText() == "draft "
