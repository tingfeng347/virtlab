"""Exercise the actual scene/debug docks across rebuilds and fresh desktop sessions."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QStyle, QStyleOptionFrame, QToolButton

from virtlab.access import Preferences
from virtlab.desktop.window import Workbench
from virtlab.project import Project


@pytest.fixture
def desktop(qtbot, tmp_path):
    QApplication.instance().setStyle("Fusion")
    project = Project.create(tmp_path / "project")
    cube = project.state()["scene"]["cube"]
    project.edit(
        {
            f"box{i}": {**cube, "position": [1 + i * 0.1, 0, 0.02], "name": f"Extra {i}"}
            for i in range(13)
        }
    )
    prefs = Preferences(tmp_path / "config")

    def start(settings=None):
        window = Workbench(Project(project.root), settings, prefs)
        window.resize(1280, 640)
        qtbot.addWidget(window)
        window.show()
        qtbot.waitExposed(window)
        qtbot.wait(40)
        return window

    return start


def click(qtbot, button, area=None):
    if area is not None:
        area.ensureWidgetVisible(button, 0, 0)
        QApplication.processEvents()
    assert button.isVisible() and not button.visibleRegion().isEmpty()
    qtbot.mouseClick(button, Qt.LeftButton)
    qtbot.wait(25)


def fold_section(w, qtbot, name):
    inspector = w.page.inspector
    button = next(b for b in inspector.widget.findChildren(QToolButton) if b.text().strip() == name)
    click(qtbot, button, inspector.scroller)


def select(w, qtbot, key):
    tree = w.page.tree
    click(qtbot, tree.rows[key][1], tree.scroller)
    assert w.selection == key


def scroll_to(w, left, right):
    for dock, position in ((w.page.tree, left), (w.page.inspector, right)):
        bar = dock.scroller.verticalScrollBar()
        assert bar.maximum() >= position
        bar.setValue(position)


def assert_docks(w, mode, key, left, right):
    assert (w.mode, w.selection) == (mode, key)
    tree, inspector = w.page.tree, w.page.inspector
    assert tree.widget.isVisible() and inspector.widget.isVisible()
    assert w.colors["selected"] in tree.rows[key][0].styleSheet()
    assert tree.scroller.verticalScrollBar().value() == left
    assert inspector.scroller.verticalScrollBar().value() == right
    debug = mode == "debug"
    assert tree.rows["arm"][0].isHidden() == debug
    assert tree.categories.isVisible() == debug
    assert inspector.fields["mass", None].isVisible() != debug
    if not debug:
        assert not inspector.fields["roughness", None].isVisible()


def test_dock_state_is_local_to_workspace_and_object_even_behind_agent(desktop, qtbot):
    w = desktop({"lang": "en", "scale": 125, "confirm_exit": False})
    click(qtbot, w.page.tree.rows["panda"][0].layout().itemAt(0).widget())
    click(qtbot, w.page.tree.arrow)
    fold_section(w, qtbot, "Physics")
    scroll_to(w, 175, 42)
    click(qtbot, w.agent_button)
    w.language()
    qtbot.wait(35)
    click(qtbot, w.agent_button)
    assert_docks(w, "debug", "cube", 175, 42)
    click(qtbot, w.tabs[0])
    select(w, qtbot, "spare")
    fold_section(w, qtbot, "材质")
    scroll_to(w, 119, 107)
    click(qtbot, w.agent_button)
    w.apply({**w.prefs, "theme": "light", "accent": "#3978E8"})
    qtbot.wait(35)
    click(qtbot, w.agent_button)
    assert_docks(w, "scene", "spare", 119, 107)
    select(w, qtbot, "cube")
    assert w.page.inspector.fields["roughness", None].isVisible()
    assert w.page.inspector.scroller.verticalScrollBar().value() == 0
    select(w, qtbot, "spare")
    assert_docks(w, "scene", "spare", 119, 107)
    click(qtbot, w.agent_button)
    click(qtbot, w.tabs[1])
    assert w.chat
    w.close()

    reopened = desktop()
    assert reopened.prefs["lang"] == "zh" and reopened.colors["accent"] == "#3978E8"
    assert reopened.chat
    click(qtbot, reopened.agent_button)
    assert_docks(reopened, "debug", "cube", 175, 42)
    click(qtbot, reopened.tabs[0])
    assert_docks(reopened, "scene", "spare", 119, 107)
    reopened.close()


def test_compact_docks_restore_after_hidden_rebuild(desktop, qtbot):
    w = desktop({"confirm_exit": False})
    scroll_to(w, 91, 56)
    w.resize(820, 570)
    qtbot.wait(40)
    w.language()
    qtbot.wait(40)
    assert not w.page.left.isVisible() and not w.page.right.isVisible()
    for side, dock, value in [("left", w.page.tree, 91), ("right", w.page.inspector, 56)]:
        w.toggle_dock(side)
        qtbot.wait(35)
        assert dock.scroller.isVisible()
        assert dock.scroller.verticalScrollBar().value() == value
    w.close()


def test_long_names_leave_xyz_values_and_visibility_toggle_reachable(desktop, qtbot):
    w = desktop({"lang": "en", "scale": 125, "confirm_exit": False})
    name = "Imported component " * 3 + "needle" + " 固定位置" * 10
    w.project.edit({"spare": {"name": name}, "camera": {"name": name}})
    w.project.put("name", name)
    w.refresh()
    qtbot.wait(35)
    select(w, qtbot, "spare")
    for scale in (125, 150, 100):
        w.apply({**w.prefs, "scale": scale})
        qtbot.wait(40)
        tree, inspector = w.page.tree, w.page.inspector
        assert tree.scroller.horizontalScrollBar().maximum() == 0
        assert inspector.scroller.horizontalScrollBar().maximum() == 0
        _, label, eye, _ = tree.rows["spare"]
        assert "…" in label.text() and label.toolTip() == name
        tree.scroller.ensureWidgetVisible(eye)
        QApplication.processEvents()
        assert eye.visibleRegion().boundingRect() == eye.rect()
        assert any(
            x.toolTip() == name and "…" in x.text() for x in inspector.widget.findChildren(QLabel)
        )
        for (field, index), editor in inspector.fields.items():
            inspector.scroller.ensureWidgetVisible(editor)
            QApplication.processEvents()
            assert editor.visibleRegion().boundingRect() == editor.rect()
            option = QStyleOptionFrame()
            editor.initStyleOption(option)
            contents = editor.style().subElementRect(QStyle.SE_LineEditContents, option, editor)
            assert editor.fontMetrics().horizontalAdvance(editor.text()) <= contents.width() - 4, (
                field,
                index,
            )
        assert inspector.fields["position", 1].text().startswith("-")
        assert inspector.combo.currentText().endswith("RGB")
        assert inspector.combo.toolTip().startswith(name)
    inspector.combo.setCurrentIndex(inspector.combo.findData("segmentation"))
    assert inspector.combo.currentText().endswith("Segmentation")
    assert inspector.combo.toolTip() == name + "  ·  Segmentation"
    click(qtbot, eye, tree.scroller)
    assert "spare" in w.ui["hidden"]
    tree.open_search()
    tree.search.setText("needle")
    assert not tree.rows["spare"][0].isHidden()
    assert tree.rows["cube"][0].isHidden()
    w.close()
