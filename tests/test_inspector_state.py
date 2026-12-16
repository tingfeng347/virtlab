"""Exercise the actual scene/debug docks across rebuilds and fresh desktop sessions."""

from math import pi

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QStyle, QStyleOptionFrame, QToolButton

from virtlab.access import Access, Preferences
from virtlab.desktop.window import Workbench
from virtlab.project import Project
from virtlab.robots import builtin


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


def click(qtbot, button, area=None, *, ready=None):
    if area is not None:
        area.ensureWidgetVisible(button, 0, 0)
        QApplication.processEvents()
    assert button.isVisible() and not button.visibleRegion().isEmpty()
    qtbot.mouseClick(button, Qt.LeftButton)
    if ready is None:
        qtbot.wait(25)
    else:
        qtbot.waitUntil(ready)


def fold_section(w, qtbot, name):
    inspector = w.page.inspector
    button = next(b for b in inspector.widget.findChildren(QToolButton) if b.text().strip() == name)
    click(qtbot, button, inspector.scroller)


def select(w, qtbot, key):
    def inspector_ready():
        # The new dock queues its scroll restoration from showEvent.
        inspector = w.page.inspector
        return (
            inspector.key == key and inspector.scroller.isVisible() and not inspector.scroller.restoring
        )

    tree = w.page.tree
    click(qtbot, tree.rows[key][1], tree.scroller, ready=inspector_ready)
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


def test_panda_arm_and_finger_previews_follow_controls_without_editing_project(desktop, qtbot):
    w = desktop({"lang": "en", "scale": 150, "confirm_exit": False})
    click(qtbot, w.tabs[0])
    state = w.project.state()
    select(w, qtbot, "panda")
    inspector = w.page.inspector
    assert len(inspector.fields) == 9
    assert inspector.scroller.horizontalScrollBar().maximum() == 0
    for field in inspector.fields.values():
        edit = field.lineEdit()
        assert edit.fontMetrics().horizontalAdvance(edit.text()) <= edit.width() - 4
    select(w, qtbot, "arm")
    assert len(w.page.inspector.fields) == 7
    spin = w.page.inspector.fields["joint", 0]
    old = spin.value()
    qtbot.keyClick(spin, Qt.Key_Up)
    assert w.frame["qpos"][0] == pytest.approx(old + 0.05)
    select(w, qtbot, "gripper")
    inspector = w.page.inspector
    assert len(inspector.fields) == 2
    assert inspector.scroller.horizontalScrollBar().maximum() == 0
    buttons = {b.text(): b for b in inspector.widget.findChildren(QPushButton)}
    for command, expected in [("Open gripper", 0.04), ("Close gripper", 0)]:
        click(qtbot, buttons[command], inspector.scroller)
        for (_, address), field in inspector.fields.items():
            assert field.value() == w.frame["qpos"][address] == expected
    assert w.project.state() == state
    w.close()


def test_go2_and_uncontrolled_model_joint_inputs_respect_limits(desktop, qtbot):
    w = desktop({"lang": "en", "scale": 125, "confirm_exit": False})
    click(qtbot, w.tabs[0])
    click(qtbot, w.page.tree.rows["panda"][0].layout().itemAt(0).widget())
    Access(w.project).robot(builtin("go2"), save=True)
    w.after_edit()
    qtbot.wait(50)
    assert w.selection == "robot" and len(w.page.inspector.fields) == 12
    select(w, qtbot, "FR_hip_joint")
    address = w.world.model.joint("FR_hip_joint").qposadr[0]
    assert len(w.page.inspector.fields) == 1
    spin = w.page.inspector.fields["joint", address]
    assert spin.accessibleName() == "FR_hip_joint"
    qtbot.keyClick(spin, Qt.Key_Up)
    assert w.frame["qpos"][address] == spin.value()
    name = "very_long_joint_name_" * 5
    source = w.project.root / "model.xml"
    source.write_text(f"""<mujoco><worldbody><body>
        <joint name="{name}" range="-90 90"/>
        <joint name="base" type="slide" axis="1 0 0" range="0 .05"/>
        <geom type="box" size=".04 .04 .04"/>
    </body></worldbody></mujoco>""")
    report = Access(w.project).robot(source, save=True)
    assert report["visible"] and not report["verified"]
    w.after_edit()
    qtbot.wait(50)
    select(w, qtbot, name)
    inspector = w.page.inspector
    assert inspector.scroller.horizontalScrollBar().maximum() == 0
    assert any(x.toolTip() == name and "…" in x.text() for x in inspector.widget.findChildren(QLabel))
    spin = inspector.fields["joint", 0]
    assert spin.visibleRegion().boundingRect() == spin.rect()
    assert spin.maximum() > pi / 2
    spin.setValue(spin.maximum())
    assert w.frame["qpos"][0] == pytest.approx(pi / 2)
    select(w, qtbot, "base")
    inspector = w.page.inspector
    assert inspector.fields["joint", 1].maximum() == 0.05
    assert any(label.text().endswith("] m") for label in inspector.widget.findChildren(QLabel))
    w.close()
