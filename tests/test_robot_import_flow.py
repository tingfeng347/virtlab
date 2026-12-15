"""A new project, permission changes, external model import and a fresh desktop session."""

from pathlib import Path

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QInputDialog,
    QMenu,
    QMessageBox,
    QPushButton,
    QStyle,
    QStyleOptionComboBox,
)

from virtlab.access import Preferences
from virtlab.desktop import load_preferences, startup_project
from virtlab.desktop.import_dialog import ImportDialog
from virtlab.desktop.settings import Settings
from virtlab.desktop.window import Workbench
from virtlab.project import Project
from virtlab.robots import builtin

JOINT = "转轴 关节_" + "long_joint_name_" * 3
MOTOR = "电机_" + "long_actuator_name_" * 2


def external_robot(folder, kind):
    folder.mkdir()
    (folder / "unrelated.txt").write_text("unrelated")
    path = folder / (
        "机械臂 示例 " + "带有空格的文件名 " * 6 + "末尾." + ("xml" if kind == "mjcf" else kind)
    )
    if kind == "mjcf":
        dependency = folder / "组件 目录" / "关节 组件.xml"
        dependency.parent.mkdir()
        dependency.write_text(f"""<mujocoinclude>
                <worldbody>
                  <body name="link"><joint name="{JOINT}" range="-90 90"/>
                  <geom type="box" size=".05 .08 .12"/></body>
                </worldbody>
                <actuator><motor name="{MOTOR}" joint="{JOINT}"/></actuator>
            </mujocoinclude>""")
        path.write_text('<mujoco model="机械臂 甲"><include file="组件 目录/关节 组件.xml"/></mujoco>')
    else:
        path.write_text(f"""<robot name="机械臂 乙">
            <link name="base"><visual><geometry><box size=".1 .1 .1"/></geometry></visual></link>
            <link name="arm">
              <inertial><mass value=".2"/><inertia ixx=".01" iyy=".01" izz=".01" ixy="0" ixz="0" iyz="0"/></inertial>
              <visual><geometry><sphere radius=".04"/></geometry></visual>
              <collision><geometry><sphere radius=".04"/></geometry></collision>
            </link>
            <joint name="{JOINT}" type="revolute">
              <parent link="base"/><child link="arm"/><origin xyz="0 0 .4"/><axis xyz="0 1 0"/>
              <limit lower="-1" upper="1" effort="2" velocity="1"/>
            </joint>
        </robot>""")
    return path


def invoke(window, action, interact):
    """Enter the same modal loop as the File menu. Never leave a failed check blocking exec()."""
    visited = []
    failures = []

    def visit():
        dialog = window.active_dialog
        try:
            assert dialog is QApplication.activeModalWidget()
            interact(dialog)
            visited.append(True)
        except BaseException as exc:
            failures.append(exc)
        finally:
            if dialog and dialog.isVisible():
                dialog.cancel() if isinstance(dialog, Settings) else dialog.reject()

    QTimer.singleShot(10, visit)
    action()
    if failures:
        raise failures[0]
    assert visited
    QApplication.processEvents()


def grant(window, kind, level, qtbot):
    def change(dialog):
        qtbot.mouseClick(dialog.tabs["plugins"], Qt.LeftButton)
        QApplication.processEvents()
        qtbot.mouseClick(dialog.findChild(QPushButton, "plugin_" + kind), Qt.LeftButton)
        QApplication.processEvents()
        field = dialog.findChild(QComboBox, "files")
        assert field.isVisible() and field.visibleRegion().boundingRect() == field.rect()
        field.setCurrentIndex(field.findData(level))
        qtbot.mouseClick(dialog.apply_button, Qt.LeftButton)

    invoke(window, window.settings, change)
    assert window.preferences.read()["plugins"][kind]["files"] == level


@pytest.mark.parametrize(
    "lang,kind,size,scale", [("zh", "mjcf", (1586, 992), 100), ("en", "urdf", (820, 570), 125)]
)
def test_external_import_and_revoke_on_fresh_project(
    qtbot, tmp_path, monkeypatch, lang, kind, size, scale
):
    QApplication.instance().setStyle("Fusion")
    profile = Preferences(tmp_path / "临时配置")
    initial = Project.create(tmp_path / "blank")
    config = {
        "project_dir": str(tmp_path / "项目 目录"),
        "confirm_exit": False,
        "lang": lang,
        "scale": scale,
        "startup": "recent",
    }
    w = Workbench(initial, config, profile)
    qtbot.addWidget(w)
    w.resize(*size)
    w.show()
    qtbot.waitExposed(w)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(str(args[-1])))
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: ("中文 项目 01", True))
    w.new_project()
    root = (tmp_path / "项目 目录" / "中文 项目 01").resolve()
    assert w.project.root == root

    model = external_robot(tmp_path / "项目以外 模型", kind)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(model), ""))

    def browse(dialog):
        assert isinstance(dialog, ImportDialog)
        qtbot.mouseClick(dialog.findChild(QPushButton, "browseRobot"), Qt.LeftButton)
        qtbot.wait(40)
        assert dialog.file.toolTip() == str(model)
        assert dialog.file.text().endswith(model.suffix) and "…" in dialog.file.text()

    def blocked(dialog):
        browse(dialog)
        assert not dialog.apply_btn.isEnabled()
        assert dialog.image.image.isNull() and dialog.image.renderer is None
        assert kind.upper() in dialog.image.error
        assert w.t("项目与所选模型目录", "Project and selected folder") in dialog.image.error
        assert not dialog.list_view.findChildren(QComboBox)
        qtbot.mouseClick(dialog.apply_btn, Qt.LeftButton)
        assert dialog.isVisible()

    invoke(w, w.import_dialog, blocked)
    assert not w.project.state()["robot"]
    grant(w, kind, "selected", qtbot)

    qtbot.mouseClick(w.page.tree.rows["cube"][2], Qt.LeftButton)

    def approve(dialog):
        browse(dialog)
        report = dialog.report
        assert report["visible"] and report["format"] == kind.upper() and not report["verified"]
        assert dialog.image.renderer is not None and not dialog.image.image.isNull()
        assert not dialog.image.error and dialog.apply_btn.isEnabled()
        assert report["joints"][0]["name"] == JOINT
        qtbot.mouseClick(dialog.mapping_button, Qt.LeftButton)
        assert dialog.list_view.isHidden()
        qtbot.mouseClick(dialog.mapping_button, Qt.LeftButton)
        QApplication.processEvents()
        (box,) = dialog.list_view.findChildren(QComboBox)
        assert dialog.list_view.horizontalScrollBar().maximum() == 0
        assert box.isVisible() and box.visibleRegion().boundingRect() == box.rect()
        assert JOINT in box.toolTip()
        assert box.currentData() == (MOTOR if kind == "mjcf" else "—")
        qtbot.mouseClick(dialog.apply_btn, Qt.LeftButton)

    invoke(w, w.import_dialog, approve)
    qtbot.wait(70)
    assert w.mode == "scene" and w.other_robot and not w.page.center.error
    assert w.ui["hidden"] == ["cube"]
    original_digest = w.robot["digest"]

    def toggle_parts(window):
        for key in ("robot", JOINT):
            qtbot.mouseClick(window.page.tree.rows[key][2], Qt.LeftButton)

    toggle_parts(w)
    invoke(w, w.import_dialog, approve)
    assert w.robot["digest"] == original_digest
    assert w.ui["hidden"] == ["cube", "robot", JOINT]
    toggle_parts(w)
    state = w.project.state()
    ref = state["robot"]
    assert Path(ref["path"]).parts[:2] == ("assets", ref["digest"])
    packaged = root / ref["path"]
    assert packaged.read_bytes() == model.read_bytes()
    assert not (packaged.parent / "unrelated.txt").exists()
    if kind == "mjcf":
        assert (packaged.parent / "组件 目录" / "关节 组件.xml").is_file()
    grant(w, kind, "project", qtbot)
    invoke(w, w.import_dialog, blocked)
    assert w.project.state() == state
    w.close()
    model.parent.rename(tmp_path / "原文件已移走")

    saved = load_preferences(profile)
    reopened = Workbench(startup_project(None, saved), saved, profile)
    qtbot.addWidget(reopened)
    reopened.resize(*size)
    reopened.show()
    qtbot.wait(100)
    assert reopened.project.root == root
    assert reopened.robot["digest"] == ref["digest"]
    assert reopened.prefs["plugins"][kind]["files"] == "project"
    assert reopened.world.model.joint(JOINT).name == JOINT
    assert not reopened.page.center.error and not reopened.page.center.image.isNull()
    toggle_parts(reopened)
    invoke(reopened, reopened.import_dialog, lambda d: qtbot.mouseClick(d.apply_btn, Qt.LeftButton))
    assert reopened.robot["digest"] != ref["digest"]
    assert reopened.ui["hidden"] == ["cube"]
    reopened.asset("panda")
    assert not reopened.other_robot and reopened.project.state()["robot"] is None
    reopened.close()


@pytest.mark.parametrize("height", [570, 800])
def test_all_go2_mappings_fit_and_builtin_menu_switches_models(qtbot, tmp_path, height):
    QApplication.instance().setStyle("Fusion")
    w = Workbench(
        Project.create(tmp_path / "project"),
        {"lang": "en", "scale": 125, "confirm_exit": False},
        Preferences(tmp_path / "cfg"),
    )
    qtbot.addWidget(w)
    w.resize(820, height)
    w.show()
    w.switch("scene")
    dialog = ImportDialog(w)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.wait(100)
    assert dialog.report["mapping"]["FR_hip_joint"] == 0

    def choose(name):
        menu = QApplication.activePopupWidget()
        assert isinstance(menu, QMenu)
        entry = next(action for action in menu.actions() if action.text() == name)
        menu.setActiveAction(entry)
        qtbot.keyClick(menu, Qt.Key_Return)

    for label, key in [("Menagerie Go2", "go2_menagerie"), ("MJX Panda", "mjx_panda")]:
        QTimer.singleShot(0, lambda name=label: choose(name))
        qtbot.mouseClick(dialog.builtin_button, Qt.LeftButton)
        qtbot.wait(80)
        assert dialog.path == builtin(key)
        assert dialog.report["verified"] and not dialog.image.error
        assert dialog.list_view.horizontalScrollBar().maximum() == 0
        if key == "go2_menagerie":
            assert dialog.report["mapping"]["FR_hip_joint"] == 3
            assert dialog.list_view.verticalScrollBar().maximum() == 0
            renderer = dialog.image.renderer
            safe = dialog.image.rect().adjusted(10, 10, -10, -10)
            for leg in ("FR", "FL", "RR", "RL"):
                pixel = renderer.projection.point(renderer.data.geom(leg).xpos)
                assert pixel is not None and safe.contains(pixel.toPoint())
            boxes = dialog.list_view.findChildren(QComboBox)
            assert len(boxes) == 4
            for combo in [dialog.unit, dialog.up, *boxes]:
                assert combo.visibleRegion().boundingRect() == combo.rect()
                option = QStyleOptionComboBox()
                combo.initStyleOption(option)
                space = combo.style().subControlRect(
                    QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, combo
                )
                assert combo.fontMetrics().horizontalAdvance(combo.currentText()) <= space.width()
            assert "FR_hip_joint" in boxes[0].toolTip()
            old = dialog.image.view.copy()
            dialog.image._change(azimuth=180)
            qtbot.mouseDClick(dialog.image, Qt.LeftButton)
            assert dialog.image.view == old
    qtbot.mouseClick(dialog.apply_btn, Qt.LeftButton)
    w.after_edit()
    assert w.project.state()["robot"]["digest"] == dialog.report["digest"]
    w.close()


def test_import_uses_current_permission_and_clears_failed_preview(qtbot, tmp_path, monkeypatch):
    from virtlab.access import default_grants

    project = Project.create(tmp_path / "lab")
    w = Workbench(project, {"confirm_exit": False}, Preferences(tmp_path / "cfg"))
    qtbot.addWidget(w)
    w.show()
    w.prefs["plugins"]["mjcf"]["files"] = "selected"
    d = ImportDialog(w)
    qtbot.addWidget(d)
    d.show()
    d.choose(external_robot(tmp_path / "外部 文档", "mjcf"))
    qtbot.wait(50)
    assert d.apply_btn.isEnabled() and not d.image.image.isNull()
    assert "控制器未匹配" in d.result.toolTip()
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    w.prefs["plugins"] = default_grants()
    d.apply_btn.click()
    assert warnings and "设置 → 插件" in warnings[0]
    assert not d.apply_btn.isEnabled() and d.image.image.isNull()
    assert not project.state()["robot"]
    empty = project.root / "空模型.xml"
    empty.write_text("<mujoco><worldbody/></mujoco>")
    d.choose(empty)
    assert "没有可见" in d.image.error and not d.apply_btn.isEnabled()
    w.prefs["plugins"]["mjcf"]["enabled"] = False
    d.choose(builtin("go2"))
    assert "启用" in d.image.error and "MJCF" in d.image.error
    d.reject()
    w.close()
