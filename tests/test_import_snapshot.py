"""The robot accepted in the modal must be the one the user inspected."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from virtlab.access import Access, Preferences
from virtlab.dependencies import model_source, restore_builtin
from virtlab.desktop.import_dialog import ImportDialog
from virtlab.desktop.window import Workbench
from virtlab.project import Project
from virtlab.robots import builtin
from virtlab.robots._assets import Source


def part(joint):
    return f"""<mujocoinclude><worldbody><body name="link">
        <joint name="{joint}" range="-45 45"/>
        <geom type="box" size=".1 .1 .1"/>
        </body></worldbody></mujocoinclude>"""


@pytest.fixture
def preview(tmp_path, qtbot, monkeypatch):
    project = Project.create(tmp_path / "新建 项目")
    window = Workbench(project, {"confirm_exit": False}, Preferences(tmp_path / "profile"))
    qtbot.addWidget(window)
    window.show()
    model = project.root / "机器人.xml"
    model.write_text('<mujoco model="preview"><include file="part.xml"/></mujoco>', encoding="utf-8")
    dependency = project.root / "part.xml"
    dependency.write_text(part("original"), encoding="utf-8")
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    dialog = ImportDialog(window)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.choose(model)
    assert dialog.apply_btn.isEnabled() and dialog.report["joints"][0]["name"] == "original"
    yield dialog, project, model, dependency, warnings
    if dialog.isVisible():
        dialog.reject()
    window.close()


def test_replaced_model_requires_a_new_preview(preview, qtbot):
    dialog, project, model, _, warnings = preview
    before = project.state()
    model.write_text('<mujoco model="replacement"><worldbody/></mujoco>', encoding="utf-8")
    qtbot.mouseClick(dialog.apply_btn, Qt.LeftButton)
    assert warnings and dialog.isVisible() and not dialog.apply_btn.isEnabled()
    assert "没有可见" in dialog.image.error
    assert project.state() == before
    assert not (project.root / "assets").exists()


def test_changed_include_requires_confirmation_and_commits_reviewed_bytes(preview, qtbot, monkeypatch):
    dialog, project, _, dependency, warnings = preview
    before = project.state()
    qtbot.mouseClick(dialog.limits, Qt.LeftButton)
    dependency.write_text(part("replacement"), encoding="utf-8")
    qtbot.mouseClick(dialog.apply_btn, Qt.LeftButton)
    assert warnings and dialog.isVisible() and dialog.apply_btn.isEnabled()
    assert project.state() == before
    assert not (project.root / "assets").exists()
    assert dialog.report["joints"][0]["name"] == "replacement"
    digest = dialog.report["digest"]
    reviewed = dependency.read_bytes()
    pack = Source.pack

    def change_during_copy(source, destination):
        dependency.write_text(part("third"), encoding="utf-8")
        return pack(source, destination)

    monkeypatch.setattr(Source, "pack", change_during_copy)
    qtbot.mouseClick(dialog.apply_btn, Qt.LeftButton)
    assert not dialog.isVisible()
    reopened = Project(project.root)
    robot = reopened.state()["robot"]
    assert robot["digest"] == digest and not robot["options"]["limits"]
    assert robot["joints"][0]["name"] == "replacement"
    assert dependency.read_bytes() != reviewed
    assert model_source(reopened, robot).files["part.xml"] == reviewed


def test_linked_assets_folder_is_rejected_before_writing(preview, tmp_path, qtbot):
    dialog, project, model, _, warnings = preview
    other = tmp_path / "other"
    other.mkdir()
    try:
        (project.root / "assets").symlink_to(other, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Cannot create directory symlinks on this host: {exc}")
    qtbot.mouseClick(dialog.apply_btn, Qt.LeftButton)
    assert warnings and dialog.isVisible() and not project.state()["robot"]
    access = Access(project)
    with pytest.raises(PermissionError, match="assets"):
        access.robot(model, save=True)
    robot = access.robot(builtin("go2"))
    robot["path"] = f"assets/{robot['digest']}/{builtin('go2').name}"
    with pytest.raises(PermissionError, match="assets"):
        restore_builtin(project, robot, access)
    assert not list(other.iterdir())


def test_replacing_panda_reveals_only_the_new_arm(qtbot, tmp_path):
    window = Workbench(
        Project.create(tmp_path / "project"),
        {"confirm_exit": False},
        Preferences(tmp_path / "profile"),
    )
    qtbot.addWidget(window)
    window.show()
    window.switch("scene")

    def hide(*names):
        for name in names:
            qtbot.mouseClick(window.page.tree.rows[name][2], Qt.LeftButton)

    def import_model(model):
        dialog = ImportDialog(window, model)
        qtbot.addWidget(dialog)
        dialog.show()
        assert dialog.report["verified"]
        qtbot.mouseClick(dialog.apply_btn, Qt.LeftButton)
        assert not dialog.isVisible()
        window.after_edit()
        assert window.robot["digest"] == dialog.report["digest"]

    hide("cube", "panda", "base", "arm", "gripper")
    import_model("mjx_panda")
    assert window.ui["hidden"] == ["cube"]
    hide("gripper")
    import_model("mjx_panda")
    assert window.ui["hidden"] == ["cube", "gripper"]
    import_model("go2")
    hide("robot", "FR_hip_joint")
    import_model("panda")
    assert window.ui["hidden"] == ["cube"]
    window.close()
