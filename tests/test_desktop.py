"""End-to-end Qt inputs against a real temporary project."""

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from virtlab.access import Preferences
from virtlab.desktop.import_dialog import ImportDialog
from virtlab.desktop.window import Workbench
from virtlab.project import Project
from virtlab.runs import Episode


@pytest.fixture
def host(qtbot, tmp_path):
    QApplication.instance().setStyle("Fusion")
    project = Project.create(tmp_path / "project")
    rid = Episode(project, interval=0.2).finish()
    project.put("example", {"debug": rid})
    window = Workbench(project, {"confirm_exit": False}, Preferences(tmp_path / "cfg"))
    qtbot.addWidget(window)
    window.show()
    window.activateWindow()
    qtbot.wait(120)
    assert not window.page.center.error
    yield window
    if window.recording:
        window.stop_record()
    window.close()


def test_debug_state(host, qtbot):
    w = host
    before = w.page.center.geometry()
    assert w.current_time() == 4.2 and w.selection == "cube"
    qtbot.mouseClick(w.agent_button, Qt.LeftButton)
    qtbot.wait(50)
    assert w.chat and w.page.center.geometry() == before
    w.chat.input.setPlainText("草稿")
    w.toggle_theme()
    qtbot.wait(100)
    assert w.chat.input.toPlainText() == "草稿"
    qtbot.keyClick(w.chat.input, Qt.Key_J, Qt.ControlModifier)
    qtbot.wait(80)
    assert not w.chat
    w.toggle_agent()
    assert w.chat.input.toPlainText() == "草稿"
    w.language()
    assert w.prefs["lang"] == "en"
    w.seek(3.8)
    assert w.frame["time"] == pytest.approx(3.8)
    assert w.chat.session["ref"]["time"] == 4.2
    w.toggle_agent()
    w.play()
    qtbot.wait(160)
    w.play()
    assert w.current_time() > 3.8


def test_debug_reference_layout_with_and_without_agent(host, qtbot):
    """Window coordinates from docs/原型图/GUI/界面标注.md, at the reference scale."""
    host.resize(1586, 992)
    page = host.page

    def bounds(widget):
        origin = widget.mapTo(host, QPoint())
        return origin.x(), origin.y(), widget.width(), widget.height()

    def check_layout():
        assert bounds(page.left) == (0, 88, 260, 683)
        # The five-pixel divider puts the viewport one pixel inside the sketch.
        assert bounds(page.center) == (265, 88, 976, 683)
        assert host.current_time() == 4.2
        if host.chat:
            assert page.right.isHidden()
            assert bounds(host.chat.widget) == (1246, 88, 340, 869)
            assert bounds(page.bottom) == (0, 776, 1241, 181)
        else:
            assert page.right.isVisible()
            assert bounds(page.right) == (1246, 88, 340, 683)
            assert bounds(page.bottom) == (0, 776, 1586, 181)

    qtbot.waitUntil(check_layout)
    for opened in (True, False):
        qtbot.mouseClick(host.agent_button, Qt.LeftButton)
        assert bool(host.chat) == opened
        qtbot.waitUntil(check_layout)


def test_manual_override(host, qtbot, monkeypatch):
    w = host
    qtbot.mouseClick(w.tabs[0], Qt.LeftButton)
    qtbot.wait(100)
    assert w.selection == "bin"
    input = w.page.inspector.fields[("position", 0)]
    input.setFocus()
    input.selectAll()
    qtbot.keyClicks(input, "0.510")
    qtbot.keyClick(input, Qt.Key_Return)
    qtbot.wait(120)
    assert w.scene["bin"]["position"][0] == 0.51
    w.toggle_agent()
    w.chat.input.setPlainText("把盒子加宽 4 厘米，位置别动。")
    qtbot.keyClick(w.chat.input, Qt.Key_Return)
    assert w.scene["bin"]["size"][0] == 0.24
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    w.chat.action(w.chat.session["messages"][-1])
    assert w.scene["bin"]["size"][0] == 0.28 and w.scene["bin"]["position"][0] == 0.51
    w.undo()
    assert w.scene["bin"]["size"][0] == 0.24
    w.redo()
    assert w.scene["bin"]["size"][0] == 0.28


def test_teleop_record_and_play(host, qtbot):
    w = host
    w.start_record()
    qtbot.wait(90)
    assert w.recording and not w.playing
    central = w.page.center
    qtbot.keyClick(central, Qt.Key_C)
    qtbot.keyPress(central, Qt.Key_D)
    for i in range(4):
        w.step()
    qtbot.keyRelease(central, Qt.Key_D)
    qtbot.keyClick(central, Qt.Key_V)
    w.step()
    qtbot.keyClick(central, Qt.Key_Return)
    qtbot.wait(35)
    assert not w.recording
    r = w.project.run(w.ui["demo"])
    assert len(r["frames"]) == 6
    assert r["frames"][0]["action"][3] == 0.0
    assert r["frames"][-2]["action"][3] == 0.075
    assert r["frames"][3]["action"][0] > r["frames"][0]["action"][0]
    assert r["frames"][1]["time"] == r["frames"][0]["effective"]


def test_import_and_control(host, qtbot):
    w = host
    w.switch("scene")
    dialog = ImportDialog(w)
    qtbot.addWidget(dialog)
    assert dialog.report["verified"] and len(dialog.report["joints"]) == 12
    dialog.commit()
    w.after_edit()
    qtbot.wait(100)
    assert w.other_robot and w.robot["kind"] == "go2"
    w.run_debug()
    w.seek(3.0)
    assert w.frame["height"] > 0.26
    w.switch("scene")
    w.ui["hidden"] = ["robot", "FR_hip_joint", "panda", "arm", "base", "gripper", "spare"]
    w.asset("panda")
    assert w.ui["hidden"] == ["spare"]
    assert w.scene["panda"]["name"] == "Panda" and not w.other_robot


def test_compact_docks_resize_and_backup_rotation(host, qtbot):
    w = host
    w.resize(850, 600)
    qtbot.wait(60)
    assert w.page.left.isHidden() and w.page.right.isHidden()
    w.toggle_dock("left")
    qtbot.wait(40)
    assert not w.page.left.isHidden() and w.page.tree.categories.isHidden()
    w.toggle_dock("right")
    qtbot.wait(40)
    assert not w.page.right.isHidden() and w.page.left.isHidden()
    w.resize(1586, 992)
    qtbot.wait(60)
    assert w.page.inspector.camera.height() == 252
    assert w.page.tree.categories.isVisible()
    root = w.project.root / "backups"
    root.mkdir()
    file = root / "2025.virtlab"
    file.write_bytes(b"outside the rotation")
    w.prefs["backups"] = 1
    w.save(backup=True)
    w.save(backup=True)
    assert file.read_bytes() == b"outside the rotation"
    assert len(list(root.glob("auto-*.virtlab"))) == 1


def test_unbundled_geometry_editing_and_relink(host, qtbot, tmp_path):
    from virtlab import archive
    from virtlab.access import Access

    original = Project.create(tmp_path / "model")
    xml = original.root / "object.xml"
    xml.write_text('<mujoco><worldbody><geom type="sphere" size="0.1"/></worldbody></mujoco>')
    Access(original).robot(xml, save=True)
    lite = archive.unpack(archive.export(original, tmp_path / "no-model"), tmp_path / "remote")
    host.set_project(lite)
    host.switch("scene")
    qtbot.wait(60)
    assert host.model_error and not host.robot and host.project.state()["robot"]
    host.edit("cube", {"mass": 0.09})
    assert lite.state()["scene"]["cube"]["mass"] == 0.09
    saved = lite.root / xml.name
    saved.write_text(xml.read_text())
    Access(lite).robot(saved, save=True)
    host.after_edit()
    qtbot.wait(80)
    assert not host.model_error and host.other_robot
    assert not archive.capabilities(lite)["missing"]


def test_3d_proposal_can_be_cancelled(host, qtbot, monkeypatch):
    host.switch("scene")
    host.toggle_agent()
    host.chat.input.setPlainText("Set the bin width to 28 cm")
    host.chat.send()
    answer = host.chat.session["messages"][-1]
    original = host.project.state()

    def discard(*_):
        qtbot.wait(100)
        assert host.scene["bin"]["size"][0] == pytest.approx(0.28)
        assert host.page.center.renderer.source is not host.world.model
        assert host.project.state() == original
        return QMessageBox.No

    monkeypatch.setattr(QMessageBox, "question", discard)
    host.chat.action(answer)
    assert host.scene == original["scene"] and host.project.state() == original
    assert host.page.center.renderer.source is host.world.model


def test_import_camera_and_mapping(host, qtbot):
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QComboBox

    dlg = ImportDialog(host)
    qtbot.addWidget(dlg)
    dlg.show()
    qtbot.wait(140)
    assert dlg.image.renderer is not None and not dlg.image.error
    assert dlg.image.strip.isHidden()
    mapping = dlg.list_view.findChildren(QComboBox)
    assert len(mapping) == 4 and "FR_hip" in mapping[0].toolTip()
    old = dlg.image.view["azimuth"]
    qtbot.mousePress(dlg.image, Qt.LeftButton, pos=QPoint(140, 150))
    qtbot.mouseMove(dlg.image, QPoint(190, 180))
    qtbot.mouseRelease(dlg.image, Qt.LeftButton, pos=QPoint(190, 180))
    assert dlg.image.view["azimuth"] != old
    from virtlab.robots import builtin

    dlg.choose(builtin("panda"))
    assert dlg.report["verified"]
    dlg.limits.setChecked(False)
    assert not dlg.report["verified"] and dlg.apply_btn.isEnabled()
    dlg.reject()
    assert dlg.image.renderer is None


def test_checkpoint_takeover_never_changes_the_parent(host, qtbot):
    before = host.project.run(host.ui["debug"])
    host.start_record(episode=Episode.branch(host.project, before["id"], 3.8, manual=True))
    assert host.recording and host.current_time() == pytest.approx(3.8)
    qtbot.keyPress(host.page.center, Qt.Key_D)
    for _ in range(4):
        host.step()
    qtbot.keyRelease(host.page.center, Qt.Key_D)
    qtbot.keyClick(host.page.center, Qt.Key_Return)
    assert host.mode == "experiments" and not host.recording
    child = host.project.run(host.ui["branch"])
    assert child["definition"]["modification"]["manual"]
    assert child["frames"][-1]["time"] == pytest.approx(3.88)
    assert host.project.run(before["id"]) == before
    assert not host.ui.get("demo")


def test_human_only_protocol_confirmation(host, qtbot):
    import pytest

    from virtlab.agent import Tools
    from virtlab.desktop.rules import Rules

    p = host.project
    prior = p.run(host.ui["debug"])
    tools = Tools(p, "researcher", writes=True)
    tools.call(
        "propose_protocol", {"patch": {"stable_time": 0.75, "observations": ["time", "pick", "place"]}}
    )
    with pytest.raises(ValueError):
        tools.call("propose_protocol", {"patch": {"observations": ["cube"]}})
    for commit in (False, True):
        dialog = Rules(host)
        qtbot.addWidget(dialog)
        dialog.changes.setCurrentIndex(1)
        assert dialog.stability.value() == 0.75 and not dialog.keys["ee"].isChecked()
        assert p.state()["protocol"]["version"] == 1
        if commit:
            dialog.accept()
        else:
            dialog.reject()
    assert p.state()["protocol"]["version"] == 2
    assert p.run(prior["id"]) == prior


def test_scrub_reuses_recorded_tracks_only_at_the_same_size(host, qtbot):
    w = host
    bar = w.page.timeline
    before = bar.grab().toImage()
    layer = bar._track_cache[1].cacheKey()
    w.seek(7.8)
    assert bar.grab().toImage() != before
    assert bar._track_cache[1].cacheKey() == layer
    w.toggle_agent()
    qtbot.wait(70)
    assert w.page.timeline is bar
    bar.grab()
    assert bar._track_cache[1].cacheKey() != layer
    w.start_record()
    try:
        w.step()
        qtbot.wait(70)
        w.page.timeline.grab()
        assert w.page.timeline._track_cache is None
    finally:
        w.stop_record()


def test_undo_redo_keys_and_recording_guard(host, qtbot):
    partner = host.ui["debug"]
    host.switch("scene")
    host.edit("cube", {"mass": 0.19})
    qtbot.keyClick(host.page.center, Qt.Key_Z, Qt.ControlModifier)
    assert host.scene["cube"]["mass"] == 0.08
    qtbot.keyClick(host.page.center, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)
    assert host.scene["cube"]["mass"] == 0.19
    host.start_record()
    try:
        host.step()
        host.branch(partner, 3.8)
        assert host.create_branch(partner, 3.8, [0, 0.04]) is None
        assert host.recording and len(host.project.runs()) == 1
    finally:
        host.stop_record()


def test_migration_summary_distinguishes_playback_and_training(host):
    info = {
        "missing": [{"name": "实验模型"}],
        "runs": [
            {"id": "RUN_002", "playback": True, "branch": True, "training_available": False},
            {"id": "RUN_003", "playback": False, "branch": False, "training_available": True},
        ],
        "resume": ["PPO_003"],
    }
    report = host.recovery_summary(info)
    assert "可回放 1/2 条，可分支 1 条" in report and "实验模型" in report
    assert "RUN_002" in report and "RUN_003" not in report and "PPO_003" in report
    host.language()
    english = host.recovery_summary(info)
    assert "Replayable runs 1/2" in english and "Branchable runs 1" in english
    assert "RUN_002" in english and "RUN_003" not in english and "PPO_003" in english
