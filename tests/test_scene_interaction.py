"""Scene edits, Agent previews and the matching debug inspector."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QSlider, QStyle, QStyleOptionSlider, QToolButton

from virtlab.access import Access, Preferences
from virtlab.agent import propose
from virtlab.desktop.window import Workbench
from virtlab.project import Project
from virtlab.robots import builtin
from virtlab.runs import Episode


@pytest.fixture
def bench(qtbot, tmp_path):
    QApplication.instance().setStyle("Fusion")
    p = Project.create(tmp_path / "project")
    w = Workbench(p, {"confirm_exit": False}, Preferences(tmp_path / "cfg"))
    qtbot.addWidget(w)
    w.show()
    w.activateWindow()
    w.switch("scene")
    qtbot.waitExposed(w)
    qtbot.waitUntil(w.isActiveWindow)
    yield w
    if w.recording:
        w.stop_record()
    w.close()


def test_width_preview_reports_intersection_and_protects_manual_size(tmp_path):
    p = Project.create(tmp_path / "bench")
    p.edit({"spare": {"position": [0.38, -0.22, 0.02]}})
    state = p.state()
    answer = propose(p, "scene", "把盒子加宽 4 厘米，位置别动")
    assert answer["tool"] is None and p.state() == state
    assert "收纳盒 ↔ 方块_02" in answer["zh"] and "bin ↔ spare" in answer["en"]
    for lang in ("zh", "en"):
        assert "10.0 mm" in answer[lang]
        assert "XYZ (0.3950, -0.2200, 0.0200) m" in answer[lang]

    p.edit({"bin": {"size": [0.25, 0.18, 0.1]}})
    state = p.state()
    answer = propose(p, "scene", "widen the bin by 4 cm")
    assert answer["tool"] is None and p.state() == state
    assert "手动" in answer["zh"] and "25 cm" in answer["zh"]
    assert "manually" in answer["en"] and "25 cm" in answer["en"]


def test_reusing_old_add_block_message_is_read_only(bench, monkeypatch):
    w = bench
    w.toggle_agent()
    w.chat.input.setPlainText("添加一个方块")
    w.chat.send()
    action = w.chat.session["messages"][-1]
    before = w.project.state()
    notices = []
    monkeypatch.setattr(w, "message", notices.append)
    answers = iter([QMessageBox.No, QMessageBox.Yes])
    monkeypatch.setattr(QMessageBox, "question", lambda *_: next(answers))
    w.chat.action(action)
    assert w.project.state() == before and "cube3" not in w.scene
    w.chat.action(action)
    committed = w.project.state()
    assert "cube3" in w.scene and committed["revision"] == before["revision"] + 1
    w.chat.action(action)
    assert "场景已更新" in notices[-1] and w.project.state() == committed


def test_transform_input_keeps_focus_and_rolls_back_incomplete_edits(bench, qtbot):
    w = bench
    for key, value in (("base", "0.003"), ("bin", "0.51")):
        w.select(key)
        fields = w.page.inspector.fields
        first = fields["position", 0]
        qtbot.waitUntil(first.isVisible)
        first.setFocus()
        first.selectAll()
        qtbot.keyClicks(first, value)
        if key == "base":
            qtbot.keyClick(first, Qt.Key_Tab)
        else:
            qtbot.mouseClick(fields["position", 1], Qt.LeftButton)
        assert w.selection == key
        obj = w.scene["panda" if key == "base" else key]
        assert obj["position"][0] == float(value)
        fields = w.page.inspector.fields
        second = fields["position", 1]
        qtbot.waitUntil(second.hasFocus, timeout=1000)
        old = second.text()
        second.selectAll()
        qtbot.keyClicks(second, "-")
        qtbot.keyClick(second, Qt.Key_Tab)
        assert second.text() == old and fields["position", 2].hasFocus()


def test_material_slider_keyboard_track_and_drag_commit_once(bench, qtbot):
    w = bench
    initial = w.state["revision"]

    def slider():
        return w.page.inspector.widget.findChild(QSlider)

    slider().setFocus()
    qtbot.keyClick(slider(), Qt.Key_Right)
    assert slider().hasFocus() and w.scene["bin"]["roughness"] == 0.51
    qtbot.mouseClick(slider(), Qt.LeftButton, pos=QPoint(3, slider().height() // 2))
    assert w.scene["bin"]["roughness"] == slider().value() / 100 < 0.51
    bar = slider()
    option = QStyleOptionSlider()
    bar.initStyleOption(option)
    start = bar.style().subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderHandle, bar).center()
    end = start + QPoint(24, 0)
    qtbot.mousePress(bar, Qt.LeftButton, pos=start)
    assert bar.isSliderDown()
    qtbot.mouseMove(bar, end)
    pending = float(w.page.inspector.fields["roughness", None].text())
    assert pending > w.scene["bin"]["roughness"] and w.state["revision"] == initial + 2
    qtbot.mouseRelease(bar, Qt.LeftButton, pos=end)
    assert w.project.state()["scene"]["bin"]["roughness"] == pending
    assert w.state["revision"] == initial + 3


def test_table_finish_follows_roughness_without_changing_the_default(bench, qtbot):
    w = bench
    w.select("table")
    material = w.world.model.material("vl_table")
    assert material.specular[0] == pytest.approx(0.13)
    assert material.shininess[0] == pytest.approx(0.65)
    roughness = w.page.inspector.fields["roughness", None]
    qtbot.waitUntil(roughness.isVisible)
    roughness.setFocus()
    roughness.selectAll()
    qtbot.keyClicks(roughness, "0.66")
    qtbot.keyClick(roughness, Qt.Key_Return)
    assert w.scene["table"]["roughness"] == 0.66
    assert w.page.inspector.widget.findChild(QSlider).value() == 66
    material = w.world.model.material("vl_table")
    assert material.specular[0] == pytest.approx(0.065)
    assert material.shininess[0] == pytest.approx(0.325)


def test_scene_does_not_offer_edits_that_the_model_will_ignore(bench):
    w = bench
    for key in ("base", "camera"):
        w.select(key)
        assert w.page.inspector.fields["size", 0].isReadOnly()
        assert not w.page.inspector.fields["position", 0].isReadOnly()
    Access(w.project).robot(builtin("go2"), save=True)
    w.after_edit()
    buttons = {b.accessibleName(): b for b in w.page.bottom.findChildren(QToolButton)}
    assert buttons["Panda"].isEnabled() and not buttons["收纳盒"].isEnabled()


def test_replay_properties_follow_recorded_poses_including_added_blocks(bench):
    w = bench
    w.add_box({"position": [0.22, 0.18, 0.17], "rotation": [15, 90, 45]})
    rid = Episode(w.project, place_offset=(0, -0.094), interval=0.2).finish()
    w.ui.update(debug=rid, debug_time=0)
    w.switch("debug")
    for key, time in (("cube3", 0), ("cube3", 8.2), ("cube", 8.2), ("cube", 4.2)):
        w.select(key)
        w.seek(time)
        start = w.world.model.joint(key + "_joint").qposadr[0]
        pose = w.frame["qpos"][start : start + 7]
        fields = w.page.inspector.fields
        pos = [float(fields["position", i].text()) for i in range(3)]
        angles = [float(fields["rotation", i].text()) for i in range(3)]
        assert pos == pytest.approx(pose[:3], abs=0.00051)
        quat = np.empty(4)
        mj.mju_euler2Quat(quat, np.radians(angles), "xyz")
        # The same rotation can be represented by either quaternion sign.
        assert abs(quat @ pose[3:]) > 1 - 1e-6


def test_live_recording_updates_agent_time_without_rebinding_a_draft(bench, qtbot):
    w = bench
    w.start_record()
    w.toggle_agent()
    w.step()
    assert w.chat.ref.text().endswith("0.02 s")
    qtbot.keyClicks(w.chat.input, "wasd cv")
    w.step()
    assert w.current_time() == 0.04 and not w.teleop.held
    assert w.chat.ref.text().endswith("0.02 s") and w.chat.change.isVisible()
    qtbot.mouseClick(w.chat.change, Qt.LeftButton)
    assert w.chat.ref.text().endswith("0.04 s") and not w.chat.change.isVisible()
    w.stop_record()
    assert w.chat.input.toPlainText() == "wasd cv"
    assert w.chat.change.isVisible() and w.chat.session["ref"]["run"] is None


def test_manual_timeline_marks_key_and_pad_transitions_at_control_resolution(bench, qtbot, monkeypatch):
    import glfw

    w = bench
    w.project.configure(simulation={"frequency": 500, "timestep": 0.002})
    # Only the device boundary is synthetic. Run the actual Qt transport,
    # MuJoCo simulation, recording and reload of the short manual trace.
    pad = SimpleNamespace(axes=[0.0] * 6, buttons=[0, 0])
    monkeypatch.setattr(glfw, "init", lambda: True)
    monkeypatch.setattr(glfw, "joystick_is_gamepad", lambda i: i == glfw.JOYSTICK_1)
    monkeypatch.setattr(glfw, "poll_events", lambda: None)
    monkeypatch.setattr(glfw, "get_gamepad_state", lambda _: pad)
    w.prefs["plugins"]["gamepad"]["enabled"] = True
    w.start_record()
    w.step()
    for _ in range(2):
        qtbot.keyClick(w.page.center, Qt.Key_C)
        w.step()
    pad.buttons[1] = 1
    w.step()
    w.step()
    w.stop_record()
    bar = w.page.timeline
    qtbot.waitUntil(bar.isVisible)
    bar.grab()
    assert [(t, closing) for _, t, closing in bar._commands] == [(0.002, True), (0.006, False)]
    start, end = bar.bounds()
    for point, stamp, closing in bar._commands:
        assert point.x() == pytest.approx(start + stamp / w.duration() * (end - start))
        qtbot.mouseMove(bar, point.toPoint())
        assert ("夹紧指令" if closing else "松开指令") in bar.toolTip()
        assert f"{stamp:.3f}" in bar.toolTip()
        qtbot.mouseClick(bar, Qt.LeftButton, pos=point.toPoint())
        assert w.current_time() == stamp
        assert w.frame["action"][3] == (0.0 if closing else 0.075)


def test_takeover_marks_exclude_expert_prefix_and_snap_to_the_command_frame(bench, qtbot):
    w = bench
    rid = Episode(w.project, interval=0.2).finish()
    child = Episode.branch(w.project, rid, 3.8, manual=True)
    w.start_record(episode=child)
    qtbot.keyClick(w.page.center, Qt.Key_V)
    w.step()
    w.step()
    w.stop_record()
    w.switch("debug")
    w.seek(0)
    bar = w.page.timeline
    qtbot.waitUntil(bar.isVisible)
    bar.grab()
    [(point, when, closing)] = bar._commands
    assert when == pytest.approx(3.8) and not closing
    qtbot.mouseClick(bar, Qt.LeftButton, pos=point.toPoint() - QPoint(4, 0))
    assert w.current_time() == when and w.frame["action"][3] == 0.075


@pytest.mark.parametrize("key", ["cube", "bin"])
def test_translation_preserves_renderer_and_replay_state(bench, qtbot, key):
    w = bench
    w.select(key)
    view = w.page.center
    renderer = view.renderer
    previous = w.state
    original = previous["scene"][key]["position"]
    position = [original[0] + 0.015, *original[1:]]
    w.edit(key, {"position": position})
    qtbot.waitUntil(lambda: not view._draw_timer.isActive())
    assert w.page.center is view and view.renderer is renderer
    assert not view.error
    assert w.state["revision"] == previous["revision"] + 1
    assert w.page.inspector.fields["position", 0].text() == f"{position[0]:.3f}"
    np.testing.assert_allclose(renderer.data.body(key).xpos, position)
    replay = w.media.world(previous)
    assert replay is not w.world
    np.testing.assert_allclose(replay.data.body(key).xpos, original)
    w.undo()
    assert w.scene[key]["position"] == original
    w.redo()
    assert w.scene[key]["position"] == position


def test_unchanged_training_poll_preserves_header(bench, monkeypatch):
    bench.switch("training")
    calls = []
    monkeypatch.setattr(bench, "status", lambda: calls.append(True))
    bench.tick()
    assert not calls
    bench.page.refresh()
    assert calls


def test_translation_validation_restores_world_before_failed_commit(bench, monkeypatch):
    w = bench
    original = w.scene["bin"]["position"]
    model = w.world.model

    def reject(*args):
        np.testing.assert_allclose(w.world.data.body("bin").xpos, original)
        raise ValueError("commit rejected")

    monkeypatch.setattr(w.project, "_commit", reject)
    with pytest.raises(ValueError, match="commit rejected"):
        w.project.edit(
            {"bin": {"position": [0.51, *original[1:]]}},
            base=w.state["revision"],
            _editor_world=w.world,
        )
    assert w.world.model is model
    assert w.world.scene == w.project.state()["scene"]
