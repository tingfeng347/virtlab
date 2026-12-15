"""Scene edits, Agent previews and the matching debug inspector."""

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QSlider, QStyle, QStyleOptionSlider, QToolButton

from virtlab.access import Access, Preferences
from virtlab.agent import propose
from virtlab.desktop.window import Workbench
from virtlab.project import Project
from virtlab.robots import builtin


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


def test_scene_does_not_offer_edits_that_the_model_will_ignore(bench):
    w = bench
    for key in ("base", "camera"):
        w.select(key)
        assert w.page.inspector.fields["size", 0].isReadOnly()
        assert not w.page.inspector.fields["position", 0].isReadOnly()
    w.select("table")
    assert not w.page.inspector.widget.findChild(QSlider).isEnabled()
    assert w.page.inspector.fields["roughness", None].isReadOnly()
    Access(w.project).robot(builtin("go2"), save=True)
    w.after_edit()
    buttons = {b.accessibleName(): b for b in w.page.bottom.findChildren(QToolButton)}
    assert buttons["Panda"].isEnabled() and not buttons["收纳盒"].isEnabled()
