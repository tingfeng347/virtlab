"""Follow a hand-operated pick through Qt recording, labelling and reopen."""

import pytest
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtWidgets import QApplication, QPushButton

from virtlab.access import Preferences
from virtlab.desktop.window import Workbench
from virtlab.project import Project

pytestmark = pytest.mark.integration


@pytest.fixture
def recording(qtbot, tmp_path):
    project = Project.create(tmp_path / "manual")
    prefs = Preferences(tmp_path / "preferences")
    host = Workbench(project, {"confirm_exit": False, "restore_layout": True}, prefs)
    qtbot.addWidget(host, before_close_func=lambda widget: widget.stop_record())
    host.show()
    host.activateWindow()
    qtbot.waitUntil(host.isActiveWindow)
    host.start_record()
    try:
        view = host.page.center
        view._change(camera="overhead")
        qtbot.waitUntil(lambda: view.renderer.projection is not None and not view._draw_timer.isActive())
        assert not view.error
        yield host
    finally:
        if host.recording:
            host.stop_record()
        if host.isVisible():
            host.close()


def _operate(qtbot, window):
    view = window.page.center

    # The search field accepts transport and gripper keys as ordinary text.
    tree = window.page.tree
    tree.open_search()
    qtbot.keyClicks(tree.search, "wasd qe cv .")
    qtbot.keyClick(tree.search, Qt.Key_Return)
    assert tree.search.text() == "wasd qe cv ."
    assert window.recording and not window.playing and window.current_time() == 0
    tree.open_search()
    view.setFocus()

    # Fixed operator inputs at 50 Hz. Only the pointer supplies horizontal
    # motion. Project the two tabletop XY coordinates onto the raised plane.
    heights = ((20, 63, Qt.Key_Q), (150, 203, Qt.Key_E), (300, 347, Qt.Key_Q), (382, 429, Qt.Key_E))
    for i in range(500):
        for start, end, key in heights:
            if i == start:
                qtbot.keyPress(view, key)
            if i == end:
                qtbot.keyRelease(view, key)
        if i == 124:
            qtbot.keyClick(view, Qt.Key_C)
        if i == 360:
            qtbot.keyClick(view, Qt.Key_V)
        if 215 <= i <= 280:
            u = (i - 215) / 65
            a = u * u * (3 - 2 * u)
            pixel = view.renderer.projection.point((0.39 + 0.14 * a, -0.22 * a, 0.211)).toPoint()
            if i == 215:
                qtbot.mousePress(view, Qt.LeftButton, pos=pixel)
            qtbot.mouseMove(view, pixel)
            if i == 280:
                qtbot.mouseRelease(view, Qt.LeftButton, pos=pixel)
        qtbot.keyClick(view, Qt.Key_Period)
    qtbot.keyClick(view, Qt.Key_Return)
    assert not window.recording


def test_mouse_drag_grasp_and_release_times_survive_annotation_and_reopen(qtbot, recording):
    host = recording
    _operate(qtbot, host)
    project, prefs = host.project, host.preferences
    rid = host.ui["demo"]
    row = project.run(rid)
    assert row["definition"]["controller"] == "manual" and row["result"]["success"]
    frames = row["frames"]
    assert len(frames) == 501
    for i, gap in ((124, 0.0), (360, 0.075)):
        assert frames[i]["time"] == pytest.approx(i / 50)
        assert frames[i - 1]["action"][3] != gap
        assert frames[i]["action"][3] == gap
        assert frames[i]["effective"] == frames[i + 1]["time"]
        assert frames[i]["action"] == frames[i + 1]["previous_action"]
    fingers = {"cube:left_finger", "cube:right_finger"}
    grasp = next(f["time"] for f in frames if fingers.issubset(f["contacts"]))
    landing = next(f["time"] for f in frames if "bin:cube" in f["contacts"])
    assert frames[124]["effective"] <= grasp < frames[360]["time"]
    assert frames[360]["effective"] <= landing < row["result"]["completion_time"]
    segments = [
        {"label": "夹爪闭合", "start": 2.48, "end": round(grasp, 4)},
        {"label": "释放落盒", "start": 7.2, "end": round(landing, 4)},
    ]

    def annotate():
        dialog = QApplication.activeModalWidget()
        try:
            assert dialog.table.rowCount() == 0
            dialog.selected.setChecked(True)
            for segment in segments:
                dialog.add(segment)
            dialog.findChild(QPushButton, "primary").click()
        finally:
            if dialog and dialog.isVisible():
                dialog.reject()

    qtbot.mouseClick(host.tabs[3], Qt.LeftButton)
    QTimer.singleShot(20, annotate)
    qtbot.mouseClick(host.page.fields[4], Qt.LeftButton)
    host.close()

    reopened = Workbench(Project(project.root), preferences=prefs)
    qtbot.addWidget(reopened)
    reopened.show()
    page = reopened.page
    assert reopened.mode == "datasets" and page.current["id"] == rid
    assert page.current["labels"]["selected"] and page.strip.segments == segments
    assert reopened.project.run(rid)["frames"] == frames
    for i, segment in enumerate(segments):
        item = page.labels.item(i)
        qtbot.mouseClick(
            page.labels.viewport(), Qt.LeftButton, pos=page.labels.visualItemRect(item).center()
        )
        assert reopened.current_time() == segment["start"]
        assert [v.request[1] for v in page.views] == [segment["start"]] * 3
    reopened.close()


def test_key_release_with_shift_stops_motion(recording, qtbot):
    view = recording.page.center
    y = recording.teleop.command[1]
    qtbot.keyPress(view, Qt.Key_W)
    qtbot.keyClick(view, Qt.Key_Period)
    moved = recording.teleop.command[1]
    assert moved > y
    qtbot.keyPress(view, Qt.Key_Shift)
    qtbot.keyRelease(view, Qt.Key_W, Qt.ShiftModifier)
    qtbot.keyRelease(view, Qt.Key_Shift)
    qtbot.keyClick(view, Qt.Key_Period)
    assert recording.teleop.command[1] == moved
    assert not recording.teleop.held


def test_drag_keeps_height_from_held_key(recording, qtbot):
    view = recording.page.center
    start = view.renderer.projection.point(recording.frame["ee"]).toPoint()
    qtbot.mousePress(view, Qt.LeftButton, pos=start)
    x, _, z, _ = recording.teleop.command
    qtbot.keyPress(view, Qt.Key_E)
    for step in range(5):
        point = start + QPoint(4 * step, 0)
        qtbot.mouseMove(view, point)
        qtbot.keyClick(view, Qt.Key_Period)
    qtbot.keyRelease(view, Qt.Key_E)
    qtbot.mouseRelease(view, Qt.LeftButton, pos=point)
    assert recording.teleop.command[0] > x
    assert recording.teleop.command[2] == pytest.approx(z + 5 * 0.18 / recording.world.frequency)
