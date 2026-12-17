"""Replay requests consume the latest state without redundant camera sampling."""

import pytest
from PySide6.QtWidgets import QApplication

from virtlab.access import Preferences
from virtlab.desktop.window import Workbench
from virtlab.project import Project
from virtlab.runs import Episode


@pytest.fixture
def replay_window(qtbot, tmp_path):
    project = Project.create(tmp_path / "project")
    run = Episode(project, interval=0.2).finish()
    project.put("layout", {"mode": "debug", "debug": run})
    window = Workbench(project, {"confirm_exit": False}, Preferences(tmp_path / "prefs"))
    qtbot.addWidget(window)
    window.resize(1280, 848)
    window.show()
    qtbot.waitUntil(lambda: not window.page.center.image.isNull())
    QApplication.processEvents()
    yield window
    window.close()


def test_manual_seek_to_same_recorded_frame_skips_refresh(replay_window, monkeypatch):
    window = replay_window
    window.seek(1.0)
    QApplication.processEvents()
    draws = []
    monkeypatch.setattr(window.page, "draw", lambda: draws.append(window.frame))
    for target in (1.0, 1.001, 0.999, 1.0):
        window.seek(target)
    assert not draws
    assert window.current_time() == 1.0


def test_burst_seek_captures_only_latest_visible_camera(replay_window, monkeypatch):
    window = replay_window
    calls = []
    original = window.media.render

    def capture(model, frame, *args):
        calls.append(frame)
        return original(model, frame, *args)

    monkeypatch.setattr(window.media, "render", capture)
    for target in (0.2, 0.4, 0.6, 0.8, 1.0):
        window.seek(target)
    QApplication.processEvents()
    QApplication.processEvents()
    assert calls == [window.frame]
    assert window.frame["time"] == 1.0


def test_hidden_preview_waits_and_catches_up_when_shown(replay_window, monkeypatch, qtbot):
    window = replay_window
    preview = window.page.inspector.camera
    calls = []
    original = window.media.render

    def capture(model, frame, *args):
        calls.append(frame)
        return original(model, frame, *args)

    monkeypatch.setattr(window.media, "render", capture)
    preview.hide()
    window.seek(0.2)
    window.seek(0.4)
    QApplication.processEvents()
    assert not calls
    preview.show()
    qtbot.waitUntil(lambda: len(calls) == 1)
    assert calls == [window.frame]
    window.page.inspector.draw()
    QApplication.processEvents()
    assert len(calls) == 1


def test_same_time_seek_restores_joint_preview(replay_window):
    window = replay_window
    window.seek(1.0)
    recorded = window.frame
    window.pose("joint1", recorded["qpos"][0] + 0.1)
    assert window.frame is not recorded
    window.seek(1.0)
    assert window.frame is recorded
