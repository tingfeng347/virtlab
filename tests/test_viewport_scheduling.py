"""Observer work is bounded by completed draws, including hidden widgets."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QMainWindow

from virtlab.desktop.common import theme
from virtlab.desktop.viewport import Viewport


class Renderer:
    def __init__(self, model, prefs, **_):
        self.source = self.model = model
        self.panda = False
        self.projection = None
        self.updates = []
        self.draws = 0

    def update(self, frame):
        self.updates.append(frame)

    def draw(self, size, *_):
        self.w, self.h = size
        self.draws += 1
        return np.zeros((self.h, self.w, 3), dtype=np.uint8)

    def close(self):
        pass


@pytest.fixture
def view(qtbot, monkeypatch):
    monkeypatch.setattr("virtlab.desktop.viewport.ViewRenderer", Renderer)
    monkeypatch.setattr(Viewport, "_initial_view", lambda _: {"style": "solid"})
    prefs = {"theme": "dark"}
    host = SimpleNamespace(prefs=prefs, colors=theme(prefs), ui={}, t=lambda zh, en: en, recording=False)
    widget = Viewport(host, "debug")
    qtbot.addWidget(widget)
    widget.resize(400, 300)
    yield widget
    widget.dispose()


def test_frame_burst_replays_only_the_latest_pending_frame(view):
    model = object()
    frames = [{"time": i * 0.02} for i in range(12)]
    for frame in frames:
        view.display(model, frame)
    # The first replay establishes the default camera. The rest are deferred.
    assert view.renderer.updates == [frames[0]]
    view._draw()
    assert view.renderer.updates == [frames[0], frames[-1]]
    assert view.displayed_time == frames[-1]["time"]
    assert view.draw_stats["completed"] == 1
    assert view.draw_stats["coalesced"] >= len(frames) - 1


def test_explicit_draw_consumes_the_queued_draw_once(view, qtbot):
    view.show()
    view.display(object(), {"time": 0.0})
    assert view._draw_timer.isActive()
    view._draw()
    assert not view._draw_timer.isActive()
    before = view.renderer.draws
    qtbot.wait(20)
    assert view.renderer.draws == before


def test_hidden_widget_keeps_latest_frame_for_its_next_show(view, qtbot):
    model = object()
    view.display(model, {"time": 0.0})
    view.show()
    qtbot.waitUntil(lambda: view.renderer.draws > 0)
    before = view.renderer.draws
    view.hide()
    for i in range(1, 8):
        view.display(model, {"time": i * 0.02})
    QApplication.processEvents()
    assert view.renderer.draws == before
    assert not view._draw_timer.isActive()
    view.show()
    qtbot.waitUntil(lambda: view.renderer.draws > before)
    assert view.renderer.draws == before + 1
    assert view.displayed_time == pytest.approx(0.14)
    assert view.renderer.updates[-1] is view.frame


def test_hiding_with_a_pending_draw_does_not_lose_it(view, qtbot):
    view.show()
    view.display(object(), {"time": 1.0})
    view.hide()
    QApplication.processEvents()
    assert view.renderer.draws == 0
    view.show()
    qtbot.waitUntil(lambda: view.renderer.draws > 0)
    assert view.displayed_time == 1.0


def test_disposal_cancels_a_pending_draw(view, qtbot):
    view.show()
    view.display(object(), {"time": 1.0})
    renderer = view.renderer
    view.dispose()
    qtbot.wait(20)
    assert renderer.draws == 0
    assert view.renderer is None


def test_disposal_discards_a_drag_before_late_move_and_release(view):
    view.display(object(), {"time": 1.0})
    view.drag = dict(origin=QPointF(), view={}, kind="transform")
    view.preview = ("bin", None, dict(position=[0.4, 0, 0]), {})
    view.dispose()
    move = QMouseEvent(
        QEvent.MouseMove, QPointF(20, 10), QPointF(20, 10), Qt.NoButton, Qt.LeftButton, Qt.NoModifier
    )
    release = QMouseEvent(
        QEvent.MouseButtonRelease,
        QPointF(20, 10),
        QPointF(20, 10),
        Qt.LeftButton,
        Qt.NoButton,
        Qt.NoModifier,
    )
    view.mouseMoveEvent(move)
    view.mouseReleaseEvent(release)
    assert view.drag is None and view.preview is None


def test_failed_renderer_replacement_discards_the_pending_drag(view):
    view.display(object(), {"time": 1.0})
    view.renderer = None
    view.drag = dict(origin=QPointF(), view={}, kind="orbit")
    event = QMouseEvent(
        QEvent.MouseMove, QPointF(20, 10), QPointF(20, 10), Qt.NoButton, Qt.RightButton, Qt.NoModifier
    )
    view.mouseMoveEvent(event)
    assert view.drag is None and view.preview is None


def test_focus_uses_latest_pending_pose_before_the_timer_runs(view, monkeypatch):
    model = object()
    view.host.scene = {}
    view.display(model, {"time": 0.0})
    view.display(model, {"time": 2.5})
    monkeypatch.setattr(view, "_pivot", lambda _: np.array([view.renderer.updates[-1]["time"], 0, 0]))
    view.tool("focus")
    assert view.view["target"] == [2.5, 0, 0]
    assert view.renderer.draws == 0


def test_minimized_parent_keeps_latest_frame_for_restore(view, qtbot):
    window = QMainWindow()
    qtbot.addWidget(window)
    window.setCentralWidget(view)
    try:
        model = object()
        view.display(model, {"time": 0.0})
        window.show()
        qtbot.waitUntil(lambda: view.renderer.draws > 0)
        window.showMinimized()
        QApplication.processEvents()
        assert window.isMinimized()
        before = view.renderer.draws
        view.display(model, {"time": 2.0})
        QApplication.processEvents()
        assert view.renderer.draws == before
        window.showNormal()
        qtbot.waitUntil(lambda: view.renderer.draws > before)
        assert view.displayed_time == 2.0
    finally:
        window.takeCentralWidget()
        view.setParent(None)


@pytest.mark.parametrize("ratio", [1.0, 1.25, 1.5])
def test_partial_paints_reuse_device_pixel_surface(view, monkeypatch, ratio):
    from math import ceil

    from PySide6.QtGui import QImage

    view.resize(401, 303)
    monkeypatch.setattr(view, "devicePixelRatioF", lambda: ratio)
    view.image = QImage(401, 303, QImage.Format_RGB888)
    view.image.fill(Qt.red)
    surface = view._display_image()
    assert surface.devicePixelRatio() == ratio
    assert surface.width() == ceil(401 * ratio)
    assert surface.height() == ceil(303 * ratio)
    assert view._display_image() is surface
    assert view.image.devicePixelRatio() == 1
    view.image.fill(Qt.blue)
    updated = view._display_image()
    assert updated is not surface and updated.pixelColor(50, 50) == Qt.blue
    view.resize(413, 309)
    assert view._display_image() is not updated
    monkeypatch.setattr(view, "devicePixelRatioF", lambda: 2.0)
    assert view._display_image().devicePixelRatio() == 2.0
