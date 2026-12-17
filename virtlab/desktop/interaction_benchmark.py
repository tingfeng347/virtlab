"""Isolated interaction measurements shared by source and frozen CLI builds.

Synthetic Qt events exercise application input handlers. Timings end at CPU
draw completion / Qt event processing, never at a monitor's physical output.
Instrumentation is installed only for this diagnostic and restored afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import platform
import statistics
import sys
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

OPERATIONS = ("rotate", "pan", "zoom", "transform", "timeline")


def _preview_state(preview):
    """Freeze transform data without ambiguous NumPy array comparisons."""
    if preview is None:
        return None
    key, pivot, patch, item = preview
    return dict(
        key=key,
        pivot=[float(value) for value in pivot],
        patch=deepcopy(patch),
        item=deepcopy(item),
    )


def distribution(values):
    """Nearest-rank P95; preserve raw samples for later comparisons."""
    if not values:
        return None
    ordered = sorted(values)
    return {
        "p50": statistics.median(ordered),
        "p95": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "max": ordered[-1],
        "samples": list(values),
    }


class Profiler:
    """Nested spans report exclusive elapsed time without double counting."""

    def __init__(self):
        self.active = False
        self.stack = []
        self.values = {}
        self.calls = {}
        self.counts = {}
        self.last_draw = {}
        self.last_completed_ns = None
        self._patches = []

    def reset(self):
        self.values.clear()
        self.calls.clear()
        self.counts = dict(requested=0, coalesced=0, completed=0)
        self.last_completed_ns = None

    @contextmanager
    def span(self, name):
        if not self.active:
            yield
            return
        frame = [time.perf_counter_ns(), 0]
        self.stack.append(frame)
        try:
            yield
        finally:
            elapsed = time.perf_counter_ns() - frame[0]
            self.stack.pop()
            self.values[name] = self.values.get(name, 0) + elapsed - frame[1]
            self.calls[name] = self.calls.get(name, 0) + 1
            if self.stack:
                self.stack[-1][1] += elapsed

    def patch(self, owner, attribute, name, before=None, after=None):
        original = getattr(owner, attribute)

        def measured(*args, **kwargs):
            if before:
                before(*args, **kwargs)
            with self.span(name):
                value = original(*args, **kwargs)
            if after:
                after(*args, **kwargs)
            return value

        self._patches.append((owner, attribute, original))
        setattr(owner, attribute, measured)

    def __enter__(self):
        import mujoco as mj

        from . import _view_render, scene
        from .assistant import Chat
        from .runtime import Transport
        from .scene import Inspector
        from .viewport import Viewport

        def request(view):
            if self.active and view.renderer and not view._disposed:
                self.counts["requested"] += 1
                self.counts["coalesced"] += int(view._draw_timer.isActive())

        def completed(view):
            if view.renderer and view.frame and not view.error and not view.image.isNull():
                self.last_draw[id(view)] = dict(
                    view=deepcopy(view.view),
                    preview=_preview_state(view.preview),
                    time=float(view.frame["time"]),
                    renderer_time=float(view.renderer.data.time),
                    image_key=view.image.cacheKey(),
                )
                if self.active:
                    self.counts["completed"] += 1
                    self.last_completed_ns = time.perf_counter_ns()

        self.patch(Viewport, "_request_draw", "draw_request", before=request)
        self.patch(Viewport, "_draw", "qimage_outline_and_dispatch", after=completed)
        self.patch(_view_render.ViewRenderer, "update", "state_replay")
        self.patch(_view_render.ViewRenderer, "draw", "renderer_cpu_setup_and_depth_conversion")
        self.patch(_view_render.ViewRenderer, "_decorate", "scene_decoration")
        self.patch(_view_render, "_contact_shadows", "cpu_contact_shadows")
        self.patch(_view_render, "_occlusion", "cpu_ambient_occlusion")
        self.patch(mj, "mjv_updateScene", "scene_update")
        self.patch(mj, "mjr_render", "render_submission")
        self.patch(mj, "mjr_readPixels", "combined_rgb_depth_readback")
        self.patch(Transport, "seek", "state_location_and_dispatch")
        self.patch(Inspector, "draw", "sidebar_refresh")
        if hasattr(scene, "_CameraPreview"):
            self.patch(scene._CameraPreview, "_draw", "side_camera_refresh")
        self.patch(Chat, "refresh", "agent_refresh")
        return self

    def __exit__(self, *_):
        for owner, attribute, original in reversed(self._patches):
            setattr(owner, attribute, original)
        self._patches.clear()


def _mouse(widget, kind, position, button, buttons):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    local = QPointF(position)
    event = QMouseEvent(
        kind, local, QPointF(widget.mapToGlobal(local.toPoint())), button, buttons, Qt.NoModifier
    )
    QApplication.sendEvent(widget, event)
    return event.position()


def _wheel(widget, amount):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    point = widget.rect().center()
    event = QWheelEvent(
        QPointF(point),
        QPointF(widget.mapToGlobal(point)),
        QPoint(),
        QPoint(0, amount),
        Qt.NoButton,
        Qt.NoModifier,
        Qt.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(widget, event)


def _panes(window):
    return window.page.panes if window.mode == "experiments" else [window.page.center]


def _flush(app, window, profiler):
    """Drain draws with a real deadline, retaining scheduler waits in timings."""

    def pending():
        camera = getattr(getattr(window.page, "inspector", None), "camera", None)
        preview_timer = getattr(camera, "_timer", None)
        return any(pane._draw_timer.isActive() for pane in _panes(window)) or bool(
            preview_timer and preview_timer.isActive()
        )

    deadline = time.monotonic() + 2.0
    while True:
        app.processEvents()
        if not pending():
            app.processEvents()
            if not pending():
                break
        if time.monotonic() >= deadline:
            raise AssertionError("Viewport draw requests did not drain within 2 seconds")
        # Native zero-time timers can become ready only after the OS yields.
        # Waiting is part of input latency and is never deducted from results.
        with profiler.span("event_loop_scheduler_wait"):
            time.sleep(0.001)
    for pane in _panes(window):
        assert not pane.error, pane.error
        assert not pane.image.isNull(), "Viewport image is empty"
        final = profiler.last_draw.get(id(pane))
        assert final is not None, "Viewport never completed a draw"
        assert final["view"] == pane.view, "Rendered camera is stale"
        assert final["time"] == pane.frame["time"], "Rendered record is stale"
        assert abs(final["renderer_time"] - pane.frame["time"]) < 1e-8
        assert final.get("preview") == _preview_state(getattr(pane, "preview", None)), (
            "Rendered object preview is stale"
        )


def _project(root, robot):
    from ..access import Access
    from ..project import Project
    from ..robots import builtin
    from ..runs import Episode, record_robot

    project = Project.create(root / "lab")
    if robot == "panda":
        original = Episode(project, place_offset=(0, -0.094), interval=0.2).finish()
        branch = Episode.branch(project, original, 3.8, offset=(0, 0.04)).finish()
    else:
        Access(project).robot(builtin("go2"), save=True)
        original = record_robot(project)
        branch = record_robot(project)
    project.put("example", dict(debug=original, original=original, branch=branch))
    return project


def _build_summary():
    """Hash loaded source / frozen code and the native physics library."""
    import marshal

    hashes = {}
    for name in (
        "virtlab.desktop.viewport",
        "virtlab.desktop._view_render",
        "virtlab.desktop.runtime",
        "virtlab.desktop.scene",
        "virtlab.desktop.timeline",
        "virtlab.desktop.experiments",
        "virtlab.desktop.interaction_benchmark",
    ):
        module = importlib.import_module(name)
        source = Path(module.__file__)
        if source.is_file():
            data = source.read_bytes()
        else:
            data = marshal.dumps(module.__loader__.get_code(name))
        hashes[name] = hashlib.sha256(data).hexdigest()
    from .. import physics

    for file in Path(physics.__file__).parent.glob("virtlab_runtime*"):
        if file.is_file() and file.suffix in (".dll", ".so", ".dylib"):
            hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    return hashes


def _measure(app, window, profiler, action, *, samples, warmup, restore=None):
    totals, draws, rows, counters = [], [], [], []
    for index in range(-warmup, samples):
        if restore:
            restore()
            _flush(app, window, profiler)
        profiler.reset()
        profiler.active = True
        started = time.perf_counter_ns()
        try:
            with profiler.span("input_handler"):
                action(index)
            with profiler.span("event_processing"):
                _flush(app, window, profiler)
        finally:
            elapsed = (time.perf_counter_ns() - started) / 1e6
            profiler.active = False
        assert profiler.counts["completed"] > 0, "Input produced no viewport draw"
        if index >= 0:
            totals.append(elapsed)
            draws.append((profiler.last_completed_ns - started) / 1e6)
            rows.append({key: value / 1e6 for key, value in profiler.values.items()})
            counters.append(profiler.counts.copy())
    phases = sorted(set().union(*(row.keys() for row in rows)))
    return dict(
        status="measured",
        input_to_draw_complete_ms=distribution(draws),
        input_to_event_processing_complete_ms=distribution(totals),
        exclusive_phases_ms={key: distribution([row.get(key, 0) for row in rows]) for key in phases},
        requests={key: sum(row[key] for row in counters) for key in counters[0]},
    )


def _camera_operation(app, window, profiler, operation, samples, warmup):
    from PySide6.QtCore import QEvent, QPointF, Qt

    view = _panes(window)[0]
    initial = deepcopy(view.view)
    origin = QPointF(view.width() * 0.66, view.height() * 0.42)

    def restore():
        view.view.clear()
        view.view.update(deepcopy(initial))
        for pane in _panes(window):
            pane._request_draw()

    def action(index, burst=1):
        if operation == "zoom":
            for _ in range(burst):
                _wheel(view, 1 if burst > 1 else 120)
            expected = initial["distance"] * math.exp(-0.12 * (burst / 120 if burst > 1 else 1))
            assert abs(view.view["distance"] - expected) < 1e-10
            return
        button = Qt.RightButton if operation == "rotate" else Qt.MiddleButton
        _mouse(view, QEvent.MouseButtonPress, origin, button, button)
        for step in range(1, burst + 1):
            end = origin + QPointF(24 * step / burst, 9 * step / burst)
            _mouse(view, QEvent.MouseMove, end, Qt.NoButton, button)
        _mouse(view, QEvent.MouseButtonRelease, end, button, Qt.NoButton)
        assert view.drag is None
        if operation == "rotate":
            assert abs(view.view["azimuth"] - (initial["azimuth"] - 24 * 0.32)) < 1e-9
        else:
            assert view.view["target"] != initial["target"]

    result = _measure(app, window, profiler, action, samples=samples, warmup=warmup, restore=restore)
    restore()
    _flush(app, window, profiler)
    result["burst_64"] = _measure(app, window, profiler, lambda i: action(i, 64), samples=1, warmup=0)
    # A burst can issue many requests, but must paint only the latest state.
    assert result["burst_64"]["requests"]["completed"] <= len(_panes(window))
    result["final_view"] = deepcopy(view.view)
    restore()
    _flush(app, window, profiler)
    return result


def _timeline_operation(app, window, profiler, samples, warmup):
    from PySide6.QtCore import QEvent, QPointF, Qt

    timeline = window.page.bar if window.mode == "experiments" else window.page.timeline
    left, right = timeline.bounds()
    duration = window.duration()
    targets = []

    def action(index, burst=1):
        fraction = 0.15 + 0.7 * ((index % max(2, samples)) + 0.5) / max(2, samples)
        origin = QPointF(left + (right - left) * 0.08, timeline.height() * 0.7)
        _mouse(timeline, QEvent.MouseButtonPress, origin, Qt.LeftButton, Qt.LeftButton)
        for step in range(1, burst + 1):
            amount = 0.08 + (fraction - 0.08) * step / burst
            end = QPointF(left + (right - left) * amount, origin.y())
            actual = _mouse(timeline, QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton)
        _mouse(timeline, QEvent.MouseButtonRelease, end, Qt.LeftButton, Qt.NoButton)
        # Match the widget's arithmetic on the exact event position. At a
        # half-frame boundary, algebraic rearrangement can change tie rounding.
        targets.append((actual.x() - left) / (right - left) * duration)

    result = _measure(app, window, profiler, action, samples=samples, warmup=warmup)
    result["burst_64"] = _measure(
        app, window, profiler, lambda i: action(samples + 1, 64), samples=1, warmup=0
    )
    assert result["burst_64"]["requests"]["completed"] <= len(_panes(window))
    from ..runs import nearest

    for pane in _panes(window):
        frames = pane.record["frames"] if window.mode == "experiments" else window.frames
        expected = frames[nearest(frames, targets[-1])]["time"]
        assert pane.frame["time"] == expected, "Timeline ended on the wrong record"
    result["requested_final_time_s"] = targets[-1]
    result["final_time_s"] = window.current_time()
    result["displayed_times_s"] = [pane.frame["time"] for pane in _panes(window)]
    return result


def _transform_operation(app, window, profiler, samples, warmup):
    from PySide6.QtCore import QEvent, QPointF, Qt

    view = window.page.center
    window.select("bin")
    view.tool("move")
    _flush(app, window, profiler)
    original = deepcopy(window.scene["bin"]["position"])
    start = view.renderer.projection.point(view.renderer.data.body("bin").xpos)
    assert start is not None and view.renderer.pick(start)[0] == "bin"
    _mouse(view, QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
    assert view.drag["kind"] == "transform"

    def action(index, burst=1):
        for step in range(1, burst + 1):
            end = start + QPointF(18 + index % 3 + step / burst, -7)
            _mouse(view, QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton)
        assert view.preview and window.scene["bin"]["position"] == original

    result = _measure(app, window, profiler, action, samples=samples, warmup=warmup)
    result["burst_64"] = _measure(
        app, window, profiler, lambda i: action(samples + 1, 64), samples=1, warmup=0
    )
    assert result["burst_64"]["requests"]["completed"] <= 1
    expected = deepcopy(view.preview[2]["position"])
    revision = window.project.state()["revision"]
    result["release_commit"] = _measure(
        app,
        window,
        profiler,
        lambda i: _mouse(view, QEvent.MouseButtonRelease, start, Qt.LeftButton, Qt.NoButton),
        samples=1,
        warmup=0,
    )
    assert window.project.state()["revision"] == revision + 1
    assert window.scene["bin"]["position"] == expected
    assert window.selection == "bin" and window.page.center.preview is None
    result["committed_position_m"] = expected
    return result


def run_case(args):
    """One isolated QApplication / project. Called by the hidden CLI command."""
    if args.preload_torch:
        __import__("torch")
    from .. import graphics

    graphics.configure()
    import mujoco
    import PySide6
    from PySide6.QtWidgets import QApplication

    from ..access import Preferences
    from .window import Workbench

    root = args.work.resolve()
    root.mkdir(parents=True, exist_ok=True)
    app = QApplication(["VirtLab interaction benchmark"])
    app.setStyle("Fusion")
    project = _project(root, args.robot)
    project.put("layout", dict(mode=args.mode, debug_time=0.0, experiments_time=0.0))
    settings = dict(
        confirm_exit=False,
        quality=args.quality,
        resolution=args.resolution,
        shadows=args.shadows,
        msaa=args.msaa,
        autosave=False,
        scale=args.ui_scale,
    )
    window = None
    with Profiler() as profiler:
        try:
            window = Workbench(project, settings, Preferences(root / "prefs"))
            window.watcher.stop()
            window.saver.stop()
            window.resize(*args.size)
            window.show()
            _flush(app, window, profiler)
            if args.agent:
                window.toggle_agent()
            if args.mode in ("scene", "debug") and not args.side_camera:
                camera = window.page.inspector.camera
                if camera is not None:
                    camera.hide()
                    # Older baselines drew hidden QLabel previews synchronously.
                    window.page.inspector.camera = None
            _flush(app, window, profiler)
            panes = _panes(window)
            camera = getattr(getattr(window.page, "inspector", None), "camera", None)
            result = dict(
                format="virtlab-interaction/1",
                robot=args.robot,
                mode=args.mode,
                platform=platform.platform(),
                python=platform.python_version(),
                mujoco=mujoco.__version__,
                pyside=PySide6.__version__,
                executable=sys.executable,
                frozen=bool(getattr(sys, "frozen", False)),
                qt_platform=app.platformName(),
                requested_window_logical_size=list(args.size),
                window_logical_size=[window.width(), window.height()],
                device_pixel_ratio=window.devicePixelRatioF(),
                logical_dpi=window.screen().logicalDotsPerInch(),
                screen_pixels=[window.screen().size().width(), window.screen().size().height()],
                graphics=graphics.current(),
                samples=args.samples,
                warmup=args.warmup,
                settings=dict(settings, side_camera_requested=args.side_camera, agent=args.agent),
                side_camera_visible=bool(camera and camera.isVisible()),
                initial_views=[deepcopy(view.view) for view in panes],
                render_sizes=[[view.image.width(), view.image.height()] for view in panes],
                build_sha256=_build_summary(),
                operations={},
                timing_notes=[
                    "Synthetic Qt input to CPU draw completion; no display scan-out measurement.",
                    "Phases are exclusive wall-clock spans on the application thread; percentiles must not be added.",
                    "Scheduler yields while draws are pending remain part of measured input latency.",
                    "Render submission excludes GPU completion; blocking pixel readback includes its wait.",
                    "RGB and depth share one readPixels call and are reported together.",
                    "QImage phase is a residual including outline and dispatch, not an isolated copy timer.",
                ],
            )
            for operation in args.operations:
                if operation == "transform" and (args.mode != "scene" or args.robot != "panda"):
                    row = dict(
                        status="skipped", reason="Object editing is supported in Panda Scene only"
                    )
                elif operation == "timeline" and args.mode == "scene":
                    row = dict(status="skipped", reason="Scene has no replay timeline")
                elif operation == "transform":
                    row = _transform_operation(app, window, profiler, args.samples, args.warmup)
                elif operation == "timeline":
                    row = _timeline_operation(app, window, profiler, args.samples, args.warmup)
                else:
                    row = _camera_operation(app, window, profiler, operation, args.samples, args.warmup)
                result["operations"][operation] = row
            result["final_displayed_times_s"] = [view.frame["time"] for view in _panes(window)]
            result["viewport_draw_stats"] = [
                getattr(view, "draw_stats", None) for view in _panes(window)
            ]
            if args.screenshot:
                args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                assert window.grab().save(str(args.screenshot))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            return result
        finally:
            if window is not None:
                window.close()
                app.processEvents()


def add_arguments(parser):
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--robot", choices=("panda", "go2"), required=True)
    parser.add_argument("--mode", choices=("scene", "debug", "experiments"), required=True)
    parser.add_argument("--size", nargs=2, type=int, default=(1586, 848))
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--quality", choices=("high", "medium", "low"), default="high")
    parser.add_argument("--resolution", type=int, default=100)
    parser.add_argument("--msaa", type=int, choices=(0, 2, 4, 8), default=4)
    parser.add_argument("--shadows", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--side-camera", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--agent", action="store_true")
    parser.add_argument("--ui-scale", type=int, choices=(100, 125, 150), default=100)
    parser.add_argument("--operations", nargs="+", choices=OPERATIONS, default=list(OPERATIONS))
    parser.add_argument("--preload-torch", action="store_true")
    parser.add_argument("--screenshot", type=Path)


def validate(args):
    if not 1 <= args.samples <= 200 or not 0 <= args.warmup <= 200:
        raise ValueError("samples must be 1..200 and warmup 0..200")
    if min(args.size) < 1 or not 20 <= args.resolution <= 200:
        raise ValueError("Positive window size and resolution 20..200 required")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args(argv)
    validate(args)
    run_case(args)
