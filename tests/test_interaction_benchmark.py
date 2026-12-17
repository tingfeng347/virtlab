"""Check diagnostic math and freshness verdicts without timing-dependent budgets."""

import argparse
from types import SimpleNamespace

import numpy as np
import pytest

from virtlab.desktop.interaction_benchmark import (
    Profiler,
    _flush,
    _mouse,
    _preview_state,
    add_arguments,
    distribution,
    validate,
)


def test_percentiles_use_nearest_rank_and_keep_original_order():
    assert distribution([]) is None
    values = [20, *range(1, 20)]
    report = distribution(values)
    assert report == dict(p50=10.5, p95=19, max=20, samples=values)
    assert distribution([7]) == dict(p50=7, p95=7, max=7, samples=[7])


def test_nested_spans_subtract_children_even_when_the_child_raises(monkeypatch):
    ticks = iter([0, 10, 30, 40])
    monkeypatch.setattr(
        "virtlab.desktop.interaction_benchmark.time.perf_counter_ns", lambda: next(ticks)
    )
    profiler = Profiler()
    profiler.active = True
    with profiler.span("parent"):
        with pytest.raises(ValueError):
            with profiler.span("child"):
                raise ValueError("interrupted")
    assert profiler.values == {"parent": 20, "child": 20}
    assert profiler.calls == {"parent": 1, "child": 1}
    assert profiler.stack == []


def test_inactive_spans_do_not_read_a_clock(monkeypatch):
    def forbidden():
        raise AssertionError("Inactive measurements should be transparent")

    monkeypatch.setattr("virtlab.desktop.interaction_benchmark.time.perf_counter_ns", forbidden)
    profiler = Profiler()
    with profiler.span("outside_measurement"):
        pass
    assert profiler.values == {}


def test_patch_cleanup_restores_functions_after_exceptions():
    owner = SimpleNamespace(function=lambda value: value + 1)
    original = owner.function
    profiler = Profiler()
    profiler.patch(owner, "function", "call")
    assert owner.function(3) == 4
    profiler.__exit__(ValueError, ValueError("failed"), None)
    assert owner.function is original
    assert profiler._patches == []


def test_argument_bounds_reject_invalid_measurements(tmp_path):
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(
        [
            "--out",
            str(tmp_path / "out.json"),
            "--work",
            str(tmp_path),
            "--robot",
            "panda",
            "--mode",
            "scene",
        ]
    )
    validate(args)
    args.samples = 0
    with pytest.raises(ValueError, match="samples"):
        validate(args)
    args.samples = 30
    args.resolution = 0
    with pytest.raises(ValueError, match="resolution"):
        validate(args)


@pytest.mark.parametrize("stale", ["view", "time", "renderer_time"])
def test_event_drain_rejects_stale_final_images(stale):
    pane = SimpleNamespace(
        _draw_timer=SimpleNamespace(isActive=lambda: False),
        error="",
        image=SimpleNamespace(isNull=lambda: False),
        view=dict(azimuth=20),
        frame=dict(time=1.2),
    )
    window = SimpleNamespace(mode="debug", page=SimpleNamespace(center=pane))
    profiler = Profiler()
    snapshot = dict(view=dict(azimuth=20), time=1.2, renderer_time=1.2)
    profiler.last_draw[id(pane)] = snapshot
    app = SimpleNamespace(processEvents=lambda: None)
    _flush(app, window, profiler)
    snapshot[stale] = dict(azimuth=19) if stale == "view" else 1.1
    with pytest.raises(AssertionError):
        _flush(app, window, profiler)


def test_event_drain_has_a_time_bound_when_requests_cannot_complete(monkeypatch):
    pane = SimpleNamespace(_draw_timer=SimpleNamespace(isActive=lambda: True))
    window = SimpleNamespace(mode="debug", page=SimpleNamespace(center=pane))
    calls = []
    clock = [0.0]
    waits = []

    def wait(seconds):
        waits.append(seconds)
        clock[0] += 0.5

    monkeypatch.setattr("virtlab.desktop.interaction_benchmark.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("virtlab.desktop.interaction_benchmark.time.sleep", wait)
    app = SimpleNamespace(processEvents=lambda: calls.append(None))
    with pytest.raises(AssertionError, match="did not drain"):
        _flush(app, window, Profiler())
    assert clock[0] == 2.0
    assert len(calls) == 5 and waits == [0.001] * 4


def test_event_drain_yields_until_a_delayed_native_timer_runs(monkeypatch):
    clock = [0.0]
    calls = []
    pane = SimpleNamespace(
        _draw_timer=SimpleNamespace(isActive=lambda: clock[0] < 0.02),
        error="",
        image=SimpleNamespace(isNull=lambda: False),
        view=dict(azimuth=20),
        frame=dict(time=1.2),
    )
    window = SimpleNamespace(mode="debug", page=SimpleNamespace(center=pane))
    profiler = Profiler()
    profiler.last_draw[id(pane)] = dict(view=pane.view.copy(), time=1.2, renderer_time=1.2)
    monkeypatch.setattr("virtlab.desktop.interaction_benchmark.time.monotonic", lambda: clock[0])

    def wait(seconds):
        clock[0] += seconds

    monkeypatch.setattr("virtlab.desktop.interaction_benchmark.time.sleep", wait)
    app = SimpleNamespace(processEvents=lambda: calls.append(None))
    _flush(app, window, profiler)
    assert len(calls) > 12
    assert clock[0] == pytest.approx(0.02)


def test_event_drain_does_not_add_a_wait_when_work_is_complete(monkeypatch):
    pane = SimpleNamespace(
        _draw_timer=SimpleNamespace(isActive=lambda: False),
        error="",
        image=SimpleNamespace(isNull=lambda: False),
        view=dict(azimuth=20),
        frame=dict(time=1.2),
    )
    profiler = Profiler()
    profiler.last_draw[id(pane)] = dict(view=pane.view.copy(), time=1.2, renderer_time=1.2)

    def forbidden(seconds):
        raise AssertionError("Already completed input must not acquire a latency floor")

    monkeypatch.setattr("virtlab.desktop.interaction_benchmark.time.sleep", forbidden)
    app = SimpleNamespace(processEvents=lambda: None)
    _flush(app, SimpleNamespace(mode="debug", page=SimpleNamespace(center=pane)), profiler)


def test_event_drain_retains_scheduler_wait_in_exclusive_measurements(monkeypatch):
    clock = [0.0]
    pane = SimpleNamespace(
        _draw_timer=SimpleNamespace(isActive=lambda: clock[0] < 0.003),
        error="",
        image=SimpleNamespace(isNull=lambda: False),
        view={},
        frame=dict(time=1.2),
    )
    profiler = Profiler()
    profiler.last_draw[id(pane)] = dict(view={}, time=1.2, renderer_time=1.2)
    profiler.active = True
    monkeypatch.setattr("virtlab.desktop.interaction_benchmark.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "virtlab.desktop.interaction_benchmark.time.perf_counter_ns", lambda: round(clock[0] * 1e9)
    )

    def wait(seconds):
        clock[0] += seconds

    monkeypatch.setattr("virtlab.desktop.interaction_benchmark.time.sleep", wait)
    with profiler.span("event_processing"):
        _flush(
            SimpleNamespace(processEvents=lambda: None),
            SimpleNamespace(mode="debug", page=SimpleNamespace(center=pane)),
            profiler,
        )
    assert profiler.values == dict(event_processing=0, event_loop_scheduler_wait=3_000_000)


def test_event_drain_rejects_a_stale_transform_preview():
    pivot = np.array([0.4, -0.2, 0.1])
    item = dict(position=pivot.tolist())
    pane = SimpleNamespace(
        _draw_timer=SimpleNamespace(isActive=lambda: False),
        error="",
        image=SimpleNamespace(isNull=lambda: False),
        view=dict(azimuth=20),
        frame=dict(time=1.2),
        preview=("bin", pivot, dict(position=[0.45, -0.2, 0.1]), item),
    )
    window = SimpleNamespace(mode="scene", page=SimpleNamespace(center=pane))
    profiler = Profiler()
    profiler.last_draw[id(pane)] = dict(
        view=pane.view.copy(),
        time=1.2,
        renderer_time=1.2,
        preview=_preview_state(pane.preview),
    )
    app = SimpleNamespace(processEvents=lambda: None)
    _flush(app, window, profiler)
    pane.preview = ("bin", pivot, dict(position=[0.5, -0.2, 0.1]), item)
    with pytest.raises(AssertionError, match="preview is stale"):
        _flush(app, window, profiler)


def test_mouse_timeline_target_uses_exact_event_arithmetic(qtbot):
    from PySide6.QtCore import QEvent, QPointF, Qt

    from virtlab.desktop.timeline import Timeline
    from virtlab.runs import nearest

    targets = []
    host = SimpleNamespace(recording=False, ui={}, duration=lambda: 10.0, seek=targets.append)
    timeline = Timeline(host)
    qtbot.addWidget(timeline)
    timeline.resize(853, 80)
    left, right = timeline.bounds()
    fraction = 0.15 + 0.7 * 1.5 / 30
    point = QPointF(left + (right - left) * fraction, 55)
    actual = _mouse(timeline, QEvent.MouseMove, point, Qt.NoButton, Qt.LeftButton)
    expected = (actual.x() - left) / (right - left) * 10.0
    assert targets[-1] == expected
    frames = [dict(time=i * 0.02) for i in range(501)]
    assert nearest(frames, targets[-1]) == nearest(frames, expected)
