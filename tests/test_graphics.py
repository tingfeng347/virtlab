"""Real offscreen readback and predictable failures at the desktop boundary."""

import json
import os
import subprocess
import sys

import mujoco as mj
import numpy as np
import pytest

from virtlab import graphics
from virtlab.desktop._view_render import ViewRenderer, default_view
from virtlab.sensors import Camera


def test_probe_reads_actual_channels_without_replacing_viewport():
    before = graphics.current()
    result = json.loads(json.dumps(graphics.probe(), allow_nan=False))
    assert result["available"], result
    assert result["rgb"] and result["depth"] and result["segmentation"]
    assert all(result[key] for key in ("backend", "vendor", "renderer", "version"))
    assert 0 <= result["msaa"] <= result["max_samples"]
    assert isinstance(result["software"], bool)
    assert graphics.current() == before


@pytest.mark.parametrize("bad", ["rgb", "depth", "segmentation"])
def test_probe_rejects_bad_pixels_even_when_context_creation_succeeds(monkeypatch, bad):
    capture = Camera.capture

    def faulty(self, *args, **kwargs):
        sample = capture(self, *args, **kwargs)
        sample[bad].fill(0)
        return sample

    monkeypatch.setattr(Camera, "capture", faulty)
    result = graphics.probe()
    assert not result["available"] and bad in result["error"]
    for component in ("rgb", "depth", "segmentation"):
        assert result[component] is (component != bad)


def test_disabled_gl_is_reported_without_breaking_numerical_use():
    code = """
import json, sys
from virtlab import graphics
graphics.configure()
assert 'mujoco' not in sys.modules and 'OpenGL' not in sys.modules
result = graphics.probe()
import mujoco as mj
model = mj.MjModel.from_xml_string('<mujoco/>')
data = mj.MjData(model)
mj.mj_step(model, data)
assert data.time > 0
print(json.dumps(result))
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "MUJOCO_GL": "off"},
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    result = json.loads(completed.stdout)
    assert not result["available"] and "MUJOCO_GL" in result["error"]


@pytest.mark.parametrize(
    "environment, libraries, expected",
    [
        ({"DISPLAY": ":0"}, {"EGL", "OSMesa"}, ""),
        ({"WAYLAND_DISPLAY": "wayland-1"}, {"EGL"}, "egl"),
        ({"DISPLAY": ":1", "XDG_SESSION_TYPE": "wayland"}, {"EGL"}, "egl"),
        ({"WAYLAND_DISPLAY": "wayland-1"}, {"OSMesa"}, "osmesa"),
        ({"WAYLAND_DISPLAY": "wayland-1", "MUJOCO_GL": "glfw"}, {"EGL"}, "glfw"),
        ({"MUJOCO_GL": "glfw"}, {"EGL"}, "glfw"),
        ({"MUJOCO_GL": "osmesa"}, {"EGL"}, "osmesa"),
        ({"PYOPENGL_PLATFORM": "osmesa"}, {"EGL", "OSMesa"}, "osmesa"),
        ({}, {"EGL", "OSMesa"}, "egl"),
        ({}, {"OSMesa"}, "osmesa"),
    ],
)
def test_headless_linux_selection_is_local(monkeypatch, environment, libraries, expected):
    monkeypatch.setattr(sys, "platform", "linux")
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "XDG_SESSION_TYPE", "MUJOCO_GL", "PYOPENGL_PLATFORM"):
        monkeypatch.delenv(key, raising=False)
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(graphics.ctypes.util, "find_library", lambda name: name in libraries)
    graphics.configure.cache_clear()
    try:
        assert graphics.configure() == expected
        assert os.environ.get("MUJOCO_GL") == environment.get("MUJOCO_GL")
        assert os.environ.get("PYOPENGL_PLATFORM") == environment.get("PYOPENGL_PLATFORM")
    finally:
        graphics.configure.cache_clear()


def test_software_detection_does_not_classify_mesa_drivers_by_vendor():
    for renderer in (
        "llvmpipe (LLVM 16.0.6)",
        "softpipe",
        "SwiftShader Device",
        "Apple Software Renderer",
    ):
        assert graphics._software(renderer)
    for renderer in ("Mesa Intel(R) UHD Graphics", "AMD Radeon RX 6600", "NVIDIA GeForce", "Apple M5"):
        assert not graphics._software(renderer)


def test_rejected_context_never_reaches_mujoco_renderer(monkeypatch):
    released = []

    class NullWindow:
        _context = None

        def __init__(self, *_):
            pass

        def free(self):
            released.append(self)

    monkeypatch.setattr(graphics, "configure", lambda: "glfw")
    monkeypatch.setattr(mj, "GLContext", NullWindow)
    monkeypatch.setattr(mj, "MjrContext", lambda *_: pytest.fail("no current context"))
    result = graphics.probe()
    assert not result["available"] and "no context" in result["error"] and len(released) == 1


def test_window_buffer_is_rejected_and_freed(monkeypatch):
    released = []

    class WindowOnly:
        currentBuffer = mj.mjtFramebuffer.mjFB_WINDOW

        def free(self):
            released.append(self)

    monkeypatch.setattr(mj, "MjrContext", lambda *_: WindowOnly())
    monkeypatch.setattr(mj, "mjr_setBuffer", lambda *_: None)
    with pytest.raises(RuntimeError, match="framebuffer unavailable"):
        graphics.offscreen(None, 100)
    assert len(released) == 1


def test_viewport_caps_and_retries_msaa_without_altering_sensor_model(monkeypatch):
    model = mj.MjModel.from_xml_string(graphics._TARGET)
    frame = {"time": 0.0}
    with Camera(model, 96, 64) as camera:
        baseline = camera.capture(frame)
        single_sample = sys.platform == "win32" and camera.graphics["vendor"].upper().startswith(
            "NVIDIA"
        )
        sensor_samples = 0 if single_sample else 4
        assert camera.context.offSamples == sensor_samples
        assert model.vis.quality.offsamples == 4
    attempts = []
    original, describe = mj.MjrContext, graphics.describe

    def constrained(model, scale):
        attempts.append(model.vis.quality.offsamples)
        if scale == mj.mjtFontScale.mjFONTSCALE_100 and attempts[-1]:
            raise mj.FatalError("multisample allocation failed")
        return original(model, scale)

    monkeypatch.setattr(graphics, "describe", lambda gl: {**describe(gl), "max_samples": 4})
    monkeypatch.setattr(mj, "MjrContext", constrained)
    prefs = {"msaa": 8}
    renderer = ViewRenderer(model, prefs)
    try:
        assert attempts == [4, 2, 0]
        assert model.vis.quality.offsamples == 4 and prefs["msaa"] == 8
        assert renderer.model.vis.quality.offsamples == 0
        renderer.update(frame)
        view = default_view(model, renderer.data)
        view["camera"] = "camera"
        image = renderer.draw((96, 64), view, prefs, [])
        assert image[32, 48, 0] > 200 and renderer.segments()[32, 48] > 0
        observed = graphics.current()
        assert observed["available"]
        assert observed["requested_msaa"] == 8 and observed["msaa"] == 0
        with Camera(model, 96, 64) as camera:
            assert attempts[-1] == sensor_samples
            assert model.vis.quality.offsamples == 4
            for channel, array in camera.capture(frame).items():
                np.testing.assert_array_equal(array, baseline[channel])
        assert graphics.current() == observed
        observed["msaa"] = 100
        assert graphics.current()["msaa"] == 0
    finally:
        renderer.close()


def test_desktop_can_recover_when_viewport_and_camera_are_unavailable(qtbot, monkeypatch, tmp_path):
    from virtlab.access import Preferences
    from virtlab.desktop.window import Workbench
    from virtlab.project import Project

    def unavailable(*_):
        raise mj.FatalError("driver offline")

    project = Project.create(tmp_path / "project")
    with monkeypatch.context() as patch:
        patch.setattr(graphics, "create_context", unavailable)
        window = Workbench(project, {"confirm_exit": False}, Preferences(tmp_path / "cfg"))
        qtbot.addWidget(window)
        window.show()
        window.page.draw()
        preview = window.page.inspector.camera
        viewport = window.page.center
        assert "driver offline" in viewport.error and viewport.image.isNull()
        qtbot.waitUntil(lambda: "driver offline" in preview.toolTip())
        assert "driver offline" in preview.toolTip() and preview.text()
        assert not window.media.cameras
        window.switch("scene")
        window.switch("debug")
    window.page.draw()
    preview = window.page.inspector.camera
    viewport = window.page.center
    qtbot.waitUntil(lambda: not viewport.image.isNull() and not preview.pixmap().isNull())
    assert not viewport.error and not preview.toolTip()
    assert not preview.pixmap().isNull()
    window.close()
