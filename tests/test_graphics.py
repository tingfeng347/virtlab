"""Real offscreen readback and predictable failures at the desktop boundary."""

import json
import os
import subprocess
import sys

import mujoco as mj
import pytest

from virtlab import graphics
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
        ({"WAYLAND_DISPLAY": "wayland-1"}, {"EGL"}, ""),
        ({"MUJOCO_GL": "glfw"}, {"EGL"}, "glfw"),
        ({"MUJOCO_GL": "osmesa"}, {"EGL"}, "osmesa"),
        ({"PYOPENGL_PLATFORM": "osmesa"}, {"EGL", "OSMesa"}, "osmesa"),
        ({}, {"EGL", "OSMesa"}, "egl"),
        ({}, {"OSMesa"}, "osmesa"),
    ],
)
def test_headless_linux_selection_is_local(monkeypatch, environment, libraries, expected):
    monkeypatch.setattr(sys, "platform", "linux")
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "MUJOCO_GL", "PYOPENGL_PLATFORM"):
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
