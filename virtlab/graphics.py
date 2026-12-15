"""MuJoCo classic rendering capabilities, measured on the active OpenGL context.

Importing this module or reading current() never imports MuJoCo, opens a window
or changes the GL backend of a numerical worker.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from functools import cache

_last_viewport = {"available": False}


def current() -> dict:
    """Last successfully created viewport. Safe to call from settings."""
    return _last_viewport.copy()


def remember_viewport(info: dict, requested: int, context):
    global _last_viewport
    _last_viewport = dict(info, available=True, requested_msaa=requested, msaa=int(context.offSamples))


def on_wayland() -> bool:
    return sys.platform.startswith("linux") and bool(
        os.getenv("WAYLAND_DISPLAY") or os.getenv("XDG_SESSION_TYPE", "").lower() == "wayland"
    )


@cache
def configure() -> str:
    """Choose an offscreen factory once, without exporting it to child processes.

    MuJoCo imports the backend named by MUJOCO_GL during its own import. Keep
    auto-detected EGL/OSMesa imports lazy so missing drivers do not stop physics.
    """
    backend = os.environ.get("MUJOCO_GL", "").strip().lower()
    if backend or not sys.platform.startswith("linux"):
        return backend
    # Qt owns the desktop surface. GLFW's Wayland driver can crash at init
    # on a seatless compositor, even when XWayland also provides DISPLAY.
    if os.getenv("DISPLAY") and not on_wayland():
        return backend
    platform = os.getenv("PYOPENGL_PLATFORM", "").lower()
    if platform in ("egl", "osmesa"):
        return platform
    if not ctypes.util.find_library("EGL") and ctypes.util.find_library("OSMesa"):
        return "osmesa"
    return "egl"


def create_context(width: int, height: int):
    """Create a real context, including for Linux without an X/Wayland display."""
    backend = configure()
    import mujoco as mj

    factory = getattr(mj, "GLContext", None)
    if factory is None or backend in ("disable", "disabled", "off", "false", "0"):
        raise RuntimeError(f"OpenGL unavailable (MUJOCO_GL={backend!r})")
    try:
        if backend == "egl":
            from mujoco.egl import GLContext as factory
        elif backend == "osmesa":
            from mujoco.osmesa import GLContext as factory

        gl = factory(width, height)
    except Exception as exc:
        name = backend or factory.__module__.split(".")[-1]
        raise RuntimeError(f"OpenGL ({name}): {exc}") from exc
    # MuJoCo's GLFW adapter silently yields from as_current() for a null
    # window. Reject it even if a different context is current on this thread.
    if not getattr(gl, "_context", True):
        gl.free()
        raise RuntimeError(f"OpenGL ({backend or 'default'}): no context")
    return gl


@cache
def _bindings(backend):
    # Use the dispatch library of the context. In particular OSMesa has its
    # own GL entry points, independent of the machine's GLX implementation.
    if sys.platform == "darwin":
        lib = ctypes.CDLL("/System/Library/Frameworks/OpenGL.framework/OpenGL")
    elif sys.platform == "win32":
        lib = ctypes.WinDLL("opengl32.dll")
    elif backend in ("egl", "osmesa"):
        from OpenGL.platform import PLATFORM  # already loaded by MuJoCo's backend

        lib = PLATFORM.GL
    else:
        lib = ctypes.CDLL("libGL.so.1")
    string = lib["glGetString"]
    string.argtypes, string.restype = [ctypes.c_uint], ctypes.c_char_p
    integer = lib["glGetIntegerv"]
    integer.argtypes, integer.restype = [ctypes.c_uint, ctypes.POINTER(ctypes.c_int)], None
    return string, integer


def _software(renderer: str) -> bool:
    # Mesa also drives physical GPUs. Only identify known CPU rasterizers.
    names = (
        "llvmpipe",
        "softpipe",
        "swrast",
        "lavapipe",
        "swiftshader",
        "software rasterizer",
        "software renderer",
        "gdi generic",
    )
    return any(name in renderer.lower() for name in names)


def describe(gl) -> dict:
    """Read once while gl is current. Never query the driver during drawing."""
    backend = type(gl).__module__.split(".")[-1]
    string, integer = _bindings(backend)
    vendor, renderer, version = (
        (string(key) or b"").decode("utf-8", "replace") for key in (0x1F00, 0x1F01, 0x1F02)
    )
    if not vendor or not renderer or not version:
        raise RuntimeError(f"OpenGL ({backend}): no active context")
    # GL_MAX_SAMPLES became core in GL 3.0. Apple's legacy 2.1 context
    # exposes it via framebuffer extensions instead.
    limit = ctypes.c_int()
    major = version.partition(".")[0]
    modern = major.isdigit() and int(major) >= 3
    extensions = () if modern else (string(0x1F03) or b"").split()
    if (
        modern
        or b"GL_ARB_framebuffer_object" in extensions
        or b"GL_EXT_framebuffer_multisample" in extensions
    ):
        integer(0x8D57, ctypes.byref(limit))
    return {
        "backend": backend,
        "vendor": vendor,
        "renderer": renderer,
        "version": version,
        "software": _software(renderer),
        "max_samples": int(limit.value),
    }


def offscreen(model, scale):
    """Require a usable FBO. Never read from a visible window as a fallback."""
    import mujoco as mj

    context = None
    try:
        context = mj.MjrContext(model, scale)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, context)
        if context.currentBuffer != mj.mjtFramebuffer.mjFB_OFFSCREEN:
            raise RuntimeError("OpenGL offscreen framebuffer unavailable")
        return context
    except Exception as exc:
        if context is not None:
            context.free()
        if isinstance(exc, mj.FatalError):
            raise RuntimeError(f"OpenGL framebuffer: {exc}") from exc
        raise


_TARGET = """
<mujoco>
  <statistic extent="1"/>
  <visual>
    <global offwidth="96" offheight="64"/>
    <quality offsamples="4"/>
    <map znear="0.01" zfar="10"/>
    <headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>
  </visual>
  <worldbody>
    <camera name="camera" pos="0 0 1.5"/>
    <geom name="target" type="box" size="0.2 0.2 0.1" rgba="1 0 0 1"/>
  </worldbody>
</mujoco>
"""


def probe() -> dict:
    """Verify the sensor path against a known red target in an isolated process."""
    result = dict(available=False, rgb=False, depth=False, segmentation=False)
    try:
        result["backend"] = configure()
        import mujoco as mj
        import numpy as np

        from .sensors import Camera

        model = mj.MjModel.from_xml_string(_TARGET)
        with Camera(model, 96, 64) as camera:
            result.update(camera.graphics)
            result.update(
                requested_msaa=int(model.vis.quality.offsamples), msaa=int(camera.context.offSamples)
            )
            sample = camera.capture({"time": 0.0})
            rgb, depth, ids = sample["rgb"], sample["depth"], sample["segmentation"]
            r, g, b = rgb[32, 48]
            result["rgb"] = bool(r > 200 and g < 40 and b < 40 and rgb[0, 0, 0] < 40)
            result["depth"] = bool(
                np.isfinite(depth).all() and abs(depth[32, 48] - 1.4) < 1e-3 and depth[0, 0] == 10
            )
            result["segmentation"] = bool(
                tuple(ids[32, 48]) == (model.geom("target").id, mj.mjtObj.mjOBJ_GEOM)
                and tuple(ids[0, 0]) == (-1, -1)
            )
        failed = [key for key in ("rgb", "depth", "segmentation") if not result[key]]
        if failed:
            raise RuntimeError("Invalid OpenGL readback: " + ", ".join(failed))
        result["available"] = True
    except Exception as exc:
        result["error"] = str(exc) or type(exc).__name__
    return result
