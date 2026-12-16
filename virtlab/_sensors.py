"""Synchronous ndarray views for the C++ trajectory and camera API."""

import ctypes as c
from functools import lru_cache

import numpy as np

from ._native import library


@lru_cache(maxsize=1)
def _api():
    core = library()
    ptr, size, scalar, flag = c.c_void_p, c.c_size_t, c.c_double, c.c_int
    core.vl_replay_frame.argtypes = [ptr, ptr, ptr, scalar, ptr, size, ptr, size, ptr, size]
    core.vl_sensor_depth.argtypes = [ptr, ptr, size, size, scalar, scalar, flag, flag, flag]
    core.vl_sensor_labels.argtypes = [ptr, ptr, size, size, ptr, size, flag]
    core.vl_trace_clock.argtypes = [ptr, size]
    core.vl_sensor_samples.argtypes = [size, size, ptr, size]
    core.vl_sensor_samples.restype = size
    return core


def replay(model, data, frame):
    from .physics.native import _load

    if data.model._address != model._address:
        raise ValueError("Model and data belong to different worlds")
    engine = _load()[2]
    # Keep the arrays alive until the native function returns. Absent
    # channels are distinct from malformed, zero-length supplied vectors.
    arrays = []
    args = []
    for key in ("qpos", "qvel", "ctrl"):
        if key not in frame:
            args.extend((None, 0))
        else:
            a = np.require(frame[key], dtype=np.float64, requirements=["C", "A"])
            if a.ndim != 1:
                raise ValueError("轨迹与机器人版本不兼容")
            arrays.append(a)
            args.extend((a.ctypes.data, a.size))
    if _api().vl_replay_frame(model._address, data._address, engine.mj_forward, frame["time"], *args):
        raise ValueError("轨迹与机器人版本不兼容")


def depth(raw, camera, zero_near, bottom_up=False):
    raw = np.require(raw, dtype=np.float32, requirements=["C", "A"])
    if raw.ndim not in (1, 2):
        raise ValueError("Expected a depth buffer")
    out = np.empty_like(raw)
    if _api().vl_sensor_depth(
        raw.ctypes.data,
        out.ctypes.data,
        raw.shape[-1],
        raw.shape[0] if raw.ndim == 2 else 1,
        camera.frustum_near,
        camera.frustum_far,
        zero_near,
        camera.orthographic,
        bottom_up,
    ):
        raise ValueError("Invalid camera frustum or image size")
    return out


def labels(rgb, scene, bottom_up=False):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected RGB segment codes")
    pairs = np.full((scene.ngeom + 1, 2), -1, dtype=np.int32)
    for geom in scene.geoms[: scene.ngeom]:
        if geom.segid >= 0:
            pairs[geom.segid + 1] = geom.objid, geom.objtype
    out = np.empty((*rgb.shape[:2], 2), dtype=np.int32)
    if _api().vl_sensor_labels(
        rgb.ctypes.data,
        out.ctypes.data,
        rgb.shape[1],
        rgb.shape[0],
        pairs.ctypes.data,
        len(pairs),
        bottom_up,
    ):
        raise ValueError("Unknown segmentation ID")
    return out


def check_clock(frames):
    times = np.fromiter((frame["time"] for frame in frames), dtype=np.float64, count=len(frames))
    if _api().vl_trace_clock(times.ctypes.data, times.size):
        raise ValueError("Expected a non-empty, strictly increasing simulation clock")


def sample_indices(count, stride):
    # A stride larger than the trajectory has the same two endpoints and
    # need not be truncated when converted to a machine-sized integer.
    stride = min(stride, count)
    samples = _api().vl_sensor_samples
    length = samples(count, stride, None, 0)
    result = np.empty(length, dtype=np.uintp)
    if not length or samples(count, stride, result.ctypes.data, length) != length:
        raise ValueError("Expected a trajectory and positive stride")
    return result.tolist()
