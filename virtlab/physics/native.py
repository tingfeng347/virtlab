"""Thin bindings to the C++20 control clock, MuJoCo stepping and state API."""

from __future__ import annotations

import ctypes as c
import platform
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

from .._native import library


class _Engine(c.Structure):
    _fields_ = [
        (symbol, c.c_void_p)
        for symbol in (
            "mj_step",
            "mj_forward",
            "mj_stateSize",
            "mj_getState",
            "mj_setState",
            "mj_resetData",
            "mj_resetDataKeyframe",
            "mj_name2id",
            "mj_setConst",
            "mj_kinematics",
            "mj_comPos",
            "mj_jac",
        )
    ]


@lru_cache(maxsize=1)
def _load():
    suffix = {"Windows": ".dll", "Darwin": ".dylib"}.get(platform.system(), ".so")
    runtime = library()
    if runtime.vl_version() != mj.mj_version():
        raise RuntimeError("MuJoCo ABI changed. Rebuild with python scripts/build_native.py")
    pattern = "mujoco.dll" if suffix == ".dll" else f"libmujoco*{suffix}*"
    path = next(Path(mj.__file__).parent.glob(pattern), None)
    if path is None:
        raise RuntimeError(f"MuJoCo shared library missing ({pattern})")
    backend = c.CDLL(str(path))
    functions = _Engine(*(c.cast(getattr(backend, key), c.c_void_p) for key, _ in _Engine._fields_))
    ptr = c.c_void_p
    runtime.vl_state_size.argtypes = [ptr, ptr]
    runtime.vl_capture.argtypes = runtime.vl_restore.argtypes = [ptr, ptr, ptr, ptr, c.c_int]
    runtime.vl_advance.argtypes = [
        ptr,
        ptr,
        ptr,
        ptr,
        c.c_int,
        c.c_int64,
        c.c_double,
        ptr,
        c.c_int,
        ptr,
        ptr,
    ]
    return runtime, backend, functions


def _checked(result: int) -> int:
    if result < 0:
        raise ValueError(
            {
                -1: "Incompatible control, contact or state dimensions",
                -2: "Non-finite state or control input",
                -3: "Control frequency must not exceed physics frequency",
                -4: "MuJoCo integration became unstable",
                -5: "Expected seven Panda arm actuators and one coupled gripper",
                -6: "Panda requires position-actuated joints",
                -7: "Panda inverse kinematics failed",
                -8: "Cannot allocate native controller or world",
                -9: "Invalid physics, control or evaluation parameters",
                -10: "Object is behind the overhead marker sensor",
                -11: "Inconsistent simulation and control clocks",
                -12: "Invalid controller state or task state",
                -13: "Invalid cube or bin geometry",
            }[result]
        )
    return result


class Runtime:
    """One independent model/data pair and command clock. No GUI dependency."""

    def __init__(self, model: mj.MjModel, data: mj.MjData, flags=None):
        if data.model._address != model._address:
            raise ValueError("Model and data belong to different worlds")
        self.library, self._backend, self._functions = _load()
        self.model = model
        self.data = data
        self._args = (c.byref(self._functions), model._address, data._address)
        self.size = self.library.vl_state_size(*self._args[:2])
        self.flags = np.ascontiguousarray([] if flags is None else flags, dtype=np.uint8)
        self.events = c.c_uint8()
        self.work = c.c_double()

    def step(self, controls, cycle: int, frequency: float) -> int:
        controls = np.ascontiguousarray(controls, dtype=np.float64)
        return _checked(
            self.library.vl_advance(
                *self._args,
                controls.ctypes.data,
                controls.size,
                cycle,
                frequency,
                self.flags.ctypes.data if self.flags.size else None,
                self.flags.size,
                c.byref(self.events),
                c.byref(self.work),
            )
        )

    def capture(self) -> list[float]:
        dest = np.empty(self.size, dtype=np.float64)
        _checked(self.library.vl_capture(*self._args, dest.ctypes.data, dest.size))
        return dest.tolist()

    def restore(self, state):
        state = np.ascontiguousarray(state, dtype=np.float64)
        _checked(self.library.vl_restore(*self._args, state.ctypes.data, state.size))
