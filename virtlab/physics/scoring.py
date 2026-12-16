"""Python records for the native, reward-independent Panda task evaluator."""

import ctypes as c
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .model import BIN_FLOOR, BIN_WALL
from .native import _checked, _load

LEFT, RIGHT, COLLISION, FLOOR, BOTH = 1, 2, 4, 8, 128


class _Geometry(c.Structure):
    _fields_ = [
        ("half_cube", c.c_double * 3),
        ("half_bin", c.c_double * 3),
        ("wall", c.c_double),
        ("floor", c.c_double),
    ]

    def __init__(self, half_cube, half_bin):
        super().__init__(tuple(half_cube), tuple(half_bin), BIN_WALL, BIN_FLOOR)


class _Task(c.Structure):
    _fields_ = [
        ("initial_z", c.c_double),
        ("peak_height", c.c_double),
        ("lifted", c.c_int),
        ("released", c.c_int),
        ("release_valid", c.c_int),
        ("inside", c.c_int),
        ("stable", c.c_double),
        ("collision", c.c_int),
        ("position_error", c.c_double),
        ("touch", c.c_int),
        ("energy", c.c_double),
        ("completion_time", c.c_double),
        ("completed", c.c_int),
    ]

    def record(self):
        result = {
            name: bool(getattr(self, name)) if field == c.c_int else getattr(self, name)
            for name, field in self._fields_[:-1]
        }
        if not self.completed:
            result["completion_time"] = None
        return result


class _Sample(c.Structure):
    _fields_ = [
        ("height", c.c_double),
        ("gap", c.c_double),
        ("speed", c.c_double),
        ("error", c.c_double),
        ("work", c.c_double),
        ("dt", c.c_double),
        ("time", c.c_double),
        ("stable_time", c.c_double),
        ("events", c.c_int),
        ("inside", c.c_int),
        ("release_in_bin", c.c_int),
    ]


@lru_cache(maxsize=1)
def _api():
    lib, _, engine = _load()
    ptr = c.c_void_p
    lib.vl_panda_sample.argtypes = [c.POINTER(_Task), c.POINTER(_Sample)]
    lib.vl_panda_sample.restype = None
    lib.vl_panda_reason.argtypes = [c.POINTER(_Task), c.c_double]
    lib.vl_panda_reason.restype = c.c_char_p
    lib.vl_panda_contacts.argtypes = [ptr, ptr, ptr, c.c_size_t]
    return lib, c.byref(engine)


def contact_flags(model):
    """Return the contact classification table used by the native substep loop."""
    flags = np.empty((model.ngeom, model.ngeom), dtype=np.uint8)
    lib, engine = _api()
    _checked(lib.vl_panda_contacts(engine, model._address, flags.ctypes.data, flags.size))
    return flags


@dataclass
class Evaluation:
    initial_z: float
    peak_height: float = 0.0
    lifted: bool = False
    released: bool = False
    release_valid: bool = False
    inside: bool = False
    stable: float = 0.0
    collision: bool = False
    position_error: float = 0.0
    touch: bool = False
    energy: float = 0.0
    completion_time: float | None = None

    def _state(self):
        return _Task(
            **{**vars(self), "completion_time": self.completion_time or 0.0},
            completed=self.completion_time is not None,
        )

    def update(
        self,
        *,
        height,
        events,
        gap,
        inside,
        speed,
        error,
        work,
        dt,
        time,
        stable_time,
        release_in_bin=True,
    ):
        task = self._state()
        sample = _Sample(
            height, gap, speed, error, work, dt, time, stable_time, events, bool(inside), release_in_bin
        )
        _api()[0].vl_panda_sample(task, sample)
        vars(self).update(task.record())

    def score(self, timeout):
        reason = _api()[0].vl_panda_reason(self._state(), timeout).decode()
        result = dict(vars(self), success=reason == "success", reason=reason)
        del result["release_valid"]
        return result


@lru_cache(maxsize=2)
def _location_api(single_bin_bounds):
    lib, engine = _api()
    locate = lib.vl_panda_location_f32 if single_bin_bounds else lib.vl_panda_location
    ptr = c.c_void_p
    locate.argtypes = [ptr, ptr, ptr, c.POINTER(_Geometry), c.POINTER(c.c_double)]
    locate.restype = c.c_int
    return locate, engine


def location(data, half_cube, half_bin):
    """Containment and placement error for the complete oriented block."""
    locate, engine = _location_api(np.asarray(half_bin).dtype.type is np.float32)
    error = c.c_double()
    geometry = _Geometry(half_cube, half_bin)
    inside = locate(engine, data.model._address, data._address, geometry, error)
    return bool(_checked(inside)), error.value
