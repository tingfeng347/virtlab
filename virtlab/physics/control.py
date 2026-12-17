"""Panda controller bindings. Only the dense linear solve uses host NumPy."""

import ctypes as c
import weakref
from functools import lru_cache

import mujoco as mj
import numpy as np

from .native import _checked, _load

_Solve = c.CFUNCTYPE(c.c_int, c.c_double)
_Vec2 = c.c_double * 2
_Vec3 = c.c_double * 3
_Vec4 = c.c_double * 4


def _vector(kind, values):
    if len(values) != kind._length_:
        raise ValueError(f"Expected a {kind._length_}-element vector")
    return kind(*values)


class _LeastSquares(c.Structure):
    _fields_ = [
        ("transpose", c.c_void_p),
        ("error", c.c_void_p),
        ("delta", c.c_void_p),
        ("solve", _Solve),
    ]

    def __init__(self):
        # Keep the same public BLAS/LAPACK path and matrix layout as archived
        # experiments. Each callback owns its arrays and never sees a world.
        jt, error, delta = np.empty((7, 6)), np.empty(6), np.empty(7)
        eye = np.eye(6)
        self._interrupts = interrupts = []

        @_Solve
        def solve(damping):
            try:
                delta[:] = jt @ np.linalg.solve(jt.T @ jt + eye * damping, error)
            except Exception:
                return -1
            except BaseException as exc:
                # ctypes drops exceptions escaping a callback. Let C++ abort
                # the transition and roll back a reset before propagating it.
                interrupts.append(exc)
                return -1
            return 0

        super().__init__(jt.ctypes.data, error.ctypes.data, delta.ctypes.data, solve)

    def check(self, status):
        if self._interrupts:
            raise self._interrupts.pop()
        return _checked(status)


@lru_cache(maxsize=1)
def _api():
    lib, _, engine = _load()
    ptr = c.c_void_p
    lib.vl_panda_expert.argtypes = [c.c_double, _Vec3, _Vec3, _Vec2, _Vec2, _Vec4]
    lib.vl_panda_expert.restype = None
    lib.vl_panda_drive.argtypes = [ptr, ptr, ptr, ptr, c.POINTER(_LeastSquares), c.POINTER(ptr)]
    lib.vl_panda_drive_delete.argtypes = [ptr]
    lib.vl_panda_drive_delete.restype = None
    lib.vl_panda_drive_map.argtypes = [ptr, ptr, c.POINTER(c.c_int)]
    lib.vl_panda_drive_map.restype = None
    lib.vl_panda_drive_memory.argtypes = [ptr, ptr, c.c_int]
    lib.vl_panda_drive_memory.restype = None
    lib.vl_panda_initialize.argtypes = [ptr, ptr, _Vec4]
    lib.vl_panda_solve.argtypes = [ptr, _Vec4, c.c_int]
    lib.vl_panda_command.argtypes = [ptr, ptr, _Vec4, ptr]
    return lib, c.byref(engine)


def expert_action(obs: dict, pick_offset=(0.0, 0.0), place_offset=(0.0, 0.0)) -> list[float]:
    """Return absolute tool centre XYZ and commanded finger gap in metres."""
    action = _Vec4()
    _api()[0].vl_panda_expert(
        obs["time"],
        _vector(_Vec3, obs["pick"]),
        _vector(_Vec3, obs["place"]),
        _vector(_Vec2, pick_offset),
        _vector(_Vec2, place_offset),
        action,
    )
    return list(action)


class PandaDrive:
    """Own the host resources borrowed by one native Cartesian controller."""

    def __init__(self, model):
        self.model = model
        self._memory = None
        self._frozen = False
        self.scratch = mj.MjData(model)
        self.jac = np.empty((6, model.nv))
        self._solver = _LeastSquares()
        self._check = self._solver.check if self._solver is not None else _checked
        self._handle = c.c_void_p()
        # Native Drive borrows the engine table. Concurrent cold cache calls
        # can return different tables, so the cache cannot own its lifetime.
        self._lib, self._engine = _api()
        _checked(
            self._lib.vl_panda_drive(
                self._engine,
                model._address,
                self.scratch._address,
                self.jac.ctypes.data,
                self._solver,
                self._handle,
            )
        )
        weakref.finalize(self, self._lib.vl_panda_drive_delete, self._handle)
        site = c.c_int()
        self.observation_q = np.empty(9, dtype=np.int32)
        self._lib.vl_panda_drive_map(self._handle, self.observation_q.ctypes.data, site)
        self.site = site.value
        self.q, self.finger_q = self.observation_q[:7], self.observation_q[7:]

    @property
    def memory(self):
        if self._memory is None:
            result = np.empty(7)
            self._lib.vl_panda_drive_memory(self._handle, result.ctypes.data, False)
            if self._frozen:
                return result
            self._memory = result
        return self._memory

    @memory.setter
    def memory(self, values):
        if self._frozen:
            raise PermissionError("Cannot change controller state during evaluation")
        array = np.ascontiguousarray(values, dtype=np.float64)
        if array.shape != (7,) or not np.isfinite(array).all():
            raise ValueError("Invalid controller state")
        self._lib.vl_panda_drive_memory(self._handle, array.ctypes.data, True)
        self._memory = array

    def _commit_memory(self):
        # The next solve replaces the array. Until then, callers can tune it
        # in place, without acquiring a raw pointer into the C++ controller.
        if self._memory is not None:
            self.memory = self._memory

    def _data(self, data):
        if data.model._address != self.model._address:
            raise ValueError("Controller belongs to a different world")
        return data._address

    def initialize(self, data, action):
        self._check(
            self._lib.vl_panda_initialize(self._handle, self._data(data), _vector(_Vec4, action))
        )
        self._memory = None

    def solve(self, action, iterations=4):
        self._commit_memory()
        self._check(self._lib.vl_panda_solve(self._handle, _vector(_Vec4, action), iterations))
        self._memory = None
        return self.memory

    def command(self, data, action):
        ctrl = np.empty(self.model.nu)
        self._commit_memory()
        self._check(
            self._lib.vl_panda_command(
                self._handle, self._data(data), _vector(_Vec4, action), ctrl.ctypes.data
            )
        )
        self._memory = None
        return ctrl
