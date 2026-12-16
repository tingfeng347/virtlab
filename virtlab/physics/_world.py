"""ctypes adapter for a single native Panda world and its versioned state."""

import ctypes as c
import weakref
from functools import lru_cache

import numpy as np

from .control import _Vec3, _Vec4, _vector
from .native import _checked, _load
from .scoring import Evaluation, _Geometry, _Task

# native/world.h ScenePrecision
_FLOOR_HEIGHT32, _CUBE_HEIGHT32, _BIN_HEIGHT32, _BIN_BOUNDS32 = 1, 2, 4, 8


class _Parameters(c.Structure):
    _fields_ = [
        ("timestep", c.c_double),
        ("frequency", c.c_double),
        ("gravity", c.c_double),
        ("stable_time", c.c_double),
        ("timeout", c.c_double),
        ("release_in_bin", c.c_int),
    ]


class _Layout(c.Structure):
    _fields_ = [
        ("geometry", _Geometry),
        ("cube", _Vec3),
        ("bin", _Vec3),
        ("table_top", c.c_double),
    ]


class _Edit(c.Structure):
    _fields_ = [
        ("frequency", c.c_double),
        ("stable_time", c.c_double),
        ("timeout", c.c_double),
        ("release_in_bin", c.c_int),
        ("bounds", c.POINTER(_Geometry)),
        ("single_bin_bounds", c.c_int),
        ("pick", c.POINTER(c.c_double)),
        ("place", c.POINTER(c.c_double)),
        ("action", c.POINTER(c.c_double)),
        ("evaluation", c.POINTER(_Task)),
        ("memory", c.POINTER(c.c_double)),
    ]


class _Observation(c.Structure):
    _fields_ = [
        ("time", c.c_double),
        ("joints", c.c_double * 9),
        ("ee", _Vec3),
        ("gap", c.c_double),
        ("pick", _Vec3),
        ("place", _Vec3),
        ("action", _Vec4),
    ]

    def record(self):
        return dict(
            time=self.time,
            joints=list(self.joints),
            ee=list(self.ee),
            grip=self.gap,
            pick=list(self.pick),
            place=list(self.place),
        )


class _Frame(c.Structure):
    _fields_ = [("observation", _Observation), ("cube", _Vec3)]


class _Checkpoint(c.Structure):
    _fields_ = [
        ("cycle", c.c_int64),
        ("action", _Vec4),
        ("pick", _Vec3),
        ("place", _Vec3),
        ("evaluation", _Task),
        ("memory", c.c_double * 7),
    ]


class _RateSpan(c.Structure):
    _fields_ = [("end_cycle", c.c_int64), ("frequency", c.c_double)]


@lru_cache(maxsize=1)
def _api():
    lib = _load()[0]
    ptr = c.c_void_p
    lib.vl_panda_world.argtypes = [
        ptr,
        ptr,
        ptr,
        ptr,
        c.c_int,
        c.POINTER(c.c_uint8),
        c.POINTER(c.c_double),
        c.POINTER(ptr),
    ]
    lib.vl_panda_world_delete.argtypes = [ptr]
    lib.vl_panda_world_delete.restype = None
    lib.vl_panda_reset.argtypes = [ptr, c.POINTER(_Parameters), c.POINTER(_Layout), _Vec4]
    lib.vl_panda_edit.argtypes = [ptr, c.POINTER(_Edit)]
    lib.vl_panda_cycle.argtypes = [ptr]
    lib.vl_panda_cycle.restype = c.c_int64
    lib.vl_panda_observe.argtypes = [ptr, c.POINTER(_Observation)]
    lib.vl_panda_observe.restype = None
    lib.vl_panda_step.argtypes = [ptr, ptr, c.c_int, c.POINTER(_Observation)]
    lib.vl_panda_frame.argtypes = [ptr, ptr, c.c_int, c.POINTER(_Frame), ptr, c.c_int, ptr, c.c_int]
    lib.vl_panda_score.argtypes = [ptr, c.POINTER(_Task)]
    lib.vl_panda_score.restype = c.c_char_p
    lib.vl_panda_snapshot.argtypes = lib.vl_panda_restore.argtypes = [
        ptr,
        c.POINTER(_Checkpoint),
        ptr,
        c.c_int,
    ]
    lib.vl_panda_restore_rates.argtypes = [
        *lib.vl_panda_restore.argtypes,
        c.POINTER(_RateSpan),
        c.c_size_t,
    ]
    return lib


@lru_cache(maxsize=1)
def _mixed_reset():
    lib = _api()
    reset = lib.vl_panda_reset_mixed
    reset.argtypes = [*lib.vl_panda_reset.argtypes, c.c_uint]
    reset.restype = c.c_int
    return reset


class WorldSession:
    """Keep the host allocations alive for exactly as long as their native borrower."""

    def __init__(self, runtime, drive):
        self._runtime = runtime
        self._drive = drive
        self._flags, self._events, self._work = runtime.flags, runtime.events, runtime.work
        self._handle = c.c_void_p()
        self._lib = _api()
        _checked(
            self._lib.vl_panda_world(
                drive._handle,
                runtime.model._address,
                runtime.data._address,
                self._flags.ctypes.data,
                self._flags.size,
                self._events,
                self._work,
                self._handle,
            )
        )
        weakref.finalize(self, self._lib.vl_panda_world_delete, self._handle)
        model = runtime.model
        self._values = np.empty(model.nq + model.nv + model.nu)
        self._qpos, self._qvel, self._ctrl = np.split(self._values, (model.nq, model.nq + model.nv))
        self._names = tuple(model.body(i).name for i in range(model.nbody))
        self._pairs = np.empty((32, 2), dtype=np.int32)

    def reset(self, config, scene, half_cube, half_bin, rng):
        params = _Parameters(*(config[name] for name, _ in _Parameters._fields_))
        table = scene["table"]
        top = table["position"][2] + table["size"][2] / 2
        layout = _Layout(
            _Geometry(half_cube, half_bin),
            _vector(_Vec3, scene["cube"]["position"]),
            _vector(_Vec3, scene["bin"]["position"]),
            top,
        )
        noise = _Vec4(*rng.normal(0, 0.23, size=4))
        # Mirror ScenePrecision. A Python float promotes differently from a
        # NumPy float64 when combined with a float32 tensor dimension.
        precision = _FLOOR_HEIGHT32 if isinstance(top, np.float32) else 0
        if np.result_type(top, half_cube[2]) == np.float32:
            precision |= _CUBE_HEIGHT32
        if np.result_type(top, half_bin[2]) == np.float32:
            precision |= _BIN_HEIGHT32
        if np.asarray(half_bin).dtype.type is np.float32:
            precision |= _BIN_BOUNDS32
        if precision:
            status = _mixed_reset()(self._handle, params, layout, noise, precision)
        else:
            status = self._lib.vl_panda_reset(self._handle, params, layout, noise)
        self._drive._check(status)
        self._drive._memory = None

    def edit(self, rules, *, bounds=None, pick=None, place=None, action=None, evaluation=None):
        edit = _Edit(*rules)
        if bounds is not None:
            cube, box = bounds
            if cube.shape != (3,) or box.shape != (3,):
                raise ValueError("Invalid cube or bin geometry")
            edit.bounds = c.pointer(_Geometry(cube, box))
            edit.single_bin_bounds = box.dtype.type is np.float32
        if pick is not None:
            edit.pick = _vector(_Vec3, pick)
        if place is not None:
            edit.place = _vector(_Vec3, place)
        if action is not None:
            edit.action = _vector(_Vec4, action)
        if evaluation is not None:
            edit.evaluation = c.pointer(evaluation._state())
        memory = self._drive._memory
        if memory is not None:
            if memory.shape != (7,):
                raise ValueError("Invalid controller state")
            edit.memory = _vector(c.c_double * 7, memory)
        _checked(self._lib.vl_panda_edit(self._handle, edit))

    @property
    def cycle(self):
        return self._lib.vl_panda_cycle(self._handle)

    def observe(self):
        output = _Observation()
        self._lib.vl_panda_observe(self._handle, output)
        return output

    @staticmethod
    def _command(action):
        command = np.ascontiguousarray(action, dtype=np.float64)
        if command.shape != (4,):
            raise ValueError("Expected XYZ and gripper gap in metres")
        return command

    def step(self, action):
        command = self._command(action)
        output = _Observation()
        self._drive._check(
            self._lib.vl_panda_step(self._handle, command.ctypes.data, command.size, output)
        )
        self._drive._memory = None
        return output

    def frame(self, action=None):
        command = None if action is None else self._command(action)
        output = _Frame()
        while True:
            count = self._drive._check(
                self._lib.vl_panda_frame(
                    self._handle,
                    None if command is None else command.ctypes.data,
                    0 if command is None else command.size,
                    output,
                    self._values.ctypes.data,
                    self._values.size,
                    self._pairs.ctypes.data,
                    len(self._pairs),
                )
            )
            if command is not None:
                self._drive._memory = None
            if count <= len(self._pairs):
                break
            # A dense contact patch can exceed the reusable buffer. Re-read
            # the current state without repeating the control transition.
            self._pairs = np.empty((count, 2), dtype=np.int32)
            command = None
        contacts = {
            ":".join(sorted((self._names[a], self._names[b]))) for a, b in self._pairs[:count].tolist()
        }
        return dict(
            **output.observation.record(),
            qpos=self._qpos.tolist(),
            qvel=self._qvel.tolist(),
            ctrl=self._ctrl.tolist(),
            cube=list(output.cube),
            contacts=sorted(contacts),
            action=list(output.observation.action),
        )

    def score(self):
        task = _Task()
        reason = self._lib.vl_panda_score(self._handle, task).decode()
        return task.record(), reason

    def snapshot(self):
        checkpoint, state = _Checkpoint(), np.empty(self._runtime.size)
        _checked(self._lib.vl_panda_snapshot(self._handle, checkpoint, state.ctypes.data, state.size))
        return dict(
            state=state.tolist(),
            cycle=checkpoint.cycle,
            memory=list(checkpoint.memory),
            action=list(checkpoint.action),
            pick=list(checkpoint.pick),
            place=list(checkpoint.place),
            evaluation=checkpoint.evaluation.record(),
        )

    def restore(self, saved):
        state = np.ascontiguousarray(saved["state"], dtype=np.float64)
        if state.shape != (self._runtime.size,):
            raise ValueError("invalid physics state")
        checkpoint = _Checkpoint(
            saved["cycle"],
            _vector(_Vec4, saved["action"]),
            _vector(_Vec3, saved["pick"]),
            _vector(_Vec3, saved["place"]),
            Evaluation(**saved["evaluation"])._state(),
            _vector(c.c_double * 7, saved["memory"]),
        )
        args = self._handle, checkpoint, state.ctypes.data, state.size
        if "control_rates" in saved:
            rates = saved["control_rates"]
            if not isinstance(rates, list) or not 0 < len(rates) <= saved["cycle"]:
                raise ValueError("Invalid rate history")
            spans = (_RateSpan * len(rates))()
            for index, (end, hz) in enumerate(rates):
                if type(end) is not int or not 0 < end <= saved["cycle"] or type(hz) not in (int, float):
                    raise ValueError("Invalid rate history")
                spans[index] = _RateSpan(end, hz)
            _checked(self._lib.vl_panda_restore_rates(*args, spans, len(spans)))
        else:
            _checked(self._lib.vl_panda_restore(*args))
        self._drive._memory = None
