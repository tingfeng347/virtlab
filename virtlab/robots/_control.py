"""C ABI marshalling for the imported-robot runtime and named controllers."""

from __future__ import annotations

import ctypes as c
import weakref
from collections.abc import Mapping
from functools import lru_cache
from threading import RLock

import mujoco as mj
import numpy as np

from virtlab.physics.native import _load

LEGS = ("FR", "FL", "RR", "RL")
FINGERS = ("finger_joint1", "finger_joint2")
_CHANNELS = 12


class _Targets(c.Structure):
    _fields_ = [("mask", c.c_uint32), ("value", c.c_double * _CHANNELS)]


class _Binding(c.Structure):
    _fields_ = [
        ("name", c.c_char_p),
        ("actuator", c.c_int),
        ("lower", c.c_double),
        ("upper", c.c_double),
    ]


class _Controls(c.Structure):
    _fields_ = [
        ("name", c.c_char_p),
        ("count", c.c_int),
        ("input_per_metre", c.c_double),
        ("channel", _Binding * _CHANNELS),
    ]


class _Trial(c.Structure):
    _fields_ = [
        ("attempted", c.c_int),
        ("passed", c.c_int),
        ("duration", c.c_double),
        ("start_height", c.c_double),
        ("end_height", c.c_double),
        ("height_span", c.c_double),
        ("support", c.c_uint32),
        ("closed", c.c_double),
        ("opened", c.c_double),
        ("hand_displacement", c.c_double),
        ("input_per_metre", c.c_double),
    ]

    def as_dict(self, kind):
        if not self.attempted:
            return {}
        result = {"passed": bool(self.passed), "duration": self.duration}
        if kind == "go2":
            result.update(
                start_height=self.start_height,
                end_height=self.end_height,
                height_span=self.height_span,
                support=_feet(self.support),
            )
        else:
            result.update(
                closed=self.closed,
                opened=self.opened,
                hand_displacement=self.hand_displacement,
                input_per_metre=self.input_per_metre,
            )
        return result


class _Inspection(c.Structure):
    _fields_ = [
        ("kind", c.c_char_p),
        ("warning", c.c_char_p),
        ("failure", c.c_char_p),
        ("visible", c.c_int),
        ("contact", c.c_int),
        ("state_size", c.c_int),
        ("controls", _Controls),
        ("trial", _Trial),
    ]


class _Checkpoint(c.Structure):
    _fields_ = [("cycle", c.c_int64), ("elapsed", c.c_double), ("targets", _Targets)]


class _Observation(c.Structure):
    _fields_ = [
        ("time", c.c_double),
        ("contacts", c.c_int),
        ("feet", c.c_uint32),
        ("height", c.c_double),
        ("gripper", c.c_double),
        ("hand", c.c_double * 3),
        ("targets", _Targets),
    ]


class _JointEdit(c.Structure):
    _fields_ = [("joint", c.c_int), ("position", c.c_double)]


def _feet(mask):
    return sorted(name for i, name in enumerate(LEGS) if mask & (1 << i))


def _check(error, _func, _args):
    if error:
        raise ValueError(error.decode("utf-8", errors="replace"))


@lru_cache(maxsize=1)
def _api():
    runtime, backend, functions = _load()
    ptr, integer, size = c.c_void_p, c.c_int, c.c_size_t
    runtime.vl_robot_abi.argtypes = [size] * 5
    runtime.vl_robot_abi.restype = integer
    if not runtime.vl_robot_abi(
        *map(c.sizeof, (_Inspection, _Checkpoint, _Observation, _Targets, _JointEdit))
    ):
        raise RuntimeError("Robot ABI changed. Rebuild with python scripts/build_native.py")
    runtime.vl_robot_destroy.argtypes = [ptr]
    runtime.vl_robot_destroy.restype = None
    for name, args in {
        "create": [ptr, ptr, ptr, integer, integer, c.POINTER(_Inspection), c.POINTER(ptr)],
        "reset": [ptr],
        "step": [ptr, c.c_double, c.POINTER(_Targets)],
        "pose": [ptr, c.POINTER(_JointEdit), size],
        "observe": [ptr, c.POINTER(_Observation), ptr, size],
        "capture": [ptr, c.POINTER(_Checkpoint), ptr, size],
        "restore": [ptr, c.POINTER(_Checkpoint), ptr, size],
        "replay": [ptr, c.c_double, ptr, size, ptr, size, ptr, size],
        "reset_controller": [ptr, ptr],
        "get_targets": [ptr, c.POINTER(_Targets)],
        "targets": [ptr, c.POINTER(_Targets), integer],
        "command": [ptr, ptr, ptr, size],
    }.items():
        method = getattr(runtime, "vl_robot_" + name)
        method.argtypes = args
        method.restype = c.c_char_p
        method.errcheck = _check
    return runtime, backend, functions


def _vector(value, error):
    result = np.require(value, dtype=np.float64, requirements=["C", "A"])
    if result.ndim != 1:
        raise ValueError(error)
    return result


class NativeRobot:
    """Keep borrowed mjModel and mjData alive until the native session is gone."""

    def __init__(self, model, data, options):
        if data.model._address != model._address:
            raise ValueError("Model and data belong to different worlds")
        self.api, self.backend, functions = _api()
        self.model, self.data = model, data
        self.handle = c.c_void_p()
        self.info = _Inspection()
        self.lock = RLock()
        # Only callers using Controller.targets need a live Python dictionary.
        # Track the last submission to avoid re-encoding unchanged targets.
        self._target_view: tuple[dict, dict] | None = None
        self.api.vl_robot_create(
            c.byref(functions),
            model._address,
            data._address,
            options["collisions"],
            options["limits"],
            self.info,
            self.handle,
        )
        weakref.finalize(self, self.api.vl_robot_destroy, self.handle)
        bindings = self.info.controls
        self.channels = {bindings.channel[i].name.decode(): i for i in range(bindings.count)}
        self.kind = self.info.kind.decode()
        self._lengths = dict(
            qpos=model.nq, qvel=model.nv, ctrl=model.nu, sensors=model.nsensordata, forces=model.nu
        )

    def encode(self, overrides):
        if not isinstance(overrides, Mapping):
            raise TypeError("Expected a dictionary of named joint targets")
        targets = _Targets()
        for name, value in overrides.items():
            if not self.channels:
                raise ValueError("No verified position controller for this model")
            if name not in self.channels:
                raise ValueError(f"Unknown action {name!r}")
            index = self.channels[name]
            targets.mask |= 1 << index
            targets.value[index] = float(value)
        return targets

    def decode(self, targets):
        return {name: targets.value[i] for name, i in self.channels.items() if targets.mask & (1 << i)}

    def target_dict(self):
        if self._target_view is None:
            values = _Targets()
            self.api.vl_robot_get_targets(self.handle, values)
            current = self.decode(values)
            self._target_view = current, current.copy()
        return self._target_view[0]

    def set_targets(self, overrides):
        # Freeze the exact input before ctypes releases the GIL. Only bind a
        # replacement after the native controller accepts the entire edit.
        submitted = dict(overrides) if isinstance(overrides, dict) else overrides
        self.api.vl_robot_targets(self.handle, self.encode(submitted), True)
        self._target_view = (overrides, submitted) if isinstance(overrides, dict) else None

    def sync_targets(self):
        if self._target_view is not None:
            current, submitted = self._target_view
            if current != submitted:
                self.set_targets(current)

    def reset(self, *, controller_data=None):
        if controller_data is None:
            self.api.vl_robot_reset(self.handle)
        else:
            self.api.vl_robot_reset_controller(self.handle, controller_data._address)
        self._target_view = None

    def step(self, seconds, targets):
        if targets is None:
            self.sync_targets()
        self.api.vl_robot_step(
            self.handle, float(seconds), None if targets is None else self.encode(targets)
        )
        if targets is not None:
            self._target_view = None

    def pose(self, edits):
        self.sync_targets()
        values = (_JointEdit * len(edits))(*edits)
        self.api.vl_robot_pose(self.handle, values, len(edits))

    def observe(self):
        self.sync_targets()
        out = _Observation()
        values = np.empty(sum(self._lengths.values()))
        self.api.vl_robot_observe(self.handle, out, values.ctypes.data, values.size)
        result = {
            "time": out.time,
            "contacts": out.contacts,
            "targets": self.decode(out.targets),
        }
        start = 0
        for name, count in self._lengths.items():
            result[name] = values[start : start + count].tolist()
            start += count
        if self.kind == "go2":
            result["feet"] = _feet(out.feet)
            if self.model.njnt and self.model.jnt_type[0] == mj.mjtJoint.mjJNT_FREE:
                result["height"] = out.height
        elif self.kind == "panda" and self.channels:
            result.update(gripper=out.gripper, hand=list(out.hand))
        return result

    def capture(self):
        self.sync_targets()
        checkpoint = _Checkpoint()
        state = np.empty(self.info.state_size)
        self.api.vl_robot_capture(self.handle, checkpoint, state.ctypes.data, state.size)
        return {
            "cycle": checkpoint.cycle,
            "elapsed": checkpoint.elapsed,
            "state": state.tolist(),
            "targets": self.decode(checkpoint.targets),
        }

    def restore(self, snapshot):
        cycle = snapshot["cycle"]
        if type(cycle) is not int or not -(1 << 63) <= cycle < (1 << 63):
            raise ValueError("Inconsistent checkpoint time")
        checkpoint = _Checkpoint(cycle, float(snapshot["elapsed"]), self.encode(snapshot["targets"]))
        state = _vector(snapshot["state"], "Invalid integration state")
        self.api.vl_robot_restore(self.handle, checkpoint, state.ctypes.data, state.size)
        self._target_view = None

    def replay(self, frame):
        self.sync_targets()
        fields = [_vector(frame[k], f"Invalid replay field {k}") for k in ("qpos", "qvel", "ctrl")]
        self.api.vl_robot_replay(
            self.handle,
            float(frame["time"]),
            *(x for field in fields for x in (field.ctypes.data, field.size)),
        )


class Controller:
    """The public inspection view delegates all control decisions to its session."""

    def __init__(self, native: NativeRobot):
        self._native = native
        self.kind = native.kind
        self.m = native.model
        spec = native.info.controls
        self.name = spec.name.decode()
        self.scale = spec.input_per_metre
        self.mapping = {name: spec.channel[i].actuator for name, i in native.channels.items()}
        self.ranges = {
            name: (spec.channel[i].lower, spec.channel[i].upper) for name, i in native.channels.items()
        }

        # Preserve address metadata for inspector and external controller users.
        names = tuple(native.channels)
        joints = names[:-1] + FINGERS if self.kind == "panda" else names
        ids = [self.m.joint(name).id for name in joints]
        self.inputs = np.array(list(self.mapping.values()), dtype=int)
        self.positions = self.m.jnt_qposadr[ids]
        self.velocities = self.m.jnt_dofadr[ids]
        self.limits = self.m.actuator_ctrlrange[self.inputs]

    @property
    def targets(self):
        """Live overrides validated when next read or applied by the native session."""
        runtime = self._native
        with runtime.lock:
            return runtime.target_dict()

    @targets.setter
    def targets(self, overrides):
        runtime = self._native
        with runtime.lock:
            runtime.set_targets(overrides)

    def validate(self, overrides):
        runtime = self._native
        values = runtime.encode(overrides)
        with runtime.lock:
            runtime.api.vl_robot_targets(runtime.handle, values, False)
        return runtime.decode(values)

    def reset(self, data):
        runtime = self._native
        if data.model._address != self.m._address:
            raise ValueError("Model and data belong to different worlds")
        with runtime.lock:
            runtime.reset(controller_data=data)

    def command(self, data):
        runtime = self._native
        if data.model._address != self.m._address:
            raise ValueError("Model and data belong to different worlds")
        out = np.empty(self.m.nu)
        with runtime.lock:
            runtime.sync_targets()
            runtime.api.vl_robot_command(runtime.handle, data._address, out.ctypes.data, out.size)
        return out
