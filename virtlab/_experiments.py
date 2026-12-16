"""Synchronous adapters for the native recorder. No callbacks outlive a call."""

from __future__ import annotations

import ctypes as c
import weakref
from functools import lru_cache

import numpy as np

from ._native import library

# Keep these ordinal values aligned with native/experiment.h.
_KINDS = ("debug", "demo", "evaluation", "branch")
_CONTROLS = ("expert", "idle", "policy", "manual", "replay")
_CHANNELS = ("time", "joints", "ee", "grip", "pick", "place")

_ERROR = {
    -1: (ValueError, "Invalid experiment configuration"),
    -2: (ValueError, "Invalid checkpoint interval"),
    -3: (PermissionError, "正式评测期间不能干预"),
    -4: (ValueError, "需要遥操作输入"),
    -5: (ValueError, "Expected a finite [x,y,z,gap] action"),
    -6: (ValueError, "所选时刻之前没有可用的保存点"),
    -7: (ValueError, "保存点不完整，只能回放或重新开始"),
    -8: (ValueError, "保存点后没有可执行的动作，请选择更早的保存点 · Select an earlier checkpoint"),
    -9: (ValueError, "Expected a finite time and XY offset"),
    -10: (ValueError, "Manual branches take live commands instead of a preset offset"),
    -11: (ValueError, "缺少控制器内部状态，只能回放或重新开始"),
    -12: (PermissionError, "Missing or unauthorised observations for this controller"),
    -13: (ValueError, "Expected a strictly increasing simulation clock"),
    -14: (RuntimeError, "Experiment host callback failed"),
    -15: (RuntimeError, "Experiment is already running"),
    -16: (MemoryError, "Cannot allocate the native experiment"),
    -17: (RuntimeError, "Retry the pending frame with append() before issuing another command"),
    -18: (ValueError, "Robot runs require a duration of 0.02 to 60 seconds"),
    -19: (ValueError, "Invalid episode timeout"),
    -20: (RuntimeError, "Simulation clock is not advancing as configured"),
}


def _check(status):
    if status < 0:
        error, message = _ERROR.get(status, (RuntimeError, f"Native experiment error {status}"))
        raise error(message)
    return status


class _Spec(c.Structure):
    _fields_ = [
        ("timeout", c.c_double),
        ("interval", c.c_double),
        ("kind", c.c_int),
        ("control", c.c_int),
        ("observations", c.c_uint),
        ("intervention", c.c_int),
    ]


class _Settings(c.Structure):
    _fields_ = [("timeout", c.c_double), ("interval", c.c_double), ("observations", c.c_uint)]


class _Frame(c.Structure):
    _fields_ = [
        ("index", c.c_int64),
        ("time", c.c_double),
        ("duration", c.c_double),
        ("next_checkpoint", c.c_double),
        ("done", c.c_int),
        ("checkpoint", c.c_int),
        ("control", c.c_int),
        ("observations", c.c_uint),
    ]


class _Checkpoint(c.Structure):
    _fields_ = [
        ("index", c.c_int64),
        ("time", c.c_double),
        ("frame_time", c.c_double),
        ("complete", c.c_int),
    ]


class _Offset(c.Structure):
    _fields_ = [("at", c.c_double), ("x", c.c_double), ("y", c.c_double)]


class _Action(c.Structure):
    _fields_ = [("values", c.c_double * 4)]


class _Branch(c.Structure):
    _fields_ = [
        ("at", c.c_double),
        ("x", c.c_double),
        ("y", c.c_double),
        ("recorded_until", c.c_double),
        ("manual", c.c_int),
        ("frame_count", c.c_int64),
        ("checkpoints", c.POINTER(_Checkpoint)),
        ("checkpoint_count", c.c_size_t),
        ("history", c.POINTER(_Offset)),
        ("history_count", c.c_size_t),
        ("replay", c.POINTER(_Action)),
        ("replay_count", c.c_size_t),
    ]


class _StandPose(c.Structure):
    _fields_ = [
        ("time", c.c_double),
        ("height", c.c_double),
        ("quaternion_w", c.c_double),
        ("feet", c.c_uint),
    ]


class _StandReport(c.Structure):
    _fields_ = [
        ("end_height", c.c_double),
        ("height_span", c.c_double),
        ("support", c.c_uint),
        ("success", c.c_int),
    ]


_RolloutStep = c.CFUNCTYPE(c.c_int, c.py_object, c.POINTER(c.c_double))
_RobotFrame = c.CFUNCTYPE(c.c_int, c.py_object, c.c_double, c.c_int, c.POINTER(c.c_double))
_Policy = c.CFUNCTYPE(c.c_int, c.py_object, c.c_int64, c.POINTER(_Action))
_Advance = c.CFUNCTYPE(c.c_int, c.py_object, c.POINTER(_Action), c.POINTER(c.c_double))
_Sample = c.CFUNCTYPE(c.c_int, c.py_object, c.POINTER(_Frame), c.POINTER(_Action))


class _Callbacks(c.Structure):
    _fields_ = [("policy", _Policy), ("advance", _Advance), ("sample", _Sample)]


def _command(values):
    try:
        values = np.asarray(values, dtype=float)
        if values.shape == (4,):
            return _Action(tuple(values))
    except (ValueError, TypeError, OverflowError):
        pass
    _check(-5)


class _Context:
    """Per-call error transport. ctypes must never discard a callback exception."""

    def __init__(self, owner):
        self.owner = owner
        self.error = None
        self.settings = None

    def check(self, status):
        if self.error is not None:
            error, self.error = self.error, None
            raise error
        _check(status)


def _guard(callback):
    def call(ctx, *args):
        try:
            callback(ctx, *args)
            return 0
        except BaseException as exc:
            ctx.error = exc
            return 1

    return call


@_Policy
@_guard
def _policy(ctx, index, out):
    episode = ctx.owner
    out[0] = _command(episode._infer(index))
    if ctx.settings is not None:
        # A custom policy can edit the definition while finish() is running.
        # C++ validates the complete edit before it lets physics advance.
        key = _settings_key(episode._definition)
        if key != ctx.key:
            ctx.settings.timeout, ctx.settings.interval, names = key
            ctx.settings.observations = _mask(names)
            ctx.key = key
            episode._run._applied = None


@_Advance
@_guard
def _advance(ctx, action, time):
    episode = ctx.owner
    episode._pending_frame = episode.world.step_frame(action.contents.values[:])
    time[0] = episode._pending_frame["time"]


@_Sample
@_guard
def _sample(ctx, state, previous):
    episode = ctx.owner
    # Copy while the native frame is borrowed, including on the final callback.
    frame = _Frame.from_buffer_copy(state.contents)
    if frame.observations != episode._run.frame.observations:
        episode._run.channels = _channels(frame.observations)
    episode._capture(frame, previous.contents.values[:] if previous else None)
    episode._run.frame = frame
    if ctx.settings is not None:
        episode._run._applied = ctx.key


_CALLBACKS = _Callbacks(_policy, _advance, _sample)


@lru_cache(maxsize=1)
def _api():
    lib = library()
    handle = c.c_void_p
    lib.vl_experiment_open.argtypes = [
        c.POINTER(_Spec),
        c.POINTER(_Branch),
        c.POINTER(handle),
        c.POINTER(_Frame),
    ]
    lib.vl_experiment_close.argtypes = [handle]
    lib.vl_experiment_close.restype = None
    lib.vl_experiment_can_fork.argtypes = [
        c.c_double,
        c.c_double,
        c.c_double,
        c.c_int,
        c.c_int,
    ]
    lib.vl_experiment_checkpoint.argtypes = [
        c.POINTER(_Checkpoint),
        c.c_size_t,
        c.c_int64,
        c.POINTER(c.c_double),
        c.POINTER(_Checkpoint),
    ]
    host = [handle, c.POINTER(_Callbacks), c.py_object]
    lib.vl_experiment_sample.argtypes = [*host, c.c_double]
    lib.vl_experiment_update.argtypes = [handle, c.POINTER(_Settings), c.POINTER(_Frame)]
    lib.vl_experiment_drive.argtypes = [*host, c.POINTER(_Action), c.c_int]
    lib.vl_experiment_drive_live.argtypes = [*lib.vl_experiment_drive.argtypes, c.POINTER(_Settings)]
    lib.vl_experiment_preview.argtypes = [handle, c.POINTER(_Action), c.POINTER(_Action)]
    lib.vl_experiment_segments.argtypes = [handle, c.POINTER(c.c_double), c.c_size_t]
    lib.vl_experiment_robot.argtypes = [c.c_double, c.c_int, _RobotFrame, c.py_object]
    lib.vl_experiment_stand.argtypes = [c.POINTER(_StandPose), c.c_size_t, c.POINTER(_StandReport)]
    lib.vl_experiment_limit.argtypes = [c.c_double, c.c_double]
    lib.vl_experiment_limit.restype = c.c_int64
    lib.vl_experiment_rollout.argtypes = [
        c.c_double,
        c.c_double,
        c.c_int64,
        _RolloutStep,
        c.py_object,
    ]
    lib.vl_experiment_rollout.restype = c.c_int64
    return lib


def _checkpoints(run):
    frames, points = run["frames"], run["checkpoints"]
    result = (_Checkpoint * len(points))()
    for n, (key, cp) in enumerate(points.items()):
        i = int(key)
        if not 0 <= i < len(frames) or str(i) != key:
            _check(-7)
        result[n] = _Checkpoint(
            i, cp["time"], frames[i]["time"], bool(cp.get("state") and cp.get("control"))
        )
    return result


def branch_checkpoint(run, at=None):
    """Query the native seek rule, or the earliest usable checkpoint without a cursor."""
    points = _checkpoints(run)
    out = _Checkpoint()
    cursor = None if at is None else c.c_double(at)
    status = _api().vl_experiment_checkpoint(points, len(points), len(run["frames"]), cursor, out)
    if status == -6:
        return None
    _check(status)
    return out.time


def can_branch_at(run, time, *, manual):
    """Only live takeover can extend a short manual recording."""
    d = run["definition"]
    frames = run.get("frames")
    if "controller" not in d:
        # A custom recording may lack a controller descriptor. Only offer
        # live input when a native seek can verify the checkpoint itself.
        if not manual or not frames or not run.get("checkpoints"):
            return False
        try:
            if branch_checkpoint(run, time) is None:
                return False
        except (KeyError, TypeError, ValueError, OverflowError):
            return False
    return bool(
        _api().vl_experiment_can_fork(
            time,
            d["state"]["protocol"]["timeout"],
            frames[-1]["time"] if frames else d.get("recorded_until", 0.0),
            d.get("controller") == "manual",
            manual,
        )
    )


def _mask(names):
    allowed = set(names)
    mask = sum(1 << i for i, name in enumerate(_CHANNELS) if name in allowed)
    if allowed.difference(_CHANNELS):
        mask |= 1 << len(_CHANNELS)
    return mask


def _settings_key(definition):
    protocol = definition["state"]["protocol"]
    return protocol["timeout"], definition["interval"], tuple(protocol["observations"])


def _spec(kind, definition, intervention):
    protocol = definition["state"]["protocol"]
    # Unknown controllers stay unknown (-1). The driver can only replace one
    # with live control after checking the selected checkpoint and deadline.
    control = definition.get("controller")
    return _Spec(
        protocol["timeout"],
        definition["interval"],
        _KINDS.index(kind),
        _CONTROLS.index(control) if control in _CONTROLS else -1,
        _mask(protocol["observations"]),
        intervention,
    )


def _channels(mask):
    return tuple(sorted(name for i, name in enumerate(_CHANNELS) if mask & (1 << i)))


class Experiment:
    """Own one native driver. Runtime state and frame deadlines come from C++."""

    _choosing_action = False

    def __init__(self, kind, definition, *, intervention=False, branch=None):
        handle = c.c_void_p()
        self.frame = _Frame()
        api = _api()
        status = api.vl_experiment_open(
            _spec(kind, definition, intervention),
            branch,
            c.byref(handle),
            self.frame,
        )
        if status == -12:
            unknown = set(definition["state"]["protocol"]["observations"]).difference(_CHANNELS)
            if unknown:
                raise PermissionError(f"Unauthorised observations: {sorted(unknown)}")
            raise PermissionError(
                f"Missing authorised observations: {list(_channels(self.frame.observations))}"
            )
        _check(status)
        self._handle = handle
        weakref.finalize(self, api.vl_experiment_close, handle)
        self.control = _CONTROLS[self.frame.control]
        self.channels = _channels(self.frame.observations)
        self._applied = _settings_key(definition)

    def clock(self, episode):
        """Inspect a pending deadline without submitting edits inside a policy callback."""
        frame = self.frame
        if episode.kind == "evaluation" or self.control == "replay":
            return frame.duration, bool(frame.done)
        timeout = episode._definition["state"]["protocol"]["timeout"]
        if timeout == frame.duration:
            return frame.duration, bool(frame.done)
        # The stateless fork predicate uses the same end tolerance as stepping.
        # The driver validates the whole edit before the next physical step.
        running = _api().vl_experiment_can_fork(frame.time, timeout, 0.0, False, False)
        return timeout, not running

    def sync(self, episode):
        if self._choosing_action:
            _check(-15)
        if episode.kind == "evaluation":
            return
        key = _settings_key(episode._definition)
        if key != self._applied:
            timeout, interval, names = key
            settings = _Settings(timeout, interval, _mask(names))
            _check(_api().vl_experiment_update(self._handle, settings, self.frame))
            self.channels = _channels(self.frame.observations)
            self._applied = key

    def preview(self, base):
        output = _Action()
        command = _command(base) if base is not None else None
        _check(_api().vl_experiment_preview(self._handle, command, output))
        return output.values[:]

    def sample(self, episode):
        if episode._pending_frame is None:
            self.sync(episode)
        ctx = _Context(episode)
        ctx.check(_api().vl_experiment_sample(self._handle, _CALLBACKS, ctx, episode.world.time))

    def drive(self, episode, action=None, *, finish=False):
        self.sync(episode)
        ctx = _Context(episode)
        if episode._branch_override and action is None:
            return self._drive_branch_policy(episode, ctx, finish)
        manual = _command(action) if action is not None else None
        args = self._handle, _CALLBACKS, ctx, manual, finish
        if episode.kind == "evaluation" or manual is not None or self.control in ("manual", "replay"):
            ctx.check(_api().vl_experiment_drive(*args))
            return
        ctx.key = self._applied
        ctx.settings = _Settings(ctx.key[0], ctx.key[1], self.frame.observations)
        ctx.check(_api().vl_experiment_drive_live(*args, ctx.settings))
        if self._applied is None:
            self.sync(episode)

    def _drive_branch_policy(self, episode, ctx, finish):
        # A replacement policy supplies the final command. It may call the
        # original preview (including replay and offsets) before each step.
        # Sending that command as external input avoids applying shifts twice.
        if episode._pending_frame is not None:
            _check(-17)
        while not self.frame.done:
            if episode._policy is None:
                _check(-4)
            self._choosing_action = True
            try:
                command = _command(episode._infer(self.frame.index))
            finally:
                self._choosing_action = False
            self.sync(episode)
            ctx.check(_api().vl_experiment_drive(self._handle, _CALLBACKS, ctx, command, False))
            if not finish:
                break

    def segments(self):
        ends = (c.c_double * 4)()
        count = _check(_api().vl_experiment_segments(self._handle, ends, len(ends)))
        names = ("接近", "抓取", "移动", "放置")
        return [dict(label=names[i], start=ends[i - 1] if i else 0.0, end=ends[i]) for i in range(count)]

    @classmethod
    def fork(cls, parent, definition, at, offset, manual):
        if len(offset) != 2:
            _check(-9)
        frames = parent["frames"]
        checkpoints = _checkpoints(parent)
        # Read legacy post_offset once. Preserve the original JSON number types
        # when serializing history, including integer zero in pre-existing runs.
        history = list(definition.get("offset_history", []))
        if not history and any(definition.get("post_offset", [])):
            history.append([definition.get("at", 0.0), definition["post_offset"]])
        changes = (_Offset * len(history))(*(_Offset(t, x, y) for t, (x, y) in history))
        replay = None
        if definition.get("controller") == "manual" and not manual:
            replay = (_Action * (len(frames) - 1))()
            for i in range(len(replay)):
                try:
                    replay[i] = _command(frames[i].get("action"))
                except ValueError:
                    # Only the native driver knows which prefix can be skipped.
                    replay[i] = _Action((float("nan"), 0, 0, 0))
        branch = _Branch(
            at,
            *offset,
            frames[-1]["time"],
            manual,
            len(frames),
            checkpoints,
            len(checkpoints),
            changes,
            len(history),
            replay,
            len(replay) if replay is not None else 0,
        )
        run = cls("branch", definition, branch=branch)
        definition.pop("post_offset", None)
        if run.control == "manual":
            definition["controller"] = "manual"
            definition.pop("recorded_until", None)
            definition.pop("offset_history", None)
        else:
            if run.control == "replay":
                definition["recorded_until"] = run.frame.duration
                history = []
            if any(offset):
                history.append([run.frame.time, list(offset)])
            if history:
                definition["offset_history"] = history
        return run


@_RobotFrame
@_guard
def _robot_frame(ctx, step, checkpoint, time):
    time[0] = ctx.owner(step, checkpoint)


def robot_record(seconds, verified_go2, record):
    ctx = _Context(record)
    status = _api().vl_experiment_robot(seconds, verified_go2, _robot_frame, ctx)
    ctx.check(status)
    return bool(status)


def stand_result(frames):
    """Project the recorded pose and foot names onto the native hold test."""
    from .robots._control import LEGS

    poses = (_StandPose * len(frames))()
    for i, frame in enumerate(frames):
        support = sum(1 << k for k, name in enumerate(LEGS) if name in frame["feet"])
        poses[i] = _StandPose(frame["time"], frame["height"], frame["qpos"][3], support)
    result = _StandReport()
    _check(_api().vl_experiment_stand(poses, len(poses), result))
    return dict(
        success=bool(result.success),
        reason="standing" if result.success else "not_standing",
        support=sorted(leg for i, leg in enumerate(LEGS) if result.support & (1 << i)),
        end_height=result.end_height,
        height_span=result.height_span,
    )


@_RolloutStep
@_guard
def _rollout_step(ctx, time):
    time[0] = ctx.owner()


def rollout_limit(timeout, frequency):
    return _check(_api().vl_experiment_limit(timeout, frequency))


def rollout(start, timeout, limit, advance):
    ctx = _Context(advance)
    steps = _api().vl_experiment_rollout(start, timeout, limit, _rollout_step, ctx)
    ctx.check(steps)
    return steps
