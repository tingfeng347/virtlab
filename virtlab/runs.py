"""Capture, controlled evaluation and rewind. Policies never receive a world or a recorded frame."""

from __future__ import annotations

import platform
from copy import copy, deepcopy
from functools import partial

import mujoco

from . import __version__
from ._experiments import Experiment, robot_record
from ._experiments import can_branch_at as can_branch_at
from ._experiments import stand_result as _stand_result
from .dependencies import model_source
from .physics import expert_action
from .project import OBSERVATIONS
from .storage import digest


def environment():
    return dict(
        virtlab=__version__,
        mujoco=mujoco.__version__,
        machine=platform.machine(),
        system=platform.system(),
        python=platform.python_version(),
    )


def world_config(project, state):
    robot = state["robot"]
    config = dict(state["simulation"])
    config.update({k: state["protocol"][k] for k in ("timeout", "stable_time")})
    # A project written before this criterion existed keeps its original scorer.
    config["release_in_bin"] = state["protocol"].get("release_in_bin", False)
    if robot:
        if robot["kind"] != "panda" or not robot["verified"]:
            raise ValueError("请切换到已匹配的 Panda")
        config["model_path"] = str(model_source(project, robot).path)
    return config


def make_world(project, state, seed=0):
    from .physics import PandaWorld

    config = world_config(project, state)
    return PandaWorld(
        scene=deepcopy(state["scene"]),
        seed=seed,
        model_path=config.pop("model_path", None),
        config=config,
    )


def observe(world, protocol, keys=None, *, debug=False):
    allow = set(protocol["observations"]).intersection(OBSERVATIONS)
    data = world.observe()
    if debug:
        data = {**data, **world.frame()}
        allow = set(data)
    requested = set(keys) if keys is not None else allow
    if requested - allow:
        raise PermissionError("未授权观测 · " + ", ".join(sorted(requested - allow)))
    return {k: deepcopy(data[k]) for k in sorted(requested)}


def controller(definition):
    name = definition["controller"]
    if name == "expert":
        return lambda obs: expert_action(obs, definition["pick_offset"], definition["place_offset"])
    if name == "idle":
        return lambda obs: [*obs["ee"], 0.075]
    if name == "policy":
        from .learning import load_policy

        return load_policy(definition["policy"])
    raise ValueError("缺少控制器内部状态，只能回放或重新开始")


def nearest(frames, at):
    """Binary search even when a physics tick does not evenly divide a control period."""
    from bisect import bisect_left

    i = bisect_left(frames, at, key=lambda f: f["time"])
    if not i:
        return 0
    if i == len(frames) or at - frames[i - 1]["time"] < frames[i]["time"] - at:
        return i - 1
    return i


class Episode:
    _pending_frame = None
    _branch_override = False

    def __init__(
        self,
        project,
        *,
        kind="debug",
        state=None,
        seed=0,
        policy=None,
        action_source="expert",
        place_offset=(0.0, 0.0),
        pick_offset=(0.0, 0.0),
        interval=1.0,
        actor="human",
        source=None,
    ):
        if kind not in ("demo", "debug", "evaluation"):
            raise ValueError(kind)
        state = deepcopy(state or project.state())
        self.project = project
        self._kind = kind
        self.world = make_world(project, state, seed)
        if kind == "evaluation":
            self.world._freeze_evaluation()
        self.frames = []
        self.checkpoints = {}
        self._definition = dict(
            state=state,
            seed=seed,
            env=environment(),
            actor=actor,
            source=deepcopy(source) if kind == "evaluation" else source,
            interval=float(interval),
            controller=action_source,
            place_offset=list(place_offset),
            pick_offset=list(pick_offset),
            task="pick_place",
            scene_sha256=digest(state["scene"]),
        )
        if policy is not None:
            from .learning import load_policy

            # A checkpoint also contains optimizer and RNG state. Only the
            # actual inference policy belongs in the run and its version hash.
            policy = load_policy(policy)
            self._definition.update(
                policy=policy.as_dict(), policy_sha256=policy.sha256, controller="policy"
            )
        self._run = Experiment(
            kind,
            self._definition,
            intervention=action_source == "manual" or any(pick_offset) or any(place_offset),
        )
        self._policy = policy
        if policy is None and self._run.control != "manual":
            self._policy = controller(self._definition)
        self.append()

    @property
    def kind(self):
        return self._kind

    @property
    def definition(self):
        # Expose a detached view of the inputs used by the native evaluation,
        # its controller and the archive. Debug and branch edits remain live.
        return deepcopy(self._definition) if self.kind == "evaluation" else self._definition

    @property
    def duration(self):
        return self._run.clock(self)[0]

    @property
    def next_checkpoint(self):
        return self._run.frame.next_checkpoint

    @property
    def done(self):
        return self._run.clock(self)[1]

    def append(self):
        self._run.sample(self)

    @property
    def policy(self):
        if self.kind == "branch" and not self._branch_override and self._run.control != "manual":
            # A script can save this callable and wrap it with its own policy.
            # Bind the original controller now, keeping the playback cursor live.
            return partial(self._preview, self._policy)
        if self.kind == "evaluation" and self._run.control == "policy":
            # NumPy's read-only flag can be reset by the owner of an array.
            # Keep the inference weights private even when inspected mid-run.
            return controller(self.definition)
        return self._policy

    @policy.setter
    def policy(self, value):
        if self.kind == "evaluation":
            raise PermissionError("正式评测期间不能更换策略")
        self._branch_override = self.kind == "branch"
        self._policy = value

    def _preview(self, controller, observation):
        base = controller(observation) if controller is not None else None
        return self._run.preview(base)

    def _infer(self, index):
        # Apply current permissions to the previous frame, even if its
        # recorded observation set was wider or narrower at capture time.
        frame = self.frames[index]
        data = frame["obs"]
        return self._policy(
            {key: copy(data[key] if key in data else frame[key]) for key in self._run.channels}
        )

    def _snapshot(self):
        return dict(
            time=self.world.time, state=self.world.snapshot(), control=self._definition["controller"]
        )

    def _capture(self, frame, previous):
        current = self._pending_frame or self.world.frame()
        if frame.index != len(self.frames) or current["time"] != frame.time:
            raise ValueError("Frame index or simulation clock changed during capture")
        observed = {k: copy(current[k]) for k in self._run.channels}
        # Prepare everything which may fail before mutating the trace. The
        # driver retains a pending publication if the recorder raises.
        checkpoint = self._snapshot() if frame.checkpoint else None
        current["previous_action"] = current.pop("action", None)
        current["obs"] = observed
        self.frames.append(current)
        self._pending_frame = None
        if previous is not None:
            self.frames[-2].update(action=previous, effective=frame.time)
        if checkpoint is not None:
            self.checkpoints[str(frame.index)] = checkpoint

    def checkpoint(self):
        self._check_recorded()
        i = self._run.frame.index
        self.checkpoints[str(i)] = self._snapshot()
        return i

    def _check_recorded(self):
        if abs(self._run.frame.time - self.world.time) > 1e-8 or self._run.frame.index + 1 != len(
            self.frames
        ):
            raise ValueError("Unrecorded simulation frame. Call append() before saving")

    def step(self, action=None):
        self._run.drive(self, action)

    def finish(self):
        self._run.drive(self, finish=True)
        return self.save()

    def save(self, *, selected=False):
        self._check_recorded()
        self._run.sync(self)
        result = {**self.world.score(), "duration": self._run.frame.time}
        labels = None
        if self.kind == "demo":
            labels = dict(
                outcome="success" if result["success"] else "failure",
                selected=selected,
                segments=self._run.segments(),
                note="",
            )
        return self.project.record(
            self.kind, self._definition, result, self.frames, self.checkpoints, labels=labels
        )

    @classmethod
    def branch(cls, project, rid, at, *, offset=(0.0, 0.0), manual=False):
        parent = project.run(rid)
        if parent["kind"] == "robot":
            raise ValueError("请选择机械臂抓放实验")
        definition = deepcopy(parent["definition"])
        if definition["env"]["mujoco"] != mujoco.__version__:
            raise ValueError("MuJoCo 版本不一致，只能回放或重新开始")
        obj = cls.__new__(cls)
        obj.project = project
        obj._kind = "branch"
        obj._run = Experiment.fork(parent, definition, at, offset, manual)
        index = obj._run.frame.index
        cp = parent["checkpoints"][str(index)]
        obj.world = make_world(project, definition["state"], definition["seed"])
        obj.world.restore(cp["state"])
        if abs(obj.world.time - obj._run.frame.time) > 1e-8:
            raise ValueError("Inconsistent checkpoint and simulation clocks")
        obj._definition = definition
        definition.update(
            parent=rid,
            parent_sha256=parent["digest"],
            at=cp["time"],
            actor="human",
            modification={"offset": list(offset), "manual": manual},
        )
        obj.frames = parent["frames"][:index] + [deepcopy(parent["frames"][index])]
        obj.frames[-1].pop("action", None)
        obj.frames[-1].pop("effective", None)
        obj.checkpoints = {i: c for i, c in parent["checkpoints"].items() if int(i) <= index}
        obj._policy = None if obj._run.control in ("manual", "replay") else controller(definition)
        return obj


def record_robot(project, seconds=4.0, targets=None):
    from .robots import RobotSession

    state = project.state()
    ref = state["robot"]
    if not ref:
        raise ValueError("请先导入机器人")
    session = RobotSession(model_source(project, ref).path, **ref["options"])
    frames, cp = [], {}

    def record(step, checkpoint):
        frame = session.step(step, targets=targets) if step else session.frame()
        if checkpoint:
            cp[str(len(frames))] = dict(
                time=frame["time"], state=session.snapshot(), control=ref["controller"]
            )
        frames.append(frame)
        return frame["time"]

    graded = robot_record(seconds, ref["kind"] == "go2" and ref["verified"], record)
    definition = dict(state=state, env=environment(), targets=targets, task="robot")
    result = {"duration": frames[-1]["time"], "controller": ref["controller"]}
    if graded:
        definition["task"] = "go2-stand-v1"
        result.update(_stand_result(frames))
    return project.record(
        "robot",
        definition,
        result,
        frames,
        cp,
    )


def evaluate(project, policy, seeds, *, state=None, source=None):
    from .learning import load_policy, randomized_scene

    seeds = list(seeds)
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation requires distinct non-negative integer seeds")
    policy = load_policy(policy).as_dict()
    state = deepcopy(state or project.state())
    source = deepcopy(source)
    results = []
    for seed in seeds:
        sample = deepcopy(state)
        sample["scene"] = randomized_scene(state["scene"], int(seed), split="test")
        episode = Episode(
            project, kind="evaluation", policy=policy, state=sample, seed=int(seed), source=source
        )
        rid = episode.finish()
        results.append({"id": rid, "seed": seed, **project.runs(rid)[0]["result"]})
    return results
