"""Capture, controlled evaluation and rewind. Policies never receive a world or a recorded frame."""

from __future__ import annotations

import platform
from copy import deepcopy

import mujoco

from . import __version__
from ._experiments import Experiment
from ._experiments import can_branch_at as can_branch_at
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
        self.kind = kind
        self.world = make_world(project, state, seed)
        self.frames = []
        self.checkpoints = {}
        self.definition = dict(
            state=state,
            seed=seed,
            env=environment(),
            actor=actor,
            source=source,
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
            self.definition.update(
                policy=policy.as_dict(), policy_sha256=policy.sha256, controller="policy"
            )
        self._run = Experiment(
            kind,
            self.definition,
            intervention=action_source == "manual" or any(pick_offset) or any(place_offset),
        )
        self.policy = policy
        if self.policy is None and self._run.control != "manual":
            self.policy = controller(self.definition)
        self.append()

    @property
    def duration(self):
        return self._run.frame.duration

    @property
    def next_checkpoint(self):
        return self._run.frame.next_checkpoint

    @property
    def done(self):
        return bool(self._run.frame.done)

    def append(self):
        self._run.sample(self)

    @property
    def policy(self):
        if self.kind == "branch" and self._run.control != "manual":
            return self._preview
        return self._policy

    @policy.setter
    def policy(self, value):
        self._policy = value

    def _preview(self, observation):
        base = self._policy(observation) if self._policy is not None else None
        return self._run.preview(base)

    def _infer(self, index):
        # Only the frozen authorization set reaches the controller, even
        # when a branch came from a legacy archive with extra fields.
        data = self.frames[index]["obs"]
        return self._policy({key: deepcopy(data[key]) for key in self._run.channels})

    def _snapshot(self):
        return dict(
            time=self.world.time, state=self.world.snapshot(), control=self.definition["controller"]
        )

    def _capture(self, frame, previous):
        current = self.world.frame()
        if frame.index != len(self.frames) or current["time"] != frame.time:
            raise ValueError("Frame index or simulation clock changed during capture")
        current["previous_action"] = current.pop("action", None)
        current["obs"] = {k: deepcopy(current[k]) for k in self._run.channels}
        # Prepare everything which may fail before mutating the trace. The
        # driver retains a pending publication if the recorder raises.
        checkpoint = self._snapshot() if frame.checkpoint else None
        self.frames.append(current)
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
            self.kind, self.definition, result, self.frames, self.checkpoints, labels=labels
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
        obj.kind = "branch"
        obj._run = Experiment.fork(parent, definition, at, offset, manual)
        index = obj._run.frame.index
        cp = parent["checkpoints"][str(index)]
        obj.world = make_world(project, definition["state"], definition["seed"])
        obj.world.restore(cp["state"])
        if abs(obj.world.time - obj._run.frame.time) > 1e-8:
            raise ValueError("Inconsistent checkpoint and simulation clocks")
        obj.definition = definition
        obj.definition.update(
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
        obj.policy = None if obj._run.control in ("manual", "replay") else controller(obj.definition)
        return obj


def _stand_result(frames):
    """Apply the model check's four-leg hold criteria to the end of this actual run."""
    last = frames[-1]["time"]
    window = [f for f in frames if f["time"] >= last - 0.5 - 1e-8]
    height = [f["height"] for f in window]
    support = set.intersection(*(set(f["feet"]) for f in window))
    passed = (
        min(height) > max(0.26, frames[0]["height"] + 0.10)
        and max(height) - min(height) < 0.01
        and all(abs(f["qpos"][3]) > 0.97 for f in window)
        and len(support) == 4
    )
    return {
        "success": passed,
        "reason": "standing" if passed else "not_standing",
        "support": sorted(support),
        "end_height": height[-1],
        "height_span": max(height) - min(height),
    }


def record_robot(project, seconds=4.0, targets=None):
    from .robots import RobotSession

    state = project.state()
    ref = state["robot"]
    if not ref:
        raise ValueError("请先导入机器人")
    session = RobotSession(model_source(project, ref).path, **ref["options"])
    if not 0.02 <= seconds <= 60:
        raise ValueError("Robot runs require a duration of 0.02 to 60 seconds")
    frames = [session.frame()]
    cp = {}
    for i in range(round(seconds * 50)):
        if i % 50 == 0:
            cp[str(i)] = {
                "time": frames[-1]["time"],
                "state": session.snapshot(),
                "control": ref["controller"],
            }
        session.step(0.02, targets=targets)
        frames.append(session.frame())
    definition = dict(state=state, env=environment(), targets=targets, task="robot")
    result = {"duration": frames[-1]["time"], "controller": ref["controller"]}
    if ref["kind"] == "go2" and ref["verified"] and frames[-1]["time"] >= 2.5 - 1e-8:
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
