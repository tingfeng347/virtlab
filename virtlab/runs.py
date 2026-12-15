"""Capture, controlled evaluation and rewind. Policies never receive a world or a recorded frame."""

from __future__ import annotations

import platform
from copy import deepcopy

import mujoco
import numpy as np

from . import __version__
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


def can_branch_at(run, time, *, manual):
    """A manual takeover can extend an early recording. Replay needs a recorded next action."""
    d = run["definition"]
    limit = d["state"]["protocol"]["timeout"]
    if not manual and d["controller"] == "manual":
        limit = run["frames"][-1]["time"]
    return time < limit - 1e-7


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
        if kind == "evaluation" and (action_source == "manual" or any(pick_offset) or any(place_offset)):
            raise PermissionError("正式评测期间不能干预")
        if not np.isfinite(interval) or interval < 0:
            raise ValueError("Invalid checkpoint interval")
        if self.definition["controller"] != "manual":
            from .learning.episodes import observations

            required = ("ee",) if self.definition["controller"] == "idle" else ("time", "pick", "place")
            observations(state["protocol"], required)
        self.policy = policy
        if self.policy is None and self.definition["controller"] != "manual":
            self.policy = controller(self.definition)
        self.next_checkpoint = 0.0
        self.append()

    @property
    def duration(self):
        return self.definition.get("recorded_until", self.definition["state"]["protocol"]["timeout"])

    @property
    def done(self):
        return self.world.time >= self.duration - 1e-7

    def append(self):
        current = self.world.frame()
        current["previous_action"] = current.pop("action", None)
        current["obs"] = observe(self.world, self.definition["state"]["protocol"])
        self.frames.append(current)
        interval = self.definition["interval"]
        if interval > 0 and current["time"] >= self.next_checkpoint - 1e-8:
            self.checkpoint()
            self.next_checkpoint += interval

    def checkpoint(self):
        i = len(self.frames) - 1
        self.checkpoints[str(i)] = dict(
            time=self.world.time, state=self.world.snapshot(), control=self.definition["controller"]
        )
        return i

    def step(self, action=None):
        if self.done:
            return
        frame = self.frames[-1]
        if action is None:
            if self.policy is None:
                raise ValueError("需要遥操作输入")
            action = self.policy(deepcopy(frame["obs"]))
        elif self.kind == "evaluation":
            raise PermissionError("正式评测期间不能干预")
        command = np.asarray(action, dtype=float)
        if command.shape != (4,) or not np.isfinite(command).all():
            raise ValueError("Expected a finite [x,y,z,gap] action")
        self.world.step(command.tolist())
        frame.update(action=command.tolist(), effective=self.world.time)
        self.append()

    def finish(self):
        while not self.done:
            self.step()
        return self.save()

    def save(self, *, selected=False):
        result = {**self.world.score(), "duration": float(self.world.time)}
        labels = None
        if self.kind == "demo":
            ends = [0.0, 2.4, 3.8, 6.5, result["duration"]]
            segments = (
                [
                    dict(label=name, start=a, end=min(b, result["duration"]))
                    for a, b, name in zip(ends, ends[1:], ("接近", "抓取", "移动", "放置"))
                    if a < result["duration"] and b > a
                ]
                if self.definition["controller"] == "expert"
                else []
            )
            labels = dict(
                outcome="success" if result["success"] else "failure",
                selected=selected,
                segments=segments,
                note="",
            )
        return self.project.record(
            self.kind, self.definition, result, self.frames, self.checkpoints, labels=labels
        )

    @classmethod
    def branch(cls, project, rid, at, *, offset=(0.0, 0.0), manual=False):
        if len(offset) != 2 or not np.isfinite([at, *offset]).all():
            raise ValueError("Expected a finite time and XY offset")
        if manual and any(offset):
            raise ValueError("Manual branches take live commands instead of a preset offset")
        parent = project.run(rid)
        if parent["kind"] == "robot":
            raise ValueError("请选择机械臂抓放实验")
        definition = parent["definition"]
        if definition["env"]["mujoco"] != mujoco.__version__:
            raise ValueError("MuJoCo 版本不一致，只能回放或重新开始")
        choices = [int(i) for i, c in parent["checkpoints"].items() if c["time"] <= at + 1e-6]
        if not choices:
            raise ValueError("所选时刻之前没有可用的保存点")
        index = max(choices)
        cp = parent["checkpoints"][str(index)]
        if "state" not in cp or not cp.get("control"):
            raise ValueError("保存点不完整，只能回放或重新开始")
        if not can_branch_at(parent, cp["time"], manual=manual):
            raise ValueError(
                "保存点后没有可执行的动作，请选择更早的保存点 · Select an earlier checkpoint"
            )
        obj = cls.__new__(cls)
        obj.project = project
        obj.kind = "branch"
        obj.world = make_world(project, definition["state"], definition["seed"])
        obj.world.restore(cp["state"])
        obj.definition = deepcopy(definition)
        obj.definition.update(
            parent=rid,
            parent_sha256=parent["digest"],
            at=cp["time"],
            actor="human",
            modification={"offset": list(offset), "manual": manual},
        )
        # The boundary frame is writable in the child. Keep the parent's
        # outgoing action available to the manual replay controller.
        obj.frames = parent["frames"][:index] + [deepcopy(parent["frames"][index])]
        obj.frames[-1].pop("action", None)
        obj.frames[-1].pop("effective", None)
        obj.checkpoints = {i: c for i, c in parent["checkpoints"].items() if int(i) <= index}
        obj.next_checkpoint = cp["time"] + obj.definition["interval"]
        if manual:
            obj.definition.update(controller="manual")
            obj.definition.pop("recorded_until", None)
            obj.definition.pop("post_offset", None)
            obj.definition.pop("offset_history", None)
            obj.policy = None
        else:
            if obj.definition["controller"] == "manual":
                # A demonstration can end before the task timeout. Its actions
                # already contain all previous human and branch interventions.
                obj.definition["recorded_until"] = parent["frames"][-1]["time"]
                obj.policy = lambda obs: parent["frames"][len(obj.frames) - 1]["action"]
                history = []
            else:
                obj.policy = controller(obj.definition)
                history = list(definition.get("offset_history", []))
                if not history and any(definition.get("post_offset", [])):
                    history.append([definition.get("at", 0.0), definition["post_offset"]])
            if any(offset):
                history.append([cp["time"], list(offset)])
            obj.definition.pop("post_offset", None)
            if history:
                obj.definition["offset_history"] = history
                base = obj.policy

                def shifted(obs):
                    t = max(0.0, min(1.0, (obj.world.time - 4.1) / 1.8))
                    delta = t * t * (3 - 2 * t)
                    action = list(base(obs))
                    for start, change in history:
                        if obj.world.time + 1e-9 >= start:
                            for j in range(2):
                                action[j] += change[j] * delta
                    return action

                obj.policy = shifted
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
