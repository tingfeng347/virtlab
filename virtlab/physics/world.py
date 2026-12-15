"""An independent, checkpointable Panda task backed by MuJoCo."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np

from .control import PandaDrive, expert_action
from .model import BIN_FLOOR, PANDA, compile_model
from .native import Runtime
from .scene import default_scene
from .scoring import Evaluation, contact_flags, location

DEFAULT_CONFIG = dict(
    timestep=0.002,
    frequency=50,
    gravity=-9.81,
    stable_time=0.5,
    release_in_bin=True,
    timeout=10.0,
    pick_offset=[0, 0],
    place_offset=[0, 0],
)


def _layout(scene):
    value = deepcopy(scene)
    for key in ("cube", "bin"):
        value[key].pop("position")
    return value


def _centroid(data, body, z, rng):
    """Synthetic overhead marker sensor. Quantise the projected centroid to one
    pixel and add independent sub-pixel noise. No per-step simulator pose feed."""
    camera = data.camera("overhead")
    p = data.body(body).xpos
    axes = camera.xmat.reshape(3, 3)
    local = axes.T @ (p - camera.xpos)
    if not np.isfinite(local).all() or local[2] >= -1e-6:
        raise ValueError(f"Object {body!r} is behind the overhead marker sensor")
    focal = 480.0 / np.tan(np.radians(55.0) / 2)
    pixels = np.rint(focal * local[:2] / -local[2]) + rng.normal(0, 0.23, size=2)
    xy = camera.xpos[:2] + pixels * (camera.xpos[2] - z) / focal
    return [*xy.tolist(), float(z)]


def _parameters(config):
    result = deepcopy({**DEFAULT_CONFIG, **config})
    timestep, hz = result["timestep"], result["frequency"]
    if (
        not all(
            map(
                math.isfinite,
                [timestep, hz, result["gravity"], result["timeout"], result["stable_time"]],
            )
        )
        or timestep <= 0
        or hz <= 0
        or not 1e-5 <= timestep * hz <= 1
        or result["timeout"] <= 0
        or result["stable_time"] < 0
        or type(result["release_in_bin"]) is not bool
    ):
        raise ValueError("Invalid physics, control or evaluation parameters")
    for key in ("pick_offset", "place_offset"):
        if len(result[key]) != 2 or not all(map(math.isfinite, result[key])):
            raise ValueError("Expected a finite XY offset")
    return result


class PandaWorld:
    def __init__(self, scene=None, seed=0, config=None, model_path=None):
        self.path = Path(model_path or PANDA)
        self.seed = 0
        self.scene = None
        self.config = deepcopy(DEFAULT_CONFIG)
        self.reset(seed=seed, scene=scene, config=config)

    @property
    def time(self):
        return round(self.data.time, 12)

    def reset(self, seed=None, scene=None, config=None):
        next_config = _parameters(config if config is not None else self.config)
        new_scene = deepcopy(scene if scene is not None else self.scene or default_scene())
        if not {"table", "panda", "cube", "bin", "camera"}.issubset(new_scene):
            raise ValueError("Incomplete Panda scene")
        if not self.scene or _layout(new_scene) != _layout(self.scene):
            self.model, self.model_digest = compile_model(new_scene, self.path)
            self.data = mj.MjData(self.model)
            self.drive = PandaDrive(self.model)
            self.runtime = Runtime(self.model, self.data, contact_flags(self.model))
        self.scene = new_scene
        self.config = next_config
        self.seed = int(seed if seed is not None else self.seed)
        self.rng = np.random.default_rng(self.seed)
        m, d = self.model, self.data
        self.frequency = self.config["frequency"]
        m.opt.timestep = self.config["timestep"]
        m.opt.gravity[:] = [0, 0, self.config["gravity"]]
        self.cycle = 0
        self.half_cube = np.array(self.scene["cube"]["size"]) / 2
        self.half_bin = np.array(self.scene["bin"]["size"]) / 2
        for key in ("cube", "bin"):
            position = self.scene[key]["position"]
            m.body(key).pos[:] = position
            if not self.scene[key]["fixed"]:
                address = m.joint(key + "_joint").qposadr[0]
                m.qpos0[address : address + 3] = position
        mj.mj_setConst(m, d)
        mj.mj_resetData(m, d)
        mj.mj_forward(m, d)
        table = self.scene["table"]
        top = table["position"][2] + table["size"][2] / 2
        self.pick = _centroid(d, "cube", top + self.half_cube[2], self.rng)
        self.place = _centroid(d, "bin", top + self.half_bin[2], self.rng)
        self.place[2] = float(top + BIN_FLOOR + self.half_cube[2])
        self.action = expert_action(dict(time=0.0, pick=self.pick, place=self.place))
        self.drive.initialize(d, self.action)
        mj.mj_forward(m, d)
        d.ctrl[:] = self.drive.command(d, self.action)
        mj.mj_forward(m, d)
        self.evaluation = Evaluation(initial_z=float(d.body("cube").xpos[2]))
        return self.observe()

    def observe(self):
        return dict(
            time=self.time,
            joints=self.data.qpos[self.drive.observation_q].tolist(),
            ee=self.data.site_xpos[self.drive.site].tolist(),
            grip=float(self.data.qpos[self.drive.finger_q].sum()),
            pick=self.pick.copy(),
            place=self.place.copy(),
        )

    def expert(self):
        return expert_action(self.observe(), self.config["pick_offset"], self.config["place_offset"])

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError("Expected XYZ and gripper gap in metres")
        action = action.copy()
        action[3] = np.clip(action[3], 0.0, 0.08)
        d = self.data
        ctrl = self.drive.command(d, action)
        ticks = self.runtime.step(ctrl, self.cycle, self.frequency)
        self.action = action.tolist()
        self.cycle += 1
        inside, error = location(d, self.half_cube, self.half_bin)
        self.evaluation.update(
            height=float(d.body("cube").xpos[2]),
            events=self.runtime.events.value,
            gap=float(d.qpos[self.drive.finger_q].sum()),
            inside=inside,
            speed=np.linalg.norm(d.body("cube").cvel[3:]),
            error=error,
            work=self.runtime.work.value,
            dt=ticks * self.model.opt.timestep,
            time=self.time,
            stable_time=self.config["stable_time"],
            release_in_bin=self.config["release_in_bin"],
        )
        return self.observe()

    def score(self):
        return self.evaluation.score(self.config["timeout"])

    def frame(self):
        d, m = self.data, self.model
        contacts = set()
        for contact in d.contact:
            if contact.dist > 0:
                continue
            parts = [m.body(m.geom_bodyid[g]).name for g in contact.geom]
            contacts.add(":".join(sorted(parts)))
        return dict(
            **self.observe(),
            qpos=d.qpos.tolist(),
            qvel=d.qvel.tolist(),
            ctrl=d.ctrl.tolist(),
            cube=d.body("cube").xpos.tolist(),
            contacts=sorted(contacts),
            action=self.action.copy(),
        )

    def snapshot(self):
        return deepcopy(
            dict(
                version=2,
                engine=mj.mj_versionString(),
                model=self.model_digest,
                scene=self.scene,
                seed=self.seed,
                config=self.config,
                rng=self.rng.bit_generator.state,
                state=self.runtime.capture(),
                cycle=self.cycle,
                memory=self.drive.memory.tolist(),
                action=self.action,
                pick=self.pick,
                place=self.place,
                evaluation=vars(self.evaluation),
            )
        )

    def restore(self, snapshot):
        """Reject partial or incompatible state without resetting the current run."""
        try:
            return self._restore(deepcopy(snapshot))
        except (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError) as exc:
            raise ValueError(f"Incompatible checkpoint, replay only ({exc})") from exc

    def _restore(self, snap):
        if (
            snap["version"] not in (1, 2)
            or snap["engine"] != mj.mj_versionString()
            or snap["model"] != self.model_digest
        ):
            raise ValueError("model or engine changed")
        if not isinstance(snap["cycle"], int) or not 0 <= snap["cycle"] <= 2**45:
            raise ValueError("invalid clock")
        for key, length in (("memory", 7), ("pick", 3), ("place", 3), ("action", 4)):
            vector = np.asarray(snap[key], dtype=float)
            if vector.shape != (length,) or not np.isfinite(vector).all():
                raise ValueError(f"invalid {key}")
        rng = np.random.default_rng(snap["seed"])
        rng.bit_generator.state = snap["rng"]
        if snap["version"] == 1:
            # Original snapshots tracked any release after a lift.
            if "release_in_bin" in snap["config"] or "release_valid" in snap["evaluation"]:
                raise ValueError("inconsistent release rule")
            snap["config"]["release_in_bin"] = False
            snap["evaluation"]["release_valid"] = snap["evaluation"]["released"]
        elif "release_in_bin" not in snap["config"]:
            raise ValueError("missing release rule")
        if snap["evaluation"].keys() != vars(self.evaluation).keys():
            raise ValueError("missing task state")
        evaluation = Evaluation(**snap["evaluation"])
        if (
            type(evaluation.release_valid) is not bool
            or evaluation.release_valid
            and not evaluation.released
        ):
            raise ValueError("invalid release state")
        for key, value in vars(evaluation).items():
            if key == "completion_time" and value is None:
                continue
            if not math.isfinite(value):
                raise ValueError("invalid task state")
        config = _parameters(snap["config"])
        target = self
        # Recompile only when the frozen task differs from the active task.
        if snap["scene"] != self.scene or config != self.config:
            target = PandaWorld(snap["scene"], snap["seed"], config, self.path)
            if target.model_digest != snap["model"]:
                raise ValueError("robot asset changed")
        state = np.asarray(snap["state"], dtype=float)
        if state.shape != (target.runtime.size,) or not np.isfinite(state).all():
            raise ValueError("invalid physics state")
        dt = config["timestep"]
        ticks = math.floor(snap["cycle"] * (1 / (dt * config["frequency"])) + 0.5)
        if not math.isclose(state[0], dt * ticks, abs_tol=1e-9):
            raise ValueError("inconsistent simulation and control clocks")
        target.runtime.restore(state)
        if target is not self:
            self.__dict__.update(vars(target))
        self.seed, self.rng = snap["seed"], rng
        self.cycle = snap["cycle"]
        self.drive.memory = np.array(snap["memory"], dtype=float)
        self.action = snap["action"]
        self.pick, self.place = snap["pick"], snap["place"]
        self.evaluation = evaluation
        return self.observe()
