"""An independent, checkpointable Panda task backed by MuJoCo."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np

from .control import PandaDrive, expert_action
from .model import compile_model, PANDA, BIN_FLOOR
from .native import Runtime
from .scene import default_scene
from .scoring import Evaluation, contact_flags, location

DEFAULT_CONFIG = dict(timestep=0.002, frequency=50, gravity=-9.81, stable_time=0.5, timeout=10.0,
                      pick_offset=[0, 0], place_offset=[0, 0])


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
    focal = 480.0 / np.tan(np.radians(55.0) / 2)
    pixels = np.rint(focal * local[:2] / -local[2]) + rng.normal(0, 0.23, size=2)
    xy = camera.xpos[:2] + pixels * (camera.xpos[2] - z) / focal
    return [*xy.tolist(), float(z)]


class PandaWorld:
    def __init__(self, scene=None, seed=0, config=None, model_path=None):
        self.path = Path(model_path or PANDA)
        self.scene = None
        self.config = deepcopy(DEFAULT_CONFIG)
        self.reset(seed=seed, scene=scene, config=config)

    @property
    def time(self):
        return round(self.data.time, 12)

    def reset(self, seed=None, scene=None, config=None):
        new_scene = deepcopy(scene or self.scene or default_scene())
        if not self.scene or _layout(new_scene) != _layout(self.scene):
            self.model, self.model_digest = compile_model(new_scene, self.path)
            self.data = mj.MjData(self.model)
            self.drive = PandaDrive(self.model)
            self.runtime = Runtime(self.model, self.data, contact_flags(self.model))
        self.scene = new_scene
        if config is not None:
            self.config = deepcopy({**DEFAULT_CONFIG, **config})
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
                address = m.joint(key+"_joint").qposadr[0]
                m.qpos0[address:address+3] = position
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
        return dict(time=self.time, joints=self.data.qpos[:9].tolist(),
                    ee=self.data.site_xpos[self.drive.site].tolist(),
                    grip=float(self.data.qpos[self.drive.finger_q].sum()),
                    pick=self.pick.copy(), place=self.place.copy())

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
            height=float(d.body("cube").xpos[2]), events=self.runtime.events.value,
            gap=float(d.qpos[self.drive.finger_q].sum()), inside=inside,
            speed=np.linalg.norm(d.body("cube").cvel[3:]), error=error,
            work=self.runtime.work.value, dt=ticks*self.model.opt.timestep,
            time=self.time, stable_time=self.config["stable_time"])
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
        return dict(**self.observe(), qpos=d.qpos.tolist(), qvel=d.qvel.tolist(),
                    ctrl=d.ctrl.tolist(), cube=d.body("cube").xpos.tolist(),
                    contacts=sorted(contacts), action=self.action.copy())

    def snapshot(self):
        return deepcopy(dict(version=1, engine=mj.mj_versionString(), model=self.model_digest,
                             scene=self.scene, seed=self.seed, config=self.config,
                             rng=self.rng.bit_generator.state, state=self.runtime.capture(),
                             cycle=self.cycle, memory=self.drive.memory.tolist(), action=self.action,
                             pick=self.pick, place=self.place, evaluation=vars(self.evaluation)))

    def restore(self, snapshot):
        snap = deepcopy(snapshot)
        if (snap.get("version") != 1 or snap.get("engine") != mj.mj_versionString()
                or snap.get("model") != self.model_digest):
            raise ValueError("Incompatible model or engine, replay only")
        self.reset(snap["seed"], snap["scene"], snap["config"])
        self.runtime.restore(snap["state"])
        self.rng.bit_generator.state = snap["rng"]
        self.cycle = snap["cycle"]
        self.drive.memory = np.array(snap["memory"])
        self.action = snap["action"]
        self.pick, self.place = snap["pick"], snap["place"]
        self.evaluation = Evaluation(**snap["evaluation"])
        return self.observe()
