"""Semantic robot bindings. Addresses for feedback and commands are independent."""

from __future__ import annotations

import math
from collections.abc import Mapping

import mujoco as mj
import numpy as np

LEGS = ("FR", "FL", "RR", "RL")
GO2_JOINTS = tuple(f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf"))
ARM = tuple(f"joint{i}" for i in range(1, 8))
FINGERS = ("finger_joint1", "finger_joint2")
ARM_HOME = np.array((0, 0, 0, -1.57079, 0, 1.57079, -0.7853))
CROUCH = np.tile([0.0, 1.25, -2.50], 4)
STAND = np.tile([0.0, 0.73, -1.49], 4)
HINGE = mj.mjtJoint.mjJNT_HINGE
SLIDE = mj.mjtJoint.mjJNT_SLIDE
FREE = mj.mjtJoint.mjJNT_FREE
JOINT = mj.mjtTrn.mjTRN_JOINT
TENDON = mj.mjtTrn.mjTRN_TENDON


def identify(model: mj.MjModel) -> str:
    names = {model.joint(i).name for i in range(model.njnt)}
    if len(names.intersection(GO2_JOINTS)) >= 6:
        return "go2"
    if set(ARM).issubset(names) and names.intersection(FINGERS):
        return "panda"
    return "generic"


def _direct_motor(m: mj.MjModel, joint: str, expected: str) -> int:
    jid = m.joint(joint).id
    candidates = np.flatnonzero((m.actuator_trntype == JOINT) & (m.actuator_trnid[:, 0] == jid))
    if len(candidates) != 1:
        raise ValueError(f"{joint}: expected one joint actuator, found {len(candidates)}")
    i = int(candidates[0])
    label = m.actuator(i).name
    if label and label != expected:
        raise ValueError(f"{joint}: actuator {label!r} conflicts with expected {expected!r}")
    if not np.allclose(m.actuator_gear[i], [1, 0, 0, 0, 0, 0]):
        raise ValueError(f"{joint}: incompatible transmission ratio")
    if not m.actuator_ctrllimited[i] or m.actuator_dyntype[i] != mj.mjtDyn.mjDYN_NONE:
        raise ValueError(f"{joint}: unsupported command limits or actuator dynamics")
    return i


def _require_joint(m: mj.MjModel, name: str, kind: mj.mjtJoint, axis, targets) -> int:
    jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise ValueError(f"{name}: missing joint")
    if m.jnt_type[jid] != kind or not np.allclose(m.jnt_axis[jid], axis):
        raise ValueError(f"{name}: incompatible type or axis")
    a, b = m.jnt_range[jid]
    if not m.jnt_limited[jid] or not (a <= min(targets) <= max(targets) <= b):
        raise ValueError(f"{name}: motion outside joint limits [{a}, {b}]")
    return jid


def _gripper(m: mj.MjModel) -> tuple[int, float]:
    """Return actuator address and native command per metre of total jaw opening."""
    fingers = [_require_joint(m, name, SLIDE, [0, 1, 0], [0, 0.04]) for name in FINGERS]
    if not any(
        m.eq_type[e] == mj.mjtEq.mjEQ_JOINT
        and m.eq_active0[e]
        and {m.eq_obj1id[e], m.eq_obj2id[e]} == set(fingers)
        and np.allclose(m.eq_data[e, :5], [0, 1, 0, 0, 0])
        for e in range(m.neq)
    ):
        raise ValueError("finger_joint1 and finger_joint2 must be synchronized")
    tendons = np.flatnonzero(m.actuator_trntype == TENDON)
    if len(tendons) == 1:
        i = int(tendons[0])
        t = m.actuator_trnid[i, 0]
        a = m.tendon_adr[t]
        if (
            m.tendon_num[t] != 2
            or set(m.wrap_objid[a : a + 2]) != set(fingers)
            or not np.all(m.wrap_type[a : a + 2] == mj.mjtWrap.mjWRAP_JOINT)
            or not np.allclose(m.wrap_prm[a : a + 2], 0.5)
        ):
            raise ValueError("Panda tendon must drive both fingers equally")
        maximum = 255.0
    else:
        i = _direct_motor(m, "finger_joint1", "actuator8")
        maximum = 0.04
    # The command at maximum input must give a 40 mm steady-state finger position.
    gain = m.actuator_gainprm[i, 0]
    bias = m.actuator_biasprm[i]
    if not (
        m.actuator_ctrllimited[i]
        and np.allclose(m.actuator_ctrlrange[i], [0, maximum])
        and np.allclose(m.actuator_gear[i], [1, 0, 0, 0, 0, 0])
        and m.actuator_dyntype[i] == mj.mjtDyn.mjDYN_NONE
        and m.actuator_biastype[i] == mj.mjtBias.mjBIAS_AFFINE
        and gain > 0
        and bias[0] == 0
        and np.isclose(gain * maximum, -bias[1] * 0.04)
    ):
        raise ValueError(f"Panda finger_joint1: incompatible input units, expected 0..{maximum:g}")
    return i, maximum / 0.08


class Controller:
    """Run named, bounded position commands on the matching MuJoCo transmissions."""

    def __init__(self, model: mj.MjModel, kind: str):
        self.m = model
        self.kind = kind
        self.ranges: dict[str, tuple[float, float]] = {}
        self.mapping: dict[str, int] = {}
        self.targets: dict[str, float] = {}
        self.scale = 1.0
        if kind == "go2":
            self.name = "go2.stand-pd.v1"
            self._bind_go2()
        elif kind == "panda":
            self.name = "panda.position.v1"
            self._bind_panda()
        else:
            raise ValueError("No compatible robot controller")
        self.inputs = np.array(list(self.mapping.values()), dtype=int)
        joints = GO2_JOINTS if kind == "go2" else ARM + FINGERS
        joint_ids = np.array([model.joint(name).id for name in joints])
        self.positions = model.jnt_qposadr[joint_ids]
        self.velocities = model.jnt_dofadr[joint_ids]
        self.limits = model.actuator_ctrlrange[self.inputs]
        self._command = np.zeros(model.nu)

    def _bind_go2(self):
        m = self.m
        if m.njnt != 13 or m.jnt_type[0] != FREE:
            raise ValueError("Go2 requires one floating base and 12 hinge joints")
        if m.nu != 12:
            raise ValueError(f"Go2 requires 12 motors, found {m.nu}")
        for ix, name in enumerate(GO2_JOINTS):
            leg, part, _ = name.split("_")
            axis = [1, 0, 0] if part == "hip" else [0, 1, 0]
            j = _require_joint(m, name, HINGE, axis, [CROUCH[ix], STAND[ix]])
            body = m.jnt_bodyid[j]
            if part == "hip":
                x, y = m.body_pos[body, :2]
                if (x > 0) != (leg[0] == "F") or (y > 0) != (leg[1] == "L"):
                    raise ValueError(f"{name}: base location and leg label disagree")
            else:
                parent = m.jnt_bodyid[m.joint(GO2_JOINTS[ix - 1]).id]
                if m.body_parentid[body] != parent:
                    raise ValueError(f"{name}: joint is on a different leg")
            if part == "calf":
                foot = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, leg)
                if foot < 0 or m.geom_bodyid[foot] != body:
                    raise ValueError(f"{name}: missing or mismatched foot contact {leg}")
            i = _direct_motor(m, name, name.removesuffix("_joint"))
            if (
                m.actuator_biastype[i] != mj.mjtBias.mjBIAS_NONE
                or m.actuator_gaintype[i] != mj.mjtGain.mjGAIN_FIXED
                or m.actuator_gainprm[i, 0] != 1
            ):
                raise ValueError(f"{name}: expected direct torque input in N m")
            self.mapping[name] = i
            self.ranges[name] = tuple(m.jnt_range[j])

    def _bind_panda(self):
        m = self.m
        if m.nu != 8 or m.njnt != 9:
            raise ValueError(f"Panda requires 7 arm and 1 gripper actuator, found {m.nu} actuators")
        for ix, name in enumerate(ARM):
            j = _require_joint(m, name, HINGE, [0, 0, 1], [ARM_HOME[ix]])
            i = _direct_motor(m, name, f"actuator{ix + 1}")
            gain = m.actuator_gainprm[i, 0]
            if not (
                m.actuator_biastype[i] == mj.mjtBias.mjBIAS_AFFINE
                and gain > 0
                and np.isclose(gain, -m.actuator_biasprm[i, 1])
            ):
                raise ValueError(f"{name}: expected position input in radians")
            lower = max(m.jnt_range[j, 0], m.actuator_ctrlrange[i, 0])
            upper = min(m.jnt_range[j, 1], m.actuator_ctrlrange[i, 1])
            if not lower <= ARM_HOME[ix] <= upper:
                raise ValueError(f"{name}: invalid actuator range")
            self.mapping[name] = i
            self.ranges[name] = (lower, upper)
        if mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "hand") < 0:
            raise ValueError("Missing Panda hand")
        self.mapping["gripper"], self.scale = _gripper(m)
        self.ranges["gripper"] = (0.0, 0.08)

    def reset(self, data: mj.MjData):
        self.targets = {}
        if self.kind == "go2":
            data.qpos[self.positions] = CROUCH
            mj.mj_forward(self.m, data)
            # Start two millimetres above contact, letting dynamics settle the feet.
            data.qpos[2] += 0.024 - min(data.geom(foot).xpos[2] for foot in LEGS)
        else:
            data.qpos[self.positions] = np.r_[ARM_HOME, 0.04, 0.04]
        data.ctrl[:] = self.command(data)
        mj.mj_forward(self.m, data)

    def validate(self, overrides: Mapping[str, float]) -> dict[str, float]:
        if not isinstance(overrides, Mapping):
            raise TypeError("Expected a dictionary of named joint targets")
        result = {}
        for name, value in overrides.items():
            if name not in self.ranges:
                raise ValueError(f"Unknown action {name!r}")
            lower, upper = self.ranges[name]
            value = float(value)
            if not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"{name}: target outside [{lower}, {upper}]")
            result[name] = value
        return result

    def command(self, data: mj.MjData) -> np.ndarray:
        if self.kind == "go2":
            s = max(0.0, min((data.time - 0.25) / 1.2, 1.0))
            ref = CROUCH + (STAND - CROUCH) * (s * s * (3 - 2 * s))
            for index, name in enumerate(GO2_JOINTS):
                if name in self.targets:
                    ref[index] = self.targets[name]
            # The two models differ in damping/contact params and motor order.
            # Feedback is gathered by joint addresses, torque scattered by transmission.
            tau = 80 * (ref - data.qpos[self.positions]) - 4 * data.qvel[self.velocities]
            self._command[self.inputs] = np.clip(tau, self.limits[:, 0], self.limits[:, 1])
        else:
            for i, name in enumerate(ARM):
                self._command[self.inputs[i]] = self.targets.get(name, ARM_HOME[i])
            self._command[self.inputs[-1]] = self.targets.get("gripper", 0.08) * self.scale
        return self._command
