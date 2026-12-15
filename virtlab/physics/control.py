"""Reference controller using only the authorised sensor estimates."""

import mujoco as mj
import numpy as np


def _smooth(t: float, start: float, end: float) -> float:
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u * u * (3.0 - 2.0 * u)


def expert_action(obs: dict, pick_offset=(0.0, 0.0), place_offset=(0.0, 0.0)) -> list[float]:
    """Return absolute tool centre XYZ and commanded finger gap in metres."""
    t = obs["time"]
    x, y, z = obs["pick"]
    bx, by, bz = obs["place"]
    x, y = x + pick_offset[0], y + pick_offset[1]
    bx, by = bx + place_offset[0], by + place_offset[1]
    traverse = _smooth(t, 4.1, 5.9)
    descend = _smooth(t, 0.45, 2.15)
    lift = _smooth(t, 3.05, 4.20)
    lower = _smooth(t, 5.98, 6.88)
    retreat = _smooth(t, 7.65, 9.0)
    close = _smooth(t, 2.45, 2.75)
    release = _smooth(t, 7.08, 7.36)
    height = z + 0.155 * (1.0 - descend) + 0.19 * lift
    height += (bz + 0.012 - z - 0.19) * (lower - retreat)
    return [x + (bx - x) * traverse, y + (by - y) * traverse, height, 0.075 * (1.0 - close + release)]


class PandaDrive:
    """Damped least-squares Cartesian control with a separate kinematic workspace."""

    def __init__(self, model):
        self.model = model
        self.scratch = mj.MjData(model)
        self.site = model.site("tcp").id
        self.joints = np.array([model.joint(f"joint{i + 1}").id for i in range(7)])
        self.fingers = np.array([model.joint(f"finger_joint{i + 1}").id for i in range(2)])
        self.q = model.jnt_qposadr[self.joints]
        self.v = model.jnt_dofadr[self.joints]
        self.finger_q = model.jnt_qposadr[self.fingers]
        self.observation_q = np.concatenate((self.q, self.finger_q))
        self.limits = model.jnt_range[self.joints]
        controls = []
        for jid in self.joints:
            linked = np.flatnonzero(
                (model.actuator_trnid[:, 0] == jid) & (model.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
            )
            if linked.size != 1:
                raise ValueError(f"Expected one Panda actuator for {model.joint(jid).name}")
            controls.append(linked[0])
        self.controls = np.array(controls)
        finger = list(set(range(model.nu)) - set(controls))
        if len(finger) != 1:
            raise ValueError("Expected one coupled Panda gripper actuator")
        self.finger = finger[0]
        self.gap_scale = float(model.actuator_ctrlrange[self.finger, 1]) / 0.08
        self.gains = model.actuator_gainprm[self.controls, 0].copy()
        if np.any(self.gains <= 0):
            raise ValueError("Panda requires position-actuated joints")
        self.jac = np.empty((6, model.nv))
        self.regularizer = np.eye(6) * 2e-5
        self.error = np.empty(6)

    def initialize(self, data, action):
        self.memory = np.array([0.0, -0.28, 0.0, -2.61, 0.0, 2.33, -0.78539816])
        self.solve(action, iterations=48)
        data.qpos[self.q] = self.memory
        data.qpos[self.finger_q] = action[3] / 2

    def solve(self, action, iterations=4):
        d, m = self.scratch, self.model
        for _ in range(iterations):
            d.qpos[self.q] = self.memory
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            # Forward kinematics does not update sites until the camera/site pass.
            hand = d.body("hand")
            rot = hand.xmat.reshape(3, 3)
            pos = hand.xpos + 0.103 * rot[:, 2]
            self.error[:3] = action[:3] - pos
            # Target axes [+Y, +X, -Z] (vertical grasp), sum of basis cross products.
            self.error[3] = (-rot[2, 0] - rot[1, 2]) * 0.5
            self.error[4] = (rot[2, 1] + rot[0, 2]) * 0.5
            self.error[5] = (rot[0, 0] - rot[1, 1]) * 0.5
            if self.error.dot(self.error) < 1e-12:
                break
            mj.mj_jac(m, d, self.jac[:3], self.jac[3:], pos, hand.id)
            j = self.jac[:, self.v]
            delta = j.T @ np.linalg.solve(j @ j.T + self.regularizer, self.error)
            self.memory = np.clip(
                self.memory + np.clip(delta, -0.12, 0.12), self.limits[:, 0], self.limits[:, 1]
            )
        return self.memory

    def command(self, data, action):
        target = self.solve(action)
        ctrl = np.empty(self.model.nu)
        ctrl[self.controls] = target + data.qfrc_bias[self.v] / self.gains
        ctrl[self.finger] = action[3] * self.gap_scale
        return np.clip(ctrl, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
