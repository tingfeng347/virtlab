"""Offline robot inspection, simulation, replay and branching."""

from __future__ import annotations

import math
import platform
from pathlib import Path

import mujoco as mj

from ._assets import GUARD, Source
from ._control import FINGERS, Controller, NativeRobot

HINGE = mj.mjtJoint.mjJNT_HINGE
SLIDE = mj.mjtJoint.mjJNT_SLIDE
FREE = mj.mjtJoint.mjJNT_FREE
JOINT = mj.mjtTrn.mjTRN_JOINT
TENDON = mj.mjtTrn.mjTRN_TENDON


def _description(model: mj.MjModel, data: mj.MjData, controller: Controller | None) -> dict:
    joints = []
    actuators = []
    by_joint = {}
    for i in range(model.nu):
        item = model.actuator(i)
        name = item.name or f"actuator_{i}"
        joint = None
        if model.actuator_trntype[i] == JOINT:
            joint_id = int(model.actuator_trnid[i, 0])
            joint = model.joint(joint_id).name or f"joint_{joint_id}"
            by_joint[joint] = name
        elif model.actuator_trntype[i] == TENDON:
            joint = "tendon:" + model.tendon(int(model.actuator_trnid[i, 0])).name
        actuators.append(
            {
                "id": i,
                "name": name,
                "joint": joint,
                "range": item.ctrlrange.tolist() if model.actuator_ctrllimited[i] else None,
            }
        )
    if controller and controller.kind == "panda":
        index = controller.mapping["gripper"]
        for name in FINGERS:
            by_joint[name] = actuators[index]["name"]
        actuators[index]["joint"] = "gripper"
    for i in range(model.njnt):
        kind = model.jnt_type[i]
        # A floating base is not a user-adjustable hinge or an actuated DOF.
        if kind == FREE:
            continue
        joint = model.joint(i)
        name = joint.name or f"joint_{i}"
        unit = "rad" if kind == HINGE else ("m" if kind == SLIDE else "quat")
        joints.append(
            {
                "name": name,
                "axis": joint.axis.tolist(),
                "range": joint.range.tolist() if model.jnt_limited[i] else None,
                "position": float(data.qpos[model.jnt_qposadr[i]])
                if unit != "quat"
                else data.joint(i).qpos.tolist(),
                "actuator": by_joint.get(name),
                "unit": unit,
                "id": i,
                "qpos": int(model.jnt_qposadr[i]),
                "dof": int(model.jnt_dofadr[i]),
            }
        )
    return {
        "joints": joints,
        "actuators": actuators,
        "mapping": controller.mapping.copy() if controller else {},
    }


def _valid_seconds(seconds: float, maximum: float = 60.0) -> float:
    seconds = float(seconds)
    if not math.isfinite(seconds) or not 0 < seconds <= maximum:
        raise ValueError(f"Expected a finite interval in (0, {maximum:g}] seconds")
    return seconds


class RobotSession:
    """A robot asset, its live MuJoCo world and a verified controller when available.

    The input XML is never modified. Positions are in metres or radians, including
    a total opening of 0..0.08 m for the 'gripper' action on either Panda variant.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        collisions: bool = True,
        limits: bool = True,
        unit: str = "m",
        up: str = "Z",
        guard: GUARD | None = None,
        on_format=None,
    ):
        if unit != "m" or up != "Z":
            raise ValueError("Convert robot dynamics and actuators to metres and Z-up before importing")
        if not isinstance(collisions, bool) or not isinstance(limits, bool):
            raise TypeError("collisions and limits must be booleans")
        self.options = {"collisions": collisions, "limits": limits, "unit": unit, "up": up}
        source = Source.read(path, guard, on_format=on_format)
        self._setup(source)

    def _setup(self, source: Source):
        self.digest = source.digest
        self.model = m = source.compile()
        self.data = mj.MjData(m)
        self._runtime = NativeRobot(m, self.data, self.options)
        self.kind = self._runtime.kind
        self.dt = float(m.opt.timestep)
        info = self._runtime.info
        self.controller = Controller(self._runtime) if info.controls.name else None
        warnings = source.warnings.copy()
        errors = []
        if info.warning:
            warnings.append(info.warning.decode())
        if not info.visible:
            warnings.append("The model has no visible robot geometry")
        if not self.options["limits"]:
            warnings.append("Joint limits disabled for this preview")
        if not self.options["collisions"]:
            warnings.append("Collisions disabled for this preview")
        if not info.contact:
            warnings.append("No active collision geometry")
        if info.failure:
            errors.append(f"Simulation trial failed: {info.failure.decode()}")
        if info.trial.attempted and not info.trial.passed:
            warnings.append("Controller trial failed: check pose, contacts, limits and actuator units")
        model_name = source.root.get("model") or source.root.get("name") or source.path.stem
        self.report = {
            "name": {"panda": "Franka Panda", "go2": "Unitree Go2"}.get(self.kind, model_name),
            "kind": self.kind,
            "format": source.format,
            "path": str(source.path),
            "digest": self.digest,
            "visible": bool(info.visible),
            "simulatable": bool(info.contact and not errors),
            "verified": bool(info.trial.passed),
            "controller": self.controller.name if self.controller else None,
            "trial": info.trial.as_dict(self.kind),
            "warnings": warnings,
            "errors": errors,
            "options": self.options.copy(),
            "timestep": self.dt,
            "engine": mj.mj_versionString(),
            "files": sorted(source.files),
            **_description(m, self.data, self.controller),
        }

    def reset(self) -> dict:
        """Return to the initial pose and release any previous target overrides."""
        with self._runtime.lock:
            self._runtime.reset()
            return self.frame()

    def step(self, seconds: float = 0.02, targets: dict[str, float] | None = None) -> dict:
        """Advance the controller. None keeps previous targets, {} releases them."""
        with self._runtime.lock:
            self._runtime.step(seconds, targets)
            return self.frame()

    def frame(self) -> dict:
        """Read all channels at the same post-integration simulation instant."""
        with self._runtime.lock:
            result = self._runtime.observe()
        positions = result["qpos"]
        result["joints"] = {
            j["name"]: positions[j["qpos"] : j["qpos"] + 4]
            if j["unit"] == "quat"
            else positions[j["qpos"]]
            for j in self.report["joints"]
        }
        return result

    def rollout(self, seconds: float = 3.0, interval: float = 0.02) -> list[dict]:
        """Sample a trajectory from the current state, including both endpoints."""
        seconds, interval = _valid_seconds(seconds), _valid_seconds(interval)
        if interval < self.dt or seconds / interval > 100_000:
            raise ValueError("Choose a sampling interval no shorter than a physics tick")
        frames = [self.frame()]
        for i in range(math.ceil(seconds / interval)):
            remaining = seconds - i * interval
            if remaining > 1e-10:
                frames.append(self.step(min(interval, remaining)))
        return frames

    def pose(self, positions: dict[str, float]) -> dict:
        """Edit a pose for inspection even when the imported model has no policy."""
        joints = {j["name"]: j for j in self.report["joints"]}
        edits = []
        for name, value in positions.items():
            if name not in joints or joints[name]["unit"] == "quat":
                raise ValueError(f"Expected a hinge or sliding joint: {name}")
            edits.append((joints[name]["id"], float(value)))
        with self._runtime.lock:
            self._runtime.pose(edits)
            return self.frame()

    def _signature(self) -> dict:
        return {
            "schema": 1,
            "digest": self.digest,
            "engine": mj.mj_versionString(),
            "machine": platform.machine(),
            "options": self.options.copy(),
            "controller": self.controller.name if self.controller else None,
        }

    def snapshot(self) -> dict:
        with self._runtime.lock:
            return {**self._signature(), **self._runtime.capture()}

    def restore(self, snapshot: dict) -> dict:
        """Reject incompatible or replay-only snapshots before mutating this world."""
        if any(snapshot.get(k) != v for k, v in self._signature().items()):
            raise ValueError("Model, environment or controller changed. Replay only.")
        if not {"targets", "state", "cycle", "elapsed"} <= snapshot.keys():
            raise ValueError("Missing controller or integration state. Replay only.")
        with self._runtime.lock:
            self._runtime.restore(snapshot)
            return self.frame()

    def replay(self, frame: dict) -> dict:
        """Display recorded kinematics without presenting them as a checkpoint."""
        with self._runtime.lock:
            self._runtime.replay(frame)
            result = self.frame()
        result["targets"] = frame.get("targets", {}).copy()
        return result


def inspect_robot(path: str | Path, **options) -> dict:
    """Return a JSON-compatible report, including a usable failure state for GUI previews."""
    try:
        return RobotSession(path, **options).report
    except (ValueError, OSError, TypeError, mj.FatalError) as error:
        return {
            "name": Path(path).stem,
            "kind": "generic",
            "format": "",
            "path": str(path),
            "digest": "",
            "visible": False,
            "simulatable": False,
            "verified": False,
            "controller": None,
            "warnings": [],
            "errors": [str(error)],
            "joints": [],
            "actuators": [],
            "mapping": {},
            "trial": {},
            "options": {k: v for k, v in options.items() if k not in ("guard", "on_format")},
            "files": [],
        }


def import_robot(path: str | Path, directory: str | Path, **options) -> dict:
    """Validate the actual bytes being copied, reporting their new model path."""
    session = RobotSession(path, **options)
    source = Source.read(path, options.get("guard"), on_format=options.get("on_format"))
    if source.digest != session.digest:
        raise ValueError("Robot package changed between inspection and import")
    report = session.report
    report["path"] = str(source.pack(directory))
    return report
