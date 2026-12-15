"""Offline robot inspection, simulation, replay and branching."""

from __future__ import annotations

import math
import platform
from pathlib import Path

import mujoco as mj
import numpy as np

from virtlab.physics.native import Runtime

from ._assets import GUARD, Source
from ._control import FINGERS, FREE, HINGE, JOINT, LEGS, SLIDE, TENDON, Controller, identify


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
        self.kind = identify(m)
        self.dt = float(m.opt.timestep)
        if not 1e-5 <= self.dt <= 0.1:
            raise ValueError(f"Unsupported simulation timestep: {self.dt:g} s")
        if not self.options["collisions"]:
            m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
            m.geom_contype[:] = m.geom_conaffinity[:] = 0
        if not self.options["limits"]:
            m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_LIMIT
            m.jnt_limited[:] = False
        self.data = mj.MjData(m)
        self._runtime = Runtime(m, self.data)
        # A command is recomputed at every physics tick. Round time boundaries once.
        self._frequency = math.nextafter(1.0 / self.dt, 0.0)
        self.controller = None
        warnings = source.warnings.copy()
        errors = []
        try:
            self.controller = Controller(m, self.kind)
        except ValueError as error:
            warnings.append(str(error))
        self._reset()
        visible = any(
            m.geom_type[i] != mj.mjtGeom.mjGEOM_PLANE and m.geom_rgba[i, 3] > 0 for i in range(m.ngeom)
        )
        if not visible:
            warnings.append("The model has no visible robot geometry")
        if not self.options["limits"]:
            warnings.append("Joint limits disabled for this preview")
        if not self.options["collisions"]:
            warnings.append("Collisions disabled for this preview")
        contact = any(
            (m.geom_contype[i] or m.geom_conaffinity[i]) and m.geom_type[i] != mj.mjtGeom.mjGEOM_PLANE
            for i in range(m.ngeom)
        )
        disabled = m.opt.disableflags
        if disabled & (mj.mjtDisableBit.mjDSBL_CONSTRAINT | mj.mjtDisableBit.mjDSBL_CONTACT):
            contact = False
        if not contact:
            warnings.append("No active collision geometry")
        # A visualization-only model can still be imported and posed.
        verified = False
        trial = {}
        try:
            self._advance(self.dt * 2)
            if self.controller and contact and self.options["limits"]:
                self._reset()
                trial = self._probe()
                verified = trial["passed"]
                if not verified:
                    warnings.append(
                        "Controller trial failed: check pose, contacts, limits and actuator units"
                    )
        except ValueError as error:
            errors.append(f"Simulation trial failed: {error}")
        finally:
            self._reset()
        if not verified:
            self.controller = None
        model_name = source.root.get("model") or source.root.get("name") or source.path.stem
        self.report = {
            "name": {"panda": "Franka Panda", "go2": "Unitree Go2"}.get(self.kind, model_name),
            "kind": self.kind,
            "format": source.format,
            "path": str(source.path),
            "digest": self.digest,
            "visible": visible,
            "simulatable": bool(contact and not errors),
            "verified": verified,
            "controller": self.controller.name if self.controller else None,
            "trial": trial,
            "warnings": warnings,
            "errors": errors,
            "options": self.options.copy(),
            "timestep": self.dt,
            "engine": mj.mj_versionString(),
            "files": sorted(source.files),
            **_description(m, self.data, self.controller),
        }

    def _probe(self) -> dict:
        """Use a disposable run, independent of the user's subsequent execution."""
        if self.kind == "go2":
            start = float(self.data.qpos[2])
            self._advance(2.0)
            heights = []
            contacts = set(LEGS)
            for _ in range(10):
                self._advance(0.05)
                heights.append(float(self.data.qpos[2]))
                contacts.intersection_update(self._feet())
            passed = (
                min(heights) > max(0.26, start + 0.10)
                and max(heights) - min(heights) < 0.01
                and abs(float(self.data.qpos[3])) > 0.97
                and len(contacts) == 4
            )
            return {
                "passed": passed,
                "duration": float(self.data.time),
                "start_height": start,
                "end_height": heights[-1],
                "support": sorted(contacts),
                "height_span": max(heights) - min(heights),
            }
        before = self.data.body("hand").xpos.copy()
        self.controller.targets = {"joint1": 0.18, "gripper": 0.0}
        self._advance(0.65)
        closed = self._opening()
        moved = float(np.linalg.norm(self.data.body("hand").xpos - before))
        self.controller.targets = {"gripper": 0.08}
        self._advance(0.65)
        opened = self._opening()
        passed = abs(closed) < 0.002 and 0.078 < opened < 0.082 and moved > 0.04
        return {
            "passed": passed,
            "duration": float(self.data.time),
            "closed": closed,
            "opened": opened,
            "hand_displacement": moved,
            "input_per_metre": self.controller.scale,
        }

    def _reset(self):
        self._cycle = 0
        self._requested = 0.0
        self._replay = False
        mj.mj_resetData(self.model, self.data)
        if self.controller is not None:
            self.controller.reset(self.data)
        else:
            if self.model.nkey:
                mj.mj_resetDataKeyframe(self.model, self.data, 0)
            mj.mj_forward(self.model, self.data)

    def reset(self) -> dict:
        """Return to the initial pose and release any previous target overrides."""
        self._reset()
        return self.frame()

    def _advance(self, seconds: float) -> None:
        self._requested += seconds
        end = round(self._requested / self.dt)
        while self._cycle < end:
            controls = self.controller.command(self.data) if self.controller else self.data.ctrl.copy()
            self._runtime.step(controls, self._cycle, self._frequency)
            self._cycle += 1

    def step(self, seconds: float = 0.02, targets: dict[str, float] | None = None) -> dict:
        """Advance the controller. None keeps previous targets, {} releases them."""
        if self._replay:
            raise ValueError("Replay frame only. Restore a checkpoint or reset before stepping.")
        seconds = _valid_seconds(seconds)
        if targets is not None:
            if self.controller is None and targets:
                raise ValueError("No verified position controller for this model")
            if self.controller:
                self.controller.targets = self.controller.validate(targets)
        self._advance(seconds)
        return self.frame()

    def _opening(self) -> float:
        return float(sum(self.data.joint(j).qpos[0] for j in FINGERS))

    def _feet(self) -> set[str]:
        feet = set()
        for contact in self.data.contact:
            a, b = contact.geom
            if a < 0 or b < 0:
                continue
            if self.model.geom_bodyid[a] == 0:
                a, b = b, a
            if self.model.geom_bodyid[b] == 0:
                name = self.model.geom(a).name
                if name in LEGS:
                    feet.add(name)
        return feet

    def frame(self) -> dict:
        """Read all channels at the same post-integration simulation instant."""
        d = self.data
        result = {
            "time": float(d.time),
            "qpos": d.qpos.tolist(),
            "qvel": d.qvel.tolist(),
            "ctrl": d.ctrl.tolist(),
            "joints": {
                j["name"]: float(d.qpos[j["qpos"]])
                if j["unit"] != "quat"
                else d.joint(j["id"]).qpos.tolist()
                for j in self.report["joints"]
            },
            "contacts": int(d.ncon),
            "sensors": d.sensordata.tolist(),
            "forces": d.actuator_force.tolist(),
            "targets": self.controller.targets.copy() if self.controller else {},
        }
        if self.kind == "go2":
            result["feet"] = sorted(self._feet())
            if self.model.njnt and self.model.jnt_type[0] == FREE:
                result["height"] = float(d.qpos[2])
        if self.kind == "panda" and self.controller:
            result["gripper"] = self._opening()
            result["hand"] = d.body("hand").xpos.tolist()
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
        checked = {}
        for name, value in positions.items():
            if name not in joints or joints[name]["unit"] == "quat":
                raise ValueError(f"Expected a hinge or sliding joint: {name}")
            value = float(value)
            limits = joints[name]["range"]
            if not math.isfinite(value) or limits and not limits[0] <= value <= limits[1]:
                raise ValueError(f"{name}: invalid joint position")
            checked[joints[name]["qpos"]] = value
        for address, value in checked.items():
            self.data.qpos[address] = value
        self.data.qvel[:] = 0
        mj.mj_forward(self.model, self.data)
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
        if self._replay:
            raise ValueError("Replay does not contain the simulator integration state")
        return {
            **self._signature(),
            "cycle": self._cycle,
            "elapsed": self._requested,
            "state": self._runtime.capture(),
            "targets": self.controller.targets.copy() if self.controller else {},
        }

    def restore(self, snapshot: dict) -> dict:
        """Reject incompatible or replay-only snapshots before mutating this world."""
        if any(snapshot.get(k) != v for k, v in self._signature().items()):
            raise ValueError("Model, environment or controller changed. Replay only.")
        if not {"targets", "state", "cycle", "elapsed"} <= snapshot.keys():
            raise ValueError("Missing controller or integration state. Replay only.")
        targets = self.controller.validate(snapshot["targets"]) if self.controller else {}
        cycle, requested = snapshot["cycle"], float(snapshot["elapsed"])
        if (
            type(cycle) is not int
            or cycle < 0
            or cycle > 2**45
            or not math.isfinite(requested)
            or requested < 0
            or round(requested / self.dt) != cycle
        ):
            raise ValueError("Inconsistent checkpoint time")
        state = np.asarray(snapshot["state"], dtype=np.float64)
        if state.shape != (self._runtime.size,) or not np.all(np.isfinite(state)):
            raise ValueError("Invalid integration state")
        if not math.isclose(state[0], cycle * self.dt, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("Physics time differs from the controller clock")
        self._runtime.restore(state)
        self._cycle, self._requested = cycle, requested
        if self.controller:
            self.controller.targets = targets
        self._replay = False
        return self.frame()

    def replay(self, frame: dict) -> dict:
        """Display recorded kinematics without presenting them as a checkpoint."""
        values = {}
        for name in ("qpos", "qvel", "ctrl"):
            value = np.asarray(frame[name], dtype=np.float64)
            if value.shape != getattr(self.data, name).shape or not np.all(np.isfinite(value)):
                raise ValueError(f"Invalid replay field {name}")
            values[name] = value
        t = float(frame["time"])
        if not math.isfinite(t) or t < 0:
            raise ValueError("Invalid replay time")
        mj.mj_resetData(self.model, self.data)
        for key, value in values.items():
            getattr(self.data, key)[:] = value
        self.data.time = t
        mj.mj_forward(self.model, self.data)
        self._replay = True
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
