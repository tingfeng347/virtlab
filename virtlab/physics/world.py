"""An independent, checkpointable Panda task backed by MuJoCo."""

from __future__ import annotations

import math
from copy import deepcopy
from functools import cached_property
from pathlib import Path

import mujoco as mj
import numpy as np

from ._world import WorldSession
from .control import PandaDrive, expert_action
from .model import PANDA, compile_model
from .native import Runtime
from .scene import default_scene
from .scoring import Evaluation, contact_flags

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


def _same(left, right):
    """Array comparisons must be scalar and preserve precision-dependent model choices."""
    if left is right:
        return True
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (
            isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and left.dtype == right.dtype
            and np.array_equal(left, right)
        )
    if isinstance(left, np.generic) or isinstance(right, np.generic):
        return type(left) is type(right) and bool(left == right)
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_same(v, right[k]) for k, v in left.items())
        )
    if isinstance(left, (tuple, list)):
        return (
            isinstance(right, type(left))
            and len(left) == len(right)
            and all(_same(a, b) for a, b in zip(left, right, strict=True))
        )
    return bool(left == right)


def _layout(scene):
    # Only these positions are applied directly by the existing native session.
    value = dict(scene)
    for key in ("cube", "bin"):
        value[key] = dict(scene[key])
        del value[key]["position"]
    return value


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
    _views = frozenset(("action", "pick", "place", "evaluation", "half_cube", "half_bin"))

    def __init__(self, scene=None, seed=0, config=None, model_path=None):
        self.path = Path(model_path or PANDA)
        self.seed = 0
        self.scene = None
        self.config = deepcopy(DEFAULT_CONFIG)
        self._frozen = None
        self.reset(seed=seed, scene=scene, config=config)

    @property
    def time(self):
        return round(self.data.time, 12)

    def reset(self, seed=None, scene=None, config=None):
        if self._frozen is not None:
            raise PermissionError("Cannot reset a running evaluation")
        next_config = _parameters(config if config is not None else self.config)
        new_scene = deepcopy(scene if scene is not None else self.scene or default_scene())
        if not {"table", "panda", "cube", "bin", "camera"}.issubset(new_scene):
            raise ValueError("Incomplete Panda scene")
        next_seed = int(seed if seed is not None else self.seed)
        rng = np.random.default_rng(next_seed)
        half_cube = np.array(new_scene["cube"]["size"]) / 2
        half_bin = np.array(new_scene["bin"]["size"]) / 2
        if not self.scene or not _same(_layout(new_scene), _layout(self.scene)):
            model, model_digest = compile_model(new_scene, self.path)
            data = mj.MjData(model)
            drive = PandaDrive(model)
            runtime = Runtime(model, data, contact_flags(model))
            session = WorldSession(runtime, drive)
            session.reset(next_config, new_scene, half_cube, half_bin, rng)
            self.model, self.model_digest, self.data = model, model_digest, data
            self.drive, self.runtime, self._session = drive, runtime, session
        else:
            self._session.reset(next_config, new_scene, half_cube, half_bin, rng)
        self.seed, self.rng = next_seed, rng
        self.scene, self.config = new_scene, next_config
        self._half_sizes = half_cube, half_bin
        self._custom_bounds = None
        self._rates = []
        self.frequency = self.config["frequency"]
        self._applied = self._rules()
        self._discard_views()
        return self.observe()

    def _freeze_evaluation(self):
        self._frozen = deepcopy((self.config, self.scene))
        self.drive._frozen = True

    def _rules(self):
        config = self.config
        if type(config["release_in_bin"]) is not bool:
            raise ValueError("Invalid release rule")
        return self.frequency, config["stable_time"], config["timeout"], config["release_in_bin"]

    def _discard_views(self):
        for key in self._views:
            vars(self).pop(key, None)

    def _sync(self):
        # Most callers never request mutable diagnostics. Keep their steps
        # entirely on the existing path unless an interactive edit is possible.
        if self._frozen is not None:
            return
        rules = self._rules()
        views = vars(self)
        if (
            self._applied == rules
            and self.drive._memory is None
            and views.keys().isdisjoint(self._views)
        ):
            return
        bounds = None
        if "half_cube" in views or "half_bin" in views:
            bounds = np.asarray(self.half_cube), np.asarray(self.half_bin)
        self._session.edit(
            rules,
            bounds=bounds,
            pick=views.get("pick"),
            place=views.get("place"),
            action=views.get("action"),
            evaluation=views.get("evaluation"),
        )
        if bounds is not None:
            self._custom_bounds = None if _same(bounds, self._half_sizes) else bounds
        if rules[0] != self._applied[0]:
            cycle = self.cycle
            if cycle and (not self._rates or self._rates[-1][0] != cycle):
                self._rates.append([cycle, float(self._applied[0])])
            if self._rates and self._rates[-1][1] == self.frequency:
                self._rates.pop()
            self.config["frequency"] = self.frequency
        self._applied = rules

    def _advanced(self):
        # Old scripts retain a live evaluator, but a step replaces the action.
        vars(self).pop("action", None)
        if "evaluation" in vars(self):
            vars(self.evaluation).update(self._session.score()[0])

    @property
    def cycle(self):
        return self._session.cycle

    @cached_property
    def half_cube(self):
        return self._half_sizes[0].copy()

    @cached_property
    def half_bin(self):
        return self._half_sizes[1].copy()

    @cached_property
    def action(self):
        return list(self._session.observe().action)

    @cached_property
    def pick(self):
        return list(self._session.observe().pick)

    @cached_property
    def place(self):
        return list(self._session.observe().place)

    @cached_property
    def evaluation(self):
        return Evaluation(**self._session.score()[0])

    def observe(self):
        self._sync()
        return self._session.observe().record()

    def expert(self):
        config = self._frozen[0] if self._frozen else self.config
        return expert_action(self.observe(), config["pick_offset"], config["place_offset"])

    def step(self, action):
        self._sync()
        result = self._session.step(action)
        self._advanced()
        return result.record()

    def score(self):
        self._sync()
        task, reason = self._session.score()
        del task["release_valid"]
        return dict(task, success=reason == "success", reason=reason)

    def frame(self):
        self._sync()
        return self._session.frame()

    def step_frame(self, action):
        """Advance one control interval and return a complete, independently owned frame."""
        if action is None:
            raise ValueError("Expected XYZ and gripper gap in metres")
        self._sync()
        result = self._session.frame(action)
        self._advanced()
        return result

    def snapshot(self):
        self._sync()
        config, scene = self._frozen or (self.config, self.scene)
        state = dict(
            version=2,
            engine=mj.mj_versionString(),
            model=self.model_digest,
            scene=scene,
            seed=self.seed,
            config=config,
            rng=self.rng.bit_generator.state,
            **self._session.snapshot(),
        )
        if self._rates:
            state["control_rates"] = self._rates
        # Interactive scoring bounds do not modify the physical mesh. Preserve
        # them only when explicitly edited, keeping ordinary archives identical.
        if self._custom_bounds is not None:
            cube, box = self._custom_bounds
            state["scoring_bounds"] = {
                "cube": cube.tolist(),
                "bin": box.tolist(),
                "single_bin": box.dtype.type is np.float32,
            }
        return deepcopy(state)

    def restore(self, snapshot):
        """Reject partial or incompatible state without resetting the current run."""
        if self._frozen is not None:
            raise PermissionError("Cannot restore over a running evaluation")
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
        if snap["evaluation"].keys() != Evaluation.__dataclass_fields__.keys():
            raise ValueError("missing task state")
        if type(snap["evaluation"]["release_valid"]) is not bool:
            raise ValueError("invalid release state")
        config = _parameters(snap["config"])
        target = self
        # Recompile only when the frozen task differs from the active task.
        if (
            not _same(snap["scene"], self.scene)
            or not _same(config, self.config)
            or config["frequency"] != self._applied[0]
            or "scoring_bounds" in snap
            or self._custom_bounds is not None
        ):
            target = PandaWorld(snap["scene"], snap["seed"], config, self.path)
            if target.model_digest != snap["model"]:
                raise ValueError("robot asset changed")
            if "scoring_bounds" in snap:
                bounds = snap["scoring_bounds"]
                if type(bounds["single_bin"]) is not bool:
                    raise ValueError("Invalid scoring precision")
                target.half_cube = np.asarray(bounds["cube"], dtype=float)
                target.half_bin = np.asarray(
                    bounds["bin"], dtype=np.float32 if bounds["single_bin"] else float
                )
                target._sync()
        target._session.restore(snap)
        self._discard_views()
        if target is not self:
            self.__dict__.update(vars(target))
        self.seed, self.rng = snap["seed"], rng
        self.frequency = config["frequency"]
        self._rates = snap.get("control_rates", [])
        return self.observe()
