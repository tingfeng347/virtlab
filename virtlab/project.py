"""Versioned project edits. A proposal is checked again inside its committing transaction."""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from pathlib import Path

from .physics import default_scene
from .storage import Store, child, digest, encode, now

OBSERVATIONS = ("time", "joints", "ee", "grip", "pick", "place")
PROTOCOL = dict(
    version=1, observations=list(OBSERVATIONS), timeout=10.0, stable_time=0.5, release_in_bin=True
)
DEFAULT_SIM = dict(timestep=0.002, frequency=50, gravity=-9.81)
FIELDS = {
    "name",
    "position",
    "rotation",
    "size",
    "color",
    "mass",
    "inertia",
    "friction",
    "roughness",
    "fixed",
}
SOURCES = ("mass", "friction", "inertia")
RESERVED = {"project", "arm", "base", "gripper", "robot", "world", "floor"}


def simulation_defaults(values=None):
    if values is None:
        return DEFAULT_SIM.copy()
    if not isinstance(values, dict) or values.keys() - DEFAULT_SIM.keys():
        raise ValueError("Invalid simulation defaults")
    sim = {**DEFAULT_SIM, **values}
    if not (
        all(type(x) in (int, float) for x in sim.values())
        and 0.0001 <= sim["timestep"] <= 0.01
        and 1 <= sim["frequency"] <= 500
        and -100 <= sim["gravity"] <= 100
    ):
        raise ValueError("Invalid simulation defaults")
    if sim["frequency"] * sim["timestep"] > 1:
        raise ValueError("物理步长不能超过控制周期")
    return sim


def validate(scene):
    """Independent geometric / inertial diagnostics, including the affected pair."""
    errors = []
    bounds = {}
    for key, item in scene.items():
        try:
            if key in RESERVED or not re.fullmatch(r"[a-zA-Z][a-zA-Z_0-9]{0,63}", key):
                raise ValueError("id")
            if not item["name"].strip() or item["kind"] not in (
                "table",
                "box",
                "camera",
                "robot",
                "bin",
            ):
                raise ValueError("name / kind")
            if not re.fullmatch("#[0-9a-fA-F]{6}", item["color"]) or not isinstance(item["fixed"], bool):
                raise ValueError("color / fixed")
            for field in ("size", "position", "rotation"):
                vector = item[field]
                if (
                    not isinstance(vector, (list, tuple))
                    or len(vector) != 3
                    or not all(type(x) in (float, int) and abs(x) < 10000 for x in vector)
                ):
                    raise ValueError(field)
            if min(item["size"]) < 1e-4 or (item["kind"] == "bin" and min(item["size"]) <= 0.02):
                raise ValueError("size")
            if not (
                all(type(item[field]) in (int, float) for field in ("mass", "friction", "roughness"))
                and 0 < item["mass"] <= 1e6
                and 0 <= item["friction"] < 100
                and 0 <= item["roughness"] <= 1
            ):
                raise ValueError("mass / friction / roughness")
            if "inertia" in item:
                i = item["inertia"]
                if (
                    not isinstance(i, (list, tuple))
                    or len(i) != 3
                    or not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in i)
                    or 2 * max(i) > sum(i)
                ):
                    raise ValueError("inertia")
            if item["kind"] in ("box", "bin", "table"):
                import mujoco as mj
                import numpy as np

                q, matrix = np.empty(4), np.empty(9)
                mj.mju_euler2Quat(q, np.radians(item["rotation"]), "xyz")
                mj.mju_quat2Mat(matrix, q)
                axes = matrix.reshape(3, 3)
                bounds[key] = np.asarray(item["position"]), abs(axes) @ np.asarray(item["size"]) * 0.5
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
            errors.append(f"{key} · {exc}")
    for key, (pos, half) in bounds.items():
        for other, (p, h) in bounds.items():
            if key >= other:
                continue
            overlap = half + h - abs(p - pos)
            if min(overlap) > 1e-6:
                center = (np.maximum(pos - half, p - h) + np.minimum(pos + half, p + h)) / 2
                xyz = ", ".join(f"{v:z.4f}" for v in center)
                errors.append(
                    f"{key} ↔ {other} · 包围盒相交 {1000 * min(overlap):.1f} mm · 重叠中心 XYZ ({xyz}) m"
                )
    return errors


def repair(scene):
    """Fill only missing physical values. Preserve estimates and their source."""
    scene = deepcopy(scene)
    changed = {}
    for key, item in scene.items():
        patch = {}
        if not item.get("mass"):
            patch["mass"] = math.prod(item["size"]) * 1000.0
        if item.get("friction") is None:
            patch["friction"] = 0.6
        if "inertia" in item and not item["inertia"]:
            a, b, c = item["size"]
            patch["inertia"] = [
                patch.get("mass", item.get("mass")) * (u * u + v * v) / 12
                for u, v in [(b, c), (a, c), (a, b)]
            ]
        if patch:
            item.update(patch)
            changed[key] = patch
    return scene, changed


class Conflict(ValueError):
    pass


class Project(Store):
    @classmethod
    def create(cls, path, name="桌面抓放", *, simulation=None):
        simulation = simulation_defaults(simulation)
        obj = cls(path, create=True)
        obj.put("format", 1)
        obj.put("name", name)
        scene = default_scene()
        obj._commit(
            0,
            dict(
                scene=scene,
                protected=[],
                protocol=PROTOCOL,
                reward={},
                sources={k: dict.fromkeys(SOURCES, "estimated") for k in scene},
                robot=None,
                simulation=simulation,
            ),
            "human",
            {"generator": "tabletop-v1"},
        )
        return obj

    @property
    def name(self):
        return self.get("name")

    def state(self, revision=None):
        with self.connect() as db:
            row = db.execute(
                "select id,state,digest from revisions "
                + ("where id=?" if revision is not None else "order by id desc limit 1"),
                (revision,) if revision is not None else (),
            ).fetchone()
            if not row:
                raise ValueError("Missing project revision")
            state = json.loads(row["state"])
            if digest(state) != row["digest"]:
                raise ValueError("Scene checksum mismatch")
            return dict(**state, revision=row["id"], digest=row["digest"])

    def history(self):
        with self.connect() as db:
            return [
                dict(**r, changes=json.loads(r["edit"]))
                for r in db.execute(
                    "select id,created,author,cast(edit as text) as edit,digest from revisions order by id"
                )
            ]

    def _commit(self, base, state, author, changes):
        state = {k: v for k, v in state.items() if k not in ("digest", "revision")}
        with self.connect(write=True) as db:
            current = db.execute("select max(id) from revisions").fetchone()[0] or 0
            if base != current:
                raise Conflict("场景已更新，请重新预览")
            db.execute(
                "insert into revisions values(?,?,?,?,?,?)",
                (base + 1, now(), author, encode(changes), encode(state), digest(state)),
            )
            self.log(db, author, "revision", {"revision": base + 1, "changes": changes})
        return base + 1

    def preview(self, changes, *, actor="human", base=None):
        if actor not in ("human", "modeler"):
            raise PermissionError(actor)
        if not isinstance(changes, dict):
            raise ValueError("Expected an object of scene edits")
        state = self.state()
        if base is not None and base != state["revision"]:
            raise Conflict("场景已更新，请重新预览")
        scene = state["scene"]
        locked = set(state["protected"])
        conflicts, diffs = [], []
        for key, patch in changes.items():
            if not isinstance(key, str) or (patch is not None and not isinstance(patch, dict)):
                raise ValueError("Invalid object patch")
            if key not in scene:
                if not isinstance(patch, dict) or patch.get("kind") != "box":
                    raise ValueError("Only box primitives can be added")
                scene[key] = {"kind": "box"}
                state["sources"][key] = dict.fromkeys(SOURCES, "estimated")
                patch = {k: v for k, v in patch.items() if k != "kind"}
            if patch is None:
                if key in default_scene():
                    raise ValueError("The task references this object")
                if actor != "human" and any(k.startswith(key + ".") for k in locked):
                    conflicts.append(key)
                diffs.append([key, scene.pop(key), None])
                state["sources"].pop(key, None)
                locked = {k for k in locked if not k.startswith(key + ".")}
                continue
            for field, value in patch.items():
                if field not in FIELDS:
                    raise ValueError(field)
                old = scene[key].get(field)
                if field in scene[key] and old == value:
                    continue
                path = key + "." + field
                if actor == "human":
                    locked.add(path)
                elif path in locked:
                    conflicts.append(path)
                diffs.append([path, old, value])
                scene[key][field] = deepcopy(value)
                if field in SOURCES:
                    state["sources"][key][field] = "manual" if actor == "human" else "estimated"
        state["protected"] = sorted(locked)
        errors = validate(scene)
        if diffs and not conflicts and all("包围盒相交" in msg for msg in errors):
            # Check the composed model before making a change durable. A
            # well-formed box can still conflict with a joint, mesh or camera.
            from .runs import make_world

            try:
                robot = state["robot"]
                if robot and (robot["kind"] != "panda" or not robot["verified"]):
                    make_world(self, {**state, "robot": None})
                else:
                    make_world(self, state)
            except (ValueError, KeyError, RuntimeError, OSError, TypeError, AttributeError) as exc:
                errors.append(f"场景无法加载 · {exc}")
        return dict(base=state["revision"], state=state, conflicts=conflicts, diff=diffs, errors=errors)

    def edit(self, changes, *, actor="human", base=None, allow_overlap=False):
        plan = self.preview(changes, actor=actor, base=base)
        if plan["conflicts"]:
            raise Conflict("保留人工修改 · " + ", ".join(plan["conflicts"]))
        errors = plan["errors"]
        if actor == "human" and allow_overlap:
            errors = [e for e in errors if "包围盒相交" not in e]
        if errors:
            raise ValueError("\n".join(errors))
        if not plan["diff"]:
            return plan["base"]
        return self._commit(plan["base"], plan["state"], actor, {"patch": changes, "diff": plan["diff"]})

    def restore_scene(self, revision):
        return self._restore(self.state(), revision)

    def _restore(self, state, revision, action=None):
        old = self.state(revision)
        changes = {"restore_scene": revision}
        if action:
            changes["navigation"] = action
        keys = ("scene", "protected", "sources", "robot")
        if not action and all(state[k] == old[k] for k in keys):
            return state["revision"]
        for k in keys:
            state[k] = old[k]
        return self._commit(state["revision"], state, "human", changes)

    def navigate_scene(self, action):
        """Move through scene edits without touching protocol, reward or simulation settings.

        Reconstruct the cursor from immutable revisions so an undo followed by a
        new edit cannot bring back the abandoned branch on the next undo.
        """
        if action not in ("undo", "redo"):
            raise ValueError("Unknown history action")
        state = self.state()
        past, future = [], []
        for row in self.history():
            change = row["changes"]
            nav = change.get("navigation")
            if nav == "undo" and len(past) > 1:
                future.append(past.pop())
            elif nav == "redo" and future:
                past.append(future.pop())
            elif change.keys() & {"generator", "patch", "robot", "restore_scene"}:
                past.append(row["id"])
                future.clear()
        if action == "undo":
            if len(past) < 2:
                return None
            target = past[-2]
        else:
            if not future:
                return None
            target = future[-1]
        return self._restore(state, target, action)

    def set_robot(self, report=None):
        state = self.state()
        if report:
            report = deepcopy(report)
            path = Path(report["path"]).resolve()
            # Cross-platform archives verify the revision hash before restoring assets.
            report["path"] = path.relative_to(self.root).as_posix()
            child(self.root / "assets", str(path.relative_to(self.root / "assets")))
        if state["robot"] == report:
            return state["revision"]
        state["robot"] = report
        return self._commit(state["revision"], state, "human", {"robot": report and report["digest"]})

    def configure(self, *, simulation=None, protocol=None, reward=None, actor="human", base=None):
        state = self.state()
        if base is not None and base != state["revision"]:
            raise Conflict("Project changed. Reopen the evaluation rules.")
        edit = {}
        if actor not in ("human", "researcher") or (actor != "human" and (simulation or protocol)):
            raise PermissionError("Only a person can confirm a new evaluation protocol")
        if protocol:
            rules = self._rules(state["protocol"], protocol)
            rules["version"] += 1
            state["protocol"] = edit["protocol"] = rules
        if reward is not None:
            from .learning.episodes import reward_weights

            reward_weights(reward)
            state["reward"] = edit["reward"] = reward
        if simulation:
            state["simulation"] = edit["simulation"] = simulation_defaults(
                {**state["simulation"], **simulation}
            )
        return self._commit(state["revision"], state, actor, edit)

    @staticmethod
    def _rules(current, patch):
        if not isinstance(patch, dict) or patch.keys() - {"timeout", "stable_time", "observations"}:
            raise ValueError("Unknown protocol fields")
        rules = {**current, **patch}
        if (
            not all(type(rules[k]) in (float, int) for k in ("stable_time", "timeout"))
            or not 0 < rules["stable_time"] < rules["timeout"] <= 120
        ):
            raise ValueError("Require 0 < stability window < time limit ≤ 120 s")
        obs = rules["observations"]
        if (
            not isinstance(obs, list)
            or not all(v in OBSERVATIONS for v in obs)
            or len(set(obs)) != len(obs)
        ):
            raise ValueError("Invalid observation list")
        return rules

    def propose_protocol(self, patch):
        self._rules(self.state()["protocol"], patch)
        with self.connect(write=True) as db:
            self.log(db, "researcher", "protocol_proposal", patch)
            return db.execute("select last_insert_rowid()").fetchone()[0]
