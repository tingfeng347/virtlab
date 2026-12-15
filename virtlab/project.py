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
PROTOCOL = dict(version=1, observations=list(OBSERVATIONS), timeout=10.0, stable_time=0.5)
DEFAULT_SIM = dict(timestep=0.002, frequency=50, gravity=-9.81)
FIELDS = {"name", "position", "rotation", "size", "color", "mass", "friction", "roughness", "fixed"}
SOURCES = ("mass", "friction", "inertia")


def validate(scene):
    """Independent geometric / inertial diagnostics, including the affected pair."""
    errors = []
    bounds = {}
    for key, item in scene.items():
        try:
            if not re.fullmatch(r"[a-zA-Z][a-zA-Z_0-9]{0,63}", key):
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
                if len(vector) != 3 or not all(math.isfinite(x) and abs(x) < 10000 for x in vector):
                    raise ValueError(field)
            if min(item["size"]) < 1e-4 or (item["kind"] == "bin" and min(item["size"]) <= 0.02):
                raise ValueError("size")
            if not (
                0 < item["mass"] <= 1e6 and 0 <= item["friction"] < 100 and 0 <= item["roughness"] <= 1
            ):
                raise ValueError("mass / friction / roughness")
            if "inertia" in item:
                i = item["inertia"]
                if (
                    not i
                    or len(i) != 3
                    or not all(math.isfinite(v) and v > 0 for v in i)
                    or 2 * max(i) > sum(i)
                ):
                    raise ValueError("inertia")
            if item["kind"] in ("box", "bin", "table"):
                import numpy as np
                import mujoco as mj

                q, matrix = np.empty(4), np.empty(9)
                mj.mju_euler2Quat(q, np.radians(item["rotation"]), "xyz")
                mj.mju_quat2Mat(matrix, q)
                axes = matrix.reshape(3, 3)
                bounds[key] = np.asarray(item["position"]), abs(axes) @ np.asarray(item["size"]) * 0.5
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            errors.append(f"{key} · {exc}")
    for key, (pos, half) in bounds.items():
        for other, (p, h) in bounds.items():
            if key >= other:
                continue
            overlap = half + h - abs(p - pos)
            if min(overlap) > 1e-6:
                errors.append(f"{key} ↔ {other} · 包围盒相交 {1000 * min(overlap):.1f} mm")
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
    def create(cls, path, name="桌面抓放"):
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
                simulation=DEFAULT_SIM,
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
                    "select id,created,author,cast(edit as text) as edit,digest from revisions"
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

    def preview(self, changes, *, actor="human"):
        if actor not in ("human", "modeler"):
            raise PermissionError(actor)
        state = self.state()
        scene = state["scene"]
        locked = set(state["protected"])
        conflicts, diffs = [], []
        for key, patch in changes.items():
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
                continue
            for field, value in patch.items():
                if field not in FIELDS:
                    raise ValueError(field)
                old = scene[key].get(field)
                if old == value:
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
        return dict(
            base=state["revision"], state=state, conflicts=conflicts, diff=diffs, errors=validate(scene)
        )

    def edit(self, changes, *, actor="human", base=None, allow_overlap=False):
        plan = self.preview(changes, actor=actor)
        if base is not None and base != plan["base"]:
            raise Conflict("场景已更新，请重新预览")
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
        state, old = self.state(), self.state(revision)
        for k in ("scene", "protected", "sources", "robot"):
            state[k] = old[k]
        return self._commit(state["revision"], state, "human", {"restore_scene": revision})

    def set_robot(self, report=None):
        state = self.state()
        if report:
            report = deepcopy(report)
            path = Path(report["path"]).resolve()
            report["path"] = str(path.relative_to(self.root))
            child(self.root / "assets", str(path.relative_to(self.root / "assets")))
        state["robot"] = report
        return self._commit(state["revision"], state, "human", {"robot": report and report["digest"]})

    def configure(self, *, simulation=None, protocol=None, reward=None, actor="human"):
        state = self.state()
        edit = {}
        if actor not in ("human", "researcher") or (actor != "human" and (simulation or protocol)):
            raise PermissionError("Only a person can confirm a new evaluation protocol")
        if protocol:
            if protocol.keys() - {"timeout", "stable_time", "observations"}:
                raise ValueError("Unknown protocol fields")
            rules = {**state["protocol"], **protocol}
            if not 0 < rules["stable_time"] < rules["timeout"] <= 120 or set(
                rules["observations"]
            ) - set(OBSERVATIONS):
                raise ValueError("Invalid protocol")
            rules["version"] += 1
            state["protocol"] = edit["protocol"] = rules
        if reward is not None:
            if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in reward.values()):
                raise ValueError("Invalid reward")
            state["reward"] = edit["reward"] = reward
        if simulation:
            sim = {**state["simulation"], **simulation}
            if sim.keys() - DEFAULT_SIM.keys() or not (
                0.0001 <= sim["timestep"] <= 0.01
                and 1 <= sim["frequency"] <= 500
                and -100 <= sim["gravity"] <= 100
            ):
                raise ValueError("Invalid simulation defaults")
            ratio = 1 / (sim["frequency"] * sim["timestep"])
            if ratio < 1 or abs(round(ratio) - ratio) > 1e-6:
                raise ValueError("每个控制周期必须包含整数个物理步")
            state["simulation"] = edit["simulation"] = sim
        return self._commit(state["revision"], state, actor, edit)

    def propose_protocol(self, patch):
        with self.connect(write=True) as db:
            self.log(db, "researcher", "protocol_proposal", patch)
