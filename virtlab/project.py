"""Versioned project edits. A proposal is checked again inside its committing transaction."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from ._project import Conflict, command
from .physics import default_scene
from .storage import Store, child, digest, encode, now

OBSERVATIONS = ("time", "joints", "ee", "grip", "pick", "place")
PROTOCOL = dict(
    version=1, observations=list(OBSERVATIONS), timeout=10.0, stable_time=0.5, release_in_bin=True
)
DEFAULT_SIM = dict(timestep=0.002, frequency=50, gravity=-9.81)


def simulation_defaults(values=None):
    return command("simulation", defaults=DEFAULT_SIM, values=values)


def validate(scene):
    """Return the native geometry, inertia and collision diagnostics."""
    return command("validate", scene=scene)


def repair(scene):
    return tuple(command("repair", scene=scene))


class Project(Store):
    @classmethod
    def create(cls, path, name="桌面抓放", *, simulation=None):
        state = command(
            "create",
            scene=default_scene(),
            protocol=PROTOCOL,
            defaults=DEFAULT_SIM,
            simulation=simulation,
        )
        obj = cls(path, create=True)
        obj.put("format", 1)
        obj.put("name", name)
        obj._commit(0, state, "human", {"generator": "tabletop-v1"})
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
        return self._plan(changes, actor=actor, base=base, commit=False, allow_overlap=False)

    def _plan(self, changes, *, actor, base, commit, allow_overlap, editor_world=None):
        # JSON object keys are strings. Reject implicit numeric-to-string
        # conversions before serialisation can alias distinct input keys.
        if isinstance(changes, dict) and any(
            not isinstance(key, str) or (patch is not None and not isinstance(patch, dict))
            for key, patch in changes.items()
        ):
            raise ValueError("Invalid object patch")
        current = self.state()
        plan = command(
            "plan",
            state=current,
            changes=changes,
            actor=actor,
            base=base,
            commit=commit,
            allow_overlap=allow_overlap,
            required=dict.fromkeys(default_scene()),
        )
        if plan.pop("compile"):
            # The backend gets the last word on mesh, joint and camera names.
            from .runs import make_world

            state = plan["state"]
            try:
                robot = state["robot"]
                if robot and (robot["kind"] != "panda" or not robot["verified"]):
                    make_world(self, {**state, "robot": None})
                elif editor_world is not None and editor_world.scene == current["scene"]:
                    # The editor owns a stopped world at seed zero. Exercise the
                    # same native reset as a new world, restoring it even when
                    # the proposal fails or the revision loses a commit race.
                    from .runs import world_config

                    config = world_config(self, state)
                    config.pop("model_path", None)
                    if robot and robot["digest"] != editor_world.model_digest:
                        make_world(self, state)
                    else:
                        try:
                            editor_world.reset(scene=state["scene"], seed=0, config=config)
                        finally:
                            editor_world.reset(scene=current["scene"], seed=0, config=config)
                else:
                    make_world(self, state)
            except (ValueError, KeyError, RuntimeError, OSError, TypeError, AttributeError) as exc:
                plan["errors"].append(f"场景无法加载 · {exc}")
        return plan

    def edit(self, changes, *, actor="human", base=None, allow_overlap=False, _editor_world=None):
        plan = self._plan(
            changes,
            actor=actor,
            base=base,
            commit=True,
            allow_overlap=allow_overlap,
            editor_world=_editor_world,
        )
        if plan["errors"]:
            raise ValueError("\n".join(plan["errors"]))
        if not plan["diff"]:
            return plan["base"]
        return self._commit(plan["base"], plan["state"], actor, {"patch": changes, "diff": plan["diff"]})

    def restore_scene(self, revision):
        return self._restore(self.state(), revision)

    def _restore(self, state, revision, action=None):
        next_state = command("restore", state=state, old=self.state(revision), action=action)
        if next_state is None:
            return state["revision"]
        changes = {"restore_scene": revision}
        if action:
            changes["navigation"] = action
        return self._commit(state["revision"], next_state, "human", changes)

    def navigate_scene(self, action):
        state = self.state()
        history = [{"id": row["id"], "changes": row["changes"]} for row in self.history()]
        target = command("navigate", action=action, history=history)
        return None if target is None else self._restore(state, target, action)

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
        edit = command(
            "configure",
            state=state,
            base=base,
            actor=actor,
            protocol=protocol,
            simulation=simulation,
            reward=reward,
        )
        if reward is not None:
            from .learning.episodes import reward_weights

            reward_weights(reward)
        return self._commit(state["revision"], {**state, **edit}, actor, edit)

    @staticmethod
    def _rules(current, patch):
        return command("protocol", current=current, patch=patch)

    def propose_protocol(self, patch):
        self._rules(self.state()["protocol"], patch)
        with self.connect(write=True) as db:
            self.log(db, "researcher", "protocol_proposal", patch)
            return db.execute("select last_insert_rowid()").fetchone()[0]
