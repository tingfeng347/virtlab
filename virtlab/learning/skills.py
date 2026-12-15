"""Names point to immutable, content-addressed policy versions."""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

from ..storage import child, digest, now
from .policy import INTERFACE, Policy, load_policy
from .storage import read, write


def _name(name: str) -> str:
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 96 or not name.isprintable():
        raise ValueError("Invalid skill name")
    return name.strip()


class SkillLibrary:
    """Local project library, with one active version per human-readable name.

    An experiment embeds the result of resolve(...).as_dict() and its sha256,
    so subsequent publication under the same name cannot change that experiment.
    """

    def __init__(self, directory):
        self.root = Path(directory)

    def _active(self, name):
        # Unicode display names never become filesystem paths.
        return child(self.root, f"{digest(_name(name))}/active.json")

    def _read(self, name, version):
        if not isinstance(version, str) or not re.fullmatch("[0-9a-f]{64}", version):
            raise ValueError("Invalid skill version")
        path = child(self.root, f"{digest(_name(name))}/{version}.json")
        record = read(path)
        policy = load_policy(record["policy"])
        if record["name"] != _name(name) or policy.sha256 != version:
            raise ValueError("Skill version checksum mismatch")
        return record, policy

    def publish(self, name, policy) -> str:
        name = _name(name)
        if not isinstance(policy, Policy):
            policy = load_policy(policy)
        version = policy.sha256
        path = child(self.root, f"{digest(name)}/{version}.json")
        if not path.exists():
            write(path, {"name": name, "created": now(), "policy": policy.as_dict()})
        self._read(name, version)
        write(self._active(name), {"name": name, "version": version})
        return version

    def list(self) -> list[dict]:
        result = []
        for active in sorted(self.root.glob("*/active.json")):
            pointer = read(child(self.root, str(active.relative_to(self.root))))
            name = pointer["name"]
            if self._active(name) != active.resolve():
                raise ValueError("Invalid skill index")
            for path in sorted(active.parent.glob("*.json")):
                if path == active:
                    continue
                record, policy = self._read(name, path.stem)
                result.append(
                    {
                        "name": name,
                        "version": path.stem,
                        "policy_sha256": path.stem,
                        "active": path.stem == pointer["version"],
                        "created": record["created"],
                        "iteration": policy.iteration,
                        "algorithm": policy.algorithm,
                        "robot": INTERFACE["robot"],
                        "interface": deepcopy(INTERFACE),
                    }
                )
        return sorted(result, key=lambda r: (r["name"], not r["active"], r["created"]))

    def resolve(
        self,
        name,
        version=None,
        *,
        robot="panda",
        observations=None,
        frame="world-z-up",
        gripper="parallel-0.08m",
        action=None,
    ) -> Policy:
        name = _name(name)
        if version is None:
            pointer = read(self._active(name))
            if pointer["name"] != name:
                raise ValueError("Invalid skill index")
            version = pointer["version"]
        _, policy = self._read(name, version)
        supplied = {"robot": robot.lower(), "frame": frame, "gripper": gripper}
        if action is not None:
            supplied["action"] = list(action)
        for key, value in supplied.items():
            if value != INTERFACE[key]:
                raise ValueError(f"Incompatible skill {key}: expected {INTERFACE[key]}, got {value}")
        if observations is not None:
            missing = set(INTERFACE["observations"]) - set(observations)
            if missing:
                raise PermissionError(f"Missing skill observations: {sorted(missing)}")
        return policy
