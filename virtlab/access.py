"""Scope built-in and declarative plug-ins separately from per-user settings."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .storage import atomic, encode


def default_grants():
    return {
        key: dict(enabled=key != "gamepad", files="project", network=False, process=False)
        for key in ("mjcf", "urdf", "gamepad", "export")
    }


def plugin_manifest(path):
    """Third-party extensions can provide presets but cannot supply executable code."""
    p = Path(path)
    if p.stat().st_size > 65536:
        raise ValueError("Plugin descriptor too large")
    obj = json.loads(p.read_bytes())
    if not (
        isinstance(obj, dict)
        and set(obj) == {"id", "name", "type", "version", "config"}
        and re.fullmatch("[a-zA-Z0-9_-]{1,40}", obj["id"])
        and obj["id"] not in default_grants()
        and obj["type"] in ("box", "training")
        and isinstance(obj["name"], str)
        and obj["version"] == 1
        and isinstance(obj["config"], dict)
    ):
        raise ValueError("Expected a version 1 box or training preset")
    if obj["type"] == "box":
        from .physics import default_scene
        from .project import validate

        config = obj["config"]
        if config.keys() - {"size", "color", "mass", "friction", "fixed", "roughness", "position"}:
            raise ValueError("Invalid box fields")
        errors = validate({"box": {**default_scene()["cube"], **config}})
        if errors:
            raise ValueError(", ".join(errors))
    else:
        config = obj["config"]
        if not (
            config.keys() <= {"algorithm", "iterations", "seed"}
            and config["algorithm"] in ("ppo", "bc")
            and 1 <= config["iterations"] <= 1000
            and isinstance(config["seed"], int)
        ):
            raise ValueError("Invalid training preset")
    return obj


class Access:
    def __init__(self, project, grants=None):
        self.project = project
        self.grants = default_grants() if grants is None else grants

    def require(self, plugin, capability=None, path=None, *, selected=None):
        grant = self.grants.get(plugin, {})
        if not grant.get("enabled"):
            raise PermissionError(f"插件未启用 · {plugin}")
        if capability is None:
            return
        if capability in ("network", "process") and grant.get(capability) is True:
            return
        if capability == "files" and path:
            path = Path(path).resolve()
            from . import __file__ as package

            if grant.get("files") in ("project", "selected"):
                # Bundled macOS resources are symlinked from Frameworks to Resources.
                # Resolve both sides before comparing without permitting sibling folders.
                models = (Path(package).parent / "models").resolve()
                if path.is_relative_to(self.project.root) or path.is_relative_to(models):
                    return
                if (
                    selected
                    and grant["files"] == "selected"
                    and path.is_relative_to(Path(selected).resolve().parent)
                ):
                    return
        raise PermissionError(f"{plugin} · 未授权 {capability}")

    def _checks(self, path):
        key = "urdf" if str(path).lower().endswith(".urdf") else "mjcf"

        def guard(p):
            self.require(key, "files", p, selected=path)

        def on_format(actual):
            nonlocal key
            key = actual
            guard(path)

        guard(path)
        return {"guard": guard, "on_format": on_format}

    def source(self, path):
        """Read one snapshot under the current format and dependency grants."""
        from .robots._assets import Source

        return Source.read(path, **self._checks(path))

    def session(self, path, **options):
        from .robots import RobotSession

        return RobotSession(path, **self._checks(path), **options)

    def robot(self, path, *, save=False, **options):
        from .dependencies import asset_directory
        from .robots import import_robot

        if not save:
            return self.session(path, **options).report
        report = import_robot(path, asset_directory(self.project), **self._checks(path), **options)
        self.project.set_robot(report)
        return report


class Preferences:
    """Preferences are outside projects and excluded from every kind of export."""

    def __init__(self, directory=None):
        self.directory = Path(directory or Path.home() / ".virtlab")
        self.file = self.directory / "preferences.json"

    def read(self):
        return json.loads(self.file.read_bytes()) if self.file.is_file() else {}

    def save(self, data):
        from .archive import _check

        _check(data)
        atomic(self.file, encode(data))
