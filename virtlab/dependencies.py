"""Bind archived models by source digest. Never substitute a similarly named robot."""

import re
from pathlib import Path

from .robots._assets import Source, builtin
from .storage import child


class MissingModel(ValueError):
    pass


def asset_path(root: Path, robot):
    rel = Path(robot["path"])
    if (
        len(rel.parts) != 3
        or rel.parts[:2] != ("assets", robot["digest"])
        or not re.fullmatch("[0-9a-f]{64}", robot["digest"])
    ):
        raise ValueError("Invalid model reference")
    file = child(root, str(rel))
    if file != root.resolve() / rel:
        raise ValueError("Model must be inside the project")
    return file


def model_source(project, robot):
    file = asset_path(project.root, robot)
    try:
        actual = Source.read(file)
        if actual.digest != robot["digest"]:
            raise ValueError("Model checksum mismatch")
    except (ValueError, OSError) as exc:
        raise MissingModel(f"{robot['name']} · {file.name} · {exc}") from exc
    return actual


def restore_builtin(project, robot, access):
    """Materialize a known installed model only when its original bytes still match."""
    for name in ("go2", "go2_menagerie", "panda", "mjx_panda"):
        path = builtin(name)
        if path.name != Path(robot["path"]).name:
            continue
        source = Source.read(path, **access._checks(path))
        if source.digest == robot["digest"]:
            return source.pack(project.root / "assets") == asset_path(project.root, robot)
    return False
