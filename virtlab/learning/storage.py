"""Small data-only artefacts. A checkpoint is never executed or unpickled."""

import json
from pathlib import Path

from ..storage import atomic, encode


def write(path: Path, data: dict) -> None:
    atomic(path, encode(data))


def read(path: Path, limit=32 * 1024 * 1024) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"File too large: {path.name}")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise TypeError(f"Expected an object in {path.name}")
    return data
