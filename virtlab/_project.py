"""UTF-8 document adapter for the C++ project domain. The host owns SQLite I/O."""

from __future__ import annotations

import ctypes as c
import json
from functools import lru_cache

from ._native import library


class Conflict(ValueError):
    """The selected revision or a human-owned field has changed."""


@lru_cache(maxsize=1)
def _api():
    core = library()
    core.vl_project_command.argtypes = [
        c.c_char_p,
        c.c_size_t,
        c.POINTER(c.c_void_p),
        c.POINTER(c.c_size_t),
    ]
    core.vl_project_command.restype = c.c_int
    core.vl_project_free.argtypes = [c.c_void_p]
    core.vl_project_free.restype = None
    return core


def command(op, *, default=None, **arguments):
    # Preserve insertion order for the human-visible diff. The storage layer
    # separately canonicalises persisted data before computing its digest.
    encoder = json.JSONEncoder(
        ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=default
    )
    try:
        request = encoder.encode({"op": op, **arguments}).encode()
    except ValueError:
        # NaN and infinity have no JSON representation. A null numeric
        # field gets the same object-specific diagnostic from the core.
        # Do not coerce revisions, actions or the entire patch to null.
        if op not in ("validate", "plan"):
            raise
        key = "scene" if op == "validate" else "changes"
        if not isinstance(arguments[key], dict):
            raise
        arguments[key] = json.loads(json.dumps(arguments[key]), parse_constant=lambda _: None)
        request = encoder.encode({"op": op, **arguments}).encode()
    core = _api()
    response = c.c_void_p()
    size = c.c_size_t()
    status = core.vl_project_command(request, len(request), c.byref(response), c.byref(size))
    try:
        if not response.value:
            raise RuntimeError("Native project command failed")
        result = c.string_at(response, size.value)
    finally:
        core.vl_project_free(response)
    if status:
        raise {1: ValueError, 2: PermissionError, 3: Conflict}.get(status, RuntimeError)(result.decode())
    return json.loads(result)
