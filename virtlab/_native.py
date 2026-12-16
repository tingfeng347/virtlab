"""Process-local loader shared by the desktop, CLI and training workers."""

import ctypes
import platform
from functools import lru_cache
from pathlib import Path

_SUFFIX = {"Windows": ".dll", "Darwin": ".dylib"}.get(platform.system(), ".so")
RUNTIME_PATH = Path(__file__).with_name("physics") / ("virtlab_runtime" + _SUFFIX)


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    path = RUNTIME_PATH
    try:
        runtime = ctypes.CDLL(str(path))
        runtime.vl_platform_abi.argtypes = []
        runtime.vl_platform_abi.restype = ctypes.c_int
        if runtime.vl_platform_abi() != 1:
            raise RuntimeError("Incompatible VirtLab ABI. Rebuild with python scripts/build_native.py")
    except (AttributeError, OSError) as exc:
        raise RuntimeError(
            f"Missing or outdated VirtLab runtime at {path}. Run python scripts/build_native.py"
        ) from exc
    return runtime
