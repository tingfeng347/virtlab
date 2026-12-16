"""The acceptance manifest must identify both sides of the runtime boundary."""

import hashlib
import re
from pathlib import Path

from virtlab._native import library
from virtlab.learning.verify import _provenance


def test_headers_and_loaded_functions_match_the_native_sources():
    root = Path(__file__).resolve().parents[1] / "native"
    symbols = re.compile(r"^VL_API\s+[^;{}]*?\b(vl_\w+)\s*\(", re.MULTILINE)

    def exported(extension):
        return {
            name
            for path in root.glob(extension)
            for name in symbols.findall(path.read_text(encoding="utf-8"))
        }

    declared = exported("*.h") | exported("*.hpp")
    assert declared == exported("*.cpp")
    assert {"vl_platform_abi", "vl_panda_sample", "vl_experiment_drive"} <= declared
    assert all(hasattr(library(), name) for name in declared)


def test_provenance_includes_loaded_runtime_and_bridges():
    data = _provenance()
    assert {"_experiments.py", "_project.py", "_native.py", "physics/_world.py"} <= set(
        data["files_sha256"]
    )
    assert {"native/exports.map", "native/api.h", "native/scene.cpp", "CMakeLists.txt"} <= set(
        data["build_sha256"]
    )
    assert data["runtime"]["native_abi"] == library().vl_platform_abi()
    binary = Path(library()._name)
    assert data["runtime"]["native_sha256"] == hashlib.sha256(binary.read_bytes()).hexdigest()
