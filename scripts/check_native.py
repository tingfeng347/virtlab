"""Build the C++ host and unit tests using this environment's pinned headers."""

import argparse
import subprocess
import sys
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verify(build: Path):
    build = build.resolve()
    build.mkdir(parents=True, exist_ok=True)
    scene = build / "tabletop.mjb"
    package = Path(mujoco.__file__).resolve().parent
    pattern = {"win32": "mujoco.dll", "darwin": "libmujoco*.dylib"}.get(sys.platform, "libmujoco.so*")
    library = next(package.glob(pattern), None)
    if not library:
        raise FileNotFoundError(f"No {pattern} in {package}")
    subprocess.run(
        [
            "cmake",
            "-S",
            ROOT,
            "-B",
            build,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_TESTING=ON",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DMUJOCO_LIBRARY={library}",
            f"-DVIRTLAB_TEST_SCENE={scene}",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", build, "--config", "Release", "--parallel", "4"], check=True)
    # A clean checkout has no installed VirtLab runtime. The fixture must
    # use exactly the same native code as the C++ host that will replay it.
    from virtlab import _native

    _native.RUNTIME_PATH = Path((build / "runtime-Release.txt").read_text(encoding="utf-8"))
    _native.library()
    from virtlab.physics import default_scene
    from virtlab.physics.model import compile_model

    model, _ = compile_model(default_scene())
    mujoco.mj_saveModel(model, str(scene))
    subprocess.run(["ctest", "--test-dir", build, "-C", "Release", "--output-on-failure"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build" / "native-tests")
    verify(parser.parse_args().build)
