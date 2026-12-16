"""Build the relocatable, C ABI VirtLab runtime against this interpreter's MuJoCo."""

import os
import platform
import shlex
import subprocess
import tempfile
from pathlib import Path

import mujoco
import nlohmann_json

ROOT = Path(__file__).resolve().parents[1]


def build() -> Path:
    include = Path(mujoco.__file__).resolve().parent / "include"
    sources = sorted((ROOT / "native").glob("*.cpp"))
    system = platform.system()
    suffix = {"Windows": ".dll", "Darwin": ".dylib"}.get(system, ".so")
    out = ROOT / "virtlab" / "physics" / ("virtlab_runtime" + suffix)
    with tempfile.TemporaryDirectory(dir=out.parent) as path:
        target = Path(path) / out.name
        if system == "Windows":
            command = [
                os.environ.get("CXX", "cl"),
                "/nologo",
                "/LD",
                "/std:c++20",
                "/DVIRTLAB_BUILD_RUNTIME",
                "/O2",
                "/fp:precise",
                "/utf-8",
                "/EHsc",
                f"/I{include}",
                f"/I{nlohmann_json.get_include()}",
                *map(str, sources),
                f"/Fe:{target}",
            ]
        else:
            command = shlex.split(os.environ.get("CXX", "c++")) + [
                "-std=c++20",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-fvisibility=hidden",
                "-dynamiclib" if system == "Darwin" else "-shared",
                "-I",
                str(include),
                "-I",
                str(nlohmann_json.get_include()),
                *map(str, sources),
                "-o",
                str(target),
            ]
            if system == "Darwin":
                command.append(f"-Wl,-install_name,@rpath/{out.name}")
            elif system == "Linux":
                command.append(f"-Wl,--version-script={ROOT / 'native/exports.map'}")
        subprocess.run(command, check=True, cwd=path)
        os.replace(target, out)
    return out


if __name__ == "__main__":
    print(build())
