"""Build an isolated offline Windows x64 folder on macOS. See README.md."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / "build"
PYTHON = "python-3.12.10-embed-amd64.zip"
TORCH_CPU = "torch-2.15.0+cpu-cp312-cp312-win_amd64.whl"
TORCH_CUDA = "torch-2.15.0+cu132-cp312-cp312-win_amd64.whl"
RELEASES = {
    None: "VirtLab-Windows-x64",
    TORCH_CPU: "VirtLab-Windows-x64-PyTorch",
    TORCH_CUDA: "VirtLab-Windows-x64-CUDA-13.2",
}
VC = "vc_redist.x64.exe"
SOURCES = {
    PYTHON: (
        "https://www.python.org/ftp/python/3.12.10/" + PYTHON,
        "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3",
    ),
    TORCH_CPU: (
        "https://download-r2.pytorch.org/whl/cpu/" + TORCH_CPU.replace("+", "%2B"),
        "5af9fb357790db09e62484b12032304f046c22c4b1895ca88c4cf5987ea369ca",
    ),
    TORCH_CUDA: (
        "https://download-r2.pytorch.org/whl/cu132/" + TORCH_CUDA.replace("+", "%2B"),
        "14424b1514fc10a8a2352710234869c9af86a9223b582c3767b7512ec038f979",
    ),
    VC: (
        "https://download.visualstudio.microsoft.com/download/pr/c5d455ba-0384-409f-a5c4-c8faba4b0205/"
        "7ACA0477C32519E54D888102ECF02495C8C05F83D61858A73BF75958DDC29835/VC_redist.x64.exe",
        "7aca0477c32519e54d888102ecf02495c8c05f83d61858a73bf75958ddc29835",
    ),
}


def fetch(name, offline):
    url, expected = SOURCES[name]
    target = BUILD / "download" / name
    target.parent.mkdir(exist_ok=True)
    if not target.is_file() and offline:
        raise FileNotFoundError(f"Offline input missing: {target}")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        local = target if target.is_file() else Path(tmp) / name
        if local != target:
            subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "3",
                    "--output",
                    local,
                    url,
                ],
                check=True,
            )
        with local.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise RuntimeError(f"SHA-256 mismatch for {name}")
        if local != target:
            local.replace(target)
    return target


def install(source, stage, torch, offline):
    uv = ["uv", "--no-config", *(["--offline"] if offline else [])]
    pip = [
        *uv,
        "pip",
        "install",
        "--python",
        sys.executable,
        "--only-binary",
        ":all:",
        "--require-hashes",
    ]
    subprocess.run([*pip, "--target", stage / "tools", "-r", HERE / "tools.lock"], check=True)
    requirements = stage / "requirements.txt"
    subprocess.run(
        [
            *uv,
            "export",
            "--locked",
            "--no-dev",
            "--no-emit-project",
            "--no-header",
            "--no-annotate",
            "--output-file",
            requirements,
        ],
        cwd=source,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    wheel = fetch(torch, offline) if torch else None
    if wheel:
        with requirements.open("a", encoding="utf-8") as stream:
            stream.write("\n" + (HERE / "torch.lock").read_text(encoding="utf-8"))
            stream.write(f"\ntorch @ {wheel.as_uri()} --hash=sha256:{SOURCES[torch][1]}\n")
    subprocess.run(
        [
            *pip,
            "--target",
            stage / "site",
            "--python-platform",
            "x86_64-pc-windows-msvc",
            "--python-version",
            "3.12",
            "-r",
            requirements,
        ],
        check=True,
    )
    return wheel


def compile_native(source, stage, release):
    from payload import icon

    zig = stage / "tools/ziglang/zig"
    # Strip the linker's path-dependent PDB ID from both launchers and the DLL.
    common = ["-target", "x86_64-windows-gnu", "-O2", "-g0", "-s"]
    icon(source / "build/VirtLab.png", stage / "VirtLab.res")
    for name, flags in (
        ("VirtLab-CLI.exe", ["-Wl,--subsystem,console"]),
        ("VirtLab.exe", ["-Wl,--subsystem,windows", "-DGUI"]),
    ):
        subprocess.run(
            [
                zig,
                "cc",
                *common,
                *flags,
                HERE / "launcher.c",
                stage / "VirtLab.res",
                "-o",
                release / name,
            ],
            cwd=stage,
            check=True,
        )
    subprocess.run(
        [
            zig,
            "c++",
            *common,
            "-std=c++20",
            "-DVIRTLAB_BUILD_RUNTIME",
            "-shared",
            "-ffp-contract=off",
            "-I",
            stage / "site/mujoco/include",
            "-I",
            stage / "tools/nlohmann_json/include",
            *sorted((source / "native").glob("*.cpp")),
            "-o",
            stage / "virtlab_runtime.dll",
        ],
        cwd=stage,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT, help="Git checkout with a release example and icon"
    )
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument(
        "--torch",
        action="store_const",
        dest="torch",
        const=TORCH_CPU,
        help="Include the pinned official PyTorch CPU wheel",
    )
    variant.add_argument(
        "--cuda",
        action="store_const",
        dest="torch",
        const=TORCH_CUDA,
        help="Include the official PyTorch CUDA 13.2 runtime for NVIDIA GPUs",
    )
    parser.add_argument("--offline", action="store_true", help="Use only previously cached files")
    args = parser.parse_args()
    source = args.source.resolve()
    if sys.platform != "darwin" or sys.version_info[:2] != (3, 12):
        parser.error("Use a macOS CPython 3.12 interpreter")
    for path in ("build/example/project.virtlab", "build/VirtLab.png", "native/runtime.cpp", "uv.lock"):
        if not (source / path).is_file():
            parser.error(f"Missing {source / path}. Prepare the release sample and icon first.")
    cache = BUILD / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    os.environ.update(
        UV_CACHE_DIR=str(cache / "uv"),
        UV_LINK_MODE="copy",
        UV_PYTHON_DOWNLOADS="never",
        ZIG_GLOBAL_CACHE_DIR=str(cache / "zig"),
        ZIG_LOCAL_CACHE_DIR=str(cache / "zig-local"),
        TMPDIR=str(cache),
        PYTHONDONTWRITEBYTECODE="1",
    )
    out = BUILD / f"windows-x64-{uuid.uuid4().hex[:12]}"
    with tempfile.TemporaryDirectory(dir=BUILD, prefix="windows-stage-") as scratch:
        stage = Path(scratch)
        result = stage / "result"
        release = result / RELEASES[args.torch]
        release.mkdir(parents=True)
        python, vc = fetch(PYTHON, args.offline), fetch(VC, args.offline)
        wheel = install(source, stage, args.torch, args.offline)
        sys.path.insert(0, str(stage / "tools"))
        from payload import assemble
        from verify import finalize

        compile_native(source, stage, release)
        urls = {"python": SOURCES[PYTHON][0], "vc": SOURCES[VC][0]}
        if wheel:
            urls["torch"] = SOURCES[args.torch][0]
        assemble(source, stage, release, python, vc, urls)
        finalize(release, source, wheel)
        result.rename(out)
    print(f"Verified archive and application files in {out}")


if __name__ == "__main__":
    main()
