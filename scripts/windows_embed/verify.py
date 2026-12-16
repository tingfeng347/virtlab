"""Validate the cross-built package and read the finished archive back in full."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.metadata as metadata
import json
import re
import shutil
import subprocess
import time
import unicodedata
from collections import defaultdict
from pathlib import PureWindowsPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pefile
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(source, *args):
    return subprocess.check_output(["git", *args], cwd=source).decode().strip()


def check_pe(release, files, native):
    names = {f.name.lower() for f in files if f.suffix.lower() in (".dll", ".exe", ".pyd")}
    external = defaultdict(list)
    delayed = defaultdict(list)
    launchers = {"VirtLab.exe": 2, "VirtLab-CLI.exe": 3}
    exports, implementations = set(), set()
    for path in native:
        functions = re.findall(r"^VL_API\s+[^;{}]*?\b(vl_\w+)\s*\(", path.read_text("utf-8"), re.M)
        (implementations if path.suffix == ".cpp" else exports).update(functions)
    if exports != implementations:
        raise ValueError(f"Native declarations differ from definitions: {exports ^ implementations}")
    if not {"vl_platform_abi", "vl_advance", "vl_restore"} <= exports:
        raise ValueError("Incomplete native API")
    runtime = "_internal/virtlab/physics/virtlab_runtime.dll"
    count = 0
    for f in files:
        if f.name.lower() not in names:
            continue
        count += 1
        key = f.relative_to(release).as_posix()
        with pefile.PE(str(f), fast_load=True) as pe:
            if pe.FILE_HEADER.Machine != 0x8664:
                raise ValueError(f"Non-x64 PE: {key}")
            imports = {"DIRECTORY_ENTRY_IMPORT": external, "DIRECTORY_ENTRY_DELAY_IMPORT": delayed}
            pe.parse_data_directories(
                directories=[pefile.DIRECTORY_ENTRY["IMAGE_" + kind] for kind in imports]
            )
            for kind, missing in imports.items():
                for entry in getattr(pe, kind, ()):
                    dll = entry.dll.decode().lower()
                    if dll not in names and not dll.startswith(("api-ms-", "ext-ms-")):
                        missing[dll].append(key)
            if key in launchers:
                pe.parse_data_directories(
                    directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_RESOURCE"]]
                )
                ids = {e.id for e in pe.DIRECTORY_ENTRY_RESOURCE.entries}
                if pe.OPTIONAL_HEADER.Subsystem != launchers.pop(key) or not {3, 14} <= ids:
                    raise ValueError(f"Wrong launch subsystem or missing icon: {key}")
            if key == runtime:
                pe.parse_data_directories(
                    directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]]
                )
                symbols = {s.name.decode() for s in pe.DIRECTORY_ENTRY_EXPORT.symbols}
                if symbols != exports:
                    raise ValueError(f"Unexpected runtime exports: {symbols}")
                exports.clear()
    if launchers or exports:
        raise ValueError("Missing desktop, CLI or native runtime")
    required = (
        "msvc",
        "vcrun",
        "vcomp",
        "qt6",
        "torch",
        "libiomp",
        "mujoco",
        "python",
        "shiboken",
        "pyside",
        "c10",
        "cublas",
        "cudart",
        "cudnn",
        "cufft",
        "cupti",
        "curand",
        "cusolver",
        "cusparse",
        "nvjitlink",
        "nvrtc",
        "nvtoolsext",
        "nvperf_host",
    )
    missing = sorted(dll for dll in external.keys() | delayed.keys() if dll.startswith(required))
    if missing:
        raise ValueError(f"Missing app libraries: {missing}")
    return {"pe_count": count, "system_imports": external, "delayed_imports": delayed}


def verify_deps(root, wheel):
    env = default_environment()
    env.update(
        sys_platform="win32",
        os_name="nt",
        platform_release="10",
        platform_system="Windows",
        platform_machine="AMD64",
        python_version="3.12",
        python_full_version="3.12.10",
        implementation_version="3.12.10",
        extra="",
    )
    packages = {canonicalize_name(d.name): d for d in metadata.distributions(path=[str(root)])}
    expected = str(parse_wheel_filename(wheel.name)[1]) if wheel else None
    actual = packages["torch"].version if "torch" in packages else None
    if actual != expected:
        raise ValueError(f"PyTorch version mismatch: expected {expected}, found {actual}")
    for name, dist in packages.items():
        for spec in dist.requires or []:
            req = Requirement(spec)
            if req.marker and not req.marker.evaluate(env):
                continue
            dep = packages.get(canonicalize_name(req.name))
            if dep is None or not req.specifier.contains(dep.version):
                raise ValueError(f"{name}: unsatisfied {spec}")
    return {key: dist.version for key, dist in packages.items()}


def verify_torch(wheel, info):
    # torch also loads DLLs dynamically, so the static PE import tables alone
    # cannot reveal a missing cuDNN engine. Compare the original wheel RECORD.
    if not wheel:
        return None
    with ZipFile(wheel) as z:
        record = next(name for name in z.namelist() if name.endswith(".dist-info/RECORD"))
        rows = csv.reader(z.read(record).decode("utf-8").splitlines())
        dlls = []
        licenses = []
        for path, checksum, _ in rows:
            if path.startswith("torch/lib/") and path.lower().endswith(".dll"):
                dlls.append(path)
            elif ".dist-info/licenses/" in path:
                licenses.append(path)
            elif path != "torch/version.py":
                continue
            sha = info.get("_internal/" + path)
            if not sha or checksum != "sha256=" + base64.urlsafe_b64encode(
                bytes.fromhex(sha)
            ).decode().rstrip("="):
                raise ValueError(f"Missing or changed wheel file: {path}")
    installed = {
        path.removeprefix("_internal/")
        for path in info
        if path.startswith("_internal/torch/lib/") and path.lower().endswith(".dll")
    }
    if installed != set(dlls):
        raise ValueError("Installed DLLs do not match the selected PyTorch wheel")
    if not licenses or "torch/lib/torch_cpu.dll" not in dlls:
        raise ValueError("Incomplete PyTorch wheel")
    cuda = parse_wheel_filename(wheel.name)[1].local == "cu132"
    if cuda != ("torch/lib/torch_cuda.dll" in dlls):
        raise ValueError("Unexpected CUDA runtime in PyTorch wheel")
    return {"name": wheel.name, "sha256": digest(wheel), "dlls": dlls, "licenses": licenses}


def check_paths(files, release):
    seen = set()
    for f in files:
        rel = f.relative_to(release).as_posix()
        identity = unicodedata.normalize("NFC", rel).casefold()
        if identity in seen or f.is_symlink():
            raise ValueError(f"Linked or conflicting path: {rel}")
        seen.add(identity)
        for part in rel.split("/"):
            if (
                PureWindowsPath(part).is_reserved()
                or part.endswith((" ", "."))
                or any(c in '<>:"\\|?*' or ord(c) < 32 for c in part)
            ):
                raise ValueError(f"Invalid Windows name: {rel}")
        if f.name in {".DS_Store", "uv_cache.json", "direct_url.json"} or f.suffix in {
            ".pyc",
            ".dylib",
            ".so",
        }:
            raise ValueError(f"Unexpected host file: {rel}")


def archive(release, files, info, source):
    # Keep the version suffix in directory names such as CUDA-13.2.
    target = release.with_name(release.name + ".zip")
    # Avoid capturing build-machine mtimes and macOS extended attributes.
    when = time.gmtime(int(git(source, "log", "-1", "--format=%ct", "--", "virtlab")))[:6]
    with ZipFile(target, "x") as z:
        for f in files:
            entry = ZipInfo(f.relative_to(release.parent).as_posix(), date_time=when)
            entry.create_system = 0
            entry.external_attr = 0x20
            entry.file_size = f.stat().st_size
            entry.compress_type = ZIP_DEFLATED
            with f.open("rb") as src, z.open(entry, "w") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
    with ZipFile(target) as z:
        if len(z.infolist()) != len(files):
            raise ValueError("Unexpected number of archive entries")
        for f in files:
            with z.open(f.relative_to(release.parent).as_posix()) as member:
                if (
                    hashlib.file_digest(member, "sha256").hexdigest()
                    != info[f.relative_to(release).as_posix()]
                ):
                    raise ValueError(f"ZIP content changed: {f}")
    sha = digest(target)
    target.with_suffix(".zip.sha256").write_text(sha + "  " + target.name + "\n")
    return {"zip_sha256": sha, "zip_bytes": target.stat().st_size}


def finalize(release, source, wheel):
    root = release / "_internal"
    packages = verify_deps(root, wheel)
    files = sorted(f for f in release.rglob("*") if f.is_file())
    check_paths(files, release)
    native = sorted(p for p in (source / "native").iterdir() if p.suffix in (".cpp", ".h", ".hpp"))
    report = check_pe(release, files, native)
    hashes = {p.name: digest(p) for p in native}
    info = {f.relative_to(release).as_posix(): digest(f) for f in files}
    for rel in git(source, "ls-files", "-z", "--", "virtlab").strip("\0").split("\0"):
        if info["_internal/" + rel] != digest(source / rel):
            raise ValueError(f"Changed source file: {rel}")
    sample = source / "build/example"
    for f in sample.rglob("*"):
        if f.is_file() and f.name != ".DS_Store":
            if info["_internal/virtlab/desktop/example/" + f.relative_to(sample).as_posix()] != digest(
                f
            ):
                raise ValueError(f"Changed sample file: {f}")
    report.update(
        source_commit=git(source, "rev-parse", "HEAD"),
        files=len(files),
        native_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        native_files_sha256=hashes,
        lock_sha256=digest(source / "uv.lock"),
        files_sha256=info,
        packages=packages,
        torch_wheel=verify_torch(wheel, info),
        bytes=sum(f.stat().st_size for f in files),
    )
    report.update(archive(release, files, info, source))
    release.with_name(release.name + ".manifest.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"{len(files)} files, {report['pe_count']} x64 PEs, ZIP SHA-256 {report['zip_sha256']}")
