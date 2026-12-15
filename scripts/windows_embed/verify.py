"""Validate the cross-built package and read the finished archive back in full."""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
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
from packaging.utils import canonicalize_name


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(source, *args):
    return subprocess.check_output(["git", *args], cwd=source).decode().strip()


def check_pe(release, files):
    names = {f.name.lower() for f in files if f.suffix.lower() in (".dll", ".exe", ".pyd")}
    external = defaultdict(list)
    launchers = {"VirtLab.exe": 2, "VirtLab-CLI.exe": 3}
    exports = {"vl_advance", "vl_capture", "vl_restore", "vl_state_size", "vl_version"}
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
            pe.parse_data_directories(
                directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]]
            )
            for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", ()):
                dll = entry.dll.decode().lower()
                if dll not in names and not dll.startswith(("api-ms-", "ext-ms-")):
                    external[dll].append(key)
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
    )
    missing = [dll for dll in external if dll.startswith(required)]
    if missing:
        raise ValueError(f"Missing app libraries: {missing}")
    return {"pe_count": count, "system_imports": external}


def verify_deps(root, torch):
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
    if ("torch" in packages) != torch:
        raise ValueError("Wrong PyTorch variant")
    for name, dist in packages.items():
        for spec in dist.requires or []:
            req = Requirement(spec)
            if req.marker and not req.marker.evaluate(env):
                continue
            dep = packages.get(canonicalize_name(req.name))
            if dep is None or not req.specifier.contains(dep.version):
                raise ValueError(f"{name}: unsatisfied {spec}")
    return {key: dist.version for key, dist in packages.items()}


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
    target = release.with_suffix(".zip")
    # Avoid capturing build-machine mtimes and macOS extended attributes.
    when = time.gmtime(int(git(source, "log", "-1", "--format=%ct", "--", "virtlab")))[:6]
    with ZipFile(target, "x") as z:
        for f in files:
            entry = ZipInfo(f.relative_to(release.parent).as_posix(), date_time=when)
            entry.create_system = 0
            entry.external_attr = 0x20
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


def finalize(release, source, torch):
    root = release / "_internal"
    packages = verify_deps(root, torch)
    files = sorted(f for f in release.rglob("*") if f.is_file())
    check_paths(files, release)
    report = check_pe(release, files)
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
        native_sha256=digest(source / "native/runtime.cpp"),
        lock_sha256=digest(source / "uv.lock"),
        files_sha256=info,
        packages=packages,
        bytes=sum(f.stat().st_size for f in files),
    )
    report.update(archive(release, files, info, source))
    release.with_suffix(".manifest.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"{len(files)} files, {report['pe_count']} x64 PEs, ZIP SHA-256 {report['zip_sha256']}")
