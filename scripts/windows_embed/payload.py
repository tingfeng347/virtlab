"""Build the Windows launcher icon and stage Python, app-local libraries and tracked assets."""

from __future__ import annotations

import csv
import importlib.metadata as meta
import re
import shutil
import subprocess
import zipfile
from io import BytesIO
from pathlib import Path
from struct import pack, unpack_from

from cabarchive import CabArchive
from PIL import Image


# A Windows .res file contains alignment-padded records, one RT_ICON per image
# and an RT_GROUP_ICON directory with ordinal IDs in place of file offsets.
def resource(kind, index, data):
    return (
        pack("<IIHHHHIHHII", len(data), 32, 65535, kind, 65535, index, 0, 0x1030 if kind else 0, 0, 0, 0)
        + data
        + b"\0" * (-len(data) % 4)
    )


def icon(png, output):
    stream = BytesIO()
    with Image.open(png) as image:
        image.save(stream, format="ICO", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    ico = stream.getvalue()
    group = bytearray(ico[:6])
    records = bytearray(resource(0, 0, b""))
    for i in range(unpack_from("<H", ico, 4)[0]):
        idx = 6 + i * 16
        size, offset = unpack_from("<II", ico, idx + 8)
        records.extend(resource(3, i + 1, ico[offset : offset + size]))
        group.extend(ico[idx : idx + 12] + pack("<H", i + 1))
    output.write_bytes(records + resource(14, 1, group))


def vc_runtime(where, redist):
    exe = redist.read_bytes()
    for match in re.finditer(b"MSCF\x00\x00\x00\x00", exe):
        start = match.start()
        length = unpack_from("<I", exe, start + 8)[0]
        outer = CabArchive(exe[start : start + length])
        for data in outer.values():
            if not data.buf.startswith(b"MSCF"):
                continue
            inner = CabArchive(data.buf)
            if "vcruntime140_threads.dll_amd64" not in inner:
                continue
            for name, dll in inner.items():
                if name.endswith(".dll_amd64") and name.startswith(
                    ("msvcp140", "concrt140", "vcruntime140")
                ):
                    (where / name.removesuffix("_amd64")).write_bytes(dll.buf)
            return
    raise RuntimeError("Microsoft x64 runtime payload missing")


def notices(where, sources, source):
    parts = [
        "VirtLab | Windows x64 | Embedded CPython 3.12.10",
        "JSON for Modern C++ 3.12.0 · https://github.com/nlohmann/json",
        (source / "native/JSON-LICENSE.txt").read_text(encoding="utf-8"),
        sources["python"],
        (where / "LICENSE.txt").read_text("utf-8", errors="replace"),
        "Microsoft Visual C++ Redistributable (x64, app-local CRT)",
        sources["vc"],
        "https://aka.ms/VCRedistLicense",
    ]
    for d in sorted(meta.distributions(path=[str(where)]), key=lambda d: d.name.lower()):
        url = (
            sources["torch"]
            if d.name.lower() == "torch"
            else f"https://pypi.org/project/{d.name}/{d.version}/"
        )
        parts.extend([f"{d.name} {d.version}", url])
        if d.name.lower() == "torch" and d.version.endswith("+cu132"):
            parts.extend(
                [
                    "NVIDIA CUDA Toolkit 13.2",
                    "https://docs.nvidia.com/cuda/archive/13.2.2/eula/index.html",
                    "NVIDIA cuDNN 9.26",
                    "https://docs.nvidia.com/deeplearning/cudnn/backend/v9.26.0/reference/eula.html",
                ]
            )
        for f in d.files or ():
            if (
                ".dist-info/" in str(f)
                and any(w in f.name.lower() for w in ("license", "copying", "notice"))
                and f.locate().is_file()
            ):
                parts.append(f.locate().read_text("utf-8", errors="replace"))
    (where / "virtlab/desktop/NOTICE.txt").write_text("\n\n".join(parts), encoding="utf-8")


def wheel_copy(stage, where):
    # Skip generated host scripts and Qt tools/plugins that require the Addons
    # wheel, QML or unrelated SQL client runtimes. VirtLab uses Qt Widgets.
    def ignore(folder, names):
        path = Path(folder).relative_to(stage).as_posix()
        excluded = {"__pycache__", ".DS_Store", "direct_url.json", "uv_cache.json"}
        if path == ".":
            excluded.update({".lock", "bin", "share"})
        if path == "PySide6":
            excluded.add("qml")
        if path in {"PySide6", "setuptools"}:
            excluded.update(f for f in names if f.endswith(".exe"))
        if path == "PySide6/plugins":
            excluded.update({"qmltooling", "designer", "sqldrivers", "platforminputcontexts"})
        if path == "PySide6/plugins/imageformats":
            excluded.add("qpdf.dll")
        return excluded

    shutil.copytree(stage, where, ignore=ignore, dirs_exist_ok=True)


def clean_records(where):
    # Relocated metadata should describe the actual payload.
    for record in where.glob("*.dist-info/RECORD"):
        with record.open(encoding="utf-8", newline="") as stream:
            rows = [row for row in csv.reader(stream) if (where / row[0]).is_file()]
        with record.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(rows)


def copy_release_inputs(source, where):
    # Do not recurse through a checkout containing user data, old libraries
    # or local preferences. The sample is a separate generated release input.
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", "virtlab"], cwd=source)
    entries = [Path(f) for f in paths.decode().split("\0") if f]
    sample = source / "build/example"
    for item in sample.rglob("*"):
        if item.is_symlink():
            raise ValueError(f"Linked sample entry: {item}")
        if item.is_file() and item.name != ".DS_Store":
            rel = item.relative_to(sample)
            if rel.as_posix() != "project.virtlab" and rel.parts[0] != "jobs":
                raise ValueError(f"Unexpected sample entry: {rel}")
            entries.append(item.relative_to(source))
    for entry in entries:
        src = source / entry
        if src.resolve() != src or not src.is_file():
            raise ValueError(f"Expected a regular release file: {entry}")
        dst = (
            where / entry
            if entry.parts[0] == "virtlab"
            else where / "virtlab/desktop/example" / src.relative_to(sample)
        )
        dst.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as incoming, dst.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)


def assemble(source, stage, release, python, vc, sources):
    where = release / "_internal"
    with zipfile.ZipFile(python) as archive:
        archive.extractall(where)
    wheel_copy(stage / "site", where)
    clean_records(where)
    vc_runtime(where, vc)
    copy_release_inputs(source, where)
    shutil.copyfile(stage / "virtlab_runtime.dll", where / "virtlab/physics/virtlab_runtime.dll")
    notices(where, sources, source)
