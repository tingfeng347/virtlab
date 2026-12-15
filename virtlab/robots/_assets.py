"""Read a closed set of local XML/mesh assets, then compile entirely from memory."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import mujoco as mj

GUARD = Callable[[Path], bool | None]
_MODELS = (Path(__file__).resolve().parent.parent / "models").resolve()
_BUILTINS = {
    "go2": _MODELS / "go2/go2.xml",
    "go2_menagerie": _MODELS / "go2/menagerie_go2.xml",
    "panda": _MODELS / "panda/panda.xml",
    "mjx_panda": _MODELS / "panda/mjx_panda.xml",
}
_MODEL_SUFFIXES = {".xml", ".mjcf", ".urdf"}
_ASSET_SUFFIXES = {
    "mesh": {".obj", ".stl", ".msh"},
    "texture": {".png"},
    "hfield": {".png", ".bin"},
    "skin": {".skn"},
}
_MAX_TOTAL = 512 * 1024**2
_MAX_XML = 8 * 1024**2


def builtin(name: str) -> Path:
    """Return a packaged model path without resolving arbitrary user path segments."""
    if name not in _BUILTINS:
        raise ValueError(f"Unknown robot {name!r}. Choose from {', '.join(_BUILTINS)}.")
    return _BUILTINS[name]


def _relative(name: str) -> PurePosixPath:
    relative = PurePosixPath(name)
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or any(c in name for c in (":", "\\", "\0"))
        or any(part.startswith(".") for part in relative.parts)
    ):
        raise PermissionError(f"External or hidden model dependency refused: {name!r}")
    return relative


def _xml(data: bytes) -> ET.Element:
    # External declarations and entities are outside the supported model dialect.
    text = data.decode("utf-8-sig")
    if "<!DOCTYPE" in text or "<!ENTITY" in text or "\0" in text:
        raise ValueError("Model must be UTF-8 XML without DTDs or entities")
    try:
        return ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid robot XML: {exc}") from exc


@dataclass
class Source:
    """Immutable source bytes and an in-memory, path-free derivative for MuJoCo."""

    path: Path
    guard: GUARD | None
    files: dict[str, bytes] = field(default_factory=dict)
    vfs: dict[str, bytes] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    root: ET.Element = field(init=False)
    format: str = field(init=False)
    digest: str = field(init=False)
    _total: int = 0

    @classmethod
    def read(cls, path: str | Path, guard: GUARD | None = None, *, on_format=None) -> Source:
        selected = Path(path).expanduser()
        if selected.is_symlink():
            raise PermissionError("Select the model directly, not through a symbolic link")
        if selected.suffix.lower() not in _MODEL_SUFFIXES:
            raise ValueError("Select an MJCF (.xml, .mjcf) or URDF model")
        source = cls(selected.resolve(strict=True), guard)
        source.root = _xml(source._load(PurePosixPath(source.path.name), _MODEL_SUFFIXES))
        if on_format and source.root.tag in ("mujoco", "robot"):
            # An .xml file can contain either format. Check the actual reader's
            # permission before following includes, meshes or material references.
            on_format("mjcf" if source.root.tag == "mujoco" else "urdf")
        if source.root.tag == "mujoco":
            source.format = "MJCF"
            source._expand(source.root)
        elif source.root.tag == "robot":
            source.format = "URDF"
            source._keep_urdf_visuals()
        else:
            raise ValueError("Expected a <mujoco> or <robot> document")
        source._resolve_assets()
        # The two upstream Go2 licenses differ, though the mesh bytes are identical.
        if source.path in _BUILTINS.values():
            for license_name in ("LICENSE", "LICENSE.menagerie"):
                candidate = source.path.parent / license_name
                if candidate.is_file():
                    source._load(PurePosixPath(license_name), {candidate.suffix.lower()})
        digest = hashlib.sha256()
        digest.update(source.path.name.encode() + b"\0")
        for name, data in sorted(source.files.items()):
            # License texts travel with the package but are not simulation inputs.
            if name not in {"LICENSE", "LICENSE.menagerie"}:
                digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
        source.digest = digest.hexdigest()
        return source

    def _load(self, relative: PurePosixPath, suffixes: set[str]) -> bytes:
        if relative.suffix.lower() not in suffixes:
            raise ValueError(f"Unsupported asset: {relative}")
        name = str(relative)
        if name in self.files:
            return self.files[name]
        path = self.path.parent / relative
        # Check every component, not just the final filename.
        resolved = path.resolve(strict=True)
        if resolved != path or not resolved.is_relative_to(self.path.parent):
            raise PermissionError(f"Model dependency escapes its directory: {relative}")
        if self.guard and self.guard(resolved) is False:
            raise PermissionError(f"Model file access denied: {relative}")
        limit = _MAX_TOTAL - self._total
        if suffixes == _MODEL_SUFFIXES:
            limit = min(limit, _MAX_XML)
        info = resolved.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit or len(self.files) >= 4096:
            raise ValueError(f"Asset is not a regular file or exceeds the import budget: {relative}")
        with resolved.open("rb") as stream:
            data = stream.read(info.st_size + 1)
        if len(data) != info.st_size:
            raise ValueError(f"Model changed during import at {relative}")
        self.files[name] = data
        self._total += len(data)
        return data

    def _expand(self, root: ET.Element) -> None:
        """Expand MJCF includes before inspecting any reference handed to MuJoCo."""
        included = {self.path.name}

        def expand(parent: ET.Element, folder: PurePosixPath, depth: int) -> None:
            if depth > 128:
                raise ValueError("Excessive MJCF nesting")
            for child in list(parent):
                if child.tag != "include":
                    expand(child, folder, depth + 1)
                    continue
                name = folder / _relative(child.get("file", ""))
                if str(name) in included:
                    raise ValueError(f"Duplicate or recursive MJCF include: {name}")
                included.add(str(name))
                doc = _xml(self._load(name, _MODEL_SUFFIXES))
                expand(doc, name.parent, depth + 1)
                index = list(parent).index(child)
                parent[index : index + 1] = list(doc)

        expand(root, PurePosixPath("."), 0)

    def _keep_urdf_visuals(self) -> None:
        settings = self.root.find("mujoco")
        if settings is None:
            settings = ET.SubElement(self.root, "mujoco")
        compiler = settings.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(settings, "compiler")
        compiler.set("discardvisual", "false")
        for visual in self.root.iter("visual"):
            for extra in visual.findall("material")[1:]:
                visual.remove(extra)
                if "Only the first URDF material per visual is used" not in self.warnings:
                    self.warnings.append("Only the first URDF material per visual is used")

    def _resolve_assets(self) -> None:
        # Compiler paths are consumed here. The compiler receives synthetic basenames,
        # all populated in its virtual filesystem, never paths supplied by an XML file.
        dirs: dict[str, PurePosixPath] = {}
        for compiler in self.root.iter("compiler"):
            for key in ("assetdir", "meshdir", "texturedir"):
                if key in compiler.attrib:
                    dirs[key] = _relative(compiler.attrib.pop(key))
        names: dict[str, str] = {}
        for elem in self.root.iter():
            if elem.tag in {"plugin", "extension", "attach", "include", "flexcomp"}:
                raise PermissionError(f"Unsupported external model feature: <{elem.tag}>")
            if elem.tag == "size" and any(
                k in elem.attrib for k in ("memory", "nstack", "njmax", "nconmax")
            ):
                raise ValueError("Explicit MuJoCo memory allocation overrides are unsupported")
            for attribute, name in list(elem.attrib.items()):
                key = attribute.lower()
                if key == "plugin":
                    raise PermissionError("Model plugins are not enabled")
                if not key.startswith("file") and key not in {
                    "meshdir",
                    "texturedir",
                    "assetdir",
                }:
                    continue
                if elem.tag not in _ASSET_SUFFIXES or key not in {"file", "filename"}:
                    raise PermissionError(f"Unsupported model reference: <{elem.tag} {attribute}=…>")
                directory = dirs.get(
                    "texturedir" if elem.tag == "texture" else "meshdir",
                    dirs.get("assetdir", PurePosixPath(".")),
                )
                relative = directory / _relative(name)
                data = self._load(relative, _ASSET_SUFFIXES[elem.tag])
                if self.format == "MJCF" and "name" not in elem.attrib:
                    elem.set("name", relative.stem)
                virtual = names.setdefault(str(relative), f"asset_{len(names)}{relative.suffix.lower()}")
                elem.set(attribute, virtual)
                self.vfs[virtual] = data

    def compile(self) -> mj.MjModel:
        if self.format == "MJCF":
            joints = {j.get("name") for j in self.root.iter("joint")}
            # The upstream standalone Go2 files deliberately omit a ground plane.
            world = self.root.find("worldbody")
            has_floor = any(g.get("type") == "plane" for g in self.root.findall("./worldbody/geom"))
            if world is not None and "FR_calf_joint" in joints and not has_floor:
                floor = ET.SubElement(
                    world,
                    "geom",
                    type="plane",
                    size="0 0 0.05",
                    friction="1 0.02 0.01",
                    rgba="0.73 0.75 0.8 1",
                )
                # Keep user-authored materials. Only known distribution XMLs receive
                # the workbench studio, including byte-for-byte project copies.
                hashes = json.loads((_MODELS / "sources.json").read_text(encoding="utf-8"))
                if hashlib.sha256(self.files[self.path.name]).hexdigest() in {
                    hashes[f"go2/{name}"]["sha256"] for name in ("go2.xml", "menagerie_go2.xml")
                }:
                    from ._studio import go2_studio

                    go2_studio(self.root, floor)
        return mj.MjModel.from_xml_string(ET.tostring(self.root, encoding="unicode"), assets=self.vfs)

    def pack(self, directory: str | Path) -> Path:
        """Atomically publish only the referenced original bytes under their digest."""
        destination = Path(directory).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / self.digest
        if target.is_symlink():
            raise PermissionError("Model package is a symbolic link")
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=destination) as temp:
                staging = Path(temp) / "model"
                for name, data in self.files.items():
                    path = staging / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as output:
                        output.write(data)
                try:
                    os.rename(staging, target)
                except OSError:
                    if not target.is_dir():
                        raise
        for name, data in self.files.items():
            existing = target / name
            if (
                existing.resolve() != existing
                or not existing.is_file()
                or existing.stat().st_size != len(data)
                or existing.read_bytes() != data
            ):
                raise ValueError(f"Existing robot package failed integrity check: {name}")
        return target / self.path.name
