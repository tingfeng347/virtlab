"""Portable projects and experiments, with allowlisted data and explicit dependencies."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .jobs import ACTIVE, folder, jobs, metrics
from .project import Project
from .runs import environment
from .storage import atomic, child, digest, encode, now

FORMAT = "virtlab/1"
SECRET = re.compile(r"api[_ -]?key|token|password|secret|authorization|credential", re.I)
JOB_FILE = re.compile(r"jobs/(?:BC|PPO)_\d+/(?:checkpoints/)?[\w.-]+\.json$")
ASSET_FILE = re.compile(r"assets/[\w./ -]+\.(?:mjcf|xml|urdf|png|stl|obj|msh|skn|bin)$", re.I)


def _check(data):
    if isinstance(data, dict):
        for k, v in data.items():
            if SECRET.search(k):
                raise ValueError("导出内容含有密钥字段")
            _check(v)
    elif isinstance(data, list):
        for item in data:
            _check(item)
    elif isinstance(data, str) and re.search(r"(?:sk-[A-Za-z0-9_-]{16,}|Bearer\s+\S{8,})", data):
        raise ValueError("导出内容可能包含密钥")


def export(project, path, *, run=None, job=None, include_assets=False):
    """A full bundle includes the chosen run's lineage and exact training inputs."""
    path = Path(path)
    revisions = []
    for edit in project.history():
        state = project.state(edit["id"])
        revisions.append(
            {
                "author": edit["author"],
                "created": edit["created"],
                "edit": edit["changes"],
                "state": state,
            }
        )
    data = dict(
        format=FORMAT,
        name=project.name,
        revisions=revisions,
        env=environment(),
        files={},
        events=project.events(100000)[::-1],
        runs=[],
        jobs=[],
        dependencies=[],
    )
    files = {}
    required = set()

    def collect(rid):
        if rid in required:
            return
        required.add(rid)
        row = project.run(rid)
        if parent := row["definition"].get("parent"):
            collect(parent)
        data["runs"].append(row)

    if run:
        collect(run)
        source = project.runs(run)[0]["definition"].get("source")
        if not job and isinstance(source, dict):
            job = source.get("job")
    if job:
        task = next((t for t in jobs(project) if t["id"] == job), None)
        if not task or task["status"] in ACTIVE:
            raise ValueError("请先暂停训练并等待写入检查点")
        for d in task["definition"]["demos"]:
            collect(d["id"])
        data["jobs"].append({**task, "pid": None, "error": None, "metrics": metrics(project, job)})
        for p in folder(project, job).rglob("*.json"):
            key = p.relative_to(project.root).as_posix()
            if not JOB_FILE.fullmatch(key) or p.is_symlink():
                continue
            content = child(project.root, key).read_bytes()
            _check(json.loads(content))
            files[key] = content
    for row in revisions:
        robot = row["state"]["robot"]
        if not robot or robot["path"] in {d["path"] for d in data["dependencies"]}:
            continue
        data["dependencies"].append(
            {
                "path": robot["path"],
                "digest": robot["digest"],
                "name": robot["name"],
                "included": include_assets,
            }
        )
        if include_assets:
            base = child(project.root, robot["path"]).relative_to(project.root)
            if base.parts[0] != "assets" or len(base.parts) < 3:
                raise ValueError("Invalid asset folder")
            for p in child(project.root, Path(*base.parts[:2])).rglob("*"):
                key = p.relative_to(project.root).as_posix()
                if p.is_file() and ASSET_FILE.fullmatch(key) and not p.is_symlink():
                    files[key] = child(project.root, key).read_bytes()
    data["files"] = {k: hashlib.sha256(b).hexdigest() for k, b in files.items()}
    data["type"] = "experiment" if job or run else "project"
    _check(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / "bundle"
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            z.writestr("manifest.json", encode(data))
            for key, blob in files.items():
                z.writestr(key, blob)
        os.replace(tmp, path)
    return path


def unpack(path, destination):
    destination = Path(destination).expanduser().absolute()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging, ZipFile(path) as z:
        tmp = Path(staging) / "restore"
        if len(z.infolist()) > 10000 or sum(i.file_size for i in z.infolist()) > 1024**3:
            raise ValueError("Bundle exceeds import limits")
        data = json.loads(z.read("manifest.json"))
        if data["format"] != FORMAT or not data["revisions"]:
            raise ValueError("Unsupported bundle")
        if sorted(z.namelist()) != sorted(["manifest.json", *data["files"]]):
            raise ValueError("Unexpected files")
        for key, sha in data["files"].items():
            if not (JOB_FILE.fullmatch(key) or ASSET_FILE.fullmatch(key)):
                raise ValueError("Unexpected file type")
            content = z.read(key)
            if hashlib.sha256(content).hexdigest() != sha:
                raise ValueError(f"Checksum mismatch: {key}")
            atomic(child(tmp, key), content)
        obj = Project(tmp, create=True)
        obj.put("name", data["name"])
        obj.put("format", 1)
        obj.put("dependencies", data["dependencies"])
        with obj.connect(write=True) as db:
            for revision, r in enumerate(data["revisions"], 1):
                state = r["state"]
                sha = state.pop("digest")
                if revision != state.pop("revision") or sha != digest(state):
                    raise ValueError("Invalid revision history")
                if state["robot"]:
                    child(tmp, state["robot"]["path"]).relative_to(tmp.resolve() / "assets")
                db.execute(
                    "insert into revisions values (?,?,?,?,?,?)",
                    (revision, r["created"], r["author"], encode(r["edit"]), encode(state), sha),
                )
            for r in data["events"]:
                db.execute(
                    "insert into events values (?,?,?,?,?)",
                    (r["id"], r["created"], r["actor"], r["action"], encode(r["data"])),
                )
            for r in data["runs"]:
                import zlib

                payload = zlib.compress(
                    encode({"frames": r["frames"], "checkpoints": r["checkpoints"]}), 3
                )
                if (
                    hashlib.sha256(
                        encode([r["kind"], r["definition"], r["result"]]) + payload
                    ).hexdigest()
                    != r["digest"]
                ):
                    raise ValueError("Invalid run")
                db.execute(
                    "insert into runs values (?,?,?,?,?,?,?)",
                    (
                        r["id"],
                        r["created"],
                        r["kind"],
                        encode(r["definition"]),
                        encode(r["result"]),
                        payload,
                        r["digest"],
                    ),
                )
                if r["kind"] == "demo":
                    db.execute("insert into labels values (?,?)", (r["id"], encode(r["labels"])))
            for t in data["jobs"]:
                folder(obj, t["id"])
                db.execute(
                    "insert into jobs values(?,?,?,?,?,?,NULL,NULL,?)",
                    (
                        t["id"],
                        t["created"],
                        encode(t["definition"]),
                        t["status"],
                        "pause",
                        encode(t["progress"]),
                        now(),
                    ),
                )
                for m in t["metrics"]:
                    db.execute(
                        "insert into metrics values (?,?,?)", (t["id"], m["iteration"], encode(m))
                    )
        os.replace(tmp, destination)
    return Project(destination)


def capabilities(project):
    missing = [
        r for r in project.get("dependencies", []) if not child(project.root, r["path"]).is_file()
    ]
    runs = project.runs()
    return {
        "missing": missing,
        "playback": bool(runs),
        "runs": [
            {
                "id": r["id"],
                "branch": bool(project.run(r["id"])["checkpoints"])
                and not missing
                and r["definition"].get("env", {}).get("mujoco") == environment()["mujoco"]
                and r["kind"] != "robot",
            }
            for r in runs
        ],
        "resume": [
            t["id"]
            for t in jobs(project)
            if t["progress"] and t["status"] in ("paused", "interrupted", "stopped") and not missing
        ],
    }
