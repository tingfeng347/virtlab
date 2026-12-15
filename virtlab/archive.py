"""Portable projects and experiments, with allowlisted data and explicit dependencies."""

from __future__ import annotations

import hashlib
import json
import os
import re
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .dependencies import MissingModel, asset_path, model_source
from .jobs import ACTIVE, folder, jobs, metrics
from .project import Project
from .runs import environment
from .storage import atomic, child, digest, encode, export_path, now, verify_run

FORMAT = "virtlab/1"
SECRET = re.compile(r"api[_ -]?key|token|password|secret|authorization|credential", re.I)
JOB_FILE = re.compile(r"jobs/(?:BC|PPO)_\d+/(?:checkpoints/step_\d{6}|initial|policy)\.json$")
SKILL_FILE = re.compile(r"skills/[0-9a-f]{64}/(?:active|[0-9a-f]{64})\.json$")
ASSET_FILE = re.compile(
    r"assets/[a-f0-9]{64}/(?:LICENSE(?:\.menagerie)?|[^:\\]+\.(?:mjcf|xml|urdf|png|stl|obj|msh|skn|bin))$",
    re.I,
)


def _check(data):
    if isinstance(data, dict):
        for k, v in data.items():
            if SECRET.search(k):
                raise ValueError("导出内容含有密钥字段")
            _check(v)
    elif isinstance(data, list):
        for item in data:
            _check(item)
    elif isinstance(data, str) and re.search(
        r"(?:sk-[A-Za-z0-9_-]{16,}|Bearer\s+\S{8,}|\b(?:api[_ -]?key|password|token)\s*[:=]\s*\S{6,})",
        data,
        re.I,
    ):
        raise ValueError("导出内容可能包含密钥")


def export(project, path, *, run=None, job=None, include_assets=False):
    """A full bundle includes the chosen run's lineage and exact training inputs."""
    path = export_path(project, path)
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
    # Only recognized versions and their active pointers are part of a project.
    from .learning import SkillLibrary

    for record in SkillLibrary(project.root / "skills").list():
        for file in [record["version"], "active"]:
            key = f"skills/{digest(record['name'])}/{file}.json"
            content = child(project.root, key).read_bytes()
            _check(json.loads(content))
            files[key] = content
    for state in [r["state"] for r in revisions] + [
        r["definition"]["state"] for r in data["runs"] + data["jobs"]
    ]:
        robot = state["robot"]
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
            source = model_source(project, robot)
            exported = source.files.copy()
            for name in ("LICENSE", "LICENSE.menagerie"):
                license_path = source.path.parent / name
                if name in robot.get("files", []):
                    if not license_path.is_file() or license_path.is_symlink():
                        raise ValueError(f"Missing model license: {name}")
                    exported[name] = license_path.read_bytes()
            for relative, content in exported.items():
                key = (Path(robot["path"]).parent / relative).as_posix()
                if not ASSET_FILE.fullmatch(key):
                    raise ValueError(f"Unsupported model dependency: {relative}")
                if key.lower().endswith((".xml", ".mjcf", ".urdf")):
                    _check(content.decode("utf-8-sig"))
                files[key] = content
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
        _check(data)
        for key, sha in data["files"].items():
            if not (JOB_FILE.fullmatch(key) or ASSET_FILE.fullmatch(key) or SKILL_FILE.fullmatch(key)):
                raise ValueError("Unexpected file type")
            if Path(key).as_posix() != key or ".." in Path(key).parts:
                raise ValueError("Unexpected file type")
            content = z.read(key)
            if hashlib.sha256(content).hexdigest() != sha:
                raise ValueError(f"Checksum mismatch: {key}")
            if key.endswith(".json"):
                _check(json.loads(content))
            target = child(tmp, key)
            if target.exists():
                raise ValueError("Duplicate file")
            atomic(target, content)
        obj = Project(tmp, create=True)
        obj.put("name", data["name"])
        obj.put("format", 1)
        obj.put("dependencies", data["dependencies"])
        from .learning import SkillLibrary

        SkillLibrary(tmp / "skills").list()
        for dep in data["dependencies"]:
            asset_path(tmp, dep)
            if dep["included"]:
                model_source(obj, dep)
        for row in data["runs"] + data["jobs"]:
            if robot := row["definition"]["state"]["robot"]:
                asset_path(tmp, robot)
        with obj.connect(write=True) as db:
            for revision, r in enumerate(data["revisions"], 1):
                state = r["state"]
                sha = state.pop("digest")
                if revision != state.pop("revision") or sha != digest(state):
                    raise ValueError("Invalid revision history")
                if state["robot"]:
                    asset_path(tmp, state["robot"])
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
                if not re.fullmatch(r"(RUN|EP|BR|ROBOT)_\d+", r["id"]):
                    raise ValueError("Invalid recording ID")
                raw = encode({"frames": r["frames"], "checkpoints": r["checkpoints"]})
                payload = zlib.compress(raw, 3)
                verify_run(r["kind"], r["definition"], r["result"], raw, payload, r["digest"])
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
                if t["status"] not in {"completed", "paused", "interrupted", "stopped", "failed"}:
                    raise ValueError("Invalid job state in bundle")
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
    """Report dependency failures per recording, not globally across scene revisions."""
    missing = {}
    seen = set()

    def available(ref):
        if not ref:
            return True
        path = ref["path"]
        if path not in seen:
            seen.add(path)
            try:
                model_source(project, ref)
            except MissingModel as error:
                missing[path] = {k: ref[k] for k in ("name", "path", "digest")}
                missing[path]["reason"] = str(error)
        return path not in missing

    for ref in project.get("dependencies", []):
        available(ref)
    active = available(project.state()["robot"])
    runs = []
    for row in project.runs():
        d = row["definition"]
        playback = available(d["state"]["robot"])
        checkpoints = project.run(row["id"])["checkpoints"]
        branch = (
            playback
            and d.get("env", {}).get("mujoco") == environment()["mujoco"]
            and row["kind"] != "robot"
            and any(cp.get("control") and cp.get("state") for cp in checkpoints.values())
        )
        runs.append({"id": row["id"], "playback": playback, "branch": branch})
    resume = []
    for task in jobs(project):
        ready = available(task["definition"]["state"]["robot"])
        if not ready or task["status"] not in ("paused", "interrupted", "stopped"):
            continue
        directory = folder(project, task["id"]) / "checkpoints"
        if task["progress"] and any(directory.glob("step_??????.json")):
            resume.append(task["id"])
    return {
        "missing": list(missing.values()),
        "active_model": active,
        "playback": any(row["playback"] for row in runs),
        "runs": runs,
        "resume": resume,
    }
