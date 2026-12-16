"""Portable projects and experiments, with allowlisted data and explicit dependencies."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from . import bundle_limits, compute
from ._experiments import branch_checkpoint, can_branch_at
from ._project import command
from .dependencies import MissingModel, asset_path, model_source
from .jobs import ACTIVE, folder, jobs, metrics, verified_policy, verify_initial
from .project import Project
from .runs import Episode, environment
from .storage import atomic, child, digest, encode, export_path, now, verify_run

FORMAT = "virtlab/1"
_WINDOWS = os.name == "nt"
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


def _same_layout(recorded, sample):
    """Allow rounding in the four seeded offsets only. All other fields stay exact."""
    sample = dict(sample)
    for name in ("cube", "bin"):
        pos = recorded[name]["position"]
        for axis in (0, 1):
            if not math.isclose(pos[axis], sample[name]["position"][axis], rel_tol=0, abs_tol=1e-15):
                return False
        sample[name] = {**sample[name], "position": [*pos[:2], *sample[name]["position"][2:]]}
    return recorded == sample


class _TrainingLinks:
    """Find only compatible, exact policy versions. Never guess from a job name alone."""

    def __init__(self, project):
        self.project = project
        self.tasks = {task["id"]: task for task in jobs(project)}
        self.histories = {}
        self.links = {}

    def history(self, job):
        if job not in self.histories:
            self.histories[job] = metrics(self.project, job)
        return self.histories[job]

    def _matches(self, task, policy, definition, formal):
        from .learning import randomized_scene

        job, args = task["id"], task["definition"]
        if args["algorithm"] != policy.algorithm or not task["progress"]:
            return False
        try:
            state, recorded = args["state"], definition["state"]
            if any(state[k] != recorded[k] for k in ("simulation", "protocol", "robot")):
                return False
            if formal or recorded["scene"] != state["scene"]:
                sample = randomized_scene(state["scene"], definition["seed"], split="test")
                if not _same_layout(recorded["scene"], sample):
                    return False
            if policy.iteration == 0:
                if expected := task["progress"].get("initial_sha256"):
                    return expected == policy.sha256
                # Older projects only retained the learner ID in the files.
                initial = verified_policy(self.project, job)
                target = verified_policy(self.project, job, task["progress"])
                verify_initial(initial, target, None)
                return initial.sha256 == policy.sha256
            # An older checkpoint file may have been removed. The committed
            # digest still identifies the exact weights embedded in the run.
            metric = next((m for m in self.history(job) if m["iteration"] == policy.iteration), None)
            return bool(metric and metric["policy_sha256"] == policy.sha256)
        except (OSError, TypeError, ValueError, KeyError, IndexError):
            # Missing trainer files need not prevent playback of a recorded run.
            return False

    def resolve(self, row):
        from .learning import load_policy

        rid = row["id"]
        if rid in self.links:
            return self.links[rid]
        d = row["definition"]
        raw = d.get("policy")
        if not isinstance(raw, dict) or d.get("policy_sha256") != digest(raw):
            return None
        try:
            policy = load_policy(raw)
        except (ValueError, TypeError, AttributeError):
            return None
        source = d.get("source")
        source = source if isinstance(source, dict) else {}
        sha = policy.sha256
        if (
            source.get("policy_sha256", sha) != sha
            or source.get("iteration", policy.iteration) != policy.iteration
        ):
            return None
        declared = source.get("job") or self.links.get(d.get("parent"))
        matches = [
            key
            for key, task in self.tasks.items()
            if (not declared or key == declared)
            and self._matches(task, policy, d, row["kind"] == "evaluation")
        ]
        self.links[rid] = matches[0] if len(matches) == 1 else None
        return self.links[rid]


def _archive_index(data):
    """Send references only. Frames, policies and checkpoints stay with the storage adapter."""
    return command(
        "archive",
        focus=data.get("focus"),
        runs=[
            {
                "id": row["id"],
                "kind": row["kind"],
                "digest": row["digest"],
                "parent": row["definition"].get("parent"),
                "parent_sha256": row["definition"].get("parent_sha256"),
            }
            for row in data["runs"]
        ],
        jobs=[
            {
                "id": job["id"],
                "status": job["status"],
                "demos": [
                    {"id": demo["id"], "digest": demo["digest"]} for demo in job["definition"]["demos"]
                ],
            }
            for job in data["jobs"]
        ],
    )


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
        # Branch chains may outgrow the interpreter stack. Keep parents
        # ahead of children so a legacy child can inherit a policy link.
        chain = []
        while rid and rid not in required:
            required.add(rid)
            row = project.run(rid)
            chain.append(row)
            rid = row["definition"].get("parent")
        data["runs"].extend(reversed(chain))

    requested = set()
    if run or job:
        data["focus"] = run or job
        links = _TrainingLinks(project)
        if run:
            collect(run)
            # A branch may omit the source retained by its parent. A single-run
            # export never pulls in the rest of the evaluation batch.
            for record in data["runs"]:
                if linked := links.resolve(record):
                    requested.add(linked)
        if job:
            requested.add(job)
            for record in project.runs():
                source = record["definition"].get("source")
                if (
                    record["kind"] == "evaluation"
                    and isinstance(source, dict)
                    and source.get("job") == job
                    and links.resolve(record) == job
                ):
                    collect(record["id"])

    for job_id in sorted(requested):
        task = links.tasks.get(job_id)
        if not task or task["status"] in ACTIVE:
            raise ValueError("请先暂停训练并等待写入检查点")
        for d in task["definition"]["demos"]:
            collect(d["id"])
        data["jobs"].append({**task, "pid": None, "error": None, "metrics": links.history(job_id)})
        for p in folder(project, job_id).rglob("*.json"):
            key = p.relative_to(project.root).as_posix()
            if not JOB_FILE.fullmatch(key) or p.is_symlink():
                continue
            # Stream checkpoints into the temporary ZIP one at a time. A long
            # training run can contain up to 100,000 separate checkpoints.
            files[key] = child(project.root, key)
    _archive_index(data)
    # Do not leak unrelated episode labels or worker messages into a scoped bundle.
    data["events"] = [
        e
        for e in data["events"]
        if (e["action"] not in ("run", "annotate") or e["data"]["id"] in required)
        and ("job" not in e["data"] or e["data"]["job"] in requested)
    ]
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
    data["type"] = "experiment" if job or run else "project"
    _check(data)
    count = len(files) + 1
    bundle_limits.check(count, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / "bundle"
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            size = 0
            for key, source in files.items():
                if isinstance(source, Path):
                    bundle_limits.check(count, size + source.stat().st_size)
                    blob = source.read_bytes()
                    _check(json.loads(blob))
                else:
                    blob = source
                size += len(blob)
                bundle_limits.check(count, size)
                data["files"][key] = hashlib.sha256(blob).hexdigest()
                z.writestr(key, blob)
            manifest = encode(data)
            bundle_limits.check(count, size + len(manifest))
            z.writestr("manifest.json", manifest)
        os.replace(tmp, path)
    return path


def _publish(staged, destination):
    if not _WINDOWS or not destination.exists():
        staged.rename(destination)
        return
    # MoveFileEx cannot replace an existing directory, even an empty one.
    # Retain the folder selected in the Windows picker and its permissions.
    # Windows rename refuses to overwrite a racing file. Reveal the database
    # last so an interrupted copy is never presented as a complete project.
    if destination.is_symlink() or destination.is_junction() or any(destination.iterdir()):
        raise FileExistsError(destination)
    moved = []
    try:
        for path in sorted(staged.iterdir(), key=lambda p: p.name == "project.virtlab"):
            moved.append(path.rename(destination / path.name))
    except OSError:
        for path in reversed(moved):
            path.rename(staged / path.name)
        raise


def unpack(path, destination):
    destination = Path(destination).expanduser().absolute()
    if (
        destination.is_symlink()
        or destination.is_junction()
        or (destination.exists() and (not destination.is_dir() or any(destination.iterdir())))
    ):
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging, ZipFile(path) as z:
        tmp = Path(staging) / "restore"
        bundle_limits.check(len(z.infolist()), sum(i.file_size for i in z.infolist()))
        data = json.loads(z.read("manifest.json"))
        if data["format"] != FORMAT or not data["revisions"]:
            raise ValueError("Unsupported bundle")
        if sorted(z.namelist()) != sorted(["manifest.json", *data["files"]]):
            raise ValueError("Unexpected files")
        _check(data)
        layout = _archive_index(data)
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
                folder(obj, t["id"])
                db.execute(
                    "insert into jobs values(?,?,?,?,?,?,NULL,NULL,?)",
                    (
                        t["id"],
                        t["created"],
                        encode(t["definition"]),
                        t["status"],
                        t.get("request", "pause"),
                        encode(t["progress"]),
                        t.get("updated") or now(),
                    ),
                )
                for m in t["metrics"]:
                    db.execute(
                        "insert into metrics values (?,?,?)", (t["id"], m["iteration"], encode(m))
                    )
        if layout:
            obj.put("layout", layout)
        _publish(tmp, destination)
    return Project(destination)


def resume_status(project, task):
    """Distinguish restoring a trainer from retrying a job that never saved an update."""
    from .learning.train import _bc_inputs, _load_latest, _options, _training_id
    from .runs import world_config

    job, args = task["id"], task["definition"]
    path = None
    try:
        compute.validate(args)
        root = folder(project, job)
        paths = sorted((root / "checkpoints").glob("step_??????.json"))
        path = child(root, paths[-1].relative_to(root)) if paths else None
        progress = task["progress"]
        if progress:
            name = f"checkpoints/step_{progress['iteration']:06d}.json"
            if not paths or progress["checkpoint"] != name or not child(root, name).is_file():
                return "blocked", f"缺少最新检查点 · Missing checkpoint · {name}"
        elif not paths and (root / "policy.json").exists():
            return "blocked", "仅有策略权重，缺少训练状态 · Weights without trainer state"

        # Rebuild the original trainer identity just as a worker would. The
        # policy alone remains portable even when the optimizer cannot resume.
        state, algorithm = args["state"], args["algorithm"]
        config = world_config(project, state)
        config["observations"] = state["protocol"]["observations"]
        inputs, duration = None, float(config["timeout"])
        if algorithm == "bc":

            def frames(source):
                demo = project.run(source["id"])
                if demo["kind"] != "demo" or demo["digest"] != source["digest"]:
                    raise ValueError(f"示范已变更 · Demonstration changed · {source['id']}")
                return demo["frames"]

            _, duration, inputs = _bc_inputs((frames(d) for d in args["demos"]), duration, path)
        options = _options(algorithm, args["options"])
        if not paths and not progress:
            return "retry", ""

        identity = _training_id(
            algorithm, state["scene"], config, options, args["seed"], inputs, duration
        )
        # A worker may have saved a checkpoint just before the metrics commit.
        # In that case the newest file, not the last logged one, will be read.
        checkpoint, latest = _load_latest([path], identity)
        if progress:
            current = verified_policy(project, job, progress)
            if current.training_id != identity or latest.iteration < current.iteration:
                raise ValueError("Checkpoint does not match training progress")
        required = {"velocity"} if algorithm == "bc" else {"step", "m", "v"}
        if (
            not required <= checkpoint["optimizer"].keys()
            or not checkpoint["rng"]
            or checkpoint["metrics"]["iteration"] != latest.iteration
            or path.name != f"step_{latest.iteration:06d}.json"
        ):
            raise ValueError("Incomplete checkpoint")
        return "resume", ""
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, AttributeError) as error:
        prefix = f"检查点校验失败 · {path.name} · " if path else ""
        return "blocked", prefix + (str(error) or type(error).__name__)


def _branch_available(project, run):
    try:
        time = branch_checkpoint(run)
        if time is None:
            return False
        if "controller" not in run["definition"]:
            # Custom recordings lack the normal controller metadata. Restore
            # in memory to verify the actual physics clock, RNG and model.
            # Do not step or save the temporary branch.
            Episode.branch(project, run["id"], time, manual=True)
            return True
        return can_branch_at(run, time, manual=True)
    except (KeyError, TypeError, ValueError, OverflowError):
        # A viewable legacy recording can have an incomplete checkpoint index.
        return False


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
    links = _TrainingLinks(project)
    runs = []
    for row in project.runs():
        d = row["definition"]
        playback = available(d["state"]["robot"])
        run = project.run(row["id"])
        branch = (
            playback
            and d.get("env", {}).get("mujoco") == environment()["mujoco"]
            and row["kind"] != "robot"
            and _branch_available(project, run)
        )
        report = {"id": row["id"], "playback": playback, "branch": branch}
        if d.get("policy"):
            linked = links.resolve(row)
            report.update(training_job=linked, training_available=bool(linked))
        runs.append(report)
    recovery = {"resume": [], "retry": [], "resume_blocked": []}
    for task in links.tasks.values():
        robot = task["definition"]["state"]["robot"]
        ready = available(robot)
        if task["status"] not in ("paused", "interrupted", "stopped", "failed"):
            continue
        if ready:
            action, reason = resume_status(project, task)
        else:
            action, reason = "blocked", missing[robot["path"]]["reason"]
        if action == "blocked":
            recovery["resume_blocked"].append({"id": task["id"], "reason": reason})
        else:
            recovery[action].append(task["id"])
    return {
        "missing": list(missing.values()),
        "active_model": active,
        "playback": any(row["playback"] for row in runs),
        "runs": runs,
        **recovery,
    }
