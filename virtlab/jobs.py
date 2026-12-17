"""Independent training workers. A job pins its scene, labels and demonstration hashes."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

from . import compute
from ._project import command
from .project import Project
from .storage import child, encode, now

ACTIVE = {"queued", "running", "pausing", "stopping"}
WORKERS = {}


def folder(project, job):
    if not re.fullmatch(r"(BC|PPO)_[0-9]+", job):
        raise ValueError("Invalid job ID")
    return child(project.root, "jobs/" + job)


def _update(db, job, **fields):
    fields["updated"] = now()
    db.execute(
        f"update jobs set {','.join(f'{k}=?' for k in fields)} where id=?", (*fields.values(), job)
    )


def _alive(pid):
    if not pid or pid < 0:
        return False
    proc = WORKERS.get(pid)
    if proc is not None:
        if proc.poll() is not None:
            WORKERS.pop(pid, None)
            return False
        return True
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _reconnect(project, row):
    if row["status"] not in ACTIVE or _alive(row["pid"]):
        return row
    # The worker can commit its final status between the read and the process
    # probe. Re-read while holding the write lock before marking anything lost.
    job = row["id"]
    with project.connect(write=True) as db:
        latest = db.execute("select * from jobs where id=?", (job,)).fetchone()
        changes = command(
            "job", event="lost", status=latest["status"], pid=latest["pid"], observed_pid=row["pid"]
        )
        if not changes:
            return latest
        status = changes["status"]
        reason = "训练进程启动失败" if status == "failed" else "训练进程意外退出"
        if latest["pid"]:
            reason += f" · jobs/{job}/worker.log"
        _update(db, job, error=reason, **changes)
        project.log(db, "worker", status, {"job": job, "error": reason})
        return db.execute("select * from jobs where id=?", (job,)).fetchone()


def jobs(project):
    with project.connect() as db:
        rows = list(db.execute("select * from jobs order by rowid"))
    items = []
    for original in rows:
        row = _reconnect(project, original)
        items.append(
            {
                **row,
                "definition": json.loads(row["definition"]),
                "progress": json.loads(row["progress"]),
            }
        )
    # Successful workers cleared their PID before exiting. Reap those children
    # too, including outstanding processes from a previously opened project.
    for pid, proc in list(WORKERS.items()):
        if proc.poll() is not None:
            WORKERS.pop(pid, None)
    return items


def get_job(project, job):
    for item in jobs(project):
        if item["id"] == job:
            return item
    raise KeyError(job)


def research_budget(project, submitted, seconds, storage_bytes):
    """Account for all workers started under one researcher's grant."""
    usage, lost = [], False
    if submitted:
        # Reconnect before reading the event log. A resumed worker cannot
        # determine the cost of an interrupted partial iteration.
        for task in jobs(project):
            if task["id"] in submitted:
                usage.append(
                    {
                        "status": task["status"],
                        "actor": task["definition"].get("actor"),
                        "seconds": task["progress"].get("seconds"),
                        "bytes": task["progress"].get("training_bytes"),
                    }
                )
        with project.connect() as db:
            events = db.execute(
                "select data from events where actor='worker' and action in ('interrupted','failed')"
            )
            lost = any(json.loads(row["data"]).get("job") in submitted for row in events)
    return command(
        "job",
        event="balance",
        usage=usage,
        lost=lost,
        count=len(submitted),
        seconds=seconds,
        bytes=storage_bytes,
    )


def metrics(project, job):
    with project.connect() as db:
        return [
            json.loads(row[0])
            for row in db.execute("select data from metrics where job=? order by iteration", (job,))
        ]


def verified_policy(project, job, metric=None, *, final=False):
    """Freeze a policy and check it against the database before using it."""
    from .learning import load_policy

    name = "initial.json" if metric is None else ("policy.json" if final else metric["checkpoint"])
    policy = load_policy(child(folder(project, job), name))
    if metric is not None and (
        policy.sha256 != metric["policy_sha256"]
        or policy.iteration != metric["iteration"]
        or policy.algorithm != metric["algorithm"]
    ):
        raise ValueError(f"检查点校验失败 · Checkpoint checksum failed · {job}")
    return policy


def verify_initial(initial, target, expected):
    if (
        initial.iteration != 0
        or initial.algorithm != target.algorithm
        or initial.training_id != target.training_id
        or (expected and initial.sha256 != expected)
    ):
        raise ValueError("初始策略校验失败 · Initial policy checksum failed")


def snapshot(project, job, *, initial=False, iteration=None):
    """Resolve and verify the exact same checkpoint for evaluation and export."""
    if initial and iteration is not None:
        raise ValueError("Select either initial weights or an iteration")
    task = get_job(project, job)
    progress = task["progress"]
    if not progress:
        raise ValueError("尚无可评测的检查点 · No checkpoints available")
    metric = progress
    if iteration is not None:
        metric = next((m for m in metrics(project, job) if m["iteration"] == iteration), None)
        if not metric:
            raise ValueError(f"Unknown iteration: {iteration}")
    final = not initial and iteration is None and task["status"] == "completed"
    policy = verified_policy(project, job, metric, final=final)
    file = "policy.json" if final else metric["checkpoint"]
    if initial:
        start = verified_policy(project, job)
        verify_initial(start, policy, progress.get("initial_sha256"))
        policy, file = start, "initial.json"
    source = {"job": job, "iteration": policy.iteration, "file": file, "policy_sha256": policy.sha256}
    return policy, task["definition"]["state"], source


def evaluate(project, job, seeds, *, initial=False, iteration=None):
    from . import runs

    policy, state, source = snapshot(project, job, initial=initial, iteration=iteration)
    return runs.evaluate(project, policy.as_dict(), seeds, state=state, source=source)


def _spawn(project, job):
    directory = folder(project, job)
    directory.mkdir(exist_ok=True, parents=True)
    cmd = compute.cli_command("--project", str(project.root), "worker", job)
    kwargs = (
        {"start_new_session": True}
        if os.name != "nt"
        else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    )
    env = {
        **os.environ,
        "PYINSTALLER_RESET_ENVIRONMENT": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    if sys.platform == "win32" and not getattr(sys, "frozen", False) and sys.prefix != sys.base_prefix:
        # Match CPython's multiprocessing.popen_spawn_win32. The venv redirector
        # has its own PID, but the scheduler must track the interpreter doing the work.
        kwargs["executable"] = str(Path(sys._base_executable).with_name(Path(cmd[0]).name))
        env["__PYVENV_LAUNCHER__"] = cmd[0]
    with child(directory, "worker.log").open("ab") as log:
        return subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            env=env,
            cwd=Path(__file__).resolve().parents[1],
            **kwargs,
        )


def _launch(db, project, job):
    # Insertion/resume and assigning the owner are a single transaction. A
    # worker opening the project waits for that transaction before it claims it.
    try:
        proc = _spawn(project, job)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        error = f"训练进程启动失败 · {exc}"
        _update(db, job, status="failed", error=error, pid=None)
        project.log(db, "worker", "failed", {"job": job, "error": error})
        return error  # Commit the failure before notifying the caller.
    WORKERS[proc.pid] = proc
    _update(db, job, pid=proc.pid)
    return None


def _training_options(algorithm, options, reward):
    from .learning.train import _options

    if options is not None and not isinstance(options, dict):
        raise ValueError("Expected an options object")
    values = dict(options or {})
    if "learning_rate" in values and type(values["learning_rate"]) not in (int, float):
        raise ValueError("Expected a numeric learning_rate")
    if "batch_size" in values and type(values["batch_size"]) is not int:
        raise ValueError("Expected an integer batch_size")
    if algorithm == "ppo":
        override = values.get("reward", {})
        if not isinstance(override, dict) or not isinstance(reward, dict):
            raise ValueError("Expected a reward object")
        weights = {**reward, **override}
        if any(type(w) not in (int, float) or abs(w) > 1e6 for w in weights.values()):
            raise ValueError("Expected numeric reward weights in [-1e6, 1e6]")
        values["reward"] = weights
    # Pin effective defaults in the job itself, including the reward terms.
    return _options(algorithm, values)


def _selected(db, required=()):
    from .learning.episodes import observations

    rows = db.execute(
        """select id, digest, definition, labels.data from runs join labels on run=id
           where kind='demo' order by runs.rowid"""
    )
    selected = []
    for row in rows:
        labels = json.loads(row["data"])
        if not labels.get("selected"):
            continue
        if required:
            protocol = json.loads(row["definition"]).get("state", {}).get("protocol", {})
            try:
                observations(protocol, required)
            except PermissionError as exc:
                raise PermissionError(f"{row['id']} · {exc}") from exc
        selected.append({"id": row["id"], "digest": row["digest"], "labels": labels})
    return selected


def selected_demos(project):
    with project.connect() as db:
        return _selected(db)


def submit(
    project,
    algorithm,
    *,
    seed=42,
    iterations=None,
    options=None,
    workers=1,
    actor="human",
    detached=True,
    budget=None,
    expected_revision=None,
    expected_demos=None,
):
    from .learning.episodes import observations
    from .learning.policy import INTERFACE
    from .learning.sampling import validate_workers
    from .runs import world_config

    validate_workers(workers)
    prepared = command(
        "job",
        event="prepare",
        actor=actor,
        algorithm=algorithm,
        iterations=iterations,
        # NumPy accepts integer seeds wider than a JSON uint64.
        seed=str(seed) if type(seed) is int else None,
        budget=budget,
    )
    iterations, budget = prepared["iterations"], prepared["budget"]
    state = project.state()
    observations(state["protocol"], INTERFACE["observations"])
    world_config(project, state)  # Validate imported Panda and its source digest.
    if options is not None and not isinstance(options, dict):
        raise ValueError("Expected an options object")
    config = dict(options or {})
    device = compute.select(config.pop("device", "cpu"))
    if device["device"] != "cpu":
        config["device"] = device["device"]
    options = _training_options(algorithm, config, state["reward"])
    with project.connect(write=True) as db:
        demos = _selected(db, INTERFACE["observations"]) if algorithm == "bc" else []
        revision = db.execute("select max(id) from revisions").fetchone()[0]
        queued = command(
            "job",
            event="admit",
            algorithm=algorithm,
            revision=revision,
            snapshot=state["revision"],
            expected_revision=expected_revision,
            demos=len(demos),
            demos_match=expected_demos is None or demos == expected_demos,
        )
        definition = dict(
            state=state,
            algorithm=algorithm,
            seed=seed,
            iterations=iterations,
            options=options,
            compute=device,
            execution={"workers": workers},
            actor=actor,
            demos=demos,
            budget=budget,
        )
        n = (
            db.execute("select max(cast(substr(id,instr(id,'_')+1) as integer)) from jobs").fetchone()[0]
            or 0
        )
        job = f"{algorithm.upper()}_{n + 1:03}"
        db.execute(
            "insert into jobs values (?,?,?,?,?,?,NULL,NULL,?)",
            (job, now(), encode(definition), queued["status"], queued["request"], encode({}), now()),
        )
        project.log(
            db, actor, "train", {"job": job, "demos": [d["id"] for d in demos], "iterations": iterations}
        )
        if detached:
            error = _launch(db, project, job)
        else:
            _update(db, job, pid=os.getpid())
            error = None
    if error:
        raise RuntimeError(error)
    if not detached:
        worker(project, job)
    return job


def request(project, job, action, *, expected_worker=None):
    if action not in ("pause", "resume", "stop"):
        raise ValueError(action)
    task = get_job(project, job)
    if action == "resume":
        compute.validate(task["definition"])
    error = None
    with project.connect(write=True) as db:
        row = db.execute("select status, pid, created from jobs where id=?", (job,)).fetchone()
        # Closing a different project may have taken a while. A replacement
        # worker (or a newly restored project) was not in the exit prompt.
        if expected_worker is not None and (
            row is None or (row["pid"], row["created"]) != expected_worker
        ):
            return
        changes = command("job", event="control", status=row["status"], action=action)
        if not changes:
            return
        _update(db, job, **changes)
        if changes["status"] == "queued":
            error = _launch(db, project, job)
        project.log(db, "human", action, {"job": job})
    if error:
        raise RuntimeError(error)


def _missed_metrics(directory, last, current):
    """The trainer saves the checkpoint before calling the database callback."""
    if current["iteration"] <= last + 1:
        return []
    from .learning import load_policy
    from .learning.train import _load_latest

    training_id = load_policy(directory / current["checkpoint"]).training_id
    recovered = []
    for iteration in range(last + 1, current["iteration"]):
        name = f"checkpoints/step_{iteration:06d}.json"
        state, _ = _load_latest([directory / name], training_id)
        metric = state["metrics"]
        if metric["iteration"] != iteration or metric["checkpoint"] != name:
            raise ValueError(f"检查点进度不匹配 · {name}")
        recovered.append(metric)
    return recovered


def worker(project: Project, job: str):
    with project.connect(write=True) as db:
        item = db.execute("select * from jobs where id=?", (job,)).fetchone()
        changes = item and command(
            "job", event="claim", status=item["status"], pid=item["pid"], worker=os.getpid()
        )
        if not changes:
            raise RuntimeError("Training is already owned or closed")
        _update(db, job, **changes)
    try:
        from .learning import load_policy, train
        from .runs import world_config

        args = json.loads(item["definition"])
        compute.validate(args)
        directory = folder(project, job)
        directory.mkdir(exist_ok=True, parents=True)
        demos = []
        for source in args["demos"]:
            row = project.run(source["id"])
            if row["kind"] != "demo" or row["digest"] != source["digest"]:
                raise ValueError("Invalid demonstration provenance")
            demos.append(row["frames"])
        progress = json.loads(item["progress"])
        last = progress.get("iteration", 0)
        if last:
            saved = directory / f"checkpoints/step_{last:06d}.json"
            if not saved.is_file() or load_policy(saved).sha256 != progress["policy_sha256"]:
                raise ValueError(f"最新检查点缺失或已更改，无法恢复训练状态 · {saved.name}")
        start = time.monotonic()
        start_elapsed = progress.get("seconds", 0)
        initial_sha = progress.get("initial_sha256")

        def update(data):
            nonlocal last, initial_sha
            seconds = start_elapsed + time.monotonic() - start
            if initial_sha is None and (directory / "initial.json").is_file():
                initial_sha = load_policy(directory / "initial.json").sha256
            data = {**data, "seconds": seconds, "initial_sha256": initial_sha}
            recovered = _missed_metrics(directory, last, data)
            budget = args["budget"]
            if budget.get("bytes"):
                size = sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())
                data["training_bytes"] = size
            with project.connect(write=True) as db:
                request = db.execute("select request from jobs where id=?", (job,)).fetchone()[0]
                for metric in [*recovered, data]:
                    db.execute(
                        "insert or replace into metrics values(?,?,?)",
                        (job, metric["iteration"], encode(metric)),
                    )
                _update(db, job, progress=encode(data))
                last = data["iteration"]
                decision = command(
                    "job",
                    event="checkpoint",
                    request=request,
                    budget=budget,
                    iteration=last,
                    iterations=args["iterations"],
                    seconds=seconds,
                    bytes=data.get("training_bytes", 0),
                )
                if decision["update"]:
                    _update(db, job, **decision["update"])
                return decision["continue"]

        config = world_config(project, args["state"])
        config["observations"] = args["state"]["protocol"]["observations"]
        train(
            args["algorithm"],
            directory,
            scene=args["state"]["scene"],
            config=config,
            demos=demos or None,
            seed=args["seed"],
            iterations=args["iterations"],
            options=args["options"],
            workers=args.get("execution", {}).get("workers", 1),
            callback=update,
            resume=bool(last) or any((directory / "checkpoints").glob("step_??????.json")),
        )
        with project.connect(write=True) as db:
            row = db.execute("select request, progress from jobs where id=?", (job,)).fetchone()
            changes = command(
                "job",
                event="finish",
                request=row["request"],
                iteration=json.loads(row["progress"]).get("iteration", 0),
                iterations=args["iterations"],
            )
            _update(db, job, **changes)
            project.log(db, "worker", changes["status"], {"job": job})
    except BaseException as exc:
        status = "failed" if isinstance(exc, Exception) else "interrupted"
        error = str(exc) or type(exc).__name__
        with project.connect(write=True) as db:
            _update(db, job, status=status, pid=None, error=error)
            project.log(db, "worker", status, {"job": job, "error": error})
        traceback.print_exc()
        raise
