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
    if not pid:
        return False
    proc = WORKERS.get(pid)
    if proc is not None:
        if proc.poll() is not None:
            WORKERS.pop(pid, None)
            return False
        return True
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        kernel.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def jobs(project):
    with project.connect() as db:
        rows = list(db.execute("select * from jobs order by rowid"))
    items = []
    for row in rows:
        item = {
            **row,
            "definition": json.loads(row["definition"]),
            "progress": json.loads(row["progress"]),
        }
        if item["status"] in ACTIVE and item["pid"] and not _alive(item["pid"]):
            with project.connect(write=True) as db:
                db.execute(
                    """update jobs set status='interrupted',pid=NULL where id=? and pid=?
                              and status in ('queued','running','pausing','stopping')""",
                    (item["id"], item["pid"]),
                )
                if db.execute("select changes()").fetchone()[0]:
                    item.update(status="interrupted", pid=None)
        items.append(item)
    return items


def get_job(project, job):
    for item in jobs(project):
        if item["id"] == job:
            return item
    raise KeyError(job)


def metrics(project, job):
    with project.connect() as db:
        return [
            json.loads(row[0])
            for row in db.execute("select data from metrics where job=? order by iteration", (job,))
        ]


def _launch(project, job):
    directory = folder(project, job)
    directory.mkdir(exist_ok=True, parents=True)
    cmd = [sys.executable]
    if not getattr(sys, "frozen", False):
        cmd.extend(["-m", "virtlab"])
    cmd.extend(["--project", str(project.root), "worker", job])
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
    with project.connect(write=True) as db:
        try:
            with open(directory / "worker.log", "ab") as log:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    env=env,
                    cwd=Path(__file__).resolve().parents[1],
                    **kwargs,
                )
        except OSError as e:
            _update(db, job, status="failed", error=str(e))
        else:
            WORKERS[proc.pid] = proc
            _update(db, job, pid=proc.pid)
            return
    raise RuntimeError(get_job(project, job)["error"])


def submit(
    project,
    algorithm,
    *,
    seed=42,
    iterations=None,
    options=None,
    actor="human",
    detached=True,
    budget=None,
):
    if algorithm not in ("ppo", "bc"):
        raise ValueError(algorithm)
    if actor not in ("researcher", "human"):
        raise PermissionError(actor)
    iterations = int(iterations if iterations is not None else (6 if algorithm == "bc" else 8))
    if not 1 <= iterations <= 100000:
        raise ValueError("Invalid iteration count")
    state = project.state()
    if state["robot"] and (state["robot"]["kind"] != "panda" or not state["robot"]["verified"]):
        raise ValueError("抓放训练需要已匹配的 Panda")
    demos = []
    if algorithm == "bc":
        for row in project.runs():
            if row["kind"] == "demo" and row["labels"].get("selected"):
                demos.append({"id": row["id"], "digest": row["digest"], "labels": row["labels"]})
        if not demos:
            raise ValueError("请先在数据集中选择示范轨迹")
    options = dict(options or {})
    if state["reward"] and algorithm == "ppo":
        options["reward"] = state["reward"]
    definition = dict(
        state=state,
        algorithm=algorithm,
        seed=int(seed),
        iterations=iterations,
        options=options,
        actor=actor,
        demos=demos,
        budget=budget or {},
    )
    with project.connect(write=True) as db:
        n = (
            db.execute("select max(cast(substr(id,instr(id,'_')+1) as integer)) from jobs").fetchone()[0]
            or 0
        )
        job = f"{algorithm.upper()}_{n + 1:03}"
        db.execute(
            "insert into jobs values (?,?,?,'queued','run',?,NULL,NULL,?)",
            (job, now(), encode(definition), encode({}), now()),
        )
        project.log(
            db, actor, "train", {"job": job, "demos": [d["id"] for d in demos], "iterations": iterations}
        )
    if detached:
        _launch(project, job)
    else:
        worker(project, job)
    return job


def request(project, job, action):
    if action not in ("pause", "resume", "stop"):
        raise ValueError(action)
    get_job(project, job)
    with project.connect(write=True) as db:
        state = db.execute("select status from jobs where id=?", (job,)).fetchone()[0]
        if action == "resume":
            if state not in ("paused", "interrupted", "failed", "stopped"):
                raise ValueError(f"Cannot resume {state}")
            _update(db, job, status="queued", request="run", error=None, pid=None)
        elif state in ACTIVE:
            _update(db, job, request=action, status="pausing" if action == "pause" else "stopping")
        elif state == "paused" and action == "stop":
            _update(db, job, request="stop", status="stopped")
        else:
            raise ValueError(f"Cannot {action} {state}")
        project.log(db, "human", action, {"job": job})
    if action == "resume":
        _launch(project, job)


def worker(project: Project, job: str):
    with project.connect(write=True) as db:
        item = db.execute("select * from jobs where id=?", (job,)).fetchone()
        if (
            not item
            or item["status"] not in {"queued", "pausing", "stopping"}
            or item["pid"] not in (os.getpid(), None)
        ):
            raise RuntimeError("Training is already owned or closed")
        _update(db, job, status="running", pid=os.getpid())
    try:
        from .learning import train
        from .runs import world_config

        args = json.loads(item["definition"])
        directory = folder(project, job)
        directory.mkdir(exist_ok=True, parents=True)
        demos = []
        for source in args["demos"]:
            row = project.run(source["id"])
            if row["kind"] != "demo" or row["digest"] != source["digest"]:
                raise ValueError("Invalid demonstration provenance")
            demos.append(row["frames"])
        start = time.monotonic()
        start_elapsed = json.loads(item["progress"]).get("seconds", 0)

        def update(data):
            seconds = start_elapsed + time.monotonic() - start
            data = {**data, "seconds": seconds}
            budget = args["budget"]
            with project.connect(write=True) as db:
                db.execute(
                    "insert or replace into metrics values(?,?,?)",
                    (job, data["iteration"], encode(data)),
                )
                _update(db, job, progress=encode(data))
                if (budget.get("seconds") and seconds > budget["seconds"]) or (
                    budget.get("bytes")
                    and sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())
                    > budget["bytes"]
                ):
                    _update(db, job, request="pause", error="Experiment budget reached")
                return db.execute("select request from jobs where id=?", (job,)).fetchone()[0] == "run"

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
            callback=update,
            resume=bool(json.loads(item["progress"]))
            or any((directory / "checkpoints").glob("step_??????.json")),
        )
        with project.connect(write=True) as db:
            row = db.execute("select request, progress from jobs where id=?", (job,)).fetchone()
            status = (
                "completed"
                if json.loads(row["progress"]).get("iteration", 0) >= args["iterations"]
                else {"pause": "paused", "stop": "stopped", "run": "interrupted"}[row["request"]]
            )
            _update(db, job, status=status, pid=None)
            project.log(db, "worker", status, {"job": job})
    except Exception as exc:
        with project.connect(write=True) as db:
            _update(db, job, status="failed", pid=None, error=str(exc))
        traceback.print_exc()
        raise
