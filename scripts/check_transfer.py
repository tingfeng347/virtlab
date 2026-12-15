"""Make portable experiments on one host, then verify the directory on another.

python scripts/check_transfer.py make transfer [--device mps]
python scripts/check_transfer.py verify transfer
"""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from virtlab import archive, compute, jobs, runs
from virtlab.access import Access
from virtlab.project import Project
from virtlab.robots import builtin

SEEDS = [101, 102]
FORK, OFFSET = 3.8, (0, 0.04)
TIMES = [FORK, 4.2, 6.5, 8.2, 10.0]


def check(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resume(project, job, iteration):
    jobs.request(project, job, "resume")
    deadline = time.monotonic() + 90
    while (task := jobs.get_job(project, job))["status"] in jobs.ACTIVE:
        if time.monotonic() > deadline:
            jobs.request(project, job, "stop")
            raise TimeoutError(f"{job} worker timed out")
        time.sleep(0.05)
    expected = "completed" if iteration == 6 else "paused"
    check(
        task["status"] == expected and task["progress"]["iteration"] == iteration,
        task["error"] or f"{job} did not reach {expected} at {iteration}",
    )
    return task


def make(root, tmp, device, env):
    root.mkdir(parents=True, exist_ok=True)
    check(not any(root.iterdir()), f"Expected empty directory: {root}")
    if device:
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
        compute.select(device)
    report = {"source": env, "files": {}}

    def save(name, project, **scope):
        path = archive.export(project, root / f"{name}.vlab", include_assets=True, **scope)
        report["files"][name] = sha(path)

    p = Project.create(tmp / "panda")
    Access(p).robot(builtin("panda"), save=True)
    parent = runs.Episode(p, place_offset=(0, -0.094), interval=0.2).finish()
    child = runs.Episode.branch(p, parent, FORK, offset=OFFSET).finish()
    outcomes = [p.run(r)["result"] for r in (parent, child)]
    check([r["success"] for r in outcomes] == [False, True], "Unexpected branch outcomes")
    report["branch"] = {"fork_s": FORK, "reasons": [r["reason"] for r in outcomes]}
    save("branch", p, run=child)
    p.annotate(runs.Episode(p, kind="demo", seed=7).finish(), selected=True, note="跨机验证")
    for backend in ["cpu", device] if device else ["cpu"]:
        # The public storage budget pauses the CPU worker at each committed
        # update. Ship update 5 with a real optimizer and one update left.
        cpu = backend == "cpu"
        job = jobs.submit(
            p,
            "bc",
            iterations=6,
            options={"device": backend},
            budget={"bytes": 1} if cpu else None,
            detached=False,
        )
        if cpu:
            for iteration in range(2, 6):
                resume(p, job, iteration)
        trials = jobs.evaluate(p, job, SEEDS)
        check(all(row["success"] for row in trials), f"{backend} reference evaluation failed")
        task = jobs.get_job(p, job)
        report[backend] = {
            "iteration": task["progress"]["iteration"],
            "compute": task["definition"]["compute"],
            "evaluation": {row["seed"]: row["reason"] for row in trials},
        }
        save(backend, p, job=job)

    robot = Project.create(tmp / "quadruped")
    Access(robot).robot(builtin("go2"), save=True)
    run = runs.record_robot(robot)
    check(robot.run(run)["result"]["success"], "Go2 did not stand")
    report["go2"] = robot.run(run)["result"]["reason"]
    save("go2", robot, run=run)
    (root / "transfer.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def compare(old, new):
    """Compare physical outcomes and key positions without bitwise float checks."""
    a, b = old["result"], new["result"]
    check((a["success"], a["reason"]) == (b["success"], b["reason"]), f"{old['id']}: {a} != {b}")

    def positions(frames):
        return [frames[runs.nearest(frames, t)][field] for t in TIMES for field in ("cube", "ee")]

    error = float(np.max(np.abs(np.subtract(positions(old["frames"]), positions(new["frames"])))))
    check(error < 0.02, f"{old['id']}: key positions differ by {error} m")
    return error


def verify_job(p, backend, info):
    (task,) = jobs.jobs(p)
    job, args, metric = task["id"], task["definition"], task["progress"]
    cpu = backend == "cpu"
    check(args["algorithm"] == "bc" and args["compute"]["device"] == backend, "Wrong trainer")
    check(task["status"] == ("paused" if cpu else "completed"), "Wrong job status")
    check(
        metric["iteration"] == (5 if cpu else 6) and metric.get("device", "cpu") == backend,
        "Unexpected checkpoint",
    )
    check(args["demos"] == jobs.selected_demos(p) and len(args["demos"]) == 1, "Demo provenance")
    archived = {r["definition"]["seed"]: r for r in p.runs() if r["kind"] == "evaluation"}
    check(sorted(archived) == SEEDS, "Missing formal evaluations")
    linked = {r["id"] for r in info["runs"] if r.get("training_job") == job}
    for row in archived.values():
        check(
            row["id"] in linked and row["definition"]["policy_sha256"] == metric["policy_sha256"],
            "Evaluation not linked to the archived checkpoint",
        )
    # No selection or import of the original training backend is needed here.
    trials = jobs.evaluate(p, job, SEEDS)
    error = max(compare(p.run(archived[r["seed"]]["id"]), p.run(r["id"])) for r in trials)
    result = {
        "checkpoint": metric["iteration"],
        "demo_sha256": args["demos"][0]["digest"],
        "policy_sha256": metric["policy_sha256"],
        "reevaluated": [r["reason"] for r in trials],
        "max_error_m": error,
    }
    if cpu:
        check(info["resume"] == [job], info["resume_blocked"])
        previous = jobs.metrics(p, job)
        final = resume(p, job, 6)
        history = jobs.metrics(p, job)
        check(
            history[:-1] == previous and [m["iteration"] for m in history] == list(range(1, 7)),
            "Training history discontinuity",
        )
        updated = jobs.verified_policy(p, job, final["progress"], final=True)
        prior = jobs.verified_policy(p, job, metric)
        check(not np.allclose(updated.weights, prior.weights), "No weight update after resume")
        after = jobs.evaluate(p, job, SEEDS)
        check(all(r["success"] for r in after), "Resumed policy failed evaluation")
        result["resumed_to"] = updated.iteration
        result["after_resume"] = [r["reason"] for r in after]
    return result


def verify(root, tmp, env):
    manifest = json.loads((root / "transfer.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    check({"branch", "go2", "cpu"} <= files.keys() <= {"branch", "go2", "cpu", "mps"}, "Bundle list")
    report = {
        "source": manifest["source"],
        "destination": env,
        "times_s": TIMES,
        "seeds": SEEDS,
        "models": {},
    }
    for name, expected in files.items():
        path = root / f"{name}.vlab"
        check(sha(path) == expected, f"{path} checksum mismatch")
        p = archive.unpack(path, tmp / name)
        info, ref = archive.capabilities(p), p.state()["robot"]
        kind = "go2" if name == "go2" else "panda"
        check(
            not info["missing"] and info["active_model"] and ref["kind"] == kind and ref["verified"],
            f"Missing or mismatched model for {name}",
        )
        check(report["models"].setdefault(kind, ref["digest"]) == ref["digest"], "Model digest changed")
        if name == "branch":
            parent, child = p.runs()
            d = child["definition"]
            check(d["parent"] == parent["id"] and abs(d["at"] - FORK) < 1e-6, "Branch provenance")
            check(not parent["result"]["success"] and child["result"]["success"], "Branch outcomes")
            for key, record, offset in [("parent", parent, (0, 0)), ("child", child, OFFSET)]:
                fresh = runs.Episode.branch(p, parent["id"], FORK, offset=offset).finish()
                report[key] = {
                    "reason": record["result"]["reason"],
                    "max_error_m": compare(p.run(record["id"]), p.run(fresh)),
                }
        elif name == "go2":
            (record,) = p.runs()
            saved, fresh = record["result"], p.run(runs.record_robot(p))["result"]
            error = abs(saved["end_height"] - fresh["end_height"])
            check(saved["success"] and fresh["success"] and error < 0.01, "Go2 stand changed")
            report[name] = {"height_error_m": error, "feet": fresh["support"]}
        else:
            report[name] = verify_job(p, name, info)
    if "mps" in files:
        check(report["cpu"]["demo_sha256"] == report["mps"]["demo_sha256"], "Different demos")
    report["torch_loaded"] = "torch" in sys.modules
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("make", "verify"):
        sub = modes.add_parser(mode)
        sub.add_argument("directory", type=Path)
        if mode == "make":
            sub.add_argument("--device", choices=["mps"])
    args = parser.parse_args()
    env = {
        **runs.environment(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch_installed": importlib.util.find_spec("torch") is not None,
    }
    directory = args.directory.expanduser().resolve()
    with TemporaryDirectory() as stage:
        if args.mode == "make":
            report = make(directory, Path(stage), args.device, env)
        else:
            report = verify(directory, Path(stage), env)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
