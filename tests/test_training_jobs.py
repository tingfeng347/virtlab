"""Training API contracts across the process, database and checkpoint boundaries."""

import os
import sys

import pytest

from virtlab import jobs
from virtlab.project import Project
from virtlab.storage import encode, now


@pytest.fixture
def project(tmp_path):
    return Project.create(tmp_path / "independent project")


@pytest.mark.parametrize(
    "args, field",
    [
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
        ({"seed": 4.5}, "seed"),
        ({"seed": "0"}, "seed"),
        ({"iterations": 0}, "iteration"),
        ({"iterations": 2.2}, "iteration"),
        ({"iterations": 100001}, "iteration"),
        ({"iterations": True}, "iteration"),
        ({"options": []}, "options"),
        ({"options": {"batch_size": 1}}, "batch"),
        ({"options": {"batch_size": 1.5}}, "batch"),
        ({"options": {"learning_rate": True}}, "learning_rate"),
        ({"options": {"learning_rate": "0.2"}}, "learning_rate"),
        ({"options": {"learning_rate": float("nan")}}, "learning_rate"),
        ({"options": {"learning_rate": 2}}, "learning_rate"),
        ({"options": {"reward": []}}, "reward"),
        ({"options": {"reward": {"success": 10}}}, "reward"),
        ({"options": {"reward": {"touch": True}}}, "reward"),
        ({"options": {"device": "GPU"}}, "device"),
        ({"budget": {"bytes": -1}}, "budget"),
        ({"budget": {"seconds": "10"}}, "budget"),
    ],
)
def test_invalid_inputs_never_create_a_job(project, args, field, monkeypatch):
    monkeypatch.setattr(jobs.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected worker"))
    with pytest.raises(ValueError, match=field):
        jobs.submit(project, "ppo", **args)
    assert jobs.jobs(project) == []
    assert not (project.root / "jobs").exists()
    assert all(event["action"] != "train" for event in project.events())


@pytest.mark.parametrize("algorithm", ["ppo", "bc"])
def test_missing_observations_never_queue(project, algorithm, monkeypatch):
    monkeypatch.setattr(jobs.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected worker"))
    project.configure(protocol={"observations": ["time", "place"]})
    with pytest.raises(PermissionError, match="pick"):
        jobs.submit(project, algorithm)
    assert not jobs.jobs(project)


def test_launch_failure_visible_and_restartable(project, monkeypatch):
    def refuse(*args, **kwargs):
        # A second client cannot see a job without its owner PID.
        with project.connect() as db:
            assert not db.execute("select id from jobs").fetchall()
        raise OSError("permission denied")

    monkeypatch.setattr(jobs.subprocess, "Popen", refuse)
    with pytest.raises(RuntimeError, match="permission denied"):
        jobs.submit(project, "ppo")
    (item,) = jobs.jobs(project)
    assert item["status"] == "failed" and not item["pid"]
    assert "permission denied" in item["error"]


def test_launch_directory_error_is_terminal(project):
    (project.root / "jobs").write_text("occupied")
    with pytest.raises(RuntimeError):
        jobs.submit(project, "ppo")
    (item,) = jobs.jobs(project)
    assert item["status"] == "failed" and item["error"] and not item["pid"]


def _orphan(project, status, pid):
    with project.connect(write=True) as db:
        db.execute(
            "insert into jobs values ('PPO_001',?,?,?,'run',?, ?,NULL,?)",
            (now(), encode({}), status, encode({}), pid, now()),
        )
    return "PPO_001"


def test_reconcile_crash_between_creation_and_start(project):
    job = _orphan(project, "queued", None)
    task = jobs.get_job(Project(project.root), job)
    assert task["status"] == "interrupted" and task["error"]


def test_reconnect_rereads_the_worker_commit(project, monkeypatch):
    job = _orphan(project, "running", os.getpid())

    def exited_after_read(pid):
        with project.connect(write=True) as db:
            jobs._update(db, job, status="completed", pid=None)
        return False

    monkeypatch.setattr(jobs, "_alive", exited_after_read)
    assert jobs.get_job(project, job)["status"] == "completed"
    jobs.request(project, job, "pause")
    jobs.request(project, job, "stop")
    assert jobs.get_job(project, job)["status"] == "completed"


def test_early_process_exit_has_diagnostic(project, monkeypatch):
    # Real short-lived child exits before it could call jobs.worker.
    spawn = jobs.subprocess.Popen

    def fail_early(command, **kwargs):
        return spawn([sys.executable, "-c", "raise SystemExit(17)"], **kwargs)

    monkeypatch.setattr(jobs.subprocess, "Popen", fail_early)
    job = jobs.submit(project, "ppo")
    with project.connect() as db:
        pid = db.execute("select pid from jobs where id=?", (job,)).fetchone()[0]
    assert jobs.WORKERS[pid].wait(timeout=10) == 17
    item = jobs.get_job(Project(project.root), job)
    assert item["status"] == "failed" and "worker.log" in item["error"]
    assert not item["pid"] and pid not in jobs.WORKERS


def _wait_for_exit(project, job):
    import time

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        item = jobs.get_job(project, job)
        if item["status"] not in jobs.ACTIVE:
            return item
        time.sleep(0.04)
    pytest.fail(f"worker did not exit for {job}")


@pytest.mark.integration
def test_disconnected_launcher_and_reopened_project(project):
    import subprocess

    project.configure(protocol={"observations": ["time", "pick", "place"]}, reward={"height": 3.5})
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "virtlab",
            "-p",
            str(project.root),
            "train",
            "ppo",
            "--iterations",
            "2",
            "--seed",
            "0",
            "--options",
            '{"learning_rate":0.137,"batch_size":2,"reward":{"lift":4}}',
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    reopened = Project(project.root)
    assert "PPO_001" in out.stdout
    task = jobs.get_job(reopened, "PPO_001")
    assert task["pid"] not in jobs.WORKERS
    item = _wait_for_exit(reopened, task["id"])
    assert item["status"] == "completed", item["error"]
    assert item["definition"]["seed"] == 0
    options = item["definition"]["options"]
    assert options["learning_rate"] == 0.137 and options["batch_size"] == 2
    assert options["reward"]["height"] == 3.5 and options["reward"]["lift"] == 4
    assert [m["episodes"] for m in jobs.metrics(reopened, task["id"])] == [2, 2]


@pytest.mark.integration
def test_interrupt_after_checkpoint_before_progress(project, monkeypatch):
    from virtlab import learning
    from virtlab.learning.storage import read

    original = learning.train

    def crash_on_progress(*args, **kwargs):
        def crash(metrics):
            raise KeyboardInterrupt

        kwargs["callback"] = crash
        return original(*args, **kwargs)

    monkeypatch.setattr(learning, "train", crash_on_progress)
    project.configure(protocol={"timeout": 1})
    with pytest.raises(KeyboardInterrupt):
        jobs.submit(project, "ppo", iterations=3, options={"batch_size": 2}, detached=False)
    (task,) = jobs.jobs(project)
    assert task["status"] == "interrupted" and not task["pid"]
    path = jobs.folder(project, task["id"]) / "checkpoints/step_000001.json"
    assert path.is_file() and not jobs.metrics(project, task["id"])
    before = read(path)["metrics"]
    jobs.request(project, task["id"], "resume")
    final = _wait_for_exit(project, task["id"])
    assert final["status"] == "completed", final["error"]
    metrics = jobs.metrics(project, task["id"])
    assert [m["iteration"] for m in metrics] == [1, 2, 3]
    assert all(metrics[0][k] == v for k, v in before.items())
    assert before == read(path)["metrics"]


@pytest.mark.integration
def test_missing_latest_checkpoint_never_silently_rewinds(project):
    project.configure(protocol={"timeout": 1})
    job = jobs.submit(project, "ppo", iterations=2, options={"batch_size": 2}, detached=False)
    item = jobs.get_job(project, job)
    latest = jobs.folder(project, job) / item["progress"]["checkpoint"]
    latest.unlink()
    with project.connect(write=True) as db:
        jobs._update(db, job, status="interrupted")
    jobs.request(project, job, "resume")
    result = _wait_for_exit(project, job)
    assert result["status"] == "failed"
    assert latest.name in result["error"] and not latest.exists()
    assert result["progress"] == item["progress"]


@pytest.mark.integration
def test_pause_cannot_undo_stop_or_let_budget_override_it(project, monkeypatch):
    from virtlab import learning

    original = learning.train

    def stop_during_launch(*args, **kwargs):
        (task,) = jobs.jobs(project)
        jobs.request(project, task["id"], "stop")
        jobs.request(project, task["id"], "pause")
        assert jobs.get_job(project, task["id"])["status"] == "stopping"
        return original(*args, **kwargs)

    monkeypatch.setattr(learning, "train", stop_during_launch)
    project.configure(protocol={"timeout": 1})
    job = jobs.submit(project, "ppo", options={"batch_size": 2}, budget={"bytes": 1}, detached=False)
    result = jobs.get_job(project, job)
    assert result["status"] == "stopped" and result["request"] == "stop"
    assert not result["error"]


def test_labels_change_after_review_prevents_launch(project):
    rid = project.record(
        "demo",
        {},
        {"duration": 0.5},
        [{"time": 0}],
        {},
        labels={"selected": True},
    )
    reviewed = jobs.selected_demos(project)
    project.annotate(rid, note="concurrent annotation")
    with pytest.raises(ValueError, match="变更"):
        jobs.submit(project, "bc", expected_demos=reviewed)
    assert not jobs.jobs(project)


def test_bc_rejects_a_selected_demo_recorded_without_the_required_observations(project):
    project.configure(protocol={"observations": ["time", "place"]})
    rid = project.record(
        "demo",
        {"state": project.state()},
        {"duration": 0.5},
        [{"time": 0, "obs": {"time": 0, "place": [0.5, 0.1, 0.1]}}],
        {},
        labels={"selected": True},
    )
    project.configure(protocol={"observations": ["time", "pick", "place"]})
    with pytest.raises(PermissionError, match=f"{rid}.*pick"):
        jobs.submit(project, "bc")
    assert not jobs.jobs(project)
