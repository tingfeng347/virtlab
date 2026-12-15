"""A researcher's grant covers one JSON-lines session, including detached workers."""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from virtlab import agent, archive, jobs
from virtlab.project import Project
from virtlab.storage import encode


@pytest.fixture
def project(tmp_path):
    p = Project.create(tmp_path / "research")
    p.configure(protocol={"timeout": 1.0})
    return p


def train(tools, n=1):
    return tools.call("train", {"algorithm": "ppo", "iterations": n})


def finish(project, job, status="completed"):
    reopened = Project(project.root)
    end = time.monotonic() + 45
    while time.monotonic() < end:
        item = jobs.get_job(reopened, job)
        if item["status"] not in jobs.ACTIVE:
            assert item["status"] == status, item["error"]
            return item
        time.sleep(0.05)
    pytest.fail("Detached worker did not reach a checkpoint")


@pytest.mark.integration
def test_successive_jobs_receive_only_the_unspent_group_budget(project, tmp_path):
    tools = agent.Tools(project, "researcher", writes=True, iterations=3, seconds=60)
    first = finish(project, train(tools))
    # A person's job interleaved with this session has its own allocation.
    human = jobs.submit(project, "ppo", iterations=1, options={"batch_size": 2}, detached=False)
    assert not jobs.get_job(project, human)["definition"]["budget"]
    second = finish(project, train(tools))
    directory = jobs.folder(project, first["id"])
    size = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
    before = first["definition"]["budget"]
    left = second["definition"]["budget"]
    assert 0 < left["seconds"] < before["seconds"] == 60
    assert left["seconds"] == pytest.approx(60 - first["progress"]["seconds"])
    assert 0 < left["bytes"] == before["bytes"] - size
    third = finish(project, train(tools))
    for key, metric in (("seconds", "seconds"), ("bytes", "training_bytes")):
        spent = sum(task["progress"][metric] for task in (first, second))
        assert third["definition"]["budget"][key] == pytest.approx(before[key] - spent)
    with pytest.raises(PermissionError, match="Iteration"):
        train(tools)
    assert len(jobs.jobs(project)) == 4
    bundle = archive.export(project, tmp_path / "job.vlab", job=third["id"])
    restored = archive.unpack(bundle, tmp_path / "restored")
    assert jobs.get_job(restored, third["id"])["progress"] == third["progress"]


@pytest.mark.integration
@pytest.mark.parametrize("resource", ["seconds", "bytes"])
def test_exhaustion_blocks_new_jobs_but_allows_manual_resume(project, monkeypatch, resource):
    seconds = 1e-6 if resource == "seconds" else 60
    if resource == "bytes":
        monkeypatch.setattr(agent, "_TRAINING_BYTES", 1)
    tools = agent.Tools(project, "researcher", writes=True, iterations=4, seconds=seconds)
    job = train(tools, 2)
    paused = finish(project, job, "paused")
    assert paused["progress"]["iteration"] == 1 and paused["error"] == "Experiment budget reached"
    with pytest.raises(PermissionError, match="budget"):
        train(tools)
    jobs.request(project, job, "resume")
    assert finish(project, job)["progress"]["iteration"] == 2
    with pytest.raises(PermissionError, match="budget"):
        train(tools)
    assert len(jobs.jobs(project)) == 1


def test_concurrent_requests_cannot_share_the_same_balance(project, monkeypatch):
    def queued(db, project, job):
        jobs._update(db, job, pid=os.getpid())

    monkeypatch.setattr(jobs, "_launch", queued)
    tools = agent.Tools(project, "researcher", writes=True, iterations=4)
    start = Barrier(2)

    def submit():
        start.wait(timeout=5)
        try:
            return train(tools)
        except PermissionError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(submit) for _ in range(2)]
    assert {result.result() for result in results} == {"PPO_001", None}
    assert len(jobs.jobs(project)) == 1 and tools.remaining == 3


@pytest.mark.integration
def test_unknown_usage_after_interruption_does_not_become_free_training(project, monkeypatch):
    tools = agent.Tools(project, "researcher", writes=True, iterations=4)
    with monkeypatch.context() as patch:
        # The first worker vanishes before writing a verified iteration.
        patch.setattr(jobs, "_launch", lambda db, p, j: jobs._update(db, j, status="running"))
        job = train(tools)
    with pytest.raises(PermissionError):
        train(tools)
    assert jobs.get_job(project, job)["status"] == "interrupted"
    jobs.request(project, job, "resume")
    finish(project, job)
    with pytest.raises(PermissionError):
        train(tools)
    assert len(jobs.jobs(project)) == 1


@pytest.mark.integration
def test_missing_accounting_fields_do_not_break_human_jobs_or_reset_the_grant(project):
    tools = agent.Tools(project, "researcher", writes=True, iterations=3)
    item = finish(project, train(tools))
    legacy = item["progress"].copy()
    legacy.pop("seconds")
    with project.connect(write=True) as db:
        jobs._update(db, item["id"], progress=encode(legacy))
    with pytest.raises(PermissionError):
        train(tools)
    assert jobs.get_job(project, item["id"])["status"] == "completed"
    assert jobs.submit(project, "ppo", iterations=1, options={"batch_size": 2}, detached=False)
