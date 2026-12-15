import time

import pytest

from virtlab import jobs
from virtlab.project import Project


@pytest.mark.integration
def test_process_death_and_reconnection(tmp_path):
    project = Project.create(tmp_path)
    task = jobs.submit(project, "ppo", iterations=4, options={"batch_size": 4})
    record = jobs.get_job(project, task)
    proc = jobs.WORKERS[record["pid"]]
    deadline = time.monotonic() + 90
    while not jobs.metrics(project, task) and time.monotonic() < deadline and proc.poll() is None:
        time.sleep(0.01)
    assert jobs.metrics(project, task)
    proc.kill()
    proc.wait(timeout=5)
    reopened = Project(tmp_path)
    assert jobs.get_job(reopened, task)["status"] == "interrupted"
    jobs.request(reopened, task, "resume")
    jobs.WORKERS[jobs.get_job(reopened, task)["pid"]].wait(timeout=90)
    result = jobs.get_job(reopened, task)
    assert result["status"] == "completed", result["error"]
    other = jobs.submit(project, "ppo", iterations=4, options={"batch_size": 4}, detached=False)
    assert (jobs.folder(project, task) / "policy.json").read_bytes() == (
        jobs.folder(project, other) / "policy.json"
    ).read_bytes()
