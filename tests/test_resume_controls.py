"""A migrated policy remains usable even when the trainer cannot be recovered."""

import json

import pytest
from PySide6.QtWidgets import QFileDialog

from virtlab import archive, compute, jobs
from virtlab.access import Preferences
from virtlab.desktop.window import Workbench
from virtlab.project import Project
from virtlab.runs import Episode

pytestmark = pytest.mark.integration


def _window(qtbot, project, monkeypatch):
    host = Workbench(project, {"confirm_exit": False}, Preferences(project.root.parent / "prefs"))
    qtbot.addWidget(host)
    host.show()
    host.notices = []
    monkeypatch.setattr(host, "message", host.notices.append)
    return host


def test_missing_or_corrupt_checkpoint_blocks_both_buttons_until_repaired(qtbot, tmp_path, monkeypatch):
    project = Project.create(tmp_path / "record")
    demo = Episode(project, kind="demo").finish()
    project.annotate(demo, selected=True)
    job = jobs.submit(project, "bc", iterations=2, budget={"bytes": 1}, detached=False)
    task = jobs.get_job(project, job)
    name = task["progress"]["checkpoint"]
    original = jobs.folder(project, job) / name
    saved = original.rename(tmp_path / original.name)
    bundle = archive.export(project, tmp_path / "missing.vlab", job=job)
    target = tmp_path / "restored"
    target.mkdir()
    host = _window(qtbot, project, monkeypatch)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(bundle), ""))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(target))
    host.unpack()
    assert host.mode == "training" and host.project.root == target
    assert "无法续训" in host.notices[-1] and job in host.notices[-1] and saved.name in host.notices[-1]
    buttons = [host.page.primary, host.transport[1]]
    for button in buttons:
        assert not button.isEnabled() and saved.name in button.toolTip()
    host.play()
    assert jobs.get_job(host.project, job)["status"] == "paused"

    restored = jobs.folder(host.project, job) / name
    restored.parent.mkdir(exist_ok=True)
    restored.write_bytes(saved.read_bytes())
    host.page.tick()
    assert all(button.isEnabled() for button in buttons)
    with monkeypatch.context() as patch:
        patch.setattr(archive, "resume_status", lambda *a: pytest.fail("Repeated full check on tick"))
        for _ in range(4):
            host.page.tick()

    # The optimizer is damaged, but the independently checked weights still work.
    state = json.loads(saved.read_text())
    state["optimizer"] = {}
    restored.write_text(json.dumps(state))
    host.transport[1].click()  # A change after the last tick must also be caught.
    assert all(not button.isEnabled() for button in buttons)
    assert jobs.get_job(host.project, job)["status"] == "paused"
    assert jobs.evaluate(host.project, job, [123])[0]["id"]
    restored.write_bytes(saved.read_bytes())
    host.page.tick()
    assert all(button.isEnabled() for button in buttons)
    host.page.primary.click()
    qtbot.waitUntil(lambda: jobs.get_job(host.project, job)["status"] == "completed", timeout=20000)
    assert len(jobs.metrics(host.project, job)) == 2


def test_worker_without_progress_can_retry_from_start(qtbot, tmp_path, monkeypatch):
    project = Project.create(tmp_path / "new")
    project.configure(protocol={"timeout": 1.0})

    def refuse(*args):
        raise OSError("Test launch failure")

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "_spawn", refuse)
        with pytest.raises(RuntimeError, match="Test launch"):
            jobs.submit(project, "ppo", iterations=1, options={"batch_size": 2})
    (task,) = jobs.jobs(project)
    info = archive.capabilities(project)
    assert not info["resume"] and not info["resume_blocked"]
    assert info["retry"] == [task["id"]]
    host = _window(qtbot, project, monkeypatch)
    host.switch("training")
    assert "从头重试" in host.recovery_summary(info)
    assert host.page.primary.isEnabled() and "重试" in host.transport[1].toolTip()
    host.transport[1].click()
    qtbot.waitUntil(lambda: jobs.get_job(project, task["id"])["status"] == "completed", timeout=20000)


def test_portable_evaluation_survives_unavailable_accelerator(qtbot, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    gpu = next((d for d in compute.devices()["devices"] if d["device"] != "cpu"), None)
    if not gpu:
        pytest.skip("No hardware accelerator available")
    project = Project.create(tmp_path / "pinned")
    project.configure(protocol={"timeout": 1.0})
    job = jobs.submit(
        project,
        "ppo",
        iterations=2,
        options={"batch_size": 2, "device": gpu["device"]},
        budget={"bytes": 1},
        detached=False,
    )
    bundle = archive.export(project, tmp_path / "accelerated.vlab", job=job)
    clone = archive.unpack(bundle, tmp_path / "elsewhere")
    with monkeypatch.context() as patch:
        patch.setattr(compute, "devices", lambda: compute._cpu_only("Accelerator missing"))
        info = archive.capabilities(clone)
        assert not info["resume"] and info["resume_blocked"][0]["id"] == job
        assert "Accelerator missing" in info["resume_blocked"][0]["reason"]
        host = _window(qtbot, clone, monkeypatch)
        assert not host.page.primary.isEnabled() and not host.transport[1].isEnabled()
        assert "Accelerator missing" in host.page.primary.toolTip()
        assert jobs.evaluate(clone, job, [101])[0]["id"]
    assert archive.capabilities(clone)["resume"] == [job]
    host.refresh()
    assert host.page.primary.isEnabled() and host.transport[1].isEnabled()
