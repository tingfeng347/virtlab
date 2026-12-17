"""Reopen the same desktop project across worker and evaluation boundaries."""

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QMessageBox,
    QPushButton,
    QSpinBox,
)

from virtlab import jobs
from virtlab.access import Preferences
from virtlab.desktop import load_preferences, startup_project
from virtlab.desktop.window import Workbench
from virtlab.project import Project


def _accept(edit):
    def confirm():
        dialog = QApplication.activeModalWidget()
        try:
            assert isinstance(dialog, QDialog)
            edit(dialog)
            dialog.findChild(QPushButton, "primary").click()
        finally:
            if dialog and dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(30, confirm)


@pytest.mark.integration
def test_exit_includes_jobs_from_previously_open_projects(qtbot, tmp_path, monkeypatch):
    first = Project.create(tmp_path / "first")
    second = Project.create(tmp_path / "second")
    config = {"background_training": False, "confirm_exit": False}
    w = Workbench(first, config, Preferences(tmp_path / "profile"))
    qtbot.addWidget(w)
    w.show()
    prompts = []

    def confirm(_window, _title, note):
        prompts.append(note)
        return QMessageBox.No if len(prompts) == 1 else QMessageBox.Yes

    monkeypatch.setattr(QMessageBox, "question", confirm)
    job = jobs.submit(first, "ppo", iterations=12, options={"batch_size": 4})
    try:
        w.set_project(second)
        assert not w.close()
        assert job in prompts[0] and str(first.root) in prompts[0]
        # A stale exit prompt must not pause a replacement worker.
        task = jobs.get_job(first, job)
        jobs.request(first, job, "pause", expected_worker=(task["pid"] + 1, task["created"]))
        assert jobs.get_job(first, job)["request"] == "run"
        assert w.close()
        qtbot.waitUntil(lambda: jobs.get_job(first, job)["status"] == "paused", timeout=30000)
        assert not jobs.jobs(second)
    finally:
        if jobs.get_job(first, job)["status"] in jobs.ACTIVE:
            jobs.request(first, job, "stop")
            qtbot.waitUntil(lambda: jobs.get_job(first, job)["status"] not in jobs.ACTIVE, timeout=30000)


@pytest.mark.integration
def test_exit_pause_reopen_and_distinguish_eval_from_training(qtbot, tmp_path, monkeypatch):
    prefs = Preferences(tmp_path / "profile")
    original = Project.create(tmp_path / "workbench")
    prefs.save(
        {
            "last_project": str(original.root),
            "project_dir": str(tmp_path),
            "background_training": False,
            "confirm_exit": False,
            "restore_layout": True,
        }
    )
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)

    def reopen():
        config = load_preferences(prefs)
        project = startup_project(None, config)
        w = Workbench(project, config, prefs)
        qtbot.addWidget(w)
        w.show()
        return w

    window = reopen()
    qtbot.mouseClick(window.tabs[2], Qt.LeftButton)

    def setup(dialog):
        updates, batch, seed = [
            field for field in dialog.findChildren(QSpinBox) if field.objectName() != "training-workers"
        ]
        updates.setValue(5)
        batch.setValue(4)
        seed.setValue(113)

    _accept(setup)
    qtbot.mouseClick(window.page.primary, Qt.LeftButton)
    job = window.ui["job"]
    immediate_status = window.status_label.text()
    assert window.close()
    qtbot.waitUntil(lambda: jobs.get_job(original, job)["status"] == "paused", timeout=20000)
    assert immediate_status in ("排队中", "训练中")

    window = reopen()
    assert window.mode == "training" and window.ui["job"] == job
    assert window.page.fields[-1].text() == "113"
    first = window.page.history[0]
    window.page.select_checkpoint(first["checkpoint"])
    qtbot.mouseClick(window.transport[1], Qt.LeftButton)
    qtbot.waitUntil(lambda: window.page.task["status"] == "completed", timeout=20000)
    assert window.page._metric() == first and len(window.page.history) == 5
    assert window.close()

    window = reopen()
    page = window.page
    assert page._metric() == first
    qtbot.mouseClick(window.transport[-1], Qt.LeftButton)
    assert page._metric()["iteration"] == 5
    summaries = []
    monkeypatch.setattr(window, "message", summaries.append)

    def evaluate_pair(dialog):
        dialog.findChild(QComboBox, "evaluation-policy").setCurrentIndex(1)
        count, seed = dialog.findChildren(QSpinBox)
        count.setValue(1)
        seed.setValue(20001)

    _accept(evaluate_pair)
    qtbot.mouseClick(page.primary, Qt.LeftButton)
    initial, final = [r for r in original.runs() if r["kind"] == "evaluation"]
    before, after = initial["definition"], final["definition"]
    assert before["seed"] == after["seed"] == 20001
    assert before["scene_sha256"] == after["scene_sha256"]
    assert before["source"]["iteration"] == 0 and after["source"]["iteration"] == 5
    assert before["policy_sha256"] == page.task["progress"]["initial_sha256"]
    assert after["policy_sha256"] == page.task["progress"]["policy_sha256"]
    assert "20001" in summaries[-1] and "训练前" in summaries[-1]
    assert window.close()

    window = reopen()
    assert window.page.fields[-1].text() == "113"
    table = window.page.logs
    messages = [table.item(i, 1).text() for i in range(table.rowCount())]
    rows = [text for text in messages if "独立评测" in text]
    assert len(rows) == 2
    for row, run, stage in zip(rows, [initial, final], ["训练前", "第 5 轮"], strict=True):
        assert run["id"] in row and stage in row and "20001" in row
        assert ("成功" if run["result"]["success"] else "失败") in row
    assert len(window.page.history) == 5
    assert window.close()
