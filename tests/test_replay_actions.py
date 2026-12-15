"""Desktop replay and handover retain the actual recorded source and policy."""

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QInputDialog,
    QToolButton,
)

from virtlab import archive, jobs
from virtlab.access import Preferences
from virtlab.desktop.window import Workbench
from virtlab.learning import load_policy
from virtlab.project import Project
from virtlab.runs import Episode

pytestmark = pytest.mark.integration


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    p = Project.create(tmp_path / "work")
    prefs = {"confirm_exit": False, "restore_layout": True, "checkpoints": True, "interval": 0.2}
    host = Workbench(p, prefs, Preferences(tmp_path / "settings"))
    host.notices = []
    monkeypatch.setattr(host, "message", host.notices.append)
    qtbot.addWidget(host)
    host.show()
    return host


def _accept_branch(*, manual_only=False):
    def accept():
        dialog = QApplication.activeModalWidget()
        try:
            fields = dialog.findChildren(QDoubleSpinBox)
            if manual_only:
                manual = dialog.findChild(QCheckBox)
                assert manual.isChecked() and not manual.isEnabled()
                assert all(not field.isEnabled() for field in fields)
            else:
                fields[1].setValue(4.0)
            dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok).click()
        finally:
            if dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(20, accept)


def test_demo_fork_opens_the_right_pair_even_after_transfer(window, monkeypatch, tmp_path):
    for mode in ("datasets", "experiments"):
        window.switch(mode)
        window.transport[1].click()
        assert not window.playing and window.toast.text()
    p = window.project
    unrelated = Episode(p, kind="demo").finish()
    Episode(p).finish()
    window.run_debug(kind="demo")
    rid = window.ui["demo"]
    original = p.run(rid)
    monkeypatch.setattr(
        QInputDialog, "getItem", lambda *a: (next(s for s in a[3] if s.startswith(rid)), True)
    )
    window.run_history()
    window.seek(3.8)
    _accept_branch()
    next(b for b in window.page.bottom.findChildren(QToolButton) if "新建分支" in b.text()).click()
    fork = window.ui["branch"]

    def check():
        assert window.mode == "experiments"
        page = window.page
        assert page.original == original and page.branch["definition"]["parent"] == rid
        assert page.branch["id"] == fork and page.bar.marker == pytest.approx(3.8)
        assert page.changes[1][1].text() == "+0.04 m"
        assert {rid, fork} <= {entry.key for entry in page.tree.rows}
        assert unrelated not in page.rows

    check()
    copied = archive.unpack(archive.export(p, tmp_path / "branch.vlab", run=fork), tmp_path / "copy")
    window.set_project(copied)
    check()


def test_terminal_checkpoint_cannot_create_a_noop_but_early_manual_recording_can_continue(window):
    window.run_debug()
    run = window.ui["debug"]
    window.branch(run, 10)
    assert "更早" in window.notices[-1] and len(window.project.runs()) == 1
    for manual in (False, True):
        with pytest.raises(ValueError, match="earlier"):
            Episode.branch(window.project, run, 10, manual=manual)

    window.start_record()
    for _ in range(10):
        window.step()
    window.stop_record()
    demo = window.ui["debug"]
    _accept_branch(manual_only=True)
    window.branch(demo, 0.2)
    assert window.recording
    window.step()
    window.stop_record()
    assert window.page.original["id"] == demo
    assert window.page.branch["frames"][-1]["time"] > 0.2
    assert window.page.changes[0][1].text() == "手动接管"
    assert not window.page.changes[1][0].isVisible()


def test_checkpoint_debug_and_formal_branches_keep_policy_and_distinct_origins(window, monkeypatch):
    p = window.project
    demo = Episode(p, kind="demo").finish()
    p.annotate(demo, selected=True)
    job = jobs.submit(p, "bc", iterations=3, detached=False)
    metric = jobs.get_job(p, job)["progress"]
    path = jobs.folder(p, job) / metric["checkpoint"]
    policy = load_policy(path)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    window.load_policy()
    window.set_playing(False)
    debug = p.run(window.ui["debug"])
    assert debug["kind"] == "debug" and not debug["definition"]["source"]
    assert debug["definition"]["policy"] == policy.as_dict()
    assert debug["definition"]["policy_sha256"] == policy.sha256 == metric["policy_sha256"]

    rid = jobs.evaluate(p, job, [20001])[0]["id"]
    formal = p.run(rid)
    window.create_branch(rid, 3.0, (0, 0.04))
    fork = window.page.branch
    assert p.run(rid) == formal and formal["kind"] == "evaluation"
    assert fork["kind"] == "branch" and fork["definition"]["parent"] == rid
    assert fork["definition"]["source"] == formal["definition"]["source"]
    assert fork["definition"]["policy_sha256"] == policy.sha256
    assert "正式评测" in window.page.headers[0].toolTip()
    assert "调试分支" in window.page.headers[1].toolTip()
