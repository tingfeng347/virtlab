"""Desktop workflows against real training checkpoints, image channels and branch traces."""

import csv
import json
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QInputDialog,
    QMessageBox,
    QSpinBox,
    QTableWidget,
)

from virtlab import jobs
from virtlab.access import Preferences
from virtlab.desktop.window import Workbench
from virtlab.learning import SkillLibrary
from virtlab.project import Project
from virtlab.runs import Episode
from virtlab.sensors import read_dataset


@pytest.fixture
def host(qtbot, tmp_path, monkeypatch):
    QApplication.instance().setStyle("Fusion")
    project = Project.create(tmp_path / "project")
    window = Workbench(project, {"confirm_exit": False}, Preferences(tmp_path / "cfg"))
    window.notices = []
    monkeypatch.setattr(window, "message", window.notices.append)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    qtbot.addWidget(window)
    window.show()
    window.activateWindow()
    yield window
    for j in jobs.jobs(project):
        if j["status"] in jobs.ACTIVE:
            jobs.request(project, j["id"], "stop")
            qtbot.waitUntil(
                lambda j=j: jobs.get_job(project, j["id"])["status"] not in jobs.ACTIVE, timeout=30000
            )
    window.close()


def _respond(callback=lambda dialog: None):
    """Answer the next real modal. Always close it, including on test failure."""

    def edit():
        dialog = QApplication.activeModalWidget()
        try:
            assert isinstance(dialog, QDialog)
            callback(dialog)
            dialog.accept()
        finally:
            if dialog and dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(20, edit)


def _select(qtbot, view, key):
    i = next(i for i, row in enumerate(view.rows) if row.key == key)
    item = view.item(i)
    view.scrollToItem(item)
    qtbot.mouseClick(view.viewport(), Qt.LeftButton, pos=view.visualItemRect(item).center())


def test_empty_research_workspaces(host, qtbot):
    for mode in ("training", "datasets", "experiments"):
        host.switch(mode)
        qtbot.wait(30)
        page = host.page
        assert page.center.isVisible() and page.right.isVisible()
        if mode == "training":
            assert not page.history and page.primary.isEnabled()
            assert not page.reward.series
        elif mode == "datasets":
            assert not page.current and not page.export_button.isEnabled()
        else:
            assert not page.original and not page.branch and not page.export_button.isEnabled()
            assert all(v.renderer is None for v in page.panes)
        center = page.center.geometry()
        host.toggle_agent()
        qtbot.wait(20)
        assert not page.right.isVisible() and center == page.center.geometry()
        host.toggle_agent()


@pytest.mark.integration
def test_dataset_seek_edit_export_and_refresh(host, qtbot, tmp_path, monkeypatch):
    host.switch("datasets")
    page = host.page
    rid = Episode(host.project, kind="demo").finish()
    host.tick()
    assert page.current["id"] == rid
    qtbot.waitUntil(lambda: len(page.strip.images) == 14, timeout=10000)
    assert all(not pix.isNull() for pix in page.strip.images)
    _select(qtbot, page.labels, "3")
    assert host.current_time() == 6.5
    assert [v.request[1] for v in page.views] == [6.5] * 3
    assert all(not view.frame.isNull() for view in page.views)
    page._change_channel(0, "wrist")
    assert page.views[0].request[2] == "wrist"
    host.language()
    host.toggle_theme()
    qtbot.wait(100)
    page = host.page
    assert page.labels.currentItem().text() == "Place"
    assert page.views[0].request[1:3] == (6.5, "wrist")
    host.toggle_agent()
    assert host.ui["demo"] == rid
    host.toggle_agent()

    def annotate(dialog):
        dialog.note.setText("Release and settle")
        dialog.selected.setChecked(True)
        dialog.table.cellWidget(3, 0).setText("Release")

    _respond(annotate)
    qtbot.mouseClick(page.fields[4], Qt.LeftButton)
    labels = host.project.run(rid)["labels"]
    assert labels["selected"] and labels["note"] == "Release and settle"
    assert labels["segments"][-1]["label"] == "Release"
    assert page.strip.segments[-1]["label"] == "Release"
    host.project.annotate(rid, outcome="unknown")
    host.tick()
    assert page.fields[4].text().strip() == "Unlabelled"

    path = tmp_path / "dataset.zip"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), "ZIP (*.zip)"))

    def export(dialog):
        dialog.findChild(QCheckBox).setChecked(True)
        dialog.findChild(QSpinBox).setValue(500)

    _respond(export)
    qtbot.mouseClick(page.export_button, Qt.LeftButton)
    assert path.is_file(), host.notices
    record = read_dataset(path)["episodes"][0]
    assert record["id"] == rid and record["labels"]["selected"]
    assert record["samples"][0]["camera"]["name"] == "wrist"
    assert record["samples"][-1]["time"] == pytest.approx(10)
    with ZipFile(path) as archive:
        for sample in record["samples"]:
            for key in ["rgb", "depth", "segmentation"]:
                assert sample[key] in archive.namelist()


@pytest.mark.integration
def test_experiment_linked_replay_branch_and_export(host, qtbot, tmp_path, monkeypatch):
    rid = Episode(host.project, interval=0.2, place_offset=(0, -0.094)).finish()
    original_digest = host.project.run(rid)["digest"]
    host.switch("experiments")
    assert not host.page.branch
    _select(qtbot, host.page.points, "3.8")
    assert host.current_time() == 3.8
    _respond()
    host.page.new_branch()
    page = host.page
    qtbot.waitUntil(lambda: all(not pane.image.isNull() for pane in page.panes), timeout=5000)
    assert not page.original["result"]["success"]
    assert page.branch["result"]["success"]
    assert page.chart.marker == page.bar.marker == 3.8
    assert host.project.run(rid)["digest"] == original_digest
    assert page.changes[1][1].text() == "+0.04 m"
    start, end = page.bar.bounds()
    qtbot.mouseClick(page.bar, Qt.LeftButton, pos=QPoint(round(start + (end - start) * 0.82), 68))
    assert host.current_time() == pytest.approx(8.2, abs=0.02)
    assert all(v.frame["time"] == pytest.approx(8.2, abs=0.02) for v in page.panes)
    left, right = page.panes
    old = left.view["azimuth"]
    qtbot.mousePress(right, Qt.RightButton, pos=QPoint(120, 150))
    qtbot.mouseMove(right, QPoint(190, 160), delay=15)
    qtbot.mouseRelease(right, Qt.RightButton, pos=QPoint(190, 160))
    assert left.view["azimuth"] != old and left.view is right.view
    assert page.chart.series[1][2][-1][1] == page.branch["frames"][-1]["ee"][2]
    for label in ("json", "csv"):
        path = tmp_path / ("runs." + label)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, path=path: (str(path), ""))
        qtbot.mouseClick(page.export_button, Qt.LeftButton)
        assert path.is_file(), host.notices
        if label == "json":
            result = json.loads(path.read_bytes())
            assert result["runs"][0]["digest"] == original_digest
            assert result["runs"][1]["parent"] == rid
        else:
            with path.open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            assert len(rows) == sum(len(r["frames"]) for r in page.bar.rows)
            assert rows[-1]["run"] == page.branch["id"]
    _select(qtbot, page.tree, rid)
    assert page.tree.currentItem().data(Qt.UserRole) == rid
    view = left.view.copy()
    host.language()
    assert host.page.panes[0].view == view
    assert host.current_time() == pytest.approx(8.2, abs=0.02)


@pytest.mark.integration
def test_training_worker_controls_checkpoints_and_skill(host, qtbot, monkeypatch):
    host.switch("training")
    page = host.page

    def setup(dialog):
        updates, batch, seed = dialog.findChildren(QSpinBox)
        updates.setValue(4)
        batch.setValue(2)
        seed.setValue(7)

    _respond(setup)
    qtbot.mouseClick(page.primary, Qt.LeftButton)
    job = host.ui["job"]
    assert job and page.task["definition"]["iterations"] == 4
    qtbot.mouseClick(page.primary, Qt.LeftButton)

    def wait_state(status):
        def ready():
            page.tick()
            return page.task["status"] == status

        qtbot.waitUntil(ready, timeout=30000)

    wait_state("paused")
    initial = page.history[0]["policy_sha256"]
    qtbot.mouseClick(page.primary, Qt.LeftButton)
    wait_state("completed")
    assert page.history[0]["policy_sha256"] == initial
    assert len(page.history) == 4 and len(page.reward.series[0][2]) == 8
    assert page.success.series[0][2][-1][0] == page.history[-1]["steps"]
    qtbot.waitUntil(lambda: not page.preview.frame.isNull(), timeout=5000)
    _select(qtbot, page.snapshots, page.history[0]["checkpoint"])
    assert page.reward.marker == page.history[0]["steps"]
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **kw: ("test policy", True))
    page.publish()
    skill = SkillLibrary(host.project.root / "skills").resolve("test policy")
    assert skill.sha256 == initial
    qtbot.mouseClick(page.success, Qt.LeftButton, pos=page.success.bounds().bottomRight().toPoint())
    assert page.success.marker == page.history[-1]["steps"]

    def choose(dialog):
        table = dialog.findChild(QTableWidget)
        assert table.item(0, 2).text() == format(page.history[-1]["reward"], ".4f")
        dialog.findChildren(QComboBox)[0].setCurrentIndex(0)
        _respond(lambda evaluate: evaluate.findChildren(QSpinBox)[0].setValue(1))

    _respond(choose)
    page.compare()
    records = [r for r in host.project.runs() if r["kind"] == "evaluation"]
    assert len(records) == 2, host.notices
    assert [r["definition"]["source"]["iteration"] for r in records] == [1, 4]
    assert len({r["definition"]["scene_sha256"] for r in records}) == 1


def test_compact_docks_keep_form_fields_reachable(host, qtbot):
    host.resize(820, 570)
    host.prefs.update(scale=125, lang="en")
    for mode in ("training", "datasets"):
        host.switch(mode)
        if not host.page.right.isVisible():
            host.toggle_dock("right")
        qtbot.wait(40)
        page = host.page
        sidebar = page.right
        assert sidebar.isVisible()
        assert all(
            a.geometry().bottom() < b.geometry().top() for a, b in zip(page.fields, page.fields[1:])
        )
        scrollbar = sidebar.verticalScrollBar()
        assert scrollbar.maximum() > 0
        scrollbar.setValue(scrollbar.maximum())
        if mode == "training":
            assert page.primary.isVisible() and page.primary.accessibleName() == "New"
            assert page.preview.visibleRegion().boundingRect().height() >= 140
        else:
            assert not page.export_button.visibleRegion().isEmpty()
        host.toggle_agent()
        assert not sidebar.isVisible()
        host.toggle_agent()
        assert sidebar.isVisible() and scrollbar.value() == scrollbar.maximum()
