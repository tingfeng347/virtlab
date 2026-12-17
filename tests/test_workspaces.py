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
    QDoubleSpinBox,
    QFileDialog,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
)

from virtlab import archive, jobs
from virtlab.access import Preferences
from virtlab.desktop import actions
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
def test_dataset_review_waits_for_the_last_thumbnail(host):
    from PySide6.QtGui import QPixmap

    from virtlab.desktop.review import _wait_for_thumbnails

    host.switch("datasets")
    strip = host.page.strip
    _wait_for_thumbnails(strip, require_images=False, timeout_ms=0)
    Episode(host.project, kind="demo").finish()
    host.tick()
    strip.timer.stop()
    assert strip.rid and strip.isVisible() and strip.thumbnail_count == 14
    with pytest.raises(RuntimeError, match="thumbnails incomplete"):
        _wait_for_thumbnails(strip, require_images=True, timeout_ms=0)
    # A late thumbnail must be included in the capture, even on a slow renderer.
    QTimer.singleShot(25, strip, lambda: strip.timer.start(0))
    _wait_for_thumbnails(strip, require_images=True)
    assert len(strip.images) == 14
    strip.images[-1] = QPixmap()
    with pytest.raises(RuntimeError, match="Missing dataset thumbnail"):
        _wait_for_thumbnails(strip, require_images=True)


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
        updates, batch, seed = [
            field for field in dialog.findChildren(QSpinBox) if field.objectName() != "training-workers"
        ]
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
    frozen = page.task["definition"]
    host.project.configure(simulation={"frequency": 25}, protocol={"stable_time": 0.75})
    initial = page.history[0]["policy_sha256"]
    qtbot.mouseClick(page.primary, Qt.LeftButton)
    wait_state("completed")
    assert page.task["definition"] == frozen
    assert page.task["definition"]["state"]["digest"] != host.project.state()["digest"]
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


def test_training_form_reviews_revision_and_detects_concurrent_changes(host):
    host.switch("training")
    project = host.project

    def change_scene(dialog):
        rules = dialog.findChild(QLabel, "experiment-protocol").text()
        permitted = dialog.findChild(QLabel, "experiment-observations").text()
        assert rules.startswith("v1") and "0.5 s" in rules
        assert "pick" in permitted and "cube" not in permitted
        project.configure(protocol={"stable_time": 0.7})

    _respond(change_scene)
    host.page.new_job()
    assert "变更" in host.notices[-1]
    assert not jobs.jobs(project)


@pytest.mark.integration
def test_frozen_jobs_independent_evaluations_and_transferred_skill(host, qtbot, tmp_path, monkeypatch):
    p = host.project
    demo = Episode(p, kind="demo").finish()
    p.annotate(demo, selected=True)
    bc = jobs.submit(p, "bc", detached=False)
    ppo = jobs.submit(p, "ppo", iterations=2, options={"batch_size": 2}, detached=False)
    host.switch("training")
    page = host.page
    assert page.task["id"] == ppo
    initial = page.task["definition"]["state"]
    assert all(f.isReadOnly() if isinstance(f, QLineEdit) else not f.isEnabled() for f in page.fields)
    p.configure(protocol={"stable_time": 0.75})
    p.edit({"bin": {"position": [0.505, -0.18, 0.05], "size": [0.28, 0.18, 0.1]}})
    p.annotate(demo, selected=False, note="later")
    page.refresh()
    assert initial["digest"] != p.state()["digest"]
    assert jobs.get_job(p, bc)["definition"]["demos"][0]["labels"]["selected"]
    qtbot.waitUntil(lambda: page._preview_key is not None, timeout=5000)
    assert page._preview_key[:2] == (ppo, page.history[-1]["policy_sha256"])
    assert page._preview_world.time == pytest.approx(4.2)
    assert page._preview_world.scene["bin"]["position"] == initial["scene"]["bin"]["position"]

    def choose_other(dialog):
        assert dialog.findChild(QLabel, "experiment-protocol").text().startswith("v1")
        candidates = dialog.findChild(QComboBox, "evaluation-policy")
        assert bc in candidates.itemText(2)
        candidates.setCurrentIndex(2)
        dialog.findChildren(QSpinBox)[0].setValue(1)

    _respond(choose_other)
    page.evaluate()
    runs = [r for r in p.runs() if r["kind"] == "evaluation"]
    assert len(runs) == 2, host.notices
    assert [r["definition"]["source"]["job"] for r in runs] == [ppo, bc]
    assert runs[0]["definition"]["scene_sha256"] == runs[1]["definition"]["scene_sha256"]
    assert runs[1]["result"]["success"] and "平均成功用时" in host.notices[-1]
    assert all(r["definition"]["state"]["protocol"] == initial["protocol"] for r in runs)
    version = runs[1]["definition"]["policy_sha256"]
    _select(qtbot, page.job_list, bc)
    assert page._metric()["policy_sha256"] == version

    def select_another_checkpoint(*args, **kwargs):
        # Simulate the checkpoint shown in the background changing while the
        # user enters a name. Publishing must preserve the version they saw.
        page.select_checkpoint(page.history[0]["checkpoint"])
        return "抓放", True

    monkeypatch.setattr(QInputDialog, "getText", select_another_checkpoint)
    page.publish()
    lib = SkillLibrary(p.root / "skills")
    assert lib.resolve("抓放").sha256 == version
    host.switch("experiments")
    host.page.select(runs[0]["id"], side=0)
    host.page.select(runs[1]["id"], side=1)
    assert host.page.chart.marker is None and host.page.cells[0][2].text() == "右侧"
    assert version[:12] in host.page.headers[1].toolTip()
    assert host.page.panes[1].frame["time"] == pytest.approx(8.2)
    lite = archive.unpack(archive.export(p, tmp_path / "lite.vlab"), tmp_path / "lite")
    assert not lite.runs() and not jobs.jobs(lite)
    host.set_project(lite)

    def run_skill(_host, entries):
        assert version[:10] in entries[0][0]
        entries[0][1]()

    monkeypatch.setattr(actions, "popup", run_skill)
    host.skills_menu()
    host.set_playing(False)
    replay = lite.run(host.ui["debug"])
    assert replay["result"]["success"]
    assert replay["definition"]["policy_sha256"] == version
    assert replay["definition"]["state"]["scene"] == p.state()["scene"]
    assert replay["definition"]["state"]["scene"] != initial["scene"]

    # The older experiment remains reproducible after publishing a new active
    # policy, including its exact job, selected demonstration and seed.
    lib.publish("抓放", jobs.folder(p, ppo) / "policy.json")
    archive_path = archive.export(p, tmp_path / "experiment.vlab", run=runs[1]["id"])
    restored = archive.unpack(archive_path, tmp_path / "experiment")
    migrated = SkillLibrary(restored.root / "skills")
    assert migrated.resolve("抓放").sha256 != version
    pinned = migrated.resolve("抓放", version)
    saved = restored.run(runs[1]["id"])
    assert archive.capabilities(restored)["playback"]
    assert jobs.get_job(restored, bc)["progress"]["policy_sha256"] == pinned.sha256 == version
    assert restored.run(demo)["labels"]["selected"] is False
    assert jobs.get_job(restored, bc)["definition"]["demos"][0]["labels"]["selected"] is True
    d = saved["definition"]
    restored_run = Episode(
        restored, policy=pinned.as_dict(), kind="evaluation", seed=d["seed"], state=d["state"]
    ).finish()
    repeat = restored.run(restored_run)
    assert repeat["result"] == saved["result"] and repeat["frames"] == saved["frames"]


@pytest.mark.integration
def test_training_parameters_preview_and_formal_pair(host, qtbot, monkeypatch):
    from virtlab.learning import Policy, load_policy, randomized_scene
    from virtlab.learning.storage import read

    project = host.project
    allowed = ["time", "pick", "place"]
    project.configure(protocol={"observations": allowed})
    demo = Episode(project, kind="demo").finish()
    project.annotate(demo, selected=True)
    host.switch("training")
    page = host.page
    original = Policy.__call__
    seen = set()

    def inspect(self, obs):
        seen.add(tuple(sorted(obs)))
        return original(self, obs)

    monkeypatch.setattr(Policy, "__call__", inspect)

    def configure(dialog):
        dialog.findChild(QComboBox).setCurrentText("BC")
        # This test verifies NumPy checkpoint options. Pin CPU even when
        # accelerator discovery finishes while the dialog is open.
        device = dialog.findChild(QComboBox, "training-device")
        device.setCurrentIndex(device.findData("cpu"))
        device.activated.emit(device.currentIndex())
        updates, batch, seed = [
            field for field in dialog.findChildren(QSpinBox) if field.objectName() != "training-workers"
        ]
        assert batch.maximum() == batch.value() == 1
        updates.setValue(5)
        seed.setValue(948)
        dialog.findChild(QDoubleSpinBox).setValue(0.475)

    _respond(configure)
    page.new_job()

    def ready():
        page.tick()
        return page.task["status"] == "completed" and page._preview_key is not None

    qtbot.waitUntil(ready, timeout=20000)
    task = page.task
    assert len(page.history) == 5 and task["definition"]["algorithm"] == "bc"
    assert [page.fields[i].text() for i in [1, 2, 3, 5]] == ["1", "0.475", "1", "948"]
    folder = jobs.folder(project, task["id"])
    state = task["definition"]["state"]
    checkpoint = read(folder / task["progress"]["checkpoint"])
    assert checkpoint["options"] == {"batch_size": 1, "learning_rate": 0.475}
    assert checkpoint["seed"] == 948
    assert seen == {tuple(sorted(allowed))}
    initial = folder / "initial.json"
    assert load_policy(initial).sha256 == task["progress"]["initial_sha256"]

    def before_after(dialog):
        combo = dialog.findChild(QComboBox, "evaluation-policy")
        combo.setCurrentIndex(1)
        count, seed = dialog.findChildren(QSpinBox)
        count.setValue(2)
        seed.setValue(541)

    _respond(before_after)
    page.evaluate()
    trials = [r for r in project.runs() if r["kind"] == "evaluation"]
    assert len(trials) == 4, host.notices
    for trial in trials:
        record = project.run(trial["id"])
        d = record["definition"]
        assert d["seed"] in [541, 542]
        assert d["state"]["scene"] == randomized_scene(state["scene"], d["seed"], split="test")
        assert d["state"]["protocol"] == state["protocol"]
        assert all(set(f["obs"]) == set(allowed) for f in record["frames"])
        key = "initial_sha256" if d["source"]["iteration"] == 0 else "policy_sha256"
        assert d["source"]["policy_sha256"] == d["policy_sha256"] == task["progress"][key]
    for seed in (541, 542):
        pair = [r for r in trials if r["definition"]["seed"] == seed]
        assert {r["definition"]["source"]["iteration"] for r in pair} == {0, 5}
        assert len({r["definition"]["scene_sha256"] for r in pair}) == 1
    assert seen == {tuple(sorted(allowed))}

    # Both policy files are verified before any result is recorded, even when
    # the second file in the comparison is the damaged one.
    latest = folder / task["progress"]["checkpoint"]
    original_bytes = latest.read_bytes()
    latest.write_bytes((folder / page.history[0]["checkpoint"]).read_bytes())
    _respond(before_after)
    page.evaluate()
    assert "校验" in host.notices[-1]
    latest.write_bytes(original_bytes)
    initial.write_bytes((folder / "policy.json").read_bytes())
    _respond(before_after)
    page.evaluate()
    assert "校验" in host.notices[-1]
    assert [r for r in project.runs() if r["kind"] == "evaluation"] == trials


@pytest.mark.integration
def test_compare_uses_distinct_versions(host):
    host.project.configure(protocol={"timeout": 1})
    jobs.submit(host.project, "ppo", iterations=2, options={"batch_size": 2}, detached=False)
    host.switch("training")
    page = host.page
    page.select_checkpoint(page.history[0]["checkpoint"])

    def choose(dialog):
        left, right = dialog.findChildren(QComboBox)
        assert left.currentIndex() != right.currentIndex()
        left.setCurrentIndex(right.currentIndex())
        evaluate = dialog.findChild(QPushButton, "primary")
        assert not evaluate.isEnabled()

    _respond(choose)
    page.compare()
    assert not host.project.runs()


def test_training_form_locks_for_missing_observations_and_empty_selection(host):
    host.switch("training")
    page = host.page

    def missing_demo(dialog):
        start = dialog.findChild(QPushButton, "primary")
        assert start.isEnabled()
        dialog.findChild(QComboBox).setCurrentText("BC")
        assert not start.isEnabled()

    _respond(missing_demo)
    page.new_job()
    assert not jobs.jobs(host.project)
    host.project.configure(protocol={"observations": ["time", "pick"]})

    def missing_place(dialog):
        assert not dialog.findChild(QPushButton, "primary").isEnabled()
        assert any("place" in label.text() for label in dialog.findChildren(QLabel))

    _respond(missing_place)
    page.new_job()
    assert not jobs.jobs(host.project)


@pytest.mark.integration
def test_single_checkpoint_compare_offers_the_initial_version(host):
    host.project.configure(protocol={"timeout": 1})
    jobs.submit(host.project, "ppo", iterations=1, options={"batch_size": 2}, detached=False)
    host.switch("training")

    def accept_pair(dialog):
        assert dialog.findChild(QComboBox, "evaluation-policy").currentIndex() == 1
        dialog.findChildren(QSpinBox)[0].setValue(1)

    _respond(accept_pair)
    host.page.compare()
    assert [r["definition"]["source"]["iteration"] for r in host.project.runs()] == [0, 1]


def test_training_device_picker_uses_verified_devices_only(host, monkeypatch, qtbot):
    from virtlab import compute
    from virtlab.desktop.training import _device_field

    devices = [compute.CPU, {"device": "rocm:1", "name": "AMD test GPU", "precision": "float32"}]
    monkeypatch.setattr(compute, "devices", lambda: {"devices": devices})
    menu = _device_field(host)
    qtbot.addWidget(menu)
    qtbot.waitUntil(lambda: menu.count() == 3)
    assert [menu.itemData(i) for i in range(menu.count())] == ["cpu", "auto", "rocm:1"]
    assert menu.currentText() == "CPU"
    assert "ROCm:1" in menu.itemText(1) and "AMD test GPU" in menu.toolTip()


def test_training_device_picker_prioritizes_verified_cuda(host, monkeypatch, qtbot):
    from virtlab import compute
    from virtlab.desktop.training import _device_field

    devices = [
        compute.CPU,
        {"device": "torch:cpu", "name": "PyTorch CPU", "precision": "float32"},
        {"device": "cuda:1", "name": "NVIDIA test GPU", "precision": "float32"},
    ]
    monkeypatch.setattr(compute, "devices", lambda: {"devices": devices})
    menu = _device_field(host)
    qtbot.addWidget(menu)
    qtbot.waitUntil(lambda: menu.count() == 4)
    assert menu.currentData() == "cuda:1" and menu.itemText(2) == "PyTorch CPU"
    assert "CUDA:1" in menu.itemText(1)


@pytest.mark.integration
def test_tensor_job_from_the_training_dialog(host, qtbot):
    from virtlab import compute

    target = compute.preferred(compute.devices())
    if target["device"] == "cpu":
        pytest.skip("An optional hardware accelerator is required for this test")
    host.project.configure(protocol={"timeout": 1})
    host.switch("training")
    page = host.page

    def select(dialog):
        picker = dialog.findChild(QComboBox, "training-device")
        qtbot.waitUntil(lambda: picker.findData(target["device"]) >= 0)
        picker.setCurrentIndex(picker.findData(target["device"]))
        updates, batch, _ = [
            field for field in dialog.findChildren(QSpinBox) if field.objectName() != "training-workers"
        ]
        updates.setValue(2)
        batch.setValue(2)

    _respond(select)
    page.new_job()
    assert page.task is not None, host.notices
    qtbot.waitUntil(
        lambda: jobs.get_job(host.project, page.task["id"])["status"] not in jobs.ACTIVE, timeout=60000
    )
    page.refresh()
    assert page.task["status"] == "completed", page.task["error"]
    assert page.task["definition"]["compute"]["device"] == target["device"]
    assert page.task["progress"]["device"] == target["device"]
    assert target["name"] in page.fields[4].toolTip()


@pytest.mark.integration
def test_pytorch_export_selected_version_and_load_in_debug(host, monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from virtlab.pytorch import load_weights

    monkeypatch.setenv("HOME", str(tmp_path))
    host.project.configure(protocol={"timeout": 1})
    job = jobs.submit(host.project, "ppo", iterations=2, options={"batch_size": 2}, detached=False)
    host.switch("training")
    first = jobs.metrics(host.project, job)[0]
    host.page.select_checkpoint(first["checkpoint"])
    out = tmp_path / "权重 1.pt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(out), ""))
    host.page.export_weights()
    assert out.exists(), host.notices
    assert load_weights(out).sha256 == first["policy_sha256"]
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (str(out), ""))
    host.load_policy()
    host.set_playing(False)
    assert host.mode == "debug", host.notices
    record = host.project.run(host.ui["debug"])
    assert record["kind"] == "debug"
    assert record["definition"]["policy"] == load_weights(out).as_dict()
    out.write_bytes(b"broken policy")
    host.load_policy()
    assert "PyTorch" in host.notices[-1]
    assert host.ui["debug"] == record["id"]


def test_agent_edit_rechecks_revision_after_confirmation(host, monkeypatch):
    host.switch("scene")
    change = {"bin": {"size": [0.28, 0.18, 0.1]}}
    base = host.project.state()["revision"]

    def external_edit(*_args):
        host.project.edit({"bin": {"position": [0.50, -0.18, 0.05]}})
        return QMessageBox.Yes

    monkeypatch.setattr(QMessageBox, "question", external_edit)
    host.preview_edit(change, base)
    assert "场景已更新" in host.notices[-1]
    state = host.project.state()
    assert state["revision"] == base + 1
    assert state["scene"]["bin"]["position"] == [0.50, -0.18, 0.05]
    assert state["scene"]["bin"]["size"][0] == 0.24


def test_play_and_step_explain_missing_observations(host):
    host.project.configure(protocol={"observations": ["time", "joints", "grip"]})
    host.after_edit()
    for mode in ("scene", "debug"):
        host.switch(mode)
        for operation in (host.play, host.step, lambda: host.run_debug(kind="demo")):
            host.notices.clear()
            operation()
            assert "评测规则" in host.notices[-1]
            assert "pick" in host.notices[-1] and "place" in host.notices[-1]
            assert not host.playing and not host.project.runs()
    # Manual teleoperation does not require the automatic controller's measurements.
    host.start_record()
    assert host.recording
    host.stop_record()


def test_recording_in_project_without_its_imported_arm(host, tmp_path):
    from shutil import copytree

    from virtlab.access import Access
    from virtlab.robots import builtin

    src = Project.create(tmp_path / "original")
    packaged = builtin("panda")
    folder = copytree(packaged.parent, src.root / "panda")
    path = folder / "custom.xml"
    path.write_bytes((folder / packaged.name).read_bytes() + b"\n")
    assert Access(src).robot(path, save=True)["verified"]
    lite = archive.unpack(archive.export(src, tmp_path / "lite"), tmp_path / "remote")
    host.set_project(lite)
    host.switch("scene")
    assert host.model_error
    for operation in (host.play, host.step, host.start_record):
        host.notices.clear()
        operation()
        assert "重新导入" in host.notices[-1] and "custom.xml" in host.notices[-1]
        assert not host.recording and not host.playing and not lite.runs()
