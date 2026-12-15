"""Exercise the actual Qt export controls and inspect the resulting data."""

from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QPushButton,
    QSpinBox,
)

from virtlab.access import Access, Preferences
from virtlab.desktop.window import Workbench
from virtlab.project import Project
from virtlab.robots import builtin
from virtlab.runs import Episode, make_world
from virtlab.sensors import Camera, export_dataset, read_dataset

pytestmark = pytest.mark.integration


def _accept(edit):
    def interact():
        dialog = QApplication.activeModalWidget()
        try:
            assert isinstance(dialog, QDialog)
            edit(dialog)
            dialog.findChild(QPushButton, "primary").click()
        finally:
            if dialog and dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(30, interact)


def test_qt_wrist_export_keeps_labels_calibration_and_terminal_sample(qtbot, tmp_path, monkeypatch):
    p = Project.create(tmp_path / "原始项目")
    Access(p).robot(builtin("panda"), save=True)
    demo = Episode(p, kind="demo", seed=13).finish()
    Episode(p, kind="demo", seed=20).finish()
    host = Workbench(p, {"confirm_exit": False}, Preferences(tmp_path / "prefs"))
    qtbot.addWidget(host)
    host.show()
    notices = []
    monkeypatch.setattr(host, "message", notices.append)
    qtbot.mouseClick(host.tabs[3], Qt.LeftButton)
    page = host.page
    page.select(demo)
    page._change_channel(0, "wrist")

    def annotate(dialog):
        dialog.note.setText("成功 · 轻放后平稳退出")
        dialog.selected.setChecked(True)
        dialog.table.cellWidget(0, 0).setText("接近方块")

    _accept(annotate)
    qtbot.mouseClick(page.fields[4], Qt.LeftButton)
    target = tmp_path / "中文标注.zip"

    def choose_path(parent, *args):
        # Keep a real nested Qt event loop between reviewing the options and
        # starting the export. No native desktop dialog or user profile access.
        dialog = QDialog(parent)
        QTimer.singleShot(25, dialog.accept)
        assert dialog.exec() == QDialog.Accepted
        return str(target), "ZIP (*.zip)"

    def options(dialog):
        scope, camera = dialog.findChildren(QComboBox)
        scope.setCurrentIndex(1)
        assert scope.currentData() == [demo]
        dialog.findChild(QCheckBox).setChecked(True)
        assert camera.currentData() == "wrist"
        dialog.findChild(QSpinBox).setValue(213)

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose_path)
    _accept(options)
    qtbot.mouseClick(page.export_button, Qt.LeftButton)
    assert target.is_file(), notices
    row = p.run(demo)
    dataset = read_dataset(target)
    (episode,) = dataset["episodes"]
    assert episode["id"] == demo and episode["frames"] == row["frames"]
    assert episode["labels"] == row["labels"]
    assert episode["labels"]["note"] == "成功 · 轻放后平稳退出"
    assert episode["labels"]["segments"][0]["label"] == "接近方块"
    samples = episode["samples"]
    assert [s["index"] for s in samples] == [0, 213, 426, 500]
    assert samples[-1]["time"] == row["result"]["duration"]
    assert samples[0]["camera"]["position"] != samples[2]["camera"]["position"]
    world = make_world(p, row["definition"]["state"], row["definition"]["seed"])
    with ZipFile(target) as z, Camera(world.model, 640, 360) as sensor:
        for sample in samples:
            frame = row["frames"][sample["index"]]
            assert sample["time"] == frame["time"]
            truth = sensor.capture(frame, camera="wrist")
            assert sample["camera"] == sensor.calibration("wrist")
            with z.open(sample["rgb"]) as f, Image.open(f) as image:
                np.testing.assert_array_equal(np.asarray(image), truth["rgb"])
            for key in ("segmentation", "depth"):
                with z.open(sample[key]) as f:
                    array = np.load(f, allow_pickle=False)
                np.testing.assert_array_equal(array, truth[key])
            labels = episode["segmentation_labels"]
            for obj, kind in np.unique(truth["segmentation"].reshape(-1, 2), axis=0):
                if obj == -1:
                    assert kind == -1
                else:
                    assert labels[obj]["object_type"] == kind
                    assert labels[obj]["body_id"] == world.model.geom_bodyid[obj]
    host.close()


def test_short_manual_recordings_keep_both_boundaries_and_reject_missing_images(tmp_path):
    p = Project.create(tmp_path / "lab")
    episode = Episode(p, kind="demo", action_source="manual")
    episode.step(episode.world.expert())
    demo = episode.save()
    path = tmp_path / "short.zip"
    export_dataset(p, [demo], path, image_stride=999, camera="overhead", width=128, height=96)
    item = read_dataset(path)["episodes"][0]
    assert [s["index"] for s in item["samples"]] == [0, 1]
    assert item["frames"][0]["effective"] == item["samples"][1]["time"]
    broken = tmp_path / "partial.zip"
    with ZipFile(path) as src, ZipFile(broken, "w") as target:
        for key in src.namelist():
            if key != item["samples"][-1]["depth"]:
                target.writestr(key, src.read(key))
    with pytest.raises(ValueError, match="depth"):
        read_dataset(broken)
