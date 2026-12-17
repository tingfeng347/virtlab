"""Actual viewport capabilities are visible independently of training choices."""

from copy import deepcopy

import pytest
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QMessageBox, QPushButton

from virtlab.desktop.settings import Settings, defaults


@pytest.fixture
def host(qtbot):
    QApplication.instance().setStyle("Fusion")
    window = QMainWindow()
    window.prefs = defaults()
    window.api_key = ""
    window.resize(820, 570)
    qtbot.addWidget(window)
    window.show()
    return window


def test_rendering_page_exposes_measured_device_and_active_samples(host, qtbot, monkeypatch):
    from virtlab import graphics

    context = dict(
        available=True,
        renderer="Example Discrete GPU",
        vendor="Example Vendor",
        version="4.6 Driver 123",
        backend="glfw",
        requested_msaa=8,
        msaa=2,
        software=False,
    )
    monkeypatch.setattr(graphics, "current", lambda: context.copy())
    monkeypatch.setattr("virtlab.desktop.settings.platform.system", lambda: "Windows")
    host.prefs["lang"] = "en"
    dialog = Settings(host, category="rendering")
    qtbot.addWidget(dialog)
    dialog.show()
    QApplication.processEvents()
    assert dialog.findChild(QLabel, "renderDevice").accessibleName() == context["renderer"]
    assert "Example Vendor" in dialog.findChild(QLabel, "renderDriver").accessibleName()
    assert "4.6 Driver 123" in dialog.findChild(QLabel, "renderDriver").accessibleName()
    sampling = dialog.findChild(QLabel, "renderSamples").accessibleName()
    assert "8×" in sampling and "2×" in sampling
    assert dialog.scroll.verticalScrollBar().maximum() == 0
    before = deepcopy(dialog.draft)
    messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: messages.append(args[-1]))
    dialog.findChild(QPushButton, "renderDeviceHelp").click()
    assert dialog.draft == before
    assert "training" in messages[0].lower()
    assert "restart" in messages[0].lower()
    dialog.reject()


def test_rendering_page_does_not_probe_or_invent_an_uncreated_device(host, qtbot, monkeypatch):
    from virtlab import graphics

    monkeypatch.setattr(graphics, "current", lambda: {"available": False})
    dialog = Settings(host, category="rendering")
    qtbot.addWidget(dialog)
    dialog.show()
    assert "尚未创建" in dialog.findChild(QLabel, "renderDevice").accessibleName()
    assert "—" in dialog.findChild(QLabel, "renderSamples").accessibleName()
    dialog.reject()


def test_lightweight_settings_can_change_training_device(host, qtbot, monkeypatch):
    from virtlab import compute, cuda_env
    from virtlab.desktop import cuda_setup

    monkeypatch.setattr(cuda_env, "supported", lambda: True)
    report = {"devices": [compute.CPU], "nvidia": "Test GPU"}
    monkeypatch.setattr(compute, "devices", lambda: report)

    def configure(parent, t):
        assert parent is dialog
        report["devices"].append({"device": "cuda:0", "name": "Test GPU"})
        return True

    monkeypatch.setattr(cuda_setup, "configure", configure)
    dialog = Settings(host, category="rendering")
    qtbot.addWidget(dialog)
    dialog.show()
    label = dialog.findChild(QLabel, "renderTrainingNote")
    qtbot.waitUntil(lambda: "CPU" in label.accessibleName())
    assert "Test GPU" in label.toolTip()

    dialog.findChild(QPushButton, "cuda-setup").click()
    qtbot.waitUntil(lambda: "CUDA:0" in label.accessibleName())
    assert dialog.scroll.horizontalScrollBar().maximum() == 0
    dialog.reject()
