"""Edits that previously diverged from the visible preference controls."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QComboBox, QLineEdit, QMessageBox, QPushButton

from virtlab.access import Preferences
from virtlab.desktop import prefs_pages
from virtlab.desktop.settings import Settings
from virtlab.desktop.window import Workbench
from virtlab.project import Project


@pytest.fixture
def settings(qtbot, tmp_path, monkeypatch):
    QApplication.instance().setStyle("Fusion")
    window = Workbench(
        Project.create(tmp_path / "project"),
        {"confirm_exit": False},
        Preferences(tmp_path / "profile"),
    )
    qtbot.addWidget(window)
    window.show()
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(args[-1]))
    dialog = Settings(window)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitExposed(dialog)
    yield dialog
    if dialog.isVisible():
        dialog.cancel()
    window.close()


@pytest.fixture
def probe(monkeypatch):
    # No network or real credentials. Resolve explicitly after leaving the Agent page.
    result = Future()
    monkeypatch.setattr(prefs_pages, "_POOL", SimpleNamespace(submit=lambda *a, **kw: result))
    return result


def test_pasted_alpha_color_does_not_change_the_preview(settings, qtbot):
    dialog = settings
    original = dialog.draft["accent"]
    dialog.open_picker()
    picker = dialog._picker
    picker.field.selectAll()
    picker.field.insert("#12345678")
    assert picker.error.isVisible() and not picker.confirm.isEnabled()
    assert picker.value == original and dialog.draft["accent"] == original
    picker.reject()
    dialog.hex.selectAll()
    dialog.hex.insert("#12345678")
    assert dialog.hex_error.isVisible()
    qtbot.mouseClick(dialog.apply_button, Qt.LeftButton)
    assert dialog.isVisible() and dialog.draft["accent"] == original
    assert dialog.host.prefs["accent"] == original
    dialog.hex.selectAll()
    dialog.hex.insert("#ab12cd")
    qtbot.mouseClick(dialog.apply_button, Qt.LeftButton)
    assert dialog.host.preferences.read()["accent"] == "#AB12CD"


def test_new_project_directory_cannot_descend_from_a_file(settings, tmp_path, qtbot, monkeypatch):
    dialog = settings
    existing = tmp_path / "existing.txt"
    existing.write_text("unchanged", encoding="utf-8")
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    dialog.select("general")
    dialog.findChild(QLineEdit, "project_dir").setText(str(existing / "sub" / "project"))
    dialog.select("simulation")
    qtbot.mouseClick(dialog.apply_button, Qt.LeftButton)
    assert warnings and dialog.isVisible() and dialog.category == "general"
    assert existing.read_text(encoding="utf-8") == "unchanged"
    destination = tmp_path / "新目录" / "Projects"
    dialog.findChild(QLineEdit, "project_dir").setText(str(destination))
    qtbot.mouseClick(dialog.apply_button, Qt.LeftButton)
    assert dialog.host.preferences.read()["project_dir"] == str(destination)
    assert not destination.exists()


def test_reselecting_a_model_after_typing_saves_the_visible_choice(settings, qtbot):
    dialog = settings
    dialog.select("agent")
    for combo in dialog.model_inputs:
        role = combo.objectName()
        value = combo.currentData()
        index = combo.currentIndex()
        combo.lineEdit().selectAll()
        qtbot.keyClicks(combo.lineEdit(), "manual-id")
        qtbot.keyClick(combo.lineEdit(), Qt.Key_Return)
        assert dialog.draft["models"][role] == "manual-id"
        combo.showPopup()
        qtbot.waitUntil(combo.view().isVisible)
        rect = combo.view().visualRect(combo.model().index(index, 0))
        qtbot.mouseClick(combo.view().viewport(), Qt.LeftButton, pos=rect.center())
        assert combo.currentText() == combo.itemText(index)
        assert dialog.draft["models"][role] == value
    qtbot.mouseClick(dialog.apply_button, Qt.LeftButton)
    assert dialog.host.preferences.read()["models"] == dialog.original["models"]


@pytest.mark.parametrize("success", [True, False])
def test_agent_probe_status_survives_tab_and_language_changes(settings, probe, qtbot, success):
    dialog = settings
    dialog.select("agent")
    dialog.findChild(QLineEdit, "endpoint").setText("https://service.invalid/v1")
    key = "test-credential"
    dialog.findChild(QLineEdit, "serviceCredential").setText(key)
    qtbot.mouseClick(dialog.test_button, Qt.LeftButton)
    dialog.select("about")
    if success:
        probe.set_result(["new-id", key])
    else:
        probe.set_exception(OSError(key))
    qtbot.waitUntil(lambda: dialog._testing is None)
    dialog.select("agent")
    message = dialog._service_result.text()
    assert ("连接成功" if success else "连接失败") in message
    assert key not in message
    assert all((combo.findData("new-id") >= 0) == success for combo in dialog.model_inputs)
    dialog.select("appearance")
    language = dialog.findChild(QComboBox, "lang")
    language.setCurrentIndex(language.findData("en"))
    dialog.select("agent")
    assert ("Connected" if success else "Connection failed") in dialog._service_result.text()
    assert dialog.test_button.isEnabled()
    qtbot.mouseClick(dialog.restore_button, Qt.LeftButton)
    assert not dialog._service_result.text() and not dialog._models


def test_pending_probe_cannot_populate_another_provider_at_the_same_url(settings, probe, qtbot):
    dialog = settings
    dialog.select("agent")
    endpoint = "http://127.0.0.1:8000/v1"
    dialog.findChild(QLineEdit, "endpoint").setText(endpoint)
    qtbot.mouseClick(dialog.test_button, Qt.LeftButton)
    qtbot.mouseClick(dialog.findChild(QPushButton, "provider_external"), Qt.LeftButton)
    dialog.findChild(QLineEdit, "endpoint").setText(endpoint)
    probe.set_result(["stale-suggestion"])
    qtbot.waitUntil(lambda: dialog._testing is None)
    assert not dialog._service_result.text() and not dialog._models
    assert dialog.test_button.isEnabled()
