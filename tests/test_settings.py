"""Exercise the modal preference sheets, never touching live preferences or credentials."""

from __future__ import annotations

import json
import threading
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QToolButton,
)

from virtlab.access import Preferences
from virtlab.desktop.prefs_pages import _Capture
from virtlab.desktop.prefs_widgets import Toggle
from virtlab.desktop.settings import CATEGORIES, Settings, defaults
from virtlab.desktop.style import apply_style


class Host(QMainWindow):
    def __init__(self, folder):
        super().__init__()
        self.preferences = Preferences(folder)
        self.api_key = ""
        self.help_pages = []
        self.preview({**defaults(), "last_project": "/untouched"})
        self.resize(1586, 992)
        self.show()

    def preview(self, prefs):
        self.prefs = deepcopy(prefs)
        apply_style(self, self.prefs)

    def apply(self, prefs):
        self.preferences.save(prefs)
        self.preview(prefs)

    def help(self, page):
        self.help_pages.append(page)


@pytest.fixture
def host(qtbot, tmp_path):
    QApplication.instance().setStyle("Fusion")
    window = Host(tmp_path / "cfg")
    qtbot.addWidget(window)
    return window


@pytest.fixture
def prefs(qtbot, host, monkeypatch):
    # Unhandled dialogs in a headless test would otherwise block the event loop.
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: pytest.fail(a[-1]))
    dialog = Settings(host)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitExposed(dialog)
    return dialog


def test_all_sheets_fit_both_languages_and_compact_windows(host, qtbot):
    for lang, mode, width, height, scale in (
        ("zh", "dark", 1586, 992, 100),
        ("en", "dark", 1280, 800, 125),
        ("en", "light", 820, 570, 125),
        ("zh", "light", 820, 570, 125),
    ):
        host.resize(width, height)
        host.preview({**host.prefs, "lang": lang, "theme": mode, "scale": scale})
        d = Settings(host)
        qtbot.addWidget(d)
        d.show()
        assert d.size().toTuple() == (min(width - 28, 906), min(height - 28, 640))
        for tab in CATEGORIES:
            qtbot.mouseClick(d.tabs[tab], Qt.LeftButton)
            QApplication.processEvents()
            assert d.category == tab
            assert d.scroll.horizontalScrollBar().maximum() == 0
            assert d.tabs[tab].isChecked() and sum(b.isChecked() for b in d.tabs.values()) == 1
            assert d.scroll.verticalScrollBar().maximum() == 0
            for widget in d.findChildren(QLabel) + d.findChildren(QPushButton):
                if widget.isVisible() and widget.text():
                    icon = 0
                    if isinstance(widget, QPushButton) and not widget.icon().isNull():
                        icon = widget.iconSize().width() + 4
                    assert (
                        widget.fontMetrics().horizontalAdvance(widget.text()) + icon <= widget.width()
                    ), widget.text()
            assert d.restore_button.isEnabled() == (tab != "about")
        if width == 820:
            d.select("shortcuts")
            QApplication.processEvents()
            assert d.findChild(QLineEdit, "search_shortcuts").height() >= 30
        d.move(host.mapToGlobal(host.rect().center()) - d.rect().center())
        d.select("appearance")
        QApplication.processEvents()
        d.open_picker()
        QApplication.processEvents()
        bounds = host.rect().translated(host.mapToGlobal(QPoint()))
        assert bounds.contains(d._picker.geometry())
        assert (
            d._picker.geometry().top()
            > d.close_button.mapToGlobal(d.close_button.rect().bottomLeft()).y()
        )
        assert d._picker.geometry().bottom() < d.apply_button.mapToGlobal(QPoint()).y()
        density = d.findChild(QPushButton, "density_loose")
        assert not d._picker.geometry().intersects(
            density.rect().translated(density.mapToGlobal(QPoint()))
        )
        d._picker.reject()
        d.cancel()


def test_picker_escape_invalid_hex_apply_and_cancel(host, prefs, qtbot):
    d = prefs
    original = deepcopy(host.prefs)
    qtbot.mouseClick(d.hex, Qt.LeftButton)
    picker = d._picker
    assert picker.isVisible()
    picker.field.selectAll()
    qtbot.keyClicks(picker.field, "#1234")
    assert not picker.confirm.isEnabled() and picker.error.isVisible()
    assert d.draft["accent"] == original["accent"]
    qtbot.keyClicks(picker.field, "56")
    qtbot.waitUntil(lambda: host.prefs["accent"] == "#123456")
    qtbot.keyClick(picker.field, Qt.Key_Escape)
    assert d.isVisible() and not picker.isVisible()
    qtbot.waitUntil(lambda: host.prefs == original)
    d.open_picker()
    picker = d._picker
    qtbot.mouseClick(picker.slider, Qt.LeftButton, pos=QPoint(70, 10))
    assert picker.value != original["accent"]
    qtbot.mouseClick(picker.plane, Qt.LeftButton, pos=QPoint(80, 70))
    picker.field.selectAll()
    qtbot.keyClicks(picker.field, "3978e8")
    assert not picker.error.isVisible()
    qtbot.mouseClick(picker.confirm, Qt.LeftButton)
    assert d.hex.text() == "#3978E8"
    assert d.swatches[4].isChecked()
    qtbot.waitUntil(lambda: host.prefs["accent"] == "#3978E8")
    d.hex.selectAll()
    qtbot.keyClicks(d.hex, "#gggggg")
    assert d.hex_error.isVisible()
    d.accept()
    assert d.isVisible() and d.draft["accent"] == "#3978E8"
    d.cancel_button.click()
    assert host.prefs == original and host.preferences.read() == {}


def test_only_appearance_previews_and_reset_is_local(prefs, host, qtbot, monkeypatch, tmp_path):
    d = prefs
    d.select("general")
    project_dir = str(tmp_path / "my projects")
    d.findChild(QLineEdit, "project_dir").setText(project_dir)
    auto = d.findChild(Toggle, "autosave")
    auto.click()
    assert not d.findChild(QComboBox, "save_minutes").isEnabled()
    copies = d.findChild(QSpinBox, "backups")
    qtbot.mouseClick(copies, Qt.LeftButton, pos=QPoint(copies.width() - 16, 9))
    assert d.draft["backups"] == 11
    d.select("appearance")
    d.tiles["light"].click()
    assert host.prefs["theme"] == "light"
    lang = d.findChild(QComboBox, "lang")
    lang.setCurrentIndex(lang.findData("en"))
    d.findChild(QPushButton, "density_loose").click()
    d.findChild(Toggle, "tips").click()
    d.swatches[5].click()
    qtbot.waitUntil(lambda: host.prefs["accent"] == "#9C57E7")
    assert host.prefs["lang"] == "en" and host.prefs["density"] == "loose" and not host.prefs["tips"]
    assert host.prefs["autosave"] and host.prefs["project_dir"] == "~/VirtLab"
    d.restore_button.click()
    assert host.prefs["lang"] == "zh" and host.prefs["theme"] == "dark"
    assert d.draft["project_dir"] == project_dir
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.No)
    qtbot.keyClick(d, Qt.Key_Escape)
    assert d.isVisible() and host.preferences.read() == {}
    d.apply_button.click()
    saved = host.preferences.read()
    assert saved == host.prefs and saved["last_project"] == "/untouched"
    assert not saved["autosave"] and saved["backups"] == 11
    assert d.result() == QDialog.Accepted


def test_shortcuts_capture_filter_replace_and_reset(prefs, qtbot, monkeypatch):
    d = prefs
    d.select("shortcuts")
    search = d.findChild(QLineEdit, "search_shortcuts")
    qtbot.keyClicks(search, "move")
    assert d.findChild(QToolButton, "edit_move").isVisible()
    assert not d.findChild(QToolButton, "edit_focus").isVisible()
    search.clear()

    def capture():
        widget = QApplication.activeModalWidget()
        assert isinstance(widget, _Capture)
        qtbot.keyClick(widget, Qt.Key_K, Qt.ControlModifier)

    QTimer.singleShot(0, capture)
    d.findChild(QToolButton, "edit_move").click()
    assert d.draft["shortcuts"]["move"] == "Ctrl+K"
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.No)
    d.assign_shortcut("rotate", "Ctrl+K")
    assert d.draft["shortcuts"]["rotate"] == "R"
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    d.assign_shortcut("rotate", "Ctrl+K")
    assert d.draft["shortcuts"]["move"] == "" and d.draft["shortcuts"]["rotate"] == "Ctrl+K"
    d.reset_page()
    assert d.draft["shortcuts"] == defaults()["shortcuts"]


@pytest.mark.parametrize(("lang", "action"), [("zh", "重做"), ("en", "Redo")])
def test_redo_is_reserved_when_recording_a_shortcut(prefs, qtbot, monkeypatch, lang, action):
    prefs.draft["lang"] = lang
    prefs.select("shortcuts")
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))

    def record():
        capture = QApplication.activeModalWidget()
        qtbot.keyClick(capture, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)

    QTimer.singleShot(0, record)
    prefs.findChild(QToolButton, "edit_rotate").click()
    assert len(warnings) == 1 and action in warnings[0]
    assert prefs.draft["shortcuts"]["rotate"] == "R"


def test_physics_and_render_changes_are_applied_only_after_confirmation(prefs, host, qtbot, monkeypatch):
    d = prefs
    d.select("simulation")
    interval = d.findChild(QDoubleSpinBox, "interval")
    d.findChild(Toggle, "checkpoints").click()
    assert not interval.isEnabled()
    step = d.findChild(QDoubleSpinBox, "timestep")
    frequency = d.findChild(QDoubleSpinBox, "frequency")
    gravity = d.findChild(QDoubleSpinBox, "gravity")
    assert gravity.text() == "−9.81 m/s²"
    gravity.setFocus()
    gravity.selectAll()
    qtbot.keyClicks(gravity, "-2.5")
    qtbot.keyClick(gravity, Qt.Key_Return)
    assert d.draft["simulation"]["gravity"] == -2.5
    step.setValue(0.01)
    frequency.setValue(500)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    d.accept()
    assert warnings and d.isVisible()
    d.findChild(QDoubleSpinBox, "timestep").setValue(0.002)
    d.findChild(QDoubleSpinBox, "frequency").setValue(60)
    d.select("rendering")
    d.findChild(Toggle, "shadows").click()
    d.findChild(QComboBox, "msaa").setCurrentIndex(0)
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.No)
    d.accept()
    assert (
        d.isVisible() and host.prefs["shadows"] and host.prefs["simulation"] == defaults()["simulation"]
    )
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    d.accept()
    assert host.prefs["simulation"] == {"timestep": 0.002, "frequency": 60, "gravity": -2.5}
    assert not host.prefs["shadows"] and host.prefs["msaa"] == 0


def test_plugin_installation_draft_and_permissions_are_independent(prefs, host, tmp_path, monkeypatch):
    d = prefs
    d.select("plugins")
    file = tmp_path / "box.json"
    manifest = {"type": "box", "config": {"mass": 0.08}, "version": 1, "name": "盒子", "id": "local_box"}
    file.write_text(json.dumps(manifest))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(file), ""))
    d.findChild(QPushButton, "installPlugin").click()
    assert d.draft["extensions"] == {"local_box": manifest}
    assert host.prefs["extensions"] == {}
    assert not d.draft["plugins"]["local_box"]["enabled"]
    d.findChild(Toggle, "enabled_local_box").click()
    assert d.draft["plugins"]["local_box"] == {
        "files": "none",
        "network": False,
        "process": False,
        "enabled": True,
    }
    search = d.findChild(QLineEdit, "search_plugins")
    search.setText("urdf")
    assert d._selected_plugin == "urdf"
    field = d.findChild(QComboBox, "files")
    field.setCurrentIndex(field.findData("selected"))
    d.findChild(Toggle, "enabled_urdf").click()
    d.accept()
    grants = host.preferences.read()["plugins"]
    assert grants["urdf"] == {"enabled": False, "files": "selected", "network": False, "process": False}
    assert grants["mjcf"] == defaults()["plugins"]["mjcf"]
    assert grants["local_box"]["enabled"]


def test_agent_loopback_discovery_no_secret_in_preferences_or_diagnostics(
    prefs, host, qtbot, monkeypatch
):
    requests = []
    key = "test-credential-0123456"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization")))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"local-model-7"}]}')

        def log_message(self, *args):
            pass

    d = prefs
    d.select("agent")
    d.findChild(QPushButton, "provider_local").click()
    address = d.findChild(QLineEdit, "endpoint")
    address.setText("https://example.invalid/v1")
    d.test_button.click()
    assert "回环" in d._service_result.text()
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            address.setText(f"http://127.0.0.1:{server.server_port}/v1")
            field = d.findChild(QLineEdit, "serviceCredential")
            assert field.echoMode() == QLineEdit.Password
            field.setText(key)
            d.test_button.click()
            qtbot.waitUntil(lambda: d.test_button.isEnabled())
            assert requests == [("/v1/models", "Bearer " + key)]
            assert "连接成功" in d._service_result.text()
            for combo in d.model_inputs:
                combo.setCurrentIndex(combo.findData("local-model-7"))
        finally:
            server.shutdown()
            worker.join()
    copied = []
    monkeypatch.setattr(QApplication.clipboard(), "setText", copied.append)
    d.select("about")
    d.findChild(QPushButton, "license").click()
    d.findChild(QPushButton, "docs").click()
    d.findChild(QPushButton, "copyEnvironment").click()
    assert host.help_pages == ["license", "docs"]
    assert "MuJoCo" in copied[0] and key not in copied[0]
    d.accept()
    assert host.api_key == key
    assert key not in host.preferences.file.read_text()
    assert set(host.prefs["models"].values()) == {"local-model-7"}


def test_changing_service_does_not_forward_credentials(prefs, host, monkeypatch):
    d = prefs
    d.select("agent")
    address = d.findChild(QLineEdit, "endpoint")
    key = d.findChild(QLineEdit, "serviceCredential")
    address.setText("https://first.invalid/v1")
    key.setText("test-secret")
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.No)
    d.findChild(QPushButton, "provider_local").click()
    assert d.draft["provider"] == "cloud" and d._key == "test-secret"
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    d.findChild(QPushButton, "provider_local").click()
    assert d.draft["provider"] == "local" and d._key == ""
    d.findChild(QPushButton, "provider_cloud").click()
    assert d._key == "test-secret"
    d.findChild(QLineEdit, "endpoint").setText("https://second.invalid/v1")
    assert not d._key
    d.cancel()
    assert not host.api_key


def test_plugin_names_keep_controls_reachable_and_searchable(host, qtbot):
    host.resize(820, 570)
    name = "本地扩展 & plugin " * 40 + "target"
    host.prefs["extensions"]["long_name"] = {"name": name}
    host.prefs["plugins"]["long_name"] = {**host.prefs["plugins"]["gamepad"]}
    d = Settings(host, "plugins")
    qtbot.addWidget(d)
    d.show()
    QApplication.processEvents()
    # A plugin supplied by the user can extend the default page. Only the form scrolls.
    footer_position = d.apply_button.pos()
    d.scroll.verticalScrollBar().setValue(21)
    d.select("shortcuts")
    d.select("plugins")
    QApplication.processEvents()
    assert d.scroll.verticalScrollBar().value() == 21
    assert d.apply_button.pos() == footer_position
    d.findChild(QLineEdit, "search_plugins").setText("target")
    QApplication.processEvents()
    assert d._selected_plugin == "long_name"
    assert d.scroll.horizontalScrollBar().maximum() == 0
    button = d.findChild(QPushButton, "plugin_long_name")
    assert button.toolTip() == name and "…" in button.text()
    qtbot.mouseClick(d.findChild(Toggle, "enabled_long_name"), Qt.LeftButton)
    assert d.draft["plugins"]["long_name"]["enabled"]
    d.cancel()


def test_discovery_discards_stale_responses_and_never_prints_keys(prefs, qtbot, monkeypatch):
    d = prefs
    d.select("agent")
    address = d.findChild(QLineEdit, "endpoint")
    field = d.findChild(QLineEdit, "serviceCredential")
    secret = "only-for-this-request"

    def probe(endpoint, key, timeout):
        if "failure" in endpoint:
            raise OSError("failed with " + key)
        return ["suggestion", "suggestion", key]

    monkeypatch.setattr("virtlab.desktop.prefs_pages.model_request", probe)
    address.setText("https://first.invalid/v1")
    field.setText(secret)
    d.test_button.click()
    address.setText("https://next.invalid/v1")
    qtbot.waitUntil(lambda: d._testing is None)
    assert not d._models and not d._service_result.text()
    field.setText(secret)
    d.test_button.click()
    qtbot.waitUntil(lambda: d._testing is None)
    assert d._models == ["suggestion"]
    assert all(c.findData("suggestion") >= 0 for c in d.model_inputs)
    custom = d.model_inputs[1].lineEdit()
    custom.selectAll()
    qtbot.keyClicks(custom, "typed-model")
    address.setText("https://failure.invalid/v1")
    assert all(c.findData("suggestion") == -1 for c in d.model_inputs)
    assert d.model_inputs[1].currentText() == "typed-model"
    field.setText(secret)
    d.test_button.click()
    qtbot.waitUntil(lambda: d._testing is None)
    assert "连接失败" in d._service_result.text() and secret not in d._service_result.text()


@pytest.fixture
def recorded_workbench(qtbot, tmp_path):
    from virtlab.desktop.window import Workbench
    from virtlab.project import Project
    from virtlab.runs import Episode

    project = Project.create(tmp_path / "project")
    run = Episode(project, interval=0.2).finish()
    project.put("example", {"debug": run})
    store = Preferences(tmp_path / "store")
    window = Workbench(project, {"confirm_exit": False}, store)
    qtbot.addWidget(window)
    window.show()
    window.activateWindow()
    qtbot.wait(80)
    yield window
    window.close()


def test_modal_round_trip_preserves_debug_state_and_chat_draft(qtbot, recorded_workbench):
    window = recorded_workbench
    project = window.project
    store = window.preferences
    window.toggle_agent()
    window.chat.input.setPlainText("尚未发送的草稿")
    original = deepcopy(window.prefs)
    saved_before = store.read()
    revision = project.state()["revision"]
    assert window.current_time() == pytest.approx(4.2)
    reference = deepcopy(window.chat.session["ref"])

    def preview_and_cancel():
        d = window.active_dialog
        try:
            assert QApplication.activeModalWidget() is d
            assert window.overlay.isVisible()
            assert window.overlay.palette().window().color().alpha() == 36
            assert d.mapToGlobal(d.rect().center()) == window.mapToGlobal(window.rect().center())
            qtbot.keyClick(d, Qt.Key_J, Qt.ControlModifier)
            assert window.ui["agent"]
            d.tiles["light"].click()
            d.swatches[4].click()
            d._preview()
            assert window.childAt(5, 5) == window.overlay
            assert window.overlay.palette().window().color().alpha() == 7
            assert window.prefs["accent"] == "#3978E8"
            window.save()
            assert store.read() == saved_before
            assert window.chat.input.toPlainText() == "尚未发送的草稿"
        finally:
            d.cancel()

    QTimer.singleShot(0, preview_and_cancel)
    window.settings()
    qtbot.wait(80)
    assert window.prefs == original and project.state()["revision"] == revision
    assert window.current_time() == pytest.approx(4.2) and window.selection == "cube"
    assert window.chat.session["ref"] == reference
    assert window.chat.input.toPlainText() == "尚未发送的草稿"
    assert window.focusWidget() == window.chat.input


def test_apply_updates_viewport_and_new_runs_without_mutating_history(
    qtbot, monkeypatch, recorded_workbench
):
    from virtlab.runs import Episode

    window = recorded_workbench
    window.resize(820, 570)
    original_run = window.ui["debug"]
    original_frequency = window.world.frequency
    next_frequency = 60 if original_frequency != 60 else 50
    recorded_msaa = window.world.model.vis.quality.offsamples
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(args[-1]))
    d = Settings(window)
    qtbot.addWidget(d)
    d.show()

    def choose(key, value):
        field = d.findChild(QComboBox, key)
        index = field.findData(value)
        assert index >= 0
        field.setCurrentIndex(index)

    choose("lang", "en")
    choose("scale", 125)
    d.findChild(QPushButton, "density_compact").click()
    assert d.apply_button.text() == "Apply"
    assert window.row == 35 and QApplication.font().pixelSize() == 20
    d.select("simulation")
    d.findChild(QDoubleSpinBox, "frequency").setValue(next_frequency)
    d.findChild(QDoubleSpinBox, "interval").setValue(0.4)
    choose("speed", 0.25)
    d.select("rendering")
    choose("quality", "medium")
    choose("resolution", 75)
    choose("msaa", 2)
    d.findChild(Toggle, "vsync").setChecked(False)
    d.findChild(Toggle, "grid").setChecked(False)
    d.apply_button.click()
    qtbot.waitUntil(lambda: window.page.center.renderer is not None)

    assert d.result() == QDialog.Accepted
    saved = window.preferences.read()
    assert saved["scale"] == 125 and saved["density"] == "compact" and saved["lang"] == "en"
    assert window.prefs["speed"] == 0.25 and window.interval() == 0.4
    assert window.ui["debug"] == original_run and window.current_time() == pytest.approx(4.2)
    assert window.world.frequency == original_frequency
    assert Episode(window.project).world.frequency == next_frequency
    assert window.page.center.renderer.model.vis.quality.offsamples == 2
    assert window.world.model.vis.quality.offsamples == recorded_msaa
    viewport = window.page.center._prefs()
    assert viewport["quality"] == "medium" and viewport["resolution"] == 75
    assert not viewport["grid"] and not viewport["vsync"]
