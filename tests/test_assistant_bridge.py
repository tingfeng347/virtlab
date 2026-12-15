"""Offline tests for the optional chat bridge, including a real HTTP loopback service."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from PySide6.QtWidgets import QMessageBox

from virtlab.access import Preferences
from virtlab.assistant_bridge import ask, public_context
from virtlab.desktop.window import Workbench
from virtlab.project import Project
from virtlab.runs import Episode


@pytest.fixture
def service():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((request, self.headers["Authorization"]))
            answer = request["messages"][-1]["content"]
            data = json.dumps({"choices": [{"message": {"content": answer}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", calls
        finally:
            server.shutdown()
            thread.join()


def test_remote_suggestions_are_bounded_and_non_mutating(tmp_path, service):
    project = Project.create(tmp_path / "p")
    endpoint, calls = service
    context = public_context(project, "scene", {})

    def reply(text):
        return ask(project, "scene", {}, context, text, "zh", endpoint, "secret42", "model-1")

    change = reply('{"action":"widen_bin","cm":4}')
    assert change["tool"] == "edit" and change["args"]["changes"]["bin"]["size"][0] == 0.28
    assert calls[0][1] == "Bearer secret42"
    assert "tool" not in reply('{"action":"train","iterations":100}')
    assert "secret42" not in reply("secret42")["text"]
    assert project.state()["revision"] == 1
    with pytest.raises(ValueError):
        reply('{"action":"widen_bin","cm":100000000}')
    project.edit({"cube": {"mass": 0.2}})
    with pytest.raises(ValueError, match="changed"):
        reply('{"action":"widen_bin","cm":4}')


def test_only_authorized_observations_and_explicit_consent(tmp_path, service, qtbot, monkeypatch):
    endpoint, calls = service
    project = Project.create(tmp_path / "p")
    project.configure(protocol={"observations": ["time", "pick", "place"]})
    rid = Episode(project, kind="evaluation", interval=0.2).finish()
    project.put("example", {"debug": rid})
    prefs = Preferences(tmp_path / "cfg")
    w = Workbench(project, {"endpoint": endpoint, "provider": "external", "confirm_exit": False}, prefs)
    w.api_key = "local-only-key"
    qtbot.addWidget(w)
    w.show()
    w.toggle_agent()
    text = '{"action":"check_run"}'
    w.chat.input.setPlainText(text)
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.No)
    w.chat.send()
    assert w.chat.input.toPlainText() == text and not calls
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    w.chat.send()
    w.chat.input.setPlainText("draft")
    qtbot.waitUntil(lambda: len(w.chat.session["messages"]) == 2, timeout=5000)
    request = calls[0][0]
    context = json.loads(request["messages"][0]["content"].splitlines()[-1])
    assert set(context["observations"]) == {"time", "pick", "place"}
    assert "qpos" not in str(request) and "cube" not in str(request)
    assert w.chat.input.toPlainText() == "draft" and w.chat.session["messages"][1]["tool"] == "branch"
    w.close()
    assert "local-only-key" not in prefs.file.read_text()
    assert "local-only-key" not in json.dumps(project.get("layout"))


def test_auto_navigation_only_when_enabled(tmp_path, qtbot):
    p = Project.create(tmp_path / "p")
    demo = Episode(p, kind="demo").finish()
    w = Workbench(p, {"confirm_exit": False}, Preferences(tmp_path / "cfg"))
    qtbot.addWidget(w)
    w.show()
    w.switch("datasets")
    w.toggle_agent()
    for flag, expected in [(True, 4.2), (False, 6.5)]:
        w.prefs["confirm_tools"] = flag
        w.chat.input.setPlainText("定位放置动作")
        w.chat.send()
        assert w.current_time() == pytest.approx(expected) and w.ui["demo"] == demo
    w.close()
