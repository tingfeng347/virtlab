"""Scene edits, Agent previews and the matching debug inspector."""

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from virtlab.access import Preferences
from virtlab.agent import propose
from virtlab.desktop.window import Workbench
from virtlab.project import Project


@pytest.fixture
def bench(qtbot, tmp_path):
    QApplication.instance().setStyle("Fusion")
    p = Project.create(tmp_path / "project")
    w = Workbench(p, {"confirm_exit": False}, Preferences(tmp_path / "cfg"))
    qtbot.addWidget(w)
    w.show()
    w.activateWindow()
    w.switch("scene")
    qtbot.waitExposed(w)
    yield w
    if w.recording:
        w.stop_record()
    w.close()


def test_width_preview_reports_intersection_and_protects_manual_size(tmp_path):
    p = Project.create(tmp_path / "bench")
    p.edit({"spare": {"position": [0.38, -0.22, 0.02]}})
    state = p.state()
    answer = propose(p, "scene", "把盒子加宽 4 厘米，位置别动")
    assert answer["tool"] is None and p.state() == state
    assert "收纳盒 ↔ 方块_02" in answer["zh"] and "bin ↔ spare" in answer["en"]
    for lang in ("zh", "en"):
        assert "10.0 mm" in answer[lang]
        assert "XYZ (0.3950, -0.2200, 0.0200) m" in answer[lang]

    p.edit({"bin": {"size": [0.25, 0.18, 0.1]}})
    state = p.state()
    answer = propose(p, "scene", "widen the bin by 4 cm")
    assert answer["tool"] is None and p.state() == state
    assert "手动" in answer["zh"] and "25 cm" in answer["zh"]
    assert "manually" in answer["en"] and "25 cm" in answer["en"]


def test_reusing_old_add_block_message_is_read_only(bench, monkeypatch):
    w = bench
    w.toggle_agent()
    w.chat.input.setPlainText("添加一个方块")
    w.chat.send()
    action = w.chat.session["messages"][-1]
    before = w.project.state()
    notices = []
    monkeypatch.setattr(w, "message", notices.append)
    answers = iter([QMessageBox.No, QMessageBox.Yes])
    monkeypatch.setattr(QMessageBox, "question", lambda *_: next(answers))
    w.chat.action(action)
    assert w.project.state() == before and "cube3" not in w.scene
    w.chat.action(action)
    committed = w.project.state()
    assert "cube3" in w.scene and committed["revision"] == before["revision"] + 1
    w.chat.action(action)
    assert "场景已更新" in notices[-1] and w.project.state() == committed
