"""Offline Agent interactions on a real Workbench and temporary projects."""

from concurrent.futures import Future

import pytest
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QPushButton, QTextEdit, QToolButton

from virtlab.access import Preferences
from virtlab.desktop.window import Workbench
from virtlab.project import Project
from virtlab.runs import Episode


@pytest.fixture
def workspace(qtbot, tmp_path):
    QApplication.instance().setStyle("Fusion")
    project = Project.create(tmp_path / "project")
    w = Workbench(
        project, {"confirm_exit": False, "lang": "en", "scale": 125}, Preferences(tmp_path / "prefs")
    )
    qtbot.addWidget(w)
    w.resize(820, 570)
    w.show()
    w.activateWindow()
    qtbot.waitExposed(w)
    click(qtbot, w.agent_button)
    yield w
    w.close()


def click(qtbot, button):
    assert button.isVisible() and not button.visibleRegion().isEmpty()
    qtbot.mouseClick(button, Qt.LeftButton)
    qtbot.wait(35)


def tool(chat, tip):
    return next(b for b in chat.widget.findChildren(QToolButton) if b.toolTip() == tip)


def send(w, qtbot, message):
    w.chat.input.setPlainText(message)
    qtbot.keyClick(w.chat.input, Qt.Key_Return)
    qtbot.wait(40)


def test_workspace_and_project_keep_separate_conversations(workspace, qtbot, tmp_path):
    w = workspace
    for index, mode in enumerate(("scene", "debug", "training", "datasets", "experiments")):
        click(qtbot, w.tabs[index])
        assert w.chat and w.chat.mode == mode
        assert not w.chat.session["messages"] and not w.chat.input.toPlainText()
        assert not w.prefs["endpoint"]
        for control in (w.chat.input, tool(w.chat, "Send")):
            assert control.visibleRegion().boundingRect() == control.rect()
        w.chat.input.setFocus()
        qtbot.keyClicks(w.chat.input, mode)
        qtbot.keyClick(w.chat.input, Qt.Key_Return, Qt.ShiftModifier)
        qtbot.keyClicks(w.chat.input, "question")
        assert not w.chat.session["messages"]
        ref = w.chat.reference()
        qtbot.keyClick(w.chat.input, Qt.Key_Return)
        assert not w.chat.input.toPlainText()
        user, reply = w.chat.session["messages"]
        assert user["text"] == mode + "\nquestion"
        assert user["ref"] == reply["ref"] == ref
        w.chat.input.setPlainText("草稿 · " + mode)
    path = w.project.root
    w.set_project(Project.create(tmp_path / "other"))
    click(qtbot, w.agent_button)
    assert not w.chat.input.toPlainText() and not w.chat.session["messages"]
    w.set_project(Project(path))
    for mode in ("debug", "training", "scene", "experiments", "datasets"):
        w.switch(mode)
        assert w.chat.input.toPlainText() == "草稿 · " + mode
        assert w.chat.session["messages"][0]["text"] == mode + "\nquestion"


@pytest.mark.parametrize("restore_layout", [True, False])
def test_reopening_without_layout_preserves_conversation_and_draft(
    workspace, qtbot, tmp_path, restore_layout
):
    w = workspace
    project = w.project
    send(w, qtbot, "What went wrong?")
    w.chat.input.setPlainText("保留这条草稿")
    w.prefs["restore_layout"] = restore_layout
    # Opening the same path before the next autosave must use the live conversation.
    w.set_project(Project(project.root))
    assert bool(w.chat) is restore_layout
    w.set_project(Project.create(tmp_path / "second"))
    w.set_project(project)
    w.save()
    session = project.get("layout")["chats"]["debug"][-1]
    assert session["messages"][0]["text"] == "What went wrong?"
    assert session["draft"] == "保留这条草稿"
    if not w.chat:
        click(qtbot, w.agent_button)
    assert w.chat.input.toPlainText() == session["draft"]


def test_user_bubbles_share_the_right_edge_at_any_length(workspace, qtbot):
    w = workspace
    for message in ("好", "帮我标出放置动作。", "What changed in this run? " * 5):
        send(w, qtbot, message)
    for width, height in ((820, 570), (1586, 992)):
        w.resize(width, height)
        qtbot.wait(50)
        content = w.chat.messages[0]
        blocks = content.findChildren(QTextEdit)
        assert len(blocks) == 6
        assert all(block.geometry().right() == content.rect().right() for block in blocks[::2])
        assert all(block.geometry().left() == 0 for block in blocks[1::2])
        assert w.chat.scroller.horizontalScrollBar().maximum() == 0


def test_long_messages_scroll_draft_and_history_survive_rebuilds(workspace, qtbot):
    w = workspace
    chinese = "长中文消息，所有的字都要保留。" * 25
    english = "checkpoint_with_an_unbroken_english_identifier_" * 16
    send(w, qtbot, chinese)
    send(w, qtbot, english)
    chat = w.chat
    bar = chat.scroller.verticalScrollBar()
    assert bar.value() == bar.maximum() > 600
    bar.setValue(300)
    target = chat.scroller.mapTo(w, chat.scroller.rect().center())
    QTest.wheelEvent(w.windowHandle(), target, QPoint(0, -120))
    qtbot.waitUntil(lambda: bar.value() > 300)
    position = bar.maximum() - 250
    bar.setValue(position)
    chat.input.setFocus()
    chat.input.setPlainText("草稿🙂\ncontinue here")
    chat.input.moveCursor(QTextCursor.End)
    chat.input.moveCursor(QTextCursor.PreviousCharacter)
    cursor = chat.input.textCursor().position()
    incoming = Future()
    incoming.set_result({"text": "answer_" * 80})
    w.listen(incoming, chat.session, chat.reference())
    w.tick()
    qtbot.wait(55)
    assert chat.input.hasFocus()
    assert chat.scroller.horizontalScrollBar().maximum() == 0
    blocks = chat.messages[0].findChildren(QTextEdit)
    assert [b.toPlainText() for b in blocks] == [m["text"] for m in chat.session["messages"]]
    for block in blocks:
        assert block.verticalScrollBar().maximum() == block.horizontalScrollBar().maximum() == 0
    assert bar.value() == position
    w.toggle_theme()
    qtbot.wait(45)
    click(qtbot, w.agent_button)
    click(qtbot, w.agent_button)
    assert w.chat.scroller.verticalScrollBar().value() == position
    click(qtbot, tool(w.chat, "New chat"))
    assert w.focusWidget() == w.chat.input
    assert not w.chat.session["messages"]
    w.chat.input.setPlainText("new conversation")

    def select_previous():
        menu = QApplication.activePopupWidget()
        assert isinstance(menu, QMenu)
        menu.setActiveAction(menu.actions()[-1])
        qtbot.keyClick(menu, Qt.Key_Return)

    QTimer.singleShot(0, select_previous)
    click(qtbot, tool(w.chat, "History"))
    assert w.focusWidget() == w.chat.input
    assert w.chat.scroller.verticalScrollBar().value() == position
    assert w.chat.input.toPlainText() == "草稿🙂\ncontinue here"
    assert w.chat.input.textCursor().position() == cursor
    click(qtbot, tool(w.chat, "Send"))
    bar = w.chat.scroller.verticalScrollBar()
    assert bar.value() == bar.maximum()


def test_translated_reference_is_current_until_object_changes(workspace, qtbot, monkeypatch):
    w = workspace
    w.select("arm")
    w.chat.input.setPlainText("机械臂")
    w.language()
    qtbot.wait(35)
    assert not w.chat.change.isVisible() and "机械臂" in w.chat.ref.text()
    questions = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: questions.append(a[-1]) or QMessageBox.No)
    qtbot.keyClick(w.chat.input, Qt.Key_Return)
    assert not questions and w.chat.session["messages"][0]["ref"]["key"] == "arm"
    w.chat.input.setPlainText("next")
    w.select("spare")
    assert w.chat.change.isVisible() and "机械臂" in w.chat.ref.text()
    w.chat.input.clear()
    assert not w.chat.change.isVisible()
    assert w.chat.ref.text() == w.chat.reference()["label"]


def test_stale_draft_and_old_actions_follow_the_original_episode(workspace, qtbot, monkeypatch):
    w = workspace
    first, second = (Episode(w.project, kind="demo").finish() for _ in range(2))
    original = Episode(w.project, interval=0.2).finish()
    a = Episode.branch(w.project, original, 3.8, offset=(0.04, 0)).finish()
    b = Episode.branch(w.project, original, 4.2, offset=(0, 0.04)).finish()
    w.switch("datasets")
    w.page.select(first)
    w.chat.input.setPlainText("place")
    w.page.select(second)
    assert w.chat.ref.text() == first and w.chat.change.isVisible()
    questions = []
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args: questions.append(args[-1]) or QMessageBox.No
    )
    qtbot.keyClick(w.chat.input, Qt.Key_Return)
    assert first in questions[-1] and w.chat.input.toPlainText() == "place"
    click(qtbot, w.chat.change)
    assert w.chat.ref.text() == second and not w.chat.change.isVisible()
    w.page.select(first)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    qtbot.keyClick(w.chat.input, Qt.Key_Return)
    qtbot.wait(40)
    assert w.chat.session["messages"][-1]["ref"]["run"] == second
    click(qtbot, w.chat.messages[0].findChild(QPushButton))
    assert w.ui["demo"] == w.page.current["id"] == second
    assert w.current_time() == pytest.approx(6.5)
    w.switch("experiments")
    w.page.select(a)
    send(w, qtbot, "What changed?")
    w.page.select(b)
    w.page._jump("4.2")
    click(qtbot, w.chat.messages[0].findChild(QPushButton))
    assert w.ui["branch"] == w.ui["experiment_selected"] == a
    assert w.ui["original"] == original
    assert w.current_time() == pytest.approx(3.8)
    assert float(w.page.points.currentItem().data(Qt.UserRole)) == pytest.approx(3.8)
