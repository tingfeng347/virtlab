"""Contextual Agent dock. Keep references and drafts per project, not per widget."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QComboBox, QFileDialog, QMenu, QMessageBox, QPlainTextEdit, QPushButton

from ..agent import propose
from ..assistant_bridge import ROLES, ask, public_context
from .common import line, panel, tool
from .scene import button_icon, scroll, title

POOL = ThreadPoolExecutor(max_workers=2)


class Composer(QPlainTextEdit):
    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and not e.modifiers() & Qt.ShiftModifier:
            self.submit()
        else:
            super().keyPressEvent(e)


class Chat:
    def __init__(self, host):
        self.host = host
        self.mode = host.mode
        sessions = host.ui.setdefault("chats", {})
        if self.mode not in sessions:
            sessions[self.mode] = [
                self.example() if host.ui.get("guide") else {"messages": [], "draft": ""}
            ]
        self.chats = sessions[self.mode]
        self.session = self.chats[-1]
        self.t = t = host.t
        self.widget, column_layout = panel(name="dock")
        header, row = title("Agent", gap=7)
        row.addWidget(tool("history", self.history, tip=t("历史", "History"), size=21))
        row.addWidget(tool("plus", self.new, tip=t("新建会话", "New chat"), size=21))
        row.addWidget(tool("x", host.toggle_agent, tip=t("收起", "Close"), size=21))
        column_layout.addWidget(header)
        self.content, body = panel(margins=(13, 0, 13, 13))
        column_layout.addWidget(self.content, 1)
        context, row = panel(horizontal=True, gap=9)
        context.setFixedHeight(46)
        context.setStyleSheet(f"border-bottom:1px solid {host.colors['line']}")
        row.addWidget(button_icon("link", host.colors["text"], 19))
        self.ref = line("")
        self.ref.setMinimumWidth(0)
        row.addWidget(self.ref, 1)
        self.change = tool("refresh-cw", self.rebind, tip=t("替换为当前引用", "Use current context"))
        row.addWidget(self.change)
        body.addWidget(context)
        self.messages = panel(margins=(0, 16, 0, 16), gap=16)
        self.scroller = scroll(self.messages[0])
        body.addWidget(self.scroller, 1)
        self.input = Composer()
        self.input.setObjectName("composer")
        self.input.setPlainText(self.session["draft"])
        self.input.setPlaceholderText(t("输入消息…", "Message…"))
        self.input.setFixedHeight(90)
        self.input.setStyleSheet("padding:8px;border-radius:6px")
        self.input.submit = self.send
        self.input.textChanged.connect(self.draft)
        body.addWidget(self.input)
        footer, f = panel(horizontal=True, gap=8)
        footer.setFixedHeight(61)
        f.addWidget(tool("paperclip", self.attach, tip=t("添加文本文件", "Attach text"), size=20))
        f.addWidget(line("│", color=host.colors["line"]))
        self.provider = QComboBox()
        self.provider.addItem(t("自动", "Auto"), "auto")
        self.provider.addItem(t("内置", "Offline"), "offline")
        if host.prefs.get("endpoint"):
            self.provider.addItem(t("已配置服务", "Configured service"), "configured")
        self.provider.setStyleSheet("QComboBox {border:0;background:transparent}")
        self.provider.setCurrentIndex(
            max(0, self.provider.findData(self.session.get("provider", "auto")))
        )
        self.provider.currentIndexChanged.connect(
            lambda _: self.session.update(provider=self.provider.currentData())
        )
        f.addWidget(self.provider)
        f.addStretch()
        send = tool(
            "arrow-up",
            self.send,
            size=23,
            color=host.colors["onAccent"],
            w=39,
            h=38,
            tip=t("发送", "Send"),
        )
        send.setStyleSheet(f"background:{host.colors['accent']};border-radius:6px")
        f.addWidget(send)
        body.addWidget(footer)
        self.refresh()
        self.render()

    def example(self):
        """Only the bundled tutorial starts with a worked, local example."""
        h = self.host
        prompts = {
            "scene": ("把盒子加宽 4 厘米，位置别动。", "Widen the bin by 4 cm without moving it."),
            "debug": ("为什么方块碰到了盒沿？", "Why was there rim contact?"),
            "datasets": ("帮我标出放置动作。", "Locate the placement segment."),
            "experiments": ("这两次有什么不同？", "What changed between these runs?"),
            "training": ("最近的成功率怎么样？", "How has the success rate changed?"),
        }
        ref = self.reference()
        intro = {"draft": "", "messages": []}
        if self.mode in ("scene", "debug") and h.other_robot:
            return intro
        if self.mode == "scene" and (h.selection != "bin" or h.state["revision"] != 1):
            return intro
        if self.mode == "debug" and ref.get("run") != h.project.get("example", {}).get("debug"):
            return intro
        prompt = h.t(*prompts[self.mode])
        answer = propose(h.project, self.mode, prompt, ref)
        if answer.get("tool"):
            intro["messages"] = [
                {"user": True, "text": prompt, "ref": ref, "example": True},
                {
                    "user": False,
                    "text": answer[h.prefs["lang"]],
                    "ref": ref,
                    "example": True,
                    "tool": answer["tool"],
                    "args": answer["args"],
                },
            ]
        return intro

    def reference(self):
        h = self.host
        from .scene import names

        if self.mode in ("scene", "debug"):
            obj = names(h).get(h.selection, h.selection)
            ref = {"label": obj, "key": h.selection}
            if self.mode == "debug":
                ref.update(
                    label=f"{obj} · {h.current_time():.2f} s",
                    run=h.ui.get("debug"),
                    time=h.current_time(),
                )
            return ref
        if self.mode == "training":
            j = h.ui.get("job")
            return {"label": j or "—", "job": j}
        if self.mode == "experiments":
            from .experiments import _title

            a, b = h.ui.get("original"), h.ui.get("branch")
            return {
                "label": " · ".join(_title(h, k) for k in (a, b) if k) or "—",
                "run": b or a,
                "original": a,
            }
        rid = h.ui.get("demo")
        return {"label": rid or "—", "run": rid}

    def refresh(self):
        now = self.reference()
        current = self.session.get("ref") or now
        self.ref.setText(current["label"])
        self.change.setVisible(now != current)

    def rebind(self):
        self.session["ref"] = self.reference()
        self.refresh()

    def draft(self):
        text = self.input.toPlainText()
        if text and not self.session["draft"]:
            self.rebind()
        elif not text:
            self.session.pop("ref", None)
        self.session["draft"] = text

    def attach(self):
        path, _ = QFileDialog.getOpenFileName(
            self.host, self.t("文本附件", "Text file"), "", "Text (*.txt *.md *.json)"
        )
        if path:
            try:
                if Path(path).stat().st_size > 32768:
                    raise ValueError("Maximum 32 KiB")
                self.input.insertPlainText("\n" + Path(path).read_text())
            except (ValueError, OSError) as exc:
                self.host.message(str(exc))

    def new(self):
        self.chats.append({"messages": [], "draft": ""})
        self.host.replace_chat()

    def history(self):
        menu = QMenu(self.widget)
        for i, session in reversed(list(enumerate(self.chats))):
            label = session["messages"][0]["text"] if session["messages"] else session["draft"]
            menu.addAction(f"{i + 1}    {label[:21] or '…'}", partial(self.restore, i))
        menu.exec(QCursor.pos())

    def restore(self, i):
        self.chats.append(self.chats.pop(i))
        self.host.replace_chat()

    def send(self):
        text = self.input.toPlainText().strip()
        if not text:
            return
        h = self.host
        ref = self.session.get("ref") or self.reference()
        if (
            ref != self.reference()
            and QMessageBox.question(
                h, "Agent", self.t("保留原引用？", "Keep original context?") + "\n" + ref["label"]
            )
            != QMessageBox.Yes
        ):
            return
        remote = h.prefs.get("endpoint") and self.provider.currentData() != "offline"
        from urllib.parse import urlsplit

        local = urlsplit(h.prefs["endpoint"]).hostname in ("127.0.0.1", "localhost", "::1")
        context = public_context(h.project, self.mode, ref) if remote else None
        if remote and (not local or h.prefs.get("provider") != "local"):
            import json

            if (
                QMessageBox.question(
                    h,
                    "Agent",
                    self.t(
                        "将输入框文字和以下工作区数据发送至该服务？",
                        "Send this message and the following workspace data to the service?",
                    )
                    + "\n"
                    + h.prefs["endpoint"]
                    + "\n\n"
                    + json.dumps(context, ensure_ascii=False, indent=2),
                )
                != QMessageBox.Yes
            ):
                return
        messages = self.session["messages"]
        messages.append({"user": True, "text": text, "ref": ref})
        self.input.clear()
        self.refresh()
        if remote:
            role = ROLES.get(self.mode, "researcher")
            future = POOL.submit(
                ask,
                h.project,
                self.mode,
                ref,
                context,
                text,
                h.prefs["lang"],
                h.prefs["endpoint"],
                h.api_key,
                h.prefs["models"][role],
            )
            h.listen(future, self.session, ref)
        else:
            result = propose(h.project, self.mode, text, ref)
            messages.append(
                {
                    "user": False,
                    "text": result[h.prefs["lang"]],
                    "ref": ref,
                    "tool": result["tool"],
                    "args": result["args"],
                }
            )
            self.maybe_locate(messages[-1])
        self.render()

    def maybe_locate(self, msg):
        # Automatic calls are limited to navigating the active, unchanged reference.
        # Writes, new branches, jobs and network transfers always require user action.
        h = self.host
        if (
            not h.prefs["confirm_tools"]
            and msg.get("tool") == "seek"
            and msg["ref"] == self.reference()
            and not self.input.toPlainText()
            and not h.active_dialog
            and not h.recording
            and not h.playing
        ):
            self.action(msg)

    def render(self):
        column_layout = self.messages[1]
        while column_layout.count():
            item = column_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        t = self.t
        labels = {
            "edit": ("box", t("预览修改", "Preview Changes")),
            "branch": ("git-branch", t("新建调试分支", "New Debug Branch")),
            "compare": ("git-compare", t("对比检查点", "Compare Checkpoints")),
            "seek": ("git-branch", t("定位到分支点", "Jump to Branch"))
            if self.mode == "experiments"
            else ("play", t("查看片段", "View Segment")),
        }
        for msg in self.session["messages"]:
            text = line(msg["text"])
            text.setWordWrap(True)
            text.setTextInteractionFlags(Qt.TextSelectableByMouse)
            sample = t("示例对话 · ", "Example · ") if msg.get("example") else ""
            text.setToolTip(sample + msg["ref"]["label"])
            if msg["user"]:
                text.setStyleSheet(
                    f"border-radius:8px;background:{self.host.colors['hover']};padding:10px 13px"
                )
                text.setFixedWidth(
                    min(268, max(56, text.fontMetrics().horizontalAdvance(msg["text"]) + 32))
                )
                text.setMinimumHeight(text.heightForWidth(text.width()))
                column_layout.addWidget(text, 0, Qt.AlignRight)
            else:
                column_layout.addWidget(line("Agent", bold=True, size=17))
                column_layout.addWidget(text)
                if msg.get("tool") in labels:
                    glyph, desc = labels[msg["tool"]]
                    btn = QPushButton(icon_wrapper(glyph), desc)
                    btn.setFixedHeight(37)
                    btn.clicked.connect(lambda _, m=msg: self.action(m))
                    column_layout.addWidget(btn, 0, Qt.AlignLeft)
        column_layout.addStretch()
        bar = self.scroller.verticalScrollBar()
        QTimer.singleShot(0, self.scroller, lambda: bar.setValue(bar.maximum()))

    def action(self, msg):
        h = self.host
        tool_name = msg["tool"]
        args = msg["args"]
        if tool_name == "branch":
            h.branch(args["run"], args["time"])
        elif tool_name == "compare":
            h.set_playing(False)
            h.ui["job"] = args["job"]
            h.page.refresh()
            h.page.compare()
        elif tool_name == "seek":
            h.set_playing(False)
            if h.mode == "datasets":
                h.page.select(args["run"])
            else:
                h.ui.update(branch=args["run"], original=args.get("original"))
                h.page.refresh()
            h.seek(args["time"])
        elif tool_name == "edit":
            h.preview_edit(args["changes"], args["base"])


def icon_wrapper(name):
    from .common import icon

    return icon(name)
