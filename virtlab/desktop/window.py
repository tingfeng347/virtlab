"""The five workspaces share a single Qt window and one project session."""

from __future__ import annotations

import sqlite3
import time
from copy import deepcopy

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QGridLayout,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QTextEdit,
    QWidget,
)

from .. import jobs
from ..access import Preferences
from .actions import Actions, popup
from .assistant import Chat
from .common import icon, line, menu_arrow, panel, tool
from .media import Media
from .runtime import Transport
from .scene import ScenePage, button_icon
from .style import apply_style

MODES = {
    "scene": ("场景", "Scene"),
    "debug": ("调试", "Debug"),
    "training": ("训练", "Training"),
    "datasets": ("数据集", "Datasets"),
    "experiments": ("实验", "Experiments"),
}


def speed_text(value):
    return ("1.0" if value == 1 else f"{value:g}") + "×"


class Workbench(QMainWindow, Actions, Transport):
    def __init__(self, project, settings=None, preferences=None):
        super().__init__()
        from .prefs_defaults import defaults

        self.preferences = preferences or Preferences()
        self.prefs = {**defaults(), **(self.preferences.read() if settings is None else settings)}
        self.new_simulation = deepcopy(self.prefs["simulation"])
        self.api_key = ""
        self.page = self.chat = self.active_dialog = self.overlay = None
        self.playing = self.recording = False
        self.mode = "debug"
        self.requests = []
        self.other_workers = {}
        self.setWindowIcon(icon("brand", "#f78721", 64))
        self.setMinimumSize(820, 570)
        self.resize(1586, 992)
        self.clock = QTimer(self)
        self.clock.setTimerType(Qt.PreciseTimer)
        self.clock.timeout.connect(self.animate)
        self.watcher = QTimer(self)
        self.watcher.timeout.connect(self.tick)
        self.saver = QTimer(self)
        self.saver.timeout.connect(self.autosave)
        self.set_project(project)
        self.watcher.start(600)
        QApplication.instance().installEventFilter(self)
        QApplication.styleHints().colorSchemeChanged.connect(self.system_theme)

    def t(self, zh, en):
        return en if self.prefs.get("lang") == "en" else zh

    @property
    def selection(self):
        return self.ui.get(self.mode + "_selection", "cube")

    def can_change_project(self):
        if self.recording:
            self.notice(self.t("请先按 Enter 保存示范", "Press Enter to save the demonstration first"))
            return False
        return True

    def set_project(self, project):
        if not self.can_change_project():
            return
        state = project.state()
        name = project.name
        if project.get("format") != 1 or not isinstance(name, str):
            raise ValueError(self.t("无法识别此项目版本", "Unrecognized project version"))
        ui = {
            "mode": "debug",
            "scene_selection": "bin",
            "debug_selection": "cube",
            "agent": False,
            "hidden": [],
            "debug_time": 4.2,
            "datasets_time": 4.2,
            "experiments_time": 8.2,
            **project.get("example", {}),
        }
        # Re-opening this same directory may race the next layout autosave.
        # Conversations are project data even when dock restoration is off.
        same_project = hasattr(self, "project") and self.project.root == project.root
        saved = deepcopy(self.ui) if same_project else project.get("layout", {})
        if self.prefs["restore_layout"]:
            ui.update(saved)
        elif "chats" in saved:
            ui["chats"] = saved["chats"]
        ids = {r["id"] for r in project.runs()}
        for k in ("debug", "demo", "original", "branch"):
            if ui.get(k) not in ids:
                ui[k] = None
        all_jobs = jobs.jobs(project)
        if ui.get("job") not in [j["id"] for j in all_jobs]:
            ui["job"] = all_jobs[-1]["id"] if all_jobs else None
        if not ui.get("debug"):
            ui["debug_time"] = 0.0
        # Validate the records the workspace needs before releasing the previous project.
        media = Media(project)
        for key in ("debug", "demo", "original", "branch"):
            if ui.get(key):
                media.run(ui[key])
        if hasattr(self, "project"):
            self.save()
            if not same_project:
                active = self._active_workers(self.project)
                if active:
                    self.other_workers[self.project.root] = (self.project, active)
            self.dispose_page()
            self.media.close()
            for future, *_ in self.requests:
                future.cancel()
            self.requests.clear()
        self.other_workers.pop(project.root, None)
        self.media = media
        self.picture = self.media.picture
        self.project = project
        self.prefs["last_project"] = str(project.root)
        self.setWindowTitle(f"VirtLab   ·   {name}")
        self.state = state
        self.prefs["simulation"] = deepcopy(state["simulation"])
        self.scene = state["scene"]
        self.robot = state["robot"]
        self.other_robot = False
        self.last_backup = time.monotonic()
        self.ui = ui
        self.mode = ui.get("mode", "debug")
        if self.mode not in MODES:
            self.mode = "debug"
        self.playing = False
        self.saver.start(60000)
        self.rebuild()

    def set_active(self, key, value):
        self.ui[key] = value
        self.layout_docks()

    def select(self, key):
        if self.mode not in ("scene", "debug"):
            return
        self.ui[self.mode + "_selection"] = key
        self.page.selected()
        self.layout_docks()
        if self.chat:
            self.chat.refresh()

    def dispose_page(self):
        if self.page and hasattr(self.page, "dispose"):
            self.page.dispose()
        self.page = self.chat = None

    def switch(self, mode):
        if self.recording and mode != "debug":
            self.notice(self.t("请先按 Enter 保存示范", "Press Enter to save the demonstration first"))
            return
        self.playing = False
        self.ui["mode"] = self.mode = mode
        self.rebuild()

    def refresh(self):
        if self.mode in ("scene", "debug"):
            self.rebuild()
        else:
            self.page.refresh()
        if self.chat:
            self.chat.refresh()

    def rebuild(self):
        self.dispose_page()
        previous = self.takeCentralWidget()
        if previous:
            previous.hide()
            previous.deleteLater()
        apply_style(self, self.prefs)
        self.prepare()
        root, v = panel(name="surface")
        self.setCentralWidget(root)
        self.header(v)
        v.addSpacing(8)
        self.area = QWidget()
        self.grid = QGridLayout(self.area)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(5)
        self.grid.setVerticalSpacing(5)
        self.grid.setRowStretch(0, 1)
        self.grid.setColumnStretch(1, 1)
        v.addWidget(self.area, 1)
        self.footer(v)
        if self.model_error:
            self.toast.setText(
                self.t(
                    "模型缺失 · 仅预览 Panda，请重新导入机器人",
                    "Missing model · Preview only. Reimport the robot.",
                )
            )
            self.toast.setToolTip(self.model_error)
        if self.mode in ("scene", "debug"):
            self.page = ScenePage(self)
        elif self.mode == "training":
            from .training import Training

            self.page = Training(self)
        elif self.mode == "datasets":
            from .datasets import Datasets

            self.page = Datasets(self)
        elif self.mode == "experiments":
            from .experiments import Experiments

            self.page = Experiments(self)
        self.grid.addWidget(self.page.left, 0, 0)
        self.grid.addWidget(self.page.center, 0, 1)
        self.grid.addWidget(self.page.right, 0, 2)
        self.page.center.setMinimumWidth(0)
        self.replace_chat()
        self.layout_docks()
        self.status()
        self.set_frame_pacing()
        root.show()
        if self.overlay:
            self.overlay.raise_()

    def header(self, v):
        c, t = self.colors, self.t
        self.header_bars = []
        for i in range(2):
            h = 37 if i == 0 else 43
            bar, row = panel(horizontal=True, name="toolbar")
            bar.setFixedHeight(h)
            left, x = panel(horizontal=True, gap=0, margins=(16 if not i else 4, 0, 0, 1))
            right, y = panel(horizontal=True, gap=4, margins=(0, 0, 10, 1))
            center, z = panel(horizontal=True, gap=17)
            row.addWidget(left, 1)
            row.addWidget(center)
            row.addWidget(right, 1)
            self.header_bars.append((left, center, right))
            y.addStretch()
            if i == 0:
                x.addWidget(button_icon("brand", "#f78721", 30))
                x.addSpacing(8)
                x.addWidget(line("VirtLab", size=21, bold=True))
                x.addSpacing(25)
                self.menus_ui = []
                for label, items in self.menus():
                    b = tool(None, text=label, w=70 if self.prefs["lang"] == "zh" else 62, h=34)
                    b.clicked.connect(
                        lambda _, m=items, btn=b: popup(
                            self, m, btn.mapToGlobal(btn.rect().bottomLeft())
                        )
                    )
                    self.menus_ui.append(b)
                    x.addWidget(b)
                self.project_label = line(self.project.name, size=17)
                self.project_label.setMaximumWidth(300)
                self.project_label.setToolTip(self.project.name)
                self.project_label.setAccessibleName(self.project.name)
                self.project_label.setText(
                    self.project_label.fontMetrics().elidedText(self.project.name, Qt.ElideMiddle, 298)
                )
                z.addWidget(self.project_label)
                y.addWidget(
                    tool(
                        "globe",
                        self.language,
                        text=" 中 / EN",
                        tip=t("切换语言", "Change language"),
                        w=max(98, round(98 * self.prefs["scale"] / 100)),
                    )
                )
                y.addWidget(
                    tool(
                        "sun" if c["panel"] != "#FFFFFF" else "moon",
                        self.toggle_theme,
                        size=20,
                        tip=t("切换主题", "Toggle theme"),
                    )
                )
                y.addWidget(tool("settings", self.settings, size=21, tip=t("设置", "Settings")))
            else:
                self.tabs = []
                for mode, pair in MODES.items():
                    width = (
                        (95 if mode in ("datasets", "experiments") else 80)
                        if self.prefs["lang"] == "zh"
                        else (119 if mode == "experiments" else 95)
                    )
                    active = mode == self.mode
                    b = tool(None, lambda m=mode: self.switch(m), text=t(*pair), w=width - 8, h=42)
                    b.setObjectName("tab_" + mode)
                    b.setStyleSheet(
                        f"font-size:17px;border-radius:0;border-bottom:3px solid {c['active'] if active else 'transparent'};font-weight:{600 if active else 400}"
                    )
                    self.tabs.append(b)
                    x.addWidget(b)
                    x.addSpacing(8)
                self.transport = []
                for glyph, label, fn in [
                    ("back-solid", t("后退一步", "Previous step"), lambda: self.step(-1)),
                    ("play-solid", t("播放 / 暂停", "Play / Pause"), self.play),
                    ("next-solid", t("单步", "Single step"), self.step),
                    ("rotate-ccw", t("重置", "Reset"), self.reset),
                ]:
                    b = tool(glyph, fn, tip=label, size=22, w=43, h=36)
                    self.transport.append(b)
                    z.addWidget(b)
                self.indicator = line("●", size=13, color=c["green"])
                y.addWidget(self.indicator)
                y.addSpacing(5)
                self.status_label = line("")
                y.addWidget(self.status_label)
                y.addSpacing(23)
                y.addWidget(line("│", color=c["muted"]))
                y.addSpacing(15)
                self.agent_button = tool(None, self.toggle_agent, text="Agent", w=75, h=42)
                self.agent_button.setObjectName("toggleAgent")
                y.addWidget(self.agent_button)
                y.addWidget(
                    tool("panel-right", self.toggle_agent, tip=t("切换 Agent", "Toggle Agent"), size=20)
                )
            x.addStretch()
            v.addWidget(bar)

    def footer(self, v):
        footer, row = panel(horizontal=True, gap=10, margins=(20, 0, 5, 0), name="footer")
        footer.setFixedHeight(35)
        row.addWidget(button_icon("monitor", self.colors["text"], 18))
        row.addWidget(line(self.t("本地", "Local"), size=15))
        self.toast = line("", size=14, color=self.colors["muted"])
        self.toast.setMinimumWidth(0)
        row.addWidget(self.toast, 1)
        row.addWidget(line("MuJoCo", size=15))
        row.addWidget(line("│", color=self.colors["muted"]))
        self.speed_button = tool(
            None, self.speed, text=speed_text(self.prefs["speed"]) + "  " + menu_arrow(), w=84
        )
        row.addWidget(self.speed_button)
        v.addWidget(footer)

    def speed(self):
        def choose(value):
            self.prefs["speed"] = value
            self.speed_button.setText(speed_text(value) + "  " + menu_arrow())
            if self.playing:
                self.set_playing(True)

        popup(self, [(speed_text(v), lambda v=v: choose(v)) for v in (0.25, 0.5, 1.0, 1.5, 2.0, 4.0)])

    def status(self):
        if not self.page:
            return
        t = self.t
        label = t("播放中", "Playing") if self.playing else t("已暂停", "Paused")
        if self.recording:
            label = t("录制中", "Recording") if self.playing else t("待录制", "Ready")
        if self.mode == "scene":
            label = t("编辑中", "Editing")
        active = self.playing
        if self.mode == "training":
            status = self.page.task["status"] if self.page.task else None
            active = status in jobs.ACTIVE
            label = {
                "completed": t("已完成", "Completed"),
                "running": t("训练中", "Training"),
                "queued": t("排队中", "Queued"),
                "failed": t("失败", "Failed"),
                "stopped": t("已停止", "Stopped"),
                "paused": t("已暂停", "Paused"),
                "pausing": t("暂停中", "Pausing"),
                "stopping": t("停止中", "Stopping"),
                "interrupted": t("已中断", "Interrupted"),
            }.get(status, label)
        self.status_label.setText(label)
        self.transport[1].setIcon(icon("pause" if active else "play-solid", self.colors["accent"], 23))
        self.agent_button.setStyleSheet(
            f"font-size:17px;border-radius:0;border-bottom:3px solid {self.colors['active'] if self.ui['agent'] else 'transparent'}"
        )

    def notice(self, text, ms=4200):
        self.toast.setText(str(text))
        QTimer.singleShot(ms, self.toast, self.toast.clear)

    def message(self, text):
        QMessageBox.information(self, "VirtLab", str(text))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.overlay:
            self.overlay.setGeometry(self.rect())
        if self.page:
            self.layout_docks()

    def layout_docks(self):
        if not self.page:
            return
        w, h = self.width(), self.height()
        scale = self.prefs.get("scale", 100) / 100
        left_visible = not self.ui.get("left_hidden", w < 1120)
        right_visible = not self.ui.get("right_hidden", w < 940)
        # At compact widths the most recently requested dock takes priority.
        if w < 1020 and left_visible and (right_visible or self.ui["agent"]):
            if self.ui["agent"] or self.ui.get("active_dock") != "left":
                left_visible = False
            else:
                right_visible = False
        self.page.left.setFixedWidth(round((260 if w >= 1400 else 228) * min(1.1, scale)))
        self.page.left.setVisible(left_visible)
        rw = round((340 if w >= 1420 else 318) * min(1.12, max(0.96, scale)))
        self.page.right.setFixedWidth(rw)
        self.page.right.setVisible(right_visible and not self.ui["agent"])
        if self.chat:
            self.chat.widget.setFixedWidth(rw)
            self.chat.widget.setVisible(self.ui["agent"])
        height = {"scene": 211, "datasets": 224}.get(self.mode, 181)
        bottom = min(height, max(120, round(h * height / 992)))
        self.page.bottom.setFixedHeight(bottom)
        if self.mode == "scene":
            self.page.bottom.fit(w - rw - 5 if self.ui["agent"] else w, bottom)
        if self.mode in ("scene", "debug"):
            available = h - bottom - 128
            if self.page.inspector.camera is not None:
                self.page.inspector.camera.setMaximumHeight(min(252, max(85, round(available * 0.37))))
            self.page.tree.size_resources(available)
        self.project_label.setVisible(w >= 1120)
        for i, b in enumerate(self.tabs):
            en = self.prefs["lang"] == "en"
            b.setFixedWidth(
                ([77, 80, 86, 89, 118] if en else [72, 72, 72, 87, 72])[i]
                if w >= 1120
                else ([63, 65, 77, 81, 114] if en else [50, 50, 50, 66, 50])[i]
            )
        for b in self.menus_ui:
            b.setFixedWidth(70 if w >= 1200 else 58 if scale > 1 else 51)
        self.indicator.setVisible(w >= 1000)
        self.status_label.setVisible(w >= 1000)
        for b in self.transport:
            b.setFixedWidth(43 if w >= 1100 else 26)

    def replace_chat(self):
        if self.chat:
            self.grid.removeWidget(self.chat.widget)
            self.chat.widget.hide()
            self.chat.widget.deleteLater()
            self.chat = None
        if self.ui["agent"]:
            self.chat = Chat(self)
            self.grid.addWidget(self.chat.widget, 0, 2, 2, 1)
        self.grid.removeWidget(self.page.bottom)
        self.grid.addWidget(self.page.bottom, 1, 0, 1, 2 if self.chat else 3)
        self.layout_docks()
        self.status()

    def toggle_agent(self):
        self.ui["agent"] = not self.ui["agent"]
        self.replace_chat()
        if self.chat:
            self.chat.input.setFocus()
        elif self.mode in ("scene", "debug"):
            self.page.draw()

    def listen(self, future, session, ref):
        self.requests.append((future, session, ref))

    def tick(self):
        if self.mode in ("training", "datasets", "experiments") and self.page:
            self.page.tick()
            if self.chat:
                self.chat.refresh()
            # Training.refresh updates the transport when the job changes.
            # Reapplying its icon and stylesheet on every idle poll repaints the header.
        for entry in self.requests[:]:
            future, session, ref = entry
            if future.done():
                self.requests.remove(entry)
                try:
                    answer = future.result()
                except Exception as exc:
                    answer = {
                        "text": self.t("服务不可用", "Service unavailable") + " · " + type(exc).__name__
                    }
                msg = {"user": False, "ref": ref, **answer}
                session["messages"].append(msg)
                if self.chat and self.chat.session is session:
                    self.chat.maybe_locate(msg)
                    self.chat.render()

    def system_theme(self, *_):
        if self.prefs.get("theme") == "system":
            self.preview(self.prefs)

    def preview(self, prefs):
        # The toolbar rebuilds the focused control. A modal preview restores it
        # only when the dialog exits, so keyboard input stays in the dialog.
        focus = self.focusWidget()
        name = focus.objectName() if focus and not self.active_dialog else ""
        self.prefs = deepcopy(prefs)
        self.rebuild()
        self._focus_named_control(name)

    def apply(self, prefs):
        if prefs["simulation"] != self.prefs["simulation"]:
            self.project.configure(simulation=prefs["simulation"])
            self.new_simulation = deepcopy(prefs["simulation"])
        speed_changed = self.prefs.get("speed") != prefs.get("speed")
        self.preview(prefs)
        if self.playing and speed_changed:
            self.set_playing(True)
        self.preferences.save({**self.prefs, "simulation": self.new_simulation})

    def language(self):
        self.apply({**self.prefs, "lang": self.t("en", "zh")})

    def toggle_theme(self):
        self.apply({**self.prefs, "theme": "dark" if self.colors["panel"] == "#FFFFFF" else "light"})

    def save(self, *, backup=False, notify=False):
        self.project.put("layout", self.ui)
        if not self.active_dialog:
            self.preferences.save({**self.prefs, "simulation": self.new_simulation})
        if backup and self.prefs["backups"] > 0:
            root = self.project.root / "backups"
            self.project.backup(root / f"auto-{time.time_ns()}.virtlab")
            backups = sorted(
                p
                for p in root.glob("auto-*.virtlab")
                if p.stem[5:].isdigit() and len(p.stem[5:]) == 19 and not p.is_symlink()
            )
            for p in backups[: -self.prefs["backups"]]:
                p.unlink()
            self.last_backup = time.monotonic()
        if notify:
            self.notice(self.t("已保存", "Saved"))

    def autosave(self):
        if (
            self.prefs["autosave"]
            and time.monotonic() - self.last_backup >= 60 * self.prefs["save_minutes"]
        ):
            self.save(backup=True)

    def eventFilter(self, obj, event):
        et = event.type()
        if self.recording and et in (QEvent.WindowDeactivate, QEvent.FocusOut):
            self.teleop.held.clear()
        if et == QEvent.ToolTip and not self.prefs.get("tips", True):
            return True
        if et not in (QEvent.KeyPress, QEvent.KeyRelease):
            return False
        # Modifiers may change between a press and its release. Always release
        # the physical motion key, even when the chord or focus has changed.
        if self.recording and et == QEvent.KeyRelease and not event.isAutoRepeat():
            bare = QKeySequence(event.key()).toString()
            if bare in self.teleop.held:
                self.teleop.held.discard(bare)
                return True
        if (
            not self.isActiveWindow()
            or QApplication.activeModalWidget()
            or QApplication.activePopupWidget()
        ):
            return False
        focus = QApplication.focusWidget()
        editing = isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox))
        code = QKeySequence(event.keyCombination()).toString()
        keys = self.prefs["shortcuts"]
        if (
            self.recording
            and not editing
            and code in ("W", "S", "A", "D", "Q", "E", "C", "V", "Return", "Enter")
        ):
            if event.isAutoRepeat():
                return True
            if et == QEvent.KeyRelease:
                return True
            if code in ("Return", "Enter"):
                self.stop_record()
            elif code in ("C", "V"):
                self.teleop.grip(code)
            else:
                self.teleop.held.add(code)
            return True
        if et != QEvent.KeyPress or event.isAutoRepeat():
            return False
        if code == keys.get("agent") and (not editing or "+" in code):
            self.toggle_agent()
            return True
        if editing:
            return False
        for name, fn in [
            ("play", self.play),
            ("step", self.step),
            ("focus", lambda: self.view_tool("focus")),
            ("move", lambda: self.view_tool("move")),
            ("scale", lambda: self.view_tool("scale")),
            ("rotate", lambda: self.view_tool("rotate")),
        ]:
            if keys.get(name) and code == keys[name]:
                fn()
                return True
        if code == "Ctrl+S":
            self.save(backup=True, notify=True)
            return True
        if code == "Ctrl+Z":
            self.undo()
            return True
        if code == "Ctrl+Shift+Z":
            self.redo()
            return True
        return False

    @staticmethod
    def _active_workers(project):
        return {
            row["id"]: (row["pid"], row["created"])
            for row in jobs.jobs(project)
            if row["status"] in ("queued", "running")
        }

    def _exit_workers(self):
        """Include only the jobs still running since we left each previous project."""
        tasks = []
        missing = []
        for project, known in [*self.other_workers.values(), (self.project, None)]:
            try:
                active = self._active_workers(project)
            except (OSError, sqlite3.Error, ValueError, KeyError):
                missing.append(str(project.root))
                continue
            for job, worker in active.items():
                if known is None or known.get(job) == worker:
                    tasks.append((project, job, worker))
        return tasks, missing

    def closeEvent(self, event):
        tasks, missing = self._exit_workers()
        if self.prefs["confirm_exit"] or tasks or missing or self.recording:
            what = (
                self.t("后台继续运行", "Continue in background")
                if self.prefs["background_training"]
                else self.t("暂停训练", "Pause training")
            )
            note = ""
            if tasks:
                note = (
                    "\n"
                    + what
                    + "\n"
                    + "\n".join(f"{job} · {project.root}" for project, job, _ in tasks)
                )
            if missing:
                note += (
                    "\n"
                    + self.t(
                        "以下项目无法检查，训练可能继续。",
                        "Cannot check these projects. Jobs may continue.",
                    )
                    + "\n"
                    + "\n".join(missing)
                )
            if self.recording:
                note += "\n" + self.t("将保存当前示范。", "This demonstration will be saved.")
            if (
                QMessageBox.question(self, "VirtLab", self.t("退出工作台？", "Close VirtLab?") + note)
                != QMessageBox.Yes
            ):
                event.ignore()
                return
        if self.recording:
            self.stop_record()
        if not self.prefs["background_training"]:
            for project, job, worker in tasks:
                try:
                    jobs.request(project, job, "pause", expected_worker=worker)
                except (OSError, sqlite3.Error, ValueError, KeyError) as exc:
                    QMessageBox.warning(
                        self,
                        self.t("无法暂停训练", "Could not pause training"),
                        f"{job} · {project.root}\n{exc}",
                    )
                    event.ignore()
                    return
        self.clock.stop()
        self.watcher.stop()
        self.saver.stop()
        self.save()
        QApplication.instance().removeEventFilter(self)
        self.dispose_page()
        self.media.close()
        event.accept()
