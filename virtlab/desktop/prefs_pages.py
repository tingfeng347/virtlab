"""Shortcut, Agent and plugin pages for the settings dialog."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from urllib.parse import urlsplit

from PySide6.QtCore import QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from ..access import default_grants, plugin_manifest
from ..agent import model_request
from .common import icon, line, panel, tool
from .prefs_defaults import defaults

_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="virtlab-probe")
_ACTIONS = {
    "play": ("播放 / 暂停", "Play / Pause"),
    "step": ("单步", "Single step"),
    "focus": ("聚焦所选", "Focus selection"),
    "move": ("移动", "Move"),
    "rotate": ("旋转", "Rotate"),
    "scale": ("缩放", "Scale"),
    "agent": ("打开 Agent", "Toggle Agent"),
}
_PLUGINS = {
    "mjcf": ("box", "MJCF 导入", "MJCF import"),
    "urdf": ("arm", "URDF 导入", "URDF import"),
    "gamepad": ("gamepad-2", "手柄控制", "Gamepad"),
    "export": ("external-link", "数据导出", "Data export"),
}


def _keys(sequence):
    if not sequence:
        return ["—"]
    parts = sequence.split("+")
    if parts[-1] == "":
        parts = parts[:-2] + ["+"]
    if sys.platform == "darwin":
        symbols = {"Ctrl": "⌘", "Alt": "⌥", "Shift": "⇧", "Meta": "⌃"}
        parts = [symbols.get(k, k) for k in parts]
    return parts


class _Capture(QDialog):
    """Capture one key chord without triggering the editor's shortcuts."""

    def __init__(self, owner, name):
        super().__init__(owner)
        t = owner.t
        self.name = name
        self.setWindowTitle(t(*_ACTIONS[name]))
        self.setMinimumWidth(365)
        v = QVBoxLayout(self)
        message = line(t("请按下新的快捷键", "Press the new shortcut"))
        message.setFixedHeight(65)
        message.setAlignment(Qt.AlignCenter)
        v.addWidget(message)
        h = QHBoxLayout()
        v.addLayout(h)
        self.value = None
        for label, value in (
            (t("恢复默认", "Reset"), defaults()["shortcuts"][name]),
            (t("清除", "Clear"), ""),
            (t("取消", "Cancel"), None),
        ):
            b = QPushButton(label)
            b.setAutoDefault(False)
            b.setFixedHeight(34)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _, v=value: self._finish(v))
            h.addWidget(b)

    def _finish(self, value):
        self.value = value
        if value is None:
            self.reject()
        else:
            self.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.reject()
            return
        if event.isAutoRepeat() or event.key() in (
            Qt.Key_Shift,
            Qt.Key_Control,
            Qt.Key_Meta,
            Qt.Key_Alt,
            Qt.Key_unknown,
        ):
            return
        value = QKeySequence(event.keyCombination()).toString(QKeySequence.PortableText)
        if value:
            self._finish(value)


class AdvancedPages:
    def _search(self, placeholder, scope):
        search = QLineEdit()
        search.setObjectName("search_" + scope)
        search.setPlaceholderText(placeholder)
        search.setAccessibleName(placeholder)
        search.setText(self._searches.get(scope, ""))
        search.addAction(icon("search", self.colors["text"], 21), QLineEdit.LeadingPosition)
        search.setClearButtonEnabled(True)
        search.setFixedHeight(36)
        search.textChanged.connect(lambda text: self._searches.update({scope: text}))
        return search

    def _shortcuts(self):
        t = self.t
        self.form.setContentsMargins(26, 20, 26, 0)
        search = self._search(t("搜索操作", "Search actions"), "shortcuts")
        self.form.addWidget(search)
        self.form.addSpacing(14)
        header, h = panel(horizontal=True, margins=(14, 0, 14, 0))
        header.setFixedHeight(41)
        h.addWidget(line(t("操作", "Action"), bold=True), 53)
        h.addWidget(line(t("快捷键", "Shortcut"), bold=True), 47)
        self.form.addWidget(header)
        self.rule()
        entries = []
        for name, desc in _ACTIONS.items():
            title = t(*desc)
            key = self.draft["shortcuts"].get(name, "")
            row, v = panel()
            item, h = panel(horizontal=True, margins=(14, 0, 8, 0))
            item.setFixedHeight(47)
            h.addWidget(line(title), 53)
            right, buttons = panel(horizontal=True, gap=8)
            for value in _keys(key):
                label = line(value)
                label.setAlignment(Qt.AlignCenter)
                label.setObjectName("prefsKey")
                label.setFixedSize(max(44, label.fontMetrics().horizontalAdvance(value) + 25), 29)
                buttons.addWidget(label)
            buttons.addStretch()
            b = tool("pencil", lambda k=name: self.edit_shortcut(k), size=21, tip=t("编辑", "Edit"))
            b.setObjectName("edit_" + name)
            b.setAccessibleName(t("编辑", "Edit") + " " + title)
            buttons.addWidget(b)
            h.addWidget(right, 47)
            v.addWidget(item)
            self.rule(v)
            self.form.addWidget(row)
            entries.append((row, " ".join((*desc, key, *_keys(key))).casefold()))

        def filter_rows(query):
            for widget, keywords in entries:
                widget.setVisible(query.strip().casefold() in keywords)

        search.textChanged.connect(filter_rows)
        filter_rows(search.text())

    def edit_shortcut(self, name):
        dialog = _Capture(self, name)
        if dialog.exec() == QDialog.Accepted:
            self.assign_shortcut(name, dialog.value)
        dialog.deleteLater()

    def assign_shortcut(self, name, sequence):
        reserved = {
            "Ctrl+S": self.t("保存", "Save"),
            "Ctrl+Z": self.t("撤销", "Undo"),
            "Ctrl+Shift+Z": self.t("重做", "Redo"),
        }
        if sequence in reserved:
            action = reserved[sequence]
            QMessageBox.warning(
                self,
                self.t("快捷键冲突", "Shortcut conflict"),
                self.t(
                    f"快捷键已用于“{action}”，请选择其他组合。",
                    f"Reserved for “{action}”. Choose another shortcut.",
                ),
            )
            return
        assignments = self.draft["shortcuts"]
        conflict = next(
            (k for k, v in assignments.items() if k != name and sequence and sequence == v), None
        )
        if conflict:
            title = self.t(*_ACTIONS[conflict])
            reason = self.t(
                f"快捷键已分配给“{title}”。替换原绑定？",
                f"This shortcut is assigned to “{title}”. Replace it?",
            )
            if (
                QMessageBox.question(self, self.t("快捷键冲突", "Shortcut conflict"), reason)
                != QMessageBox.Yes
            ):
                return
            assignments[conflict] = ""
        assignments[name] = sequence
        self.select("shortcuts")

    def _model_choices(self, role):
        t = self.t
        options = [
            ("general", t("通用模型", "General")),
            ("vision", t("视觉模型", "Vision")),
            ("reasoning", t("推理模型", "Reasoning")),
        ]
        current = self.draft["models"][role]
        options.extend(
            (value, value)
            for value in dict.fromkeys([*self._models, current])
            if value and value not in ("general", "vision", "reasoning")
        )
        return options

    def _discovered_models(self, values):
        """Forget other endpoints' suggestions without discarding typed model IDs."""
        self._models = list(dict.fromkeys(values))
        if self.category != "agent":
            return
        for combo in self.model_inputs:
            role = combo.objectName()
            with QSignalBlocker(combo):
                combo.clear()
                for value, label in self._model_choices(role):
                    combo.addItem(label, value)
                combo.setCurrentIndex(combo.findData(self.draft["models"][role]))

    def _agent(self):
        t = self.t
        side = 30 if self.width() >= 870 else 16
        self.form.setContentsMargins(side, 12, side, 0)

        def add(label, control, height=54):
            return self.row(label, control, height=height, column=t(150, 157), rule=False)

        add(
            t("模型来源", "Model source"),
            self.segments(
                "provider",
                [
                    ("local", t("本地模型", "Local model")),
                    ("cloud", t("云端服务", "Cloud service")),
                    ("external", t("外部 Agent", "External Agent")),
                ],
                width=410,
                height=35,
            ),
            55,
        )
        address = QLineEdit(self.draft["endpoint"])
        address.setObjectName("endpoint")
        address.setPlaceholderText(
            {
                "local": "http://127.0.0.1:11434/v1",
                "cloud": "https://api.example.invalid/v1",
                "external": "http://127.0.0.1:8000/v1",
            }[self.draft["provider"]]
        )
        address.setToolTip(
            t(
                "兼容聊天补全的服务地址，留空使用内置离线工具",
                "Chat completions endpoint. Leave blank to use offline tools.",
            )
        )
        address.setFixedHeight(34)
        add(t("服务地址", "Service URL"), address, 57)
        wrapper, h = panel(horizontal=True, gap=18)
        key = QLineEdit(self._key)
        key.setObjectName("serviceCredential")
        key.setEchoMode(QLineEdit.Password)
        key.setPlaceholderText("••••••••••••")
        key.setAccessibleName(t("API 密钥", "API key"))
        key.setFixedHeight(36)
        key.setToolTip(t("密钥仅在本次会话使用", "Used only for this session"))
        eye = key.addAction(icon("eye", self.colors["text"], 22), QLineEdit.TrailingPosition)
        eye.setToolTip(t("显示或隐藏密钥", "Show or hide API key"))

        def reveal():
            hidden = key.echoMode() == QLineEdit.Password
            key.setEchoMode(QLineEdit.Normal if hidden else QLineEdit.Password)
            eye.setIcon(icon("eye-off" if hidden else "eye", self.colors["text"], 22))

        eye.triggered.connect(reveal)

        def edit_key(text):
            self._key = text
            if self._models:
                self._discovered_models([])
            self._set_probe_status()

        key.textChanged.connect(edit_key)

        def change_address(text):
            value = text.strip()
            if self.draft["endpoint"] != value:
                # Never carry a secret over to a different endpoint.
                self.draft["endpoint"] = value
                key.clear()
                if self._models:
                    self._discovered_models([])
                self._set_probe_status()

        address.textChanged.connect(change_address)
        h.addWidget(key, 1)
        self.test_button = self.button(
            t("测试连接", "Test connection"), self._test_connection, t(109, 148), 36, "testConnection"
        )
        self.test_button.setEnabled(not self._testing)
        h.addWidget(self.test_button)
        add(t("API 密钥", "API key"), wrapper)
        self.form.addSpacing(15)
        self.rule()
        self.form.addSpacing(16)
        self.model_inputs = []
        for role, zh, en in (
            ("modeler", "建模 Agent", "Modeling Agent"),
            ("robot", "机器人 Agent", "Robot Agent"),
            ("researcher", "研究 Agent", "Research Agent"),
        ):
            box = self.combo(
                role, self._model_choices(role), store=self.draft["models"], width=342, height=33
            )
            box.setEditable(True)
            if not self.draft["models"][role]:
                box.clearEditText()
            box.setCompleter(None)
            box.setInsertPolicy(box.InsertPolicy.NoInsert)
            box.lineEdit().textEdited.connect(
                lambda text, r=role: self.draft["models"].update({r: text.strip()})
            )
            # After typing, reselecting the current row only emits activated.
            box.activated.connect(
                lambda index, r=role, b=box: self.draft["models"].update({r: b.itemData(index)})
            )
            box.setToolTip(t("可直接输入模型 ID", "Type a model ID or choose one from the list"))
            self.model_inputs.append(box)
            add(t(zh, en), box, 49)
        self.form.addSpacing(17)
        self.rule()
        self.row(
            t("工具调用确认", "Confirm tool calls"),
            self.toggle("confirm_tools"),
            column=t(154, 180),
            height=65,
            rule=False,
        )
        self._service_result = line(t(*self._probe_status))
        self._service_result.setObjectName("serviceResult")
        self._service_result.setWordWrap(True)
        self.form.addWidget(self._service_result)

    def _switch_service(self, value):
        previous = self.draft["provider"]
        if value == previous:
            return
        text = self.t(
            "此更改会影响建模、机器人和研究 Agent 的下一次请求。已运行的任务不受影响。切换服务？",
            "This changes the next request for the modeling, robot and research agents. Running jobs are unaffected. Switch service?",
        )
        if QMessageBox.question(self, "Agent", text) != QMessageBox.Yes:
            self.select("agent")
            return
        self._services[previous] = (
            self.draft["endpoint"],
            self._key,
            self.draft["models"],
            self._models,
        )
        self.draft["provider"] = value
        endpoint, self._key, models, self._models = self._services.get(
            value, ("", "", defaults()["models"], [])
        )
        self.draft.update(endpoint=endpoint, models=models)
        self._set_probe_status()
        self.select("agent")

    def _set_probe_status(self, zh="", en=""):
        # The page is recreated when changing categories or the interface language.
        self._probe_status = (zh, en)
        if self.category == "agent":
            self._service_result.setText(self.t(zh, en))

    def _valid_service(self, testing=False):
        url = self.draft["endpoint"]
        if not url and not testing and not self._key:
            return True
        t = self.t
        reason = None
        try:
            parts = urlsplit(url)
            if parts.port == 0:
                raise ValueError
            local = parts.hostname in ("127.0.0.1", "localhost", "::1")
            if not (parts.hostname and (parts.scheme == "https" or (local and parts.scheme == "http"))):
                raise ValueError
            if parts.query or parts.fragment or parts.username is not None or parts.password is not None:
                raise ValueError
            if self.draft["provider"] == "local" and not local:
                reason = t("本地模型仅支持回环地址", "Local models require a loopback URL.")
            elif not testing and not all(self.draft["models"].values()):
                reason = t("请为每个角色选择模型", "Choose a model for every role.")
        except ValueError:
            reason = t(
                "请使用 HTTPS 或本机 HTTP 服务地址，地址中不能包含密钥。",
                "Use HTTPS or local HTTP without credentials in the URL.",
            )
        if reason:
            if self.category != "agent":
                self.select("agent")
            self._service_result.setText(reason)
            return False
        return True

    def _test_connection(self):
        if self._testing or not self._valid_service(True):
            return
        provider, endpoint, key = self.draft["provider"], self.draft["endpoint"], self._key
        self._set_probe_status("正在连接…", "Connecting…")
        self.test_button.setEnabled(False)
        result = self._testing = _POOL.submit(model_request, endpoint, key, timeout=6)
        timer = QTimer(self)

        def check():
            if not result.done():
                return
            timer.stop()
            timer.deleteLater()
            self._testing = None
            if self.category == "agent":
                self.test_button.setEnabled(True)
            if (provider, endpoint, key) != (self.draft["provider"], self.draft["endpoint"], self._key):
                return
            try:
                models = result.result()
                self._discovered_models(
                    m
                    for m in models
                    if isinstance(m, str) and 0 < len(m) < 256 and not (key and key in m)
                )
                count = len(self._models)
                noun = "model" if count == 1 else "models"
                self._set_probe_status(f"连接成功 · {count} 个模型", f"Connected · {count} {noun}")
            except (OSError, HTTPException, ValueError, KeyError, TypeError, RuntimeError) as exc:
                reason = type(exc).__name__
                self._set_probe_status(
                    f"连接失败，请检查服务地址或密钥 · {reason}",
                    f"Connection failed. Check URL and key. · {reason}",
                )

        timer.timeout.connect(check)
        timer.start(70)

    def _plugin_label(self, name):
        return self.fontMetrics().elidedText(
            " ".join(name.splitlines()), Qt.ElideRight, self.width() - self.nav.width() - 210
        )

    def _plugins(self):
        t = self.t
        self.form.setContentsMargins(26, 21, 27, 0)
        header, h = panel(horizontal=True, gap=23)
        search = self._search(t("搜索插件", "Search plugins"), "plugins")
        h.addWidget(search, 1)
        install = self.button(
            "  " + t("安装本地插件", "Install local plugin"),
            self.install_plugin,
            t(172, 208),
            36,
            "installPlugin",
        )
        install.setIcon(icon("plus", self.colors["text"], 23))
        install.setIconSize(QSize(23, 23))
        h.addWidget(install)
        self.form.addWidget(header)
        self.form.addSpacing(18)
        self.plugin_rows = {}
        self.plugin_names = {}
        plugins = self.draft["plugins"]
        for key in (*_PLUGINS, *self.draft["extensions"]):
            if key not in plugins:
                continue
            symbol, zh, en = _PLUGINS.get(key, ("puzzle", key, key))
            title = (
                t(zh, en) if key in _PLUGINS else self.draft["extensions"][key]["name"].strip() or key
            )
            self.plugin_names[key] = title
            row, v = panel()
            body, h = panel(horizontal=True, margins=(5, 0, 14, 0))
            body.setFixedHeight(49)
            text = self._plugin_label(title).replace("&", "&&")
            select = self.button(
                "    " + text, lambda k=key: self._choose_plugin(k), None, 48, "plugin_" + key
            )
            select.setAccessibleName(title)
            select.setIcon(icon(symbol, self.colors["text"], 28))
            select.setIconSize(QSize(28, 28))
            select.setProperty("flatrow", True)
            select.setToolTip(title)
            h.addWidget(select, 1)
            toggle = self.toggle("enabled", plugins[key])
            toggle.setObjectName("enabled_" + key)
            toggle.setAccessibleName(title)
            h.addWidget(toggle)
            v.addWidget(body)
            self.rule(v)
            self.form.addWidget(row)
            self.plugin_rows[key] = (row, body)
        self.form.addSpacing(24)
        self.rule()
        self.permissions, _layout = panel()
        self.form.addWidget(self.permissions)

        def filter_rows(query):
            matches = []
            for key, (row, _) in self.plugin_rows.items():
                match = query.casefold().strip() in (key + " " + self.plugin_names[key]).casefold()
                row.setVisible(match)
                if match:
                    matches.append(key)
            self.permissions.setVisible(bool(matches))
            if matches:
                self._choose_plugin(
                    self._selected_plugin if self._selected_plugin in matches else matches[0]
                )

        search.textChanged.connect(filter_rows)
        filter_rows(search.text())

    def _choose_plugin(self, key):
        self._selected_plugin = key
        for candidate, (_, body) in self.plugin_rows.items():
            body.setStyleSheet("background:" + self.colors["selected"] if key == candidate else "")
        layout = self.permissions.layout()
        while layout.count():
            widget = layout.takeAt(0).widget()
            widget.hide()
            widget.setParent(None)
            widget.deleteLater()
        t = self.t
        label = line(self._plugin_label(self.plugin_names[key]) + t(" · 权限", " · Permissions"))
        label.setToolTip(self.plugin_names[key])
        label.setFixedHeight(45)
        layout.addWidget(label)
        files = [
            ("project", t("仅项目目录", "Project only")),
            ("selected", t("项目与所选模型目录", "Project and selected folder")),
            ("none", t("禁止", "Deny")),
        ]
        allow = [(False, t("禁止", "Deny")), (True, t("允许", "Allow"))]
        for capability, title, choices in (
            ("files", t("文件读取", "Read files"), files),
            ("network", t("网络访问", "Network"), allow),
            ("process", t("启动外部程序", "Start programs"), allow),
        ):
            row, h = panel(horizontal=True)
            row.setFixedHeight(44)
            field = line(title)
            field.setFixedWidth(176)
            h.addWidget(field)
            cb = self.combo(capability, choices, store=self.draft["plugins"][key], width=295)
            cb.setAccessibleName(title)
            h.addWidget(cb)
            h.addStretch(1)
            layout.addWidget(row)

    def install_plugin(self):
        path, _ = QFileDialog.getOpenFileName(
            self, self.t("安装本地插件", "Install local plugin"), "", "JSON (*.json)"
        )
        if not path:
            return
        try:
            manifest = plugin_manifest(path)
            plugin_id = manifest["id"]
            if plugin_id in default_grants() or plugin_id in self.draft["extensions"]:
                raise ValueError(self.t("插件已安装", "Plugin already installed"))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            QMessageBox.warning(self, self.t("插件安装失败", "Plugin installation failed"), str(exc))
            return
        self.draft["extensions"][plugin_id] = manifest
        self.draft["plugins"][plugin_id] = {
            "enabled": False,
            "files": "none",
            "network": False,
            "process": False,
        }
        self._selected_plugin = plugin_id
        self._searches["plugins"] = ""
        self.select("plugins")
