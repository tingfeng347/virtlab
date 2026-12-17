"""Modal desktop preferences. The project and credentials never enter a preview draft."""

from __future__ import annotations

import platform
from copy import deepcopy
from pathlib import Path

import mujoco
from PySide6.QtCore import QLocale, QPoint, QRect, QSize, Qt, QTimer, qVersion
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .. import __version__, cuda_env
from .common import icon, line, mix, panel, theme
from .prefs_defaults import defaults
from .prefs_pages import AdvancedPages
from .prefs_widgets import (
    HEX,
    SWATCHES,
    BackupCount,
    ColorField,
    ColorPicker,
    Combo,
    Swatch,
    ThemeTile,
    Toggle,
    thumbnail,
)

CATEGORIES = {
    "general": ("settings", "常规", "General"),
    "appearance": ("monitor", "外观", "Appearance"),
    "shortcuts": ("keyboard", "快捷键", "Shortcuts"),
    "simulation": ("flask-conical", "仿真", "Simulation"),
    "rendering": ("layers", "渲染与计算", "GPU & display")
    if cuda_env.supported()
    else ("layers", "渲染", "Rendering"),
    "agent": ("cpu", "Agent", "Agent"),
    "plugins": ("puzzle", "插件", "Plugins"),
    "about": ("info", "关于", "About"),
}
GROUP_KEYS = {
    "general": (
        "startup",
        "project_dir",
        "autosave",
        "save_minutes",
        "backups",
        "restore_layout",
        "confirm_exit",
        "background_training",
    ),
    "appearance": ("theme", "accent", "lang", "scale", "density", "tips"),
    "shortcuts": ("shortcuts",),
    "simulation": ("simulation", "speed", "checkpoints", "interval", "collisions"),
    "rendering": ("device", "resolution", "quality", "msaa", "vsync", "shadows", "ao", "grid"),
    "agent": ("provider", "endpoint", "models", "confirm_tools"),
    "plugins": ("plugins",),
    "about": (),
}


class _Number(QDoubleSpinBox):
    def textFromValue(self, value):
        return f"{value:g}".replace("-", "−") if not self.hasFocus() else f"{value:g}"

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.lineEdit().setText(f"{self.value():g}{self.suffix()}")
        self.selectAll()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.lineEdit().setText(f"{self.value():g}".replace("-", "−") + self.suffix())

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _DeviceLabel(QLabel):
    """Expose full driver information without widening a compact sheet."""

    def __init__(self, text, name, *, small=False):
        super().__init__(text)
        self.full_text = text
        self.setObjectName(name)
        self.setAccessibleName(text)
        self.setToolTip(text)
        self.setFixedHeight(18)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.setMinimumWidth(0)
        if small:
            self.setStyleSheet("font-size:12px")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setText(self.fontMetrics().elidedText(self.full_text, Qt.ElideRight, self.width()))


def _folder(value):
    """A new directory is valid only beneath an existing directory."""
    try:
        path = Path(value).expanduser()
        if not path.is_absolute() or "\0" in str(path):
            return None
        ancestor = path
        while not ancestor.exists():
            if ancestor == ancestor.parent or ancestor.is_symlink():
                return None
            ancestor = ancestor.parent
        return path if ancestor.is_dir() else None
    except (ValueError, OSError, RuntimeError):
        pass
    return None


class Settings(QDialog, AdvancedPages):
    def __init__(self, host, category="appearance"):
        super().__init__(host, Qt.Dialog | Qt.FramelessWindowHint)
        self.host = host
        self.original = deepcopy({**defaults(), **host.prefs})
        self.draft = deepcopy(self.original)
        self._key = getattr(host, "api_key", "")
        self._services = {}
        self._models = []
        self._testing = None
        self._probe_status = ("", "")
        self._searches = {}
        self._scrolls = {}
        self._selected_plugin = "urdf"
        self._picker = None
        self._thumb = None
        self._previewed = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._preview)
        self.category = ""
        self.setObjectName("preferences")
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setModal(True)
        self.setFixedSize(min(host.width() - 28, 906), min(host.height() - 28, 640))
        # The appearance sheet uses 503 logical pixels at the reference size.
        # On short screens save space around controls, never crop their contents.
        self._short = self.height() < 622
        outside = QVBoxLayout(self)
        outside.setContentsMargins(0, 0, 0, 0)
        self.shell, inner = panel(margins=(1, 1, 1, 1), name="prefsShell")
        outside.addWidget(self.shell)
        header, h = panel(horizontal=True, margins=(23, 0, 9, 0), name="prefsHeader")
        header.setFixedHeight(42 if self._short else 48)
        self.title = line()
        self.title.setObjectName("prefsHeading")
        h.addWidget(self.title, 1)
        self.close_button = self.button("", self.reject, 35, 34, "prefsClose")
        h.addWidget(self.close_button)
        inner.addWidget(header)
        body, b = panel(horizontal=True)
        self.nav, nav = panel(margins=(12, 14, 0, 0), name="prefsNav")
        self.nav.setFixedWidth(min(224, max(176, self.width() - 660)))
        self.tabs = {}
        for key in CATEGORIES:
            button = self.button("", lambda k=key: self.select(k), None, 44, "prefsNavItem")
            button.setObjectName("nav_" + key)
            button.setProperty("nav", True)
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setIconSize(QSize(22, 22))
            self.tabs[key] = button
            nav.addWidget(button)
        nav.addStretch(1)
        b.addWidget(self.nav)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        b.addWidget(self.scroll, 1)
        inner.addWidget(body, 1)
        footer, h = panel(horizontal=True, gap=15, margins=(25, 0, 20, 1), name="prefsFooter")
        footer.setFixedHeight(49 if self._short else 69)
        self.restore_button = self.button("", self.reset_page, 120, 35, "restoreDefaults")
        self.cancel_button = self.button("", self.cancel, 104, 35, "cancelSettings")
        self.apply_button = self.button("", self.accept, 104, 35, "applySettings")
        h.addWidget(self.restore_button)
        h.addStretch(1)
        h.addWidget(self.cancel_button)
        h.addWidget(self.apply_button)
        inner.addWidget(footer)
        self._style()
        self.select(category)
        QApplication.styleHints().colorSchemeChanged.connect(self._system_changed)

    def t(self, zh, en):
        return en if self.draft["lang"] == "en" else zh

    def _system_changed(self, *_):
        if self.draft["theme"] == "system" and self.isVisible():
            self._style()
            self.select(self.category)

    def _style(self):
        c = self.colors = theme(self.draft)
        dark = QColor(c["panel"]).lightness() < 128
        outline = mix(c["line"], c["text"], 0.20 if dark else 0.12)
        secondary = mix(c["panel"], c["text"], 0.08 if dark else 0.025)
        self.setStyleSheet(f"""
            QDialog#preferences {{background:transparent}}
            QWidget {{font-size:17px;color:{c["text"]};selection-color:{c["text"]};selection-background-color:{c["selected"]}}}
            QWidget#prefsShell {{background:{c["panel"]};border:1px solid {outline};border-radius:8px}}
            QWidget#prefsHeader {{background:{c["header"]};border-top-left-radius:7px;border-top-right-radius:7px;border-bottom:1px solid {c["line"]}}}
            QWidget#prefsFooter {{background:{c["bar"]};border-top:1px solid {c["line"]};border-bottom-left-radius:7px;border-bottom-right-radius:7px}}
            QWidget#prefsNav {{background:{c["bar"]};border-right:1px solid {c["line"]}}}
            QWidget#prefsPage {{background:{c["panel"]}}}
            QWidget#prefsRule {{background:{c["line"]}}}
            QScrollArea {{background:transparent;border:0}}
            QLabel#prefsHeading {{font-size:21px;font-weight:600}}
            QLabel#prefsGroup {{font-size:19px;font-weight:600}}
            QLabel#prefsBrand {{font-size:35px;font-weight:600}}
            QLabel#prefsError {{font-size:13px;color:{"#FF9486" if dark else "#AC372C"}}}
            QLabel#prefsKey {{font-size:16px;background:{secondary};border-radius:5px;border:1px solid {outline}}}
            QPushButton {{padding:0 4px;border:1px solid {outline};border-radius:5px;background:{secondary}}}
            QPushButton:hover,QToolButton:hover {{background:{c["hover"]}}}
            QPushButton:pressed,QToolButton:pressed {{background:{c["selected"]}}}
            QPushButton#prefsClose,QPushButton[nav=true],QPushButton[flatrow=true] {{border:none;border-radius:0;background:transparent}}
            QPushButton[nav=true] {{text-align:left;padding-left:{18 if self.nav.width() >= 200 else 11}px;font-size:18px}}
            QPushButton[flatrow=true] {{text-align:left;padding-left:10px}}
            QPushButton[nav=true]:hover,QPushButton[flatrow=true]:hover,QPushButton#prefsClose:hover {{background:{c["hover"]}}}
            QPushButton[nav=true]:checked,QPushButton[flatrow=true]:checked,QWidget#pluginSelected {{background:{c["selected"]}}}
            QPushButton[segment=true] {{background:transparent;font-size:16px;border-radius:4px}}
            QPushButton[segment=true]:checked {{background:{c["selected"]};border:1px solid {c["accent"]}}}
            QPushButton:focus:!pressed {{border:1px solid {c["active"]}}}
            QPushButton#applySettings {{background:{c["accent"]};border:1px solid {c["accent"]};color:{c["onAccent"]};font-weight:600}}
            QPushButton#applySettings:pressed {{background:{c["active"]}}}
            QPushButton:disabled,QComboBox:disabled,QDoubleSpinBox:disabled {{color:{c["muted"]}}}
            QLineEdit,QComboBox,QDoubleSpinBox,QSpinBox {{background:{c["field"]};border:1px solid {outline};border-radius:4px;padding:0 10px}}
            QSpinBox,QDoubleSpinBox {{padding-left:10px}}
            QSpinBox::up-button,QSpinBox::down-button {{width:28px;background:transparent;border:0}}
            QSpinBox::up-arrow,QSpinBox::down-arrow {{image:none}}
            QComboBox {{padding-right:28px}}
            QComboBox QLineEdit,QAbstractSpinBox QLineEdit {{border:none;padding:0;background:transparent}}
            QLineEdit:focus,QComboBox:focus,QDoubleSpinBox:focus,QSpinBox:focus {{border:1px solid {c["active"]}}}
            QComboBox::drop-down {{border:none;width:27px}}
            QComboBox::down-arrow {{image:none;width:0;height:0}}
            QComboBox QAbstractItemView {{background:{c["panel"]};border:1px solid {c["line"]};outline:none;selection-background-color:{c["selected"]}}}
            QComboBox QAbstractItemView::item {{min-height:30px;padding:0 5px}}
            QWidget#colorPicker {{background:transparent}}
        """)
        self.title.setText(self.t("设置", "Settings"))
        self.setWindowTitle(self.title.text())
        self.close_button.setIcon(icon("x", c["text"], 24))
        self.close_button.setIconSize(QSize(24, 24))
        self.close_button.setAccessibleName(self.t("关闭", "Close"))
        self.cancel_button.setText(self.t("取消", "Cancel"))
        self.apply_button.setText(self.t("应用", "Apply"))
        self.restore_button.setText(self.t("恢复默认", "Restore Defaults"))
        self.restore_button.setFixedWidth(self.t(120, 168))
        for key, (symbol, zh, en) in CATEGORIES.items():
            button = self.tabs[key]
            button.setText("   " + self.t(zh, en))
            button.setAccessibleName(button.text().strip())
            button.setIcon(icon(symbol, c["text"], 22))

    def select(self, category):
        if category not in CATEGORIES:
            category = "appearance"
        scroll_y = self.scroll.verticalScrollBar().value()
        previous = self.scroll.takeWidget()
        if previous:
            self._scrolls[self.category] = scroll_y
            previous.hide()
            previous.setParent(None)
            previous.deleteLater()
        self.category = category
        self.tabs[category].setChecked(True)
        self.restore_button.setEnabled(category != "about")
        page, self.form = panel(margins=(30, 0, 27, 0), name="prefsPage")
        self.form.setAlignment(Qt.AlignTop)
        self.form.setSizeConstraint(QVBoxLayout.SetMinimumSize)
        getattr(self, "_" + category)()
        if self._short:
            left, top, right, bottom = self.form.getContentsMargins()
            self.form.setContentsMargins(left, min(top, 10), right, bottom)
            for i in range(self.form.count()):
                spacer = self.form.itemAt(i).spacerItem()
                if spacer:
                    spacer.changeSize(0, min(8, spacer.sizeHint().height()))
        self.form.addStretch(1)
        self.scroll.setWidget(page)
        self.scroll.verticalScrollBar().setValue(self._scrolls.get(category, 0))

    def button(self, label, callback, width=None, height=34, name=""):
        button = QPushButton(label)
        button.setObjectName(name)
        button.setAutoDefault(False)
        button.setFixedHeight(height)
        if width:
            button.setFixedWidth(width)
        button.setCursor(Qt.PointingHandCursor)
        button.clicked.connect(lambda _checked=False: callback())
        return button

    def rule(self, layout=None):
        widget = QWidget()
        widget.setObjectName("prefsRule")
        widget.setFixedHeight(1)
        (layout or self.form).addWidget(widget)

    def row(self, label, control, *, height=51, column=166, rule=True):
        wrapper, h = panel(horizontal=True)
        if self._short:
            height -= 5
        wrapper.setFixedHeight(height - int(rule))
        caption = line(label)
        caption.setFixedWidth(column)
        caption.setBuddy(control)
        h.addWidget(caption)
        h.addWidget(control)
        if control.maximumWidth() < 10000:
            h.addStretch(1)
        control.setAccessibleName(label)
        self.form.addWidget(wrapper)
        if rule:
            self.rule()
        return control

    def group(self, text, height=50):
        title = line(text)
        title.setObjectName("prefsGroup")
        title.setFixedHeight(height - 1)
        self.form.addWidget(title)
        self.rule()

    def combo(self, key, options, *, store=None, width=242, height=31):
        target = self.draft if store is None else store
        cb = Combo(self.colors)
        cb.setObjectName(key)
        cb.setFixedHeight(height)
        if width:
            cb.setFixedWidth(width)
        for value, label in options:
            cb.addItem(label, value)
        cb.setCurrentIndex(max(0, cb.findData(target.get(key))))

        def update():
            target[key] = cb.currentData()
            if key in GROUP_KEYS["appearance"]:
                self._appearance_changed(key)

        cb.currentIndexChanged.connect(update)
        return cb

    def toggle(self, key, store=None):
        target = self.draft if store is None else store
        button = Toggle(target[key], self.colors)
        button.setObjectName(key)

        def update(value):
            target[key] = value
            if key in GROUP_KEYS["appearance"]:
                self._appearance_changed(key)

        button.toggled.connect(update)
        return button

    def segments(self, key, items, width=242, height=31):
        wrapper, h = panel(horizontal=True)
        wrapper.setFixedSize(width, height)
        for value, label in items:
            button = self.button(
                label, lambda v=value: self._choose(key, v), None, height, key + "_" + value
            )
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setChecked(value == self.draft[key])
            button.setProperty("segment", True)
            h.addWidget(button, 1)
        return wrapper

    def _choose(self, key, value):
        if key == "provider":
            self._switch_service(value)
        elif value != self.draft[key]:
            self.draft[key] = value
            self._appearance_changed(key)

    def _general(self):
        t = self.t
        self.form.addSpacing(9)

        def add(label, widget, height=55):
            return self.row(label, widget, height=height, column=t(166, 194))

        add(
            t("启动时", "On startup"),
            self.combo(
                "startup",
                [
                    ("recent", t("打开最近项目", "Open recent project")),
                    ("new", t("新建项目", "New project")),
                ],
                width=260,
                height=34,
            ),
            60,
        )
        group, h = panel(horizontal=True, gap=14)
        path = QLineEdit(self.draft["project_dir"])
        path.setObjectName("project_dir")
        path.setFixedHeight(34)
        path.setMinimumWidth(80)
        path.textChanged.connect(lambda text: self.draft.update(project_dir=text.strip()))

        def browse():
            directory = QFileDialog.getExistingDirectory(
                self, t("默认项目目录", "Project folder"), str(_folder(path.text()) or Path.home())
            )
            if directory:
                path.setText(directory)

        h.addWidget(path, 1)
        h.addWidget(self.button(t("浏览…", "Browse…"), browse, 98, 34, "browse"))
        add(t("默认项目目录", "Project folder"), group, 60)
        toggle = add(t("自动保存", "Auto-save"), self.toggle("autosave"))
        minutes = add(
            t("保存间隔", "Save every"),
            self.combo(
                "save_minutes",
                [(i, f"{i} " + t("分钟", "min")) for i in (1, 2, 5, 10, 15, 30, 60)],
                width=260,
                height=34,
            ),
        )
        minutes.setEnabled(toggle.isChecked())
        toggle.toggled.connect(minutes.setEnabled)
        backups = BackupCount()
        backups.setObjectName("backups")
        backups.setRange(0, 1000)
        backups.setValue(self.draft["backups"])
        backups.setSuffix(t(" 份", " copies"))
        backups.setFixedSize(184, 34)
        backups.valueChanged.connect(lambda n: self.draft.update(backups=n))
        add(t("保留备份", "Keep backups"), backups)
        for key, zh, en in (
            ("restore_layout", "恢复上次布局", "Restore last layout"),
            ("confirm_exit", "退出时确认", "Confirm on exit"),
            ("background_training", "后台训练", "Background training"),
        ):
            add(t(zh, en), self.toggle(key))

    def _appearance(self):
        t = self.t
        title = line(t("主题", "Theme"))
        title.setFixedHeight(46 if self._short else 49)
        self.form.addWidget(title)
        tiles, h = panel(horizontal=True, gap=24, margins=(4, 0, 0, 0))
        if self._thumb is None:
            self._thumb = thumbnail(self.host)
        self.tiles = {}
        for mode, text in (
            ("system", t("跟随系统", "System")),
            ("light", t("亮色", "Light")),
            ("dark", t("暗色", "Dark")),
        ):
            card = ThemeTile(mode, text, self._thumb, self.colors, compact=self._short)
            card.setChecked(mode == self.draft["theme"])
            card.setAutoExclusive(True)
            card.clicked.connect(lambda checked=False, m=mode: self._choose("theme", m))
            h.addWidget(card, 1)
            self.tiles[mode] = card
        self.form.addWidget(tiles)
        self.form.addSpacing(15)
        self.rule()
        choices, h = panel(horizontal=True)
        self.swatches = []
        for color in SWATCHES:
            circle = Swatch(color)
            circle.setChecked(color == self.draft["accent"].upper())
            circle.clicked.connect(lambda checked=False, v=color: self._set_color(v))
            self.swatches.append(circle)
            h.addWidget(circle)
            h.addStretch(1)
        h.addSpacing(8)
        bar = QWidget()
        bar.setObjectName("prefsRule")
        bar.setFixedSize(1, 25)
        h.addWidget(bar)
        h.addSpacing(19)
        self.hex = ColorField(self.draft["accent"])
        self.hex.setAccessibleName(t("自定义强调色", "Custom accent"))
        self.hex.setObjectName("hex")
        self.hex.setFixedHeight(32)
        self.hex.setFixedWidth(144 if self.width() >= 870 else 119)
        self.hex.requested.connect(self.open_picker)
        self.hex.textEdited.connect(self._edit_hex)
        self.hex.returnPressed.connect(self._commit_hex)
        self.hex.editingFinished.connect(self._commit_hex)
        self.hex_error = line()
        self.hex_error.setObjectName("prefsError")
        self.hex_error.hide()
        v = QVBoxLayout()
        v.setSpacing(2)
        v.addWidget(self.hex)
        v.addWidget(self.hex_error)
        h.addLayout(v, 4)
        h.addSpacing(13)
        self.row(t("强调色", "Accent color"), choices, height=65, column=162)
        self.row(
            t("界面语言", "Language"),
            self.combo("lang", [("zh", "简体中文"), ("en", "English")]),
            height=52,
        )
        self.row(
            t("界面缩放", "Interface scale"),
            self.combo("scale", [(v, f"{v}%") for v in (80, 90, 100, 110, 120, 125, 150)]),
        )
        self.density_group = self.row(
            t("布局密度", "Layout density"),
            self.segments(
                "density",
                [
                    ("compact", t("紧凑", "Compact")),
                    ("normal", t("标准", "Standard")),
                    ("loose", t("宽松", "Loose")),
                ],
                width=t(242, 291),
            ),
        )
        self.row(t("显示工具提示", "Show tooltips"), self.toggle("tips"), rule=False)

    def _edit_hex(self, value):
        valid = HEX.fullmatch(value)
        self.hex_error.setVisible(not valid)
        self.hex_error.setText(self.t("请输入 #RRGGBB", "Use #RRGGBB"))
        if valid:
            self._set_color("#" + valid[1].upper(), write=False)

    def _commit_hex(self):
        if HEX.fullmatch(self.hex.text()):
            self.hex.setText(self.draft["accent"])

    def open_picker(self):
        if self._picker:
            if self._picker.isVisible():
                return
            self._picker.deleteLater()
        picker = self._picker = ColorPicker(self, self.draft["accent"], compact=self._short)
        picker.preview.connect(self._set_color)
        origin = self.hex.mapToGlobal(
            QPoint(self.hex.width() - picker.width() + 52, self.hex.height() + 9)
        )
        # The popup belongs to the workbench, even when the desktop spans multiple screens.
        bounds = QRect(self.host.mapToGlobal(QPoint()), self.host.size()).adjusted(6, 0, -6, 0)
        density_end = self.density_group.mapToGlobal(self.density_group.rect().topRight()).x()
        origin.setX(max(origin.x(), density_end + 7))
        bottom = min(bounds.bottom() + 1, self.apply_button.mapToGlobal(QPoint()).y() - 10)
        if origin.y() + picker.height() > bottom or origin.x() + picker.width() > bounds.right() + 1:
            above = self.hex.mapToGlobal(QPoint()).y() - picker.height() - 5
            origin.setY(max(bounds.top(), above))
        origin.setX(min(bounds.right() + 1 - picker.width(), max(bounds.left(), origin.x())))
        picker.move(origin)
        picker.show()
        self._highlight_color()
        picker.field.setFocus()
        picker.field.selectAll()

    def _highlight_color(self):
        editing = self._picker and self._picker.isVisible()
        self.hex.setStyleSheet(f"border:1px solid {self.colors['active']}" if editing else "")

    def _set_color(self, value, write=True):
        self.draft["accent"] = value.upper()
        if write:
            self.hex.setText(value.upper())
            self.hex_error.hide()
        self._style()
        self._highlight_color()
        for circle in self.swatches:
            circle.setChecked(value.upper() == circle.color)
        for widget in [*self.tiles.values(), *self.findChildren(Toggle)]:
            widget.colors = self.colors
            widget.update()
        self._timer.start(85)

    def _appearance_changed(self, key):
        if key in ("theme", "lang"):
            self._style()
            self.select("appearance")
        self._preview()

    def _preview(self):
        self._timer.stop()
        preview = deepcopy(self.original)
        for key in GROUP_KEYS["appearance"]:
            preview[key] = self.draft[key]
        self.host.preview(preview)
        self._previewed = True

    def _number(self, key, low, high, step, suffix, *, nested=True):
        target = self.draft["simulation"] if nested else self.draft
        spin = _Number()
        spin.setObjectName(key)
        spin.setLocale(QLocale.c())
        spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        spin.setDecimals(6 if key == "timestep" else (0 if key == "frequency" else 3))
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setValue(target[key])
        spin.setSuffix(" " + suffix)
        spin.setFixedSize(233, 31)
        spin.valueChanged.connect(lambda v: target.update({key: int(v) if key == "frequency" else v}))
        return spin

    def _simulation(self):
        t = self.t
        self.group(t("物理参数", "Physics"))

        def add(label, widget):
            return self.row(label, widget, height=46, column=t(184, 216))

        engine = self.combo("engine", [("mujoco", "MuJoCo")], width=233)
        hint = t(
            "仅对新建的 Panda 抓放运行生效。Go2 等独立机器人沿用模型参数。",
            "Applies to new Panda pick-and-place runs. Standalone robots such as Go2 use their own model settings.",
        )
        for caption, control in (
            (t("物理引擎", "Physics engine"), engine),
            (t("仿真步长", "Time step"), self._number("timestep", 0.0001, 0.01, 0.0001, "s")),
            (t("控制频率", "Control rate"), self._number("frequency", 1, 500, 1, "Hz")),
            (t("重力 Z", "Gravity Z"), self._number("gravity", -100, 100, 0.01, "m/s²")),
        ):
            control.setToolTip(hint)
            add(caption, control)
        self.form.addSpacing(13)
        self.group(t("运行与调试", "Run and debug"))
        add(
            t("实时倍率", "Playback speed"),
            self.combo(
                "speed",
                [(s, ("1.0" if s == 1 else f"{s:g}") + "×") for s in (0.25, 0.5, 1.0, 1.5, 2.0, 4.0)],
                width=233,
            ),
        )
        enable = add(t("定期创建保存点", "Periodic checkpoints"), self.toggle("checkpoints"))
        interval = add(
            t("保存间隔", "Save every"), self._number("interval", 0.002, 3600, 0.1, "s", nested=False)
        )
        checkpoint_hint = t(
            "适用于新建的抓放调试和示范。独立评测与独立机器人运行使用各自的保存间隔。",
            "For new pick-and-place debug runs and demonstrations. Evaluations and standalone robots use their own intervals.",
        )
        enable.setToolTip(checkpoint_hint)
        interval.setToolTip(checkpoint_hint)
        interval.setEnabled(enable.isChecked())
        enable.toggled.connect(interval.setEnabled)
        add(t("碰撞可视化", "Show collisions"), self.toggle("collisions"))

    def _rendering(self):
        from ..graphics import current

        t = self.t
        self.group(t("视口", "Viewport"), height=36)
        column = t(166, 194)
        context = current()
        info, details = panel(gap=0)
        info.setObjectName("device")
        if context["available"]:
            renderer = context["renderer"]
            driver = f"{context['vendor']} · OpenGL {context['version']}"
            sampling = t(
                f"当前请求 {context['requested_msaa']}× · 实际 {context['msaa']}× MSAA",
                f"Active request {context['requested_msaa']}× · actual {context['msaa']}× MSAA",
            )
            if context["software"]:
                renderer += t(" · 软件渲染", " · Software rendering")
            info.setToolTip(f"{driver}\n{context['backend'].upper()} · {sampling}")
        else:
            renderer = t("尚未创建视口", "No active viewport")
            driver = t("OpenGL 设备由系统选择", "OpenGL device selected by the system")
            sampling = t("当前实际采样 —", "Active samples —")
        for text, name, small in (
            (renderer, "renderDevice", False),
            (driver, "renderDriver", True),
            (sampling, "renderSamples", True),
        ):
            details.addWidget(_DeviceLabel(text, name, small=small))
        self.row(t("显示设备", "Display device"), info, height=68, column=column)
        for key, label, items in (
            (
                "quality",
                t("视口画质", "Quality"),
                [("low", t("低", "Low")), ("medium", t("中", "Medium")), ("high", t("高", "High"))],
            ),
            (
                "resolution",
                t("分辨率缩放", "Resolution scale"),
                [(v, f"{v}%") for v in (50, 75, 100, 125, 150, 200)],
            ),
            (
                "msaa",
                t("抗锯齿", "Anti-aliasing"),
                [(0, t("关闭", "Off"))] + [(v, f"{v}× MSAA") for v in (2, 4, 8)],
            ),
        ):
            field = self.combo(key, items)
            self.row(label, field, height=44, column=column)
        explanation, row = panel(horizontal=True, gap=5)
        explanation.setFixedHeight(26)
        note = _DeviceLabel(
            t("训练设备在训练对话框中单独选择", "Training device is chosen in the training dialog"),
            "renderTrainingNote",
            small=True,
        )
        row.addWidget(note, 1)
        if cuda_env.supported():
            from .cuda_setup import configure, watch_device

            refresh = watch_device(note, t)

            def setup():
                if configure(self, t):
                    refresh()

            row.addWidget(
                self.button(t("配置 CUDA…", "Set up CUDA…"), setup, t(118, 142), 24, "cuda-setup")
            )
        row.addWidget(
            self.button(
                t("设备说明", "Device help"),
                self._render_device_help,
                t(76, 104),
                24,
                "renderDeviceHelp",
            )
        )
        self.form.addWidget(explanation)
        self.group(t("显示选项", "Display"), height=36)
        for key, zh, en in (
            ("vsync", "垂直同步", "Vertical sync"),
            ("shadows", "阴影", "Shadows"),
            ("ao", "环境光遮蔽", "Ambient occlusion"),
            ("grid", "显示网格", "Show grid"),
        ):
            self.row(t(zh, en), self.toggle(key), height=42, column=column)

    def _render_device_help(self):
        detail = self.t(
            "显示设备由系统在创建 OpenGL 上下文时选择。训练设备在训练对话框中单独配置；选择 CUDA 训练不会切换已经创建的视口。",
            "The system selects the display device when creating the OpenGL context. Choose the training device separately in the training dialog. Selecting CUDA for training does not switch an existing viewport.",
        )
        if platform.system() == "Windows":
            detail += self.t(
                "\n\nWindows：设置 → 系统 → 显示 → 图形，为当前 VirtLab.exe 或源码使用的 python.exe 选择图形偏好。源码、轻量版与 CUDA 版的可执行文件需要分别设置。完全退出后重新启动，再回到此页核对实际渲染器。系统偏好是否生效，以这里的实际设备为准。",
                "\n\nWindows: Settings → System → Display → Graphics. Set the graphics preference for the current VirtLab.exe or the python.exe used for source runs. Configure source, lightweight and CUDA executables separately. Fully exit and restart the application, then check the actual renderer here. The measured device confirms whether the system preference took effect.",
            )
        detail += self.t(
            "\n\n关闭阴影可减少显示负载；此项不会更改标定相机、观测或正式评测。",
            "\n\nDisabling shadows reduces display work. Calibrated cameras, observations and formal evaluation retain their own settings.",
        )
        QMessageBox.information(self, self.t("显示与训练设备", "Display and training devices"), detail)

    def _about(self):
        t = self.t
        brand, h = panel(horizontal=True, gap=20, margins=(6, 0, 0, 0))
        brand.setFixedHeight(121)
        logo = QLabel()
        logo.setPixmap(icon("brand", "#F78721", 78).pixmap(QSize(78, 78)))
        h.addWidget(logo)
        names, v = panel()
        v.setAlignment(Qt.AlignVCenter)
        title = line("VirtLab")
        title.setObjectName("prefsBrand")
        v.addWidget(title)
        v.addWidget(line(t("具身智能仿真平台", "Embodied AI simulation platform")))
        h.addWidget(names, 1)
        self.form.addWidget(brand)
        self.rule()
        self.form.addSpacing(10)
        self.row(
            t("版本", "Version"), line(t("开发预览", "Developer Preview")), height=40, rule=False
        ).setToolTip(__version__)
        self.row(t("运行模式", "Run mode"), line(t("本地", "Local")), height=40, rule=False)
        self.row(t("物理引擎", "Physics engine"), line("MuJoCo"), height=40, rule=False)
        self.form.addSpacing(15)
        self.rule()
        for key, label in (
            ("license", t("开源许可", "Open-source licenses")),
            ("docs", t("帮助文档", "Documentation")),
        ):
            link = self.button("    " + label, lambda k=key: self.host.help(k), None, 50, key)
            link.setProperty("flatrow", True)
            link.setIcon(icon("file-text", self.colors["text"], 22))
            link.setIconSize(QSize(22, 22))
            h = QHBoxLayout(link)
            h.addStretch()
            arrow = QLabel()
            arrow.setPixmap(icon("chevron-right", self.colors["text"], 20).pixmap(QSize(20, 20)))
            h.addWidget(arrow)
            self.form.addWidget(link)
            self.rule()
        self.form.addSpacing(26)

        def copy():
            data = [
                f"VirtLab {__version__}",
                f"MuJoCo {mujoco.mj_versionString()}",
                f"Qt {qVersion()}",
                f"Python {platform.python_version()}",
                f"{platform.system()} {platform.release()} {platform.machine()}",
            ]
            QApplication.clipboard().setText("\n".join(data))
            copy_button.setText(t("已复制", "Copied"))

        copy_button = self.button(
            t("复制环境信息", "Copy environment"), copy, t(166, 196), 37, "copyEnvironment"
        )
        self.form.addWidget(copy_button)

    def reset_page(self):
        values = defaults()
        if self.category == "agent":
            self._key = ""
            self._services.clear()
            self._models = []
            self._set_probe_status()
        if self.category == "plugins":
            for k in self.draft["extensions"]:
                values["plugins"][k] = {
                    "enabled": False,
                    "files": "none",
                    "network": False,
                    "process": False,
                }
        for k in GROUP_KEYS[self.category]:
            self.draft[k] = values[k]
        self._style()
        self.select(self.category)
        if self.category == "appearance":
            self._preview()

    def cancel(self):
        self._timer.stop()
        if self._previewed:
            self.host.preview(deepcopy(self.original))
        super().reject()

    def reject(self):
        if self._picker and self._picker.isVisible():
            self._picker.reject()
            return
        if (self.draft != self.original or self._key != self.host.api_key) and (
            QMessageBox.question(
                self,
                self.windowTitle(),
                self.t("放弃尚未应用的设置？", "Discard unapplied settings?"),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            != QMessageBox.Yes
        ):
            return
        self.cancel()

    def accept(self):
        self._timer.stop()
        t = self.t
        if self.category == "appearance" and not HEX.fullmatch(self.hex.text()):
            self.hex.setFocus()
            return
        if _folder(self.draft["project_dir"]) is None:
            self.select("general")
            QMessageBox.warning(
                self,
                self.windowTitle(),
                t(
                    "请选择完整的项目目录，路径中不能包含普通文件。",
                    "Choose an absolute project folder. No part of its path can be a regular file.",
                ),
            )
            return
        sim = self.draft["simulation"]
        if sim["timestep"] * sim["frequency"] > 1:
            self.select("simulation")
            QMessageBox.warning(
                self,
                self.windowTitle(),
                t(
                    "仿真步长不能大于控制周期",
                    "The time step cannot exceed the control period.",
                ),
            )
            return
        if not self._valid_service():
            return
        if (
            sim != self.original["simulation"]
            and QMessageBox.question(
                self,
                self.windowTitle(),
                t(
                    "将物理参数应用于新建的 Panda 抓放运行？已有记录和独立机器人模型保持不变。",
                    "Apply physics settings to new Panda pick-and-place runs? Existing runs and standalone models keep their settings.",
                ),
            )
            != QMessageBox.Yes
        ):
            return
        previous = self.host.api_key
        self.host.api_key = self._key
        try:
            self.host.apply(deepcopy(self.draft))
        except (ValueError, OSError, RuntimeError) as exc:
            self.host.api_key = previous
            QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        super().accept()
