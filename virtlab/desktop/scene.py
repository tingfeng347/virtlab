"""Scene and debug docks. Object identifiers never depend on translated display text."""

from __future__ import annotations

import math
from functools import partial
from pathlib import Path

import mujoco as mj
import numpy as np
from PySide6.QtCore import QEvent, QLocale, QObject, QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtGui import QDoubleValidator, QFontMetrics, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStyle,
    QStyleOptionFrame,
    QToolButton,
)

from .common import icon, line, menu_arrow, panel, tool
from .timeline import bottom

ORDER = ("table", "cube", "spare", "bin", "camera")
GLYPHS = {
    "table": "table-2",
    "bin": "tray",
    "camera": "camera",
    "panda": "arm",
    "robot": "arm",
    "base": "base",
    "arm": "arm",
    "gripper": "gripper",
    "project": "box",
}


class _DockScroll(QScrollArea):
    """Restore only once the dock has a real viewport, including behind Agent."""

    def __init__(self, ui, key):
        super().__init__()
        self.ui = ui
        self.key = key
        self.restoring = False
        self.verticalScrollBar().valueChanged.connect(self._remember)

    def showEvent(self, event):
        self.restoring = True
        super().showEvent(event)
        QTimer.singleShot(0, self, self._restore)

    def _restore(self):
        if self.isVisible():
            self.verticalScrollBar().setValue(self.ui.get(self.key, 0))
            self.restoring = False

    def _remember(self, value):
        if self.isVisible() and not self.restoring:
            self.ui[self.key] = value


def scroll(content, *, ui=None, key=None):
    box = _DockScroll(ui, key) if ui is not None else QScrollArea()
    box.setWidgetResizable(True)
    box.setFrameShape(QScrollArea.NoFrame)
    box.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    box.setWidget(content)
    return box


def title(text, gap=3):
    bar, row = panel(horizontal=True, name="header", gap=gap, margins=(12, 0, 6, 0))
    bar.setFixedHeight(37)
    row.addWidget(line(text, bold=True, size=17))
    row.addStretch()
    return bar, row


def button_icon(name, color, size):
    label = QLabel()
    label.setPixmap(icon(name, color, size).pixmap(QSize(size, size)))
    label.setFixedSize(size + 1, size + 1)
    return label


def _folder_button(host, label, action, *, library=False):
    """Keep the disclosure marker within the existing full-row click target."""
    button = tool(
        "folder", action, text=" " + label, w=0, h=30 if library else 31, size=18 if library else 19
    )
    inset = 1 if library else 17
    button.setStyleSheet(f"QToolButton{{text-align:left;padding-left:{inset + 18}px}}")
    marker = button_icon("play-solid", host.colors["muted"], 11)
    marker.setAttribute(Qt.WA_TransparentForMouseEvents)
    marker.setParent(button)
    marker.move(inset, (button.height() - marker.height()) // 2)
    return button


class _ElideName(QObject):
    """Keep a full, searchable name without displacing neighboring controls."""

    def __init__(self, widget, name):
        super().__init__(widget)
        widget.setAccessibleName(name)
        widget.setToolTip(name)
        widget.setSizePolicy(QSizePolicy.Ignored, widget.sizePolicy().verticalPolicy())
        widget.installEventFilter(self)

    def eventFilter(self, widget, event):
        if event.type() in (QEvent.Resize, QEvent.FontChange):
            text = widget.accessibleName()
            width = widget.contentsRect().width()
            button = isinstance(widget, QToolButton)
            if button:
                width -= widget.iconSize().width() + 8
                text = " " + text
            display = widget.fontMetrics().elidedText(text, Qt.ElideMiddle, max(0, width))
            widget.setText(display.replace("&", "&&") if button else display)
        return False


class _CameraSelector(QComboBox):
    """Reserve the channel suffix when the project uses a long camera name."""

    def resizeEvent(self, event):
        super().resizeEvent(event)
        for index in range(self.count()):
            name, separator, channel = self.itemData(index, Qt.ToolTipRole).rpartition("  ·  ")
            suffix = separator + channel
            room = self.width() - 48 - self.fontMetrics().horizontalAdvance(suffix)
            self.setItemText(
                index, self.fontMetrics().elidedText(name, Qt.ElideMiddle, max(0, room)) + suffix
            )


class _Number(QLineEdit):
    """Fit the sign and unit in a fixed-height numeric cell at every UI scale."""

    def __init__(self, text):
        super().__init__(text)
        self.original = text
        self.max_size = min(20, self.font().pixelSize())
        self.textChanged.connect(self._fit)

    def focusOutEvent(self, event):
        # Qt skips editingFinished for intermediate input such as "" or "-".
        if self.isModified() and not self.hasAcceptableInput():
            self.setText(self.original)
        super().focusOutEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def _fit(self):
        option = QStyleOptionFrame()
        self.initStyleOption(option)
        width = self.style().subElementRect(QStyle.SE_LineEditContents, option, self).width() - 4
        font = self.font()
        font.setPixelSize(self.max_size)
        while font.pixelSize() > 10 and QFontMetrics(font).horizontalAdvance(self.text()) > width:
            font.setPixelSize(font.pixelSize() - 1)
        if font.pixelSize() != self.font().pixelSize():
            self.setFont(font)


class _FocusedWheel:
    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _JointSpin(_FocusedWheel, QDoubleSpinBox):
    pass


class _MaterialSlider(_FocusedWheel, QSlider):
    pass


def names(host):
    t = host.t
    if host.other_robot:
        return {
            "project": host.project.name,
            "robot": host.robot["name"],
            **{j["name"]: j["name"] for j in host.robot["joints"]},
        }
    return {
        "project": host.project.name,
        "panda": "Panda",
        "base": t("基座", "Base"),
        "arm": t("机械臂", "Arm"),
        "gripper": t("夹爪", "Gripper"),
        **{k: host.scene[k]["name"] for k in ORDER if k in host.scene},
        **{k: v["name"] for k, v in host.scene.items() if k not in ORDER and k != "panda"},
    }


class ObjectTree:
    def __init__(self, host):
        self.host = host
        self.mode = host.mode
        self.ui = host.ui
        self.robot_key = "robot" if host.other_robot else "panda"
        self.rows = {}
        self.widget, column_layout = panel(name="dock")
        t = host.t
        bar, row = title(t("场景树", "Scene Tree"))
        self.search = QLineEdit()
        self.search.setPlaceholderText(t("搜索对象", "Find object"))
        self.search.setClearButtonEnabled(True)
        self.search.hide()
        self.search.textChanged.connect(self.show_matching)
        row.addWidget(tool("search", self.open_search, tip=t("搜索", "Find")))
        row.addWidget(tool("plus", host.asset_menu, tip=t("添加", "Add")))
        column_layout.addWidget(bar)
        column_layout.addWidget(self.search)
        body, tree = panel(margins=(1, 5, 1, 4))
        self.entries = names(host)
        for key, label in self.entries.items():
            child = key in ("arm", "base", "gripper") or (
                host.other_robot and key not in ("project", "robot")
            )
            pad = 0 if key == "project" else 20 if not child else 40
            item, x = panel(horizontal=True, gap=0, margins=(pad, 0, 4, 0), name="treeRow")
            item.setFixedHeight(host.row)
            collapse = key in ("project", "panda", "robot")
            if collapse:
                arrow = tool(
                    "chevron-right" if key in self.collapsed() else "chevron-down",
                    partial(self.fold, key),
                    w=23,
                    size=16,
                )
                x.addWidget(arrow)
            else:
                x.addSpacing(23)
            label_button = tool(
                GLYPHS.get(key, "box" if not child else "axis-3d"),
                partial(host.select, key),
                text=" " + label,
                tip=label,
                w=0,
                h=host.row,
                size=19,
            )
            label_button.setStyleSheet("text-align:left;padding-left:1px;background:transparent")
            _ElideName(label_button, label)
            x.addWidget(label_button, 1)
            eye = tool(
                "eye-off" if key in host.ui["hidden"] else "eye",
                partial(self.hide, key),
                w=29,
                h=28,
                size=18,
                tip=t("切换可见性", "Toggle visibility"),
            )
            x.addWidget(eye)
            tree.addWidget(item)
            self.rows[key] = item, label_button, eye, child
        tree.addStretch()
        self.scroller = scroll(body, ui=self.ui, key=self.mode + "_scroll")
        column_layout.addWidget(self.scroller, 1)
        self.show_matching()
        self.update()
        if host.mode in ("scene", "debug"):
            self.resources, r = panel(name="dock")
            h, hl = title(t("资源", "Assets"))
            self.arrow = tool("chevron-down", self.fold_resources)
            hl.addWidget(self.arrow)
            r.addWidget(h)
            self.categories, items = panel()
            for label, fn in [
                (t("机器人", "Robots"), host.import_dialog),
                (t("场景", "Scenes"), lambda: host.switch("scene")),
                (t("策略", "Policies"), host.skills_menu),
            ]:
                items.addWidget(_folder_button(host, label, fn))
            r.addWidget(self.categories)
            r.addStretch()
            column_layout.addSpacing(4)
            column_layout.addWidget(self.resources)
            self.size_resources(host.height() - 340)

    def assets_folded(self):
        state = self.ui.get("assets_fold", {})
        # Older layouts stored a single preference shared by both workspaces.
        if isinstance(state, bool):
            return state
        return state.get(self.mode, self.host.height() < 760)

    def fold_resources(self):
        state = self.ui.setdefault("assets_fold", {})
        if isinstance(state, bool):
            state = self.ui["assets_fold"] = dict.fromkeys(("scene", "debug"), state)
        state[self.mode] = not self.assets_folded()
        self.size_resources(self.widget.height())

    def size_resources(self, height):
        small = self.assets_folded()
        self.categories.setVisible(not small)
        self.resources.setFixedHeight(37 if small else min(176, max(134, height - 505)))
        self.arrow.setIcon(icon("chevron-right" if small else "chevron-down", self.host.colors["text"]))

    def collapsed(self):
        return self.ui.setdefault(self.mode + "_fold", [])

    def fold(self, key):
        groups = self.collapsed()
        groups.remove(key) if key in groups else groups.append(key)
        self.rows[key][0].layout().itemAt(0).widget().setIcon(
            icon("chevron-right" if key in groups else "chevron-down")
        )
        self.show_matching()

    def open_search(self):
        self.search.setVisible(not self.search.isVisible())
        if self.search.isVisible():
            self.search.setFocus()
        else:
            self.search.clear()

    def show_matching(self, *_):
        text = self.search.text().strip().lower()
        collapsed = self.collapsed()
        for key, (row, _, _, child) in self.rows.items():
            show = key == "project" or (
                "project" not in collapsed and (not child or self.robot_key not in collapsed)
            )
            row.setVisible(text in self.entries[key].lower() if text else show)

    def hide(self, key):
        hidden = self.host.ui["hidden"]
        keys = list(self.rows) if key == "project" else [key]
        if key in hidden:
            self.host.ui["hidden"] = [k for k in hidden if k not in keys]
        else:
            hidden.extend(k for k in keys if k not in hidden)
        for k in keys:
            self.rows[k][2].setIcon(icon("eye-off" if k in self.host.ui["hidden"] else "eye"))
        self.host.page.draw()

    def update(self):
        for k, (item, btn, eye, child) in self.rows.items():
            selected = k == self.host.selection
            c = self.host.colors
            item.setStyleSheet(
                "QWidget#treeRow{background:" + (c["selected"] if selected else "transparent") + "}"
            )
            btn.setIcon(
                icon(
                    GLYPHS.get(k, "box" if not child else "axis-3d"),
                    c["accent"] if selected else c["text"],
                    19,
                )
            )


def _xyz_degrees(quat):
    """Invert the scene's intrinsic xyz Euler convention for recorded free joints."""
    r = np.empty(9)
    mj.mju_quat2Mat(r, np.asarray(quat, dtype=float))
    cos_y = math.hypot(r[0], r[1])
    y = math.atan2(r[2], cos_y)
    if cos_y > 1e-8:
        x, z = math.atan2(-r[5], r[8]), math.atan2(-r[1], r[0])
    else:
        # At ±90° only a combined X/Z angle is observable.
        x, z = 0, math.atan2(r[3], r[4])
    return np.degrees((x, y, z))


class _CameraPreview(QLabel):
    """Coalesce display previews independently of the sensor/control clock."""

    def __init__(self, inspector):
        super().__init__()
        self.inspector = inspector
        self._model = self._frame = self._channel = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._draw)

    def request(self):
        if self.isVisible() and not self.window().isMinimized() and not self._timer.isActive():
            self._timer.start(0)

    def showEvent(self, event):
        super().showEvent(event)
        self.request()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def _draw(self):
        inspector = self.inspector
        host = inspector.host
        # A page or selection may have been replaced before this callback.
        if (
            not self.isVisible()
            or self.window().isMinimized()
            or getattr(host.page, "inspector", None) is not inspector
        ):
            return
        model, frame, channel = host.world.model, host.frame, inspector.combo.currentData()
        if model is self._model and frame is self._frame and channel == self._channel:
            return
        try:
            image = host.media.render(model, frame, channel, 384, 276)
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            self.setText(host.t("相机预览不可用", "Camera preview unavailable"))
            self.setToolTip(str(exc))
            self._model = self._frame = self._channel = None
        else:
            self.setPixmap(image)
            self.setToolTip("")
            # Keep the objects themselves alive so identity cannot be recycled.
            self._model, self._frame, self._channel = model, frame, channel


class Inspector:
    def __init__(self, host):
        self.host = host
        self.widget, column_layout = panel(name="dock")
        t = host.t
        self.fields = {}
        self._joint_frame = None
        self.key = key = host.selection
        self.folded = host.ui.setdefault(f"{host.mode}_{key}_fold", [])
        self.camera = None
        bar, _ = title(t("属性", "Properties"))
        column_layout.addWidget(bar)
        content, self.layout = panel(margins=(10, 0, 10, 0))
        obj, r = panel(horizontal=True, gap=9, margins=(5, 0, 0, 0))
        obj.setFixedHeight(43)
        r.addWidget(button_icon(GLYPHS.get(key, "box"), host.colors["accent"], 23))
        name = names(host).get(key, key)
        label = line(name, bold=True, size=17)
        _ElideName(label, name)
        r.addWidget(label, 1)
        self.layout.addWidget(obj)
        self.object = host.scene.get(key)
        if (host.other_robot and key != "project") or key in ("arm", "gripper", "base", "panda"):
            self.joints()
        elif self.object:
            self.transforms()
            self.properties()
        else:
            revision = line(f"v{host.state['revision']} · {host.project.name}")
            _ElideName(revision, revision.text())
            self.layout.addWidget(revision)
        self.layout.addStretch()
        self.scroller = scroll(content, ui=host.ui, key=f"{host.mode}_{key}_scroll")
        column_layout.addWidget(self.scroller, 1)
        if host.mode == "debug" and not host.other_robot:
            self.camera = _CameraPreview(self)
            self.camera.setAlignment(Qt.AlignCenter)
            self.camera.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
            self.camera.setScaledContents(True)
            self.camera.setMinimumHeight(85)
            self.camera.setMaximumHeight(252 if host.height() >= 850 else 138)
            self.combo = _CameraSelector()
            self.combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            for k, label in (
                ("rgb", "RGB"),
                ("depth", t("深度", "Depth")),
                ("segmentation", t("分割", "Segmentation")),
                ("wrist", t("腕部", "Wrist")),
                ("overhead", t("俯视", "Overhead")),
            ):
                full = host.scene["camera"]["name"] + "  ·  " + label
                self.combo.addItem(full, k)
                self.combo.setItemData(self.combo.count() - 1, full, Qt.ToolTipRole)
            self.combo.setCurrentIndex(max(0, self.combo.findData(host.ui.get("channel", "rgb"))))
            self.combo.setToolTip(self.combo.currentData(Qt.ToolTipRole))
            self.combo.currentIndexChanged.connect(self.change_camera)
            self.combo.setFixedHeight(35)
            self.combo.setStyleSheet("QComboBox{border-radius:0;padding-left:10px}")
            column_layout.addWidget(self.combo)
            column_layout.addWidget(self.camera, 1)

    def change_camera(self, *_):
        self.host.ui["channel"] = self.combo.currentData()
        self.combo.setToolTip(self.combo.currentData(Qt.ToolTipRole))
        self.draw()

    def section(self, zh, en):
        folded = en in self.folded
        b = tool(
            "chevron-right" if folded else "chevron-down",
            text=" " + self.host.t(zh, en),
            w=0,
            h=34,
            size=15,
        )
        b.setStyleSheet(
            f"text-align:left;font-weight:600;border-radius:0;border-bottom:1px solid {self.host.colors['line']};border-top:1px solid {self.host.colors['line']}"
        )
        self.layout.addWidget(b)
        container, body = panel(gap=5, margins=(3, 5, 1, 9))

        def collapse():
            show = container.isHidden()
            self.folded.remove(en) if show else self.folded.append(en)
            container.setVisible(show)
            b.setIcon(icon("chevron-down" if show else "chevron-right"))

        b.clicked.connect(collapse)
        self.layout.addWidget(container)
        container.setHidden(folded)
        return body

    def _edit(self, patch):
        # The model reload replaces this inspector while the next field is
        # receiving focus. Restore that field on the new page after the edit.
        focus = self.host.focusWidget()
        keep = isinstance(focus, (_Number, QSlider)) and self.widget.isAncestorOf(focus)
        name = focus.objectName() if keep else None
        self.host.edit(self.key, patch)
        if name and self.host.mode == "scene" and self.host.page.inspector.key == self.key:
            target = self.host.page.inspector.widget.findChild(type(focus), name)
            if target is not None:
                target.setFocus(Qt.TabFocusReason)

    def number(self, field, value, index=None, *, digits=3, unit=""):
        editor = _Number(f"{value:.{digits}f}" + unit)
        editor.setObjectName(field + str(index))
        editor.setAlignment(
            Qt.AlignRight | Qt.AlignVCenter if index is not None else Qt.AlignLeft | Qt.AlignVCenter
        )
        editor.setFixedHeight(26)
        editor.setMinimumWidth(36)
        editor.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        editor.setReadOnly(self.host.mode == "debug")
        if field == "size" and self.object["kind"] in ("robot", "camera"):
            editor.setReadOnly(True)
            editor.setToolTip(self.host.t("此对象不支持缩放", "This object cannot be scaled"))
        if index is not None:
            editor.setStyleSheet("padding:0 2px")
        if not unit:
            v = QDoubleValidator(-9999, 9999, 6, editor)
            v.setLocale(QLocale.c())
            editor.setValidator(v)

        def apply():
            if not editor.isModified():
                return
            editor.setModified(False)
            text = editor.text().replace(unit, "").strip()
            try:
                new = float(text)
            except ValueError:
                editor.setText(editor.original)
                return
            if index is not None:
                vector = list(self.object[field])
                vector[index] = new
                new = vector
            self._edit({field: new})

        editor.editingFinished.connect(apply)
        self.fields[(field, index)] = editor
        return editor

    def sync_position(self):
        self.object = self.host.scene[self.key]
        for i, value in enumerate(self.object["position"]):
            editor = self.fields["position", i]
            editor.original = f"{value:.3f}"
            editor.setText(editor.original)

    def transforms(self):
        t = self.host.t
        body = self.section("变换", "Transform")
        grid = QGridLayout()
        grid.setSpacing(6)
        body.addLayout(grid)
        for i, (axis, c) in enumerate(zip("XYZ", ("#ed473c", "#65ce64", "#5599f2"))):
            grid.addWidget(line(axis, color=c), 0, i + 1, Qt.AlignCenter)
            grid.setColumnStretch(i + 1, 1)
        for j, (field, desc, unit) in enumerate(
            [
                ("position", t("位置", "Position"), "m"),
                ("rotation", t("旋转", "Rotation"), "°"),
                ("size", t("尺寸", "Size"), "m"),
            ],
            1,
        ):
            grid.addWidget(line(desc, size=15), j, 0)
            for i, v in enumerate(self.object[field]):
                grid.addWidget(self.number(field, v, i, digits=1 if j == 2 else 3), j, i + 1)
            grid.addWidget(line(unit, size=14), j, 4)
        grid.setColumnMinimumWidth(0, 53)

    def properties(self):
        t = self.host.t
        obj = self.object
        if self.key == "camera":
            return

        def pair(body, label, widget):
            wrapper, row = panel(horizontal=True, gap=6)
            desc = line(label, size=15)
            desc.setMinimumWidth(85 if self.host.prefs["lang"] == "zh" else 95)
            row.addWidget(desc)
            row.addWidget(widget, 1)
            body.addWidget(wrapper)

        def collision():
            w = QComboBox()
            w.addItem(t("复合体", "Compound") if self.key == "bin" else t("盒体", "Box"))
            w.setToolTip(t("由对象几何生成", "Derived from object geometry"))
            return w

        if self.host.mode == "debug" or self.key != "bin":
            body = self.section("物理", "Physics")
            for field, name, unit in (
                ("mass", t("质量", "Mass"), " kg"),
                ("friction", t("摩擦系数", "Friction"), ""),
            ):
                w = self.number(field, obj[field], digits=2, unit=unit)
                estimated = self.host.state["sources"][self.key][field] == "estimated"
                tip = t("估算参数", "Estimated") if estimated else t("手动输入", "Manual")
                if field == "mass":
                    source = self.host.state["sources"][self.key]["inertia"]
                    if obj.get("inertia"):
                        values = ", ".join(f"{value:.6g}" for value in obj["inertia"])
                        label = t("手动输入", "Manual") if source == "manual" else t("估算", "Estimated")
                        tip += "\n" + t("主惯量", "Principal inertia") + f" ({label}) · {values} kg·m²"
                    else:
                        tip += "\n" + t(
                            "惯量由 MuJoCo 按几何估算", "MuJoCo infers inertia from geometry"
                        )
                w.setToolTip(tip)
                pair(body, name, w)
            pair(body, t("碰撞", "Collision"), collision())
        if self.host.mode == "scene":
            body = self.section("材质", "Material")
            btn = QPushButton("   " + menu_arrow())
            btn.setStyleSheet("text-align:right")
            swatch = QLabel(btn)
            swatch.setGeometry(9, 5, 20, 20)
            swatch.setStyleSheet(f"background:{obj['color']};border:1px solid #aaa;border-radius:2px")

            def change():
                from PySide6.QtGui import QColor

                color = QColorDialog.getColor(QColor(obj["color"]), self.host)
                if color.isValid():
                    self.host.edit(self.key, {"color": color.name()})

            btn.clicked.connect(change)
            pair(body, t("材质", "Material"), btn)
            wrap, h = panel(horizontal=True, gap=10)
            slider = _MaterialSlider(Qt.Horizontal)
            slider.setFocusPolicy(Qt.StrongFocus)
            slider.setObjectName("roughnessSlider")
            slider.setMinimumWidth(15)
            slider.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            slider.setRange(0, 100)
            slider.setValue(round(obj["roughness"] * 100))
            number = self.number("roughness", obj["roughness"], digits=2)
            number.setFixedWidth(64)
            slider.setTracking(False)
            slider.sliderMoved.connect(lambda v: number.setText(f"{v / 100:.2f}"))
            slider.valueChanged.connect(lambda v: self._edit({"roughness": v / 100}))
            h.addWidget(slider)
            h.addWidget(number)
            pair(body, t("粗糙度", "Roughness"), wrap)
            if self.key == "bin":
                body = self.section("碰撞", "Collision")
                pair(body, t("碰撞", "Collision"), collision())
            body = self.section("刚体", "Rigid Body")
            fixed = QCheckBox(t(" 固定", " Fixed"))
            fixed.setChecked(obj["fixed"])
            fixed.toggled.connect(lambda v: self.host.edit(self.key, {"fixed": v}))
            body.addWidget(fixed)

    def joints(self):
        host = self.host
        t = host.t
        world = host.world
        model = world.model
        if not host.other_robot and self.key == "base":
            self.object = host.scene["panda"]
            self.key = "panda"
            self.transforms()
            return
        body = self.section("关节", "Joints")
        frame = host.frame
        for j in range(model.njnt):
            joint = model.joint(j)
            name = joint.name or f"joint_{j}"
            finger = "finger" in name
            kind = mj.mjtJoint(int(joint.type[0]))
            if kind not in (mj.mjtJoint.mjJNT_SLIDE, mj.mjtJoint.mjJNT_HINGE):
                continue
            if host.other_robot and self.key != "robot" and name != self.key:
                continue
            if not host.other_robot and (
                self.key == "gripper" and not finger or self.key == "arm" and finger
            ):
                continue
            wrap, h = panel(horizontal=True, gap=2)
            label = line(name, size=14)
            _ElideName(label, name)
            h.addWidget(label, 1)
            spin = _JointSpin()
            spin.setFocusPolicy(Qt.StrongFocus)
            spin.setAccessibleName(name)
            spin.setKeyboardTracking(False)
            spin.setDecimals(4)
            spin.setSingleStep(0.005 if finger else 0.05)
            limits = tuple(map(float, joint.range)) if joint.limited[0] else None
            spin.setRange(*(limits or (-float("inf"), float("inf"))))
            spin.setValue(frame["qpos"][joint.qposadr[0]])
            spin.setFixedWidth(max(115, spin.fontMetrics().horizontalAdvance("-0.0000") + 34))
            spin.setEnabled(not host.recording)
            spin.valueChanged.connect(partial(self._preview_joint, name, limits))
            h.addWidget(spin)
            self.fields[("joint", int(joint.qposadr[0]))] = spin
            body.addWidget(wrap)
            unit = "m" if kind == mj.mjtJoint.mjJNT_SLIDE else "rad"
            axis = ", ".join(f"{v:g}" for v in joint.axis)
            span = f"[{limits[0]:.3f}, {limits[1]:.3f}]" if limits else t("无限位", "Unlimited")
            detail = line(
                f"{t('轴向', 'Axis')} ({axis})    {span} {unit}", size=12, color=host.colors["muted"]
            )
            detail.setWordWrap(True)
            body.addWidget(detail)
        if not host.other_robot:
            row, h = panel(horizontal=True, gap=6)
            for text, gap in [
                (t("打开夹爪", "Open gripper"), 0.04),
                (t("合拢夹爪", "Close gripper"), 0),
            ]:
                b = QPushButton(text)
                b.setEnabled(not host.recording)
                if b.font().pixelSize() > 20:
                    b.setStyleSheet("font-size:20px")
                b.clicked.connect(lambda _, v=gap: host.pose("finger_joint1", v))
                h.addWidget(b)
            body.addWidget(row)

    def _preview_joint(self, name, limits, value):
        if getattr(self.host.page, "inspector", None) is not self:
            return
        # The spinbox rounds limits to its display precision. Honor the actual model at both ends.
        if limits:
            value = min(limits[1], max(limits[0], value))
        self.host.pose(name, value)

    def draw(self):
        host = self.host
        frame = host.frame
        if self.camera is not None:
            self.camera.request()
        # Scrubbing can leave the spin box focused. Preserve a partial entry
        # only for redraws of that same frame, never for a different pose.
        for (field, i), w in self.fields.items():
            if field == "joint" and (self._joint_frame is not frame or not w.hasFocus()):
                with QSignalBlocker(w):
                    w.setValue(frame["qpos"][i])
        self._joint_frame = frame
        if (
            host.mode == "debug"
            and ("position", 0) in self.fields
            and self.object["kind"] in ("box", "bin", "table")
            and not self.object["fixed"]
        ):
            start = host.world.model.joint(self.key + "_joint").qposadr[0]
            pose = frame["qpos"][start : start + 7]
            angles = _xyz_degrees(pose[3:])
            for i in range(3):
                self.fields["position", i].setText(f"{pose[i]:z.3f}")
                self.fields["rotation", i].setText(f"{angles[i]:z.1f}")


def library(host):
    t = host.t
    box, layout = panel(name="dock")
    header, h = panel(horizontal=True, name="header", gap=36, margins=(10, 0, 14, 0))
    header.setFixedHeight(38)
    name = line(t("  资源库  ", "  Assets  "), bold=True, size=17)
    name.setStyleSheet("background:transparent;border-bottom:3px solid " + host.colors["active"])
    h.addWidget(name)
    crumb = line(t("项目   /   模型", "Project   /   Models"))
    h.addWidget(crumb)
    h.addStretch()
    search = QLineEdit()
    search.setPlaceholderText(t("搜索", "Search"))
    search.setClearButtonEnabled(True)
    search.addAction(icon("search", host.colors["muted"]), QLineEdit.LeadingPosition)
    search.setFixedSize(211, 29)
    h.addWidget(search)
    layout.addWidget(header)
    body, row = panel(horizontal=True, margins=(12, 5, 16, 9))
    folders, left = panel()
    buttons = []
    category = [None]

    def refresh(*_):
        for key, widget, button, caption in buttons:
            group = category[0]
            allowed = (
                group is None
                or (group == 0 and key in ("go2", "panda"))
                or (group == 1 and key not in ("go2", "panda"))
                or (group == 2 and key in ("bin", "cube", "table"))
            )
            widget.setVisible(allowed and search.text().lower() in (key + caption.text()).lower())

    def choose(idx):
        category[0] = None if category[0] == idx else idx
        search.clear()
        refresh()

    for i, label in enumerate([t("机器人", "Robots"), t("道具", "Props"), t("材质", "Materials")]):
        left.addWidget(_folder_button(host, label, partial(choose, i), library=True))
    left.addStretch()
    row.addWidget(folders)
    gallery, cards = panel(horizontal=True)
    row.addWidget(gallery, 1)
    for key, label in [
        ("panda", "Panda"),
        ("go2", "Go2"),
        ("table", t("工作台", "Table")),
        ("bin", t("收纳盒", "Bin")),
        ("cube", t("方块", "Cube")),
        ("camera", t("相机", "Camera")),
    ]:
        wrapper, v = panel(gap=4)
        b = QToolButton()
        pix = QPixmap(str(Path(__file__).with_name("thumbs") / (key + ".png")))
        b.setIcon(pix)
        b.setToolTip(label)
        if host.other_robot and key not in ("go2", "panda"):
            b.setEnabled(False)
            b.setToolTip(t("请先返回 Panda 实验台", "Return to the Panda bench first"))
        b.setAccessibleName(label)
        b.setStyleSheet(
            f"QToolButton{{background:{host.colors['hover']};border-radius:4px}} QToolButton:hover{{border:1px solid {host.colors['accent']}}}"
        )
        b.clicked.connect(lambda _, k=key: host.asset(k))
        v.addStretch()
        v.addWidget(b, 0, Qt.AlignHCenter)
        caption = line(label)
        caption.setAlignment(Qt.AlignCenter)
        v.addWidget(caption)
        v.addStretch()
        cards.addWidget(wrapper)
        buttons.append((key, wrapper, b, caption))
    cards.addStretch()
    search.textChanged.connect(refresh)

    def fit(width, height):
        compact = width < 760
        if compact and category[0] is not None:
            category[0] = None
            refresh()
        folders.setVisible(not compact)
        folders.setFixedWidth(185 if width > 1000 else 138)
        crumb.setVisible(width >= 610)
        search.setFixedWidth(min(211, max(135, round(width * 0.35))))
        # Use six equal columns for both the full and Agent library. Filtering
        # hides columns without stretching the remaining thumbnails or labels.
        if width >= 1360:
            row.setSpacing(29)
            max_column, max_thumb = 189, 166
        else:
            row.setSpacing(44 if width >= 1120 else 12)
            max_column, max_thumb = 164, 126
        margins = row.contentsMargins()
        available = width - margins.left() - margins.right()
        if not compact:
            available -= folders.width() + row.spacing()
        column = min(max_column, available // len(buttons))
        thumb_width = min(max_thumb, column - (5 if compact else 12))
        max_height = height - header.height() - margins.top() - margins.bottom() - 4
        for _, wrapper, b, caption in buttons:
            wrapper.setFixedWidth(column)
            font = caption.font()
            font.setPixelSize(min(13 if compact else 17, host.font().pixelSize()))
            caption.setFont(font)
            thumb_height = min(114, round(thumb_width * 0.71), max_height - caption.sizeHint().height())
            b.setFixedSize(thumb_width, thumb_height)
            b.setIconSize(QSize(thumb_width - 16, thumb_height - 10))

    box.fit = fit
    layout.addWidget(body, 1)
    return box


class ScenePage:
    def __init__(self, host):
        from .viewport import Viewport

        self.host = host
        self.tree = ObjectTree(host)
        self.left = self.tree.widget
        self.center = Viewport(host, host.mode)
        self.right, rl = panel()
        self.inspector = Inspector(host)
        rl.addWidget(self.inspector.widget)
        self.timeline = None
        if host.mode == "debug":
            self.bottom, self.timeline = bottom(host)
        else:
            self.bottom = library(host)
        self.draw()

    def draw(self):
        self.center.display(self.host.world.model, self.host.frame)
        if not self.host.ui.get("agent"):
            self.inspector.draw()
        elif self.host.recording and self.host.chat:
            self.host.chat.refresh()
        if self.timeline:
            self.timeline.update()

    def selected(self):
        self.tree.update()
        old = self.inspector.widget
        self.inspector = Inspector(self.host)
        self.right.layout().replaceWidget(old, self.inspector.widget)
        old.hide()
        old.deleteLater()
        self.draw()

    def dispose(self):
        self.center.dispose()
