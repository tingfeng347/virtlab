"""Import review backed by the same local asset guards and robot trial as the CLI."""

import json
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from ..access import Access
from ..dependencies import asset_directory
from ..robots import builtin
from .common import icon, line, panel, tool
from .prefs_widgets import Combo
from .scene import button_icon, scroll, title
from .viewport import Viewport

WARNING_TEXT = {
    "No compatible robot controller": "控制器未匹配，导入后仍可查看模型和调整关节。",
    "No active collision geometry": "模型没有启用的碰撞体。",
    "Joint limits disabled for this preview": "此次预览已停用关节限位。",
    "Collisions disabled for this preview": "此次预览已停用碰撞。",
    "Only the first URDF material per visual is used": "每个 URDF 可视部件仅使用第一种材质。",
    "Controller trial failed: check pose, contacts, limits and actuator units": "控制器试运行失败，请检查姿态、接触、限位和执行器单位。",
}


def reveal_robot(ui, previous, *, panda: bool):
    """Clear hidden parts on replacement without changing unrelated scene objects."""
    parts = {"robot", *(joint["name"] for joint in (previous or {}).get("joints", []))}
    if panda:
        parts.update(("panda", "base", "arm", "gripper"))
    ui["hidden"] = [name for name in ui.get("hidden", []) if name not in parts]


class ImportView(Viewport):
    """Independent orbit camera over the exact validated pose."""

    def __init__(self, host):
        super().__init__(host, "import")
        self.go2 = False
        self.setToolTip(
            host.t(
                "拖动旋转视角，滚轮缩放，双击复位。",
                "Drag to orbit, scroll to zoom, double-click to reset.",
            )
        )

    def _labels(self):
        for button in self.menus:
            button.hide()
        self.strip.hide()

    def show_robot(self, robot):
        self.host.ui.pop("import_robot_view", None)
        self.go2 = robot.kind == "go2"
        self.display(robot.model, robot.frame())
        self.host.ui.pop("import_robot_view", None)

    def _initial_view(self):
        view = super()._initial_view()
        if self.go2:
            view.update(azimuth=237, elevation=-15, distance=self._go2_distance())
        return view

    def _go2_distance(self):
        # Preserve the reference angle. On a narrow portrait preview the horizontal
        # field of view is smaller, so back up until both front feet fit.
        return max(1.44, 1.78 * self.height() / max(1, self.width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.go2 and self.view:
            self.view["distance"] = self._go2_distance()

    def clear(self):
        self._draw_timer.stop()
        if self.renderer:
            self.renderer.close()
        self.renderer = self.frame = self.drag = self.view = None
        self.image = QImage()
        self.error = ""
        self.update()

    def mousePressEvent(self, event):
        if self.renderer and self.renderer.projection:
            self.drag = {
                "kind": "pan" if event.modifiers() & Qt.ShiftModifier else "orbit",
                "origin": event.position(),
                "view": dict(self.view),
            }

    def mouseDoubleClickEvent(self, event):
        self.drag = None
        self.reset_view()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.renderer or not self.renderer.projection or not self.host.prefs["grid"]:
            return
        # Metric ruler in the camera focal plane. Rescales with distance and zoom.
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QColor("#EAEDF2"))
        font = p.font()
        font.setPixelSize(13)
        p.setFont(font)
        projection = self.renderer.projection
        scale = projection.scale / (1 if projection.ortho else self.view["distance"])
        metres = next(
            (
                d
                for d in (5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)
                if d * scale < self.width() * 0.68
            ),
            0.001,
        )
        right = 20 + scale * metres
        y = self.height() - 30
        p.drawLine(QPointF(20, y), QPointF(right, y))
        for i in range(11):
            x = 20 + (right - 20) * i / 10
            p.drawLine(QPointF(x, y), QPointF(x, y - (6 if i % 5 == 0 else 3)))
        p.drawText(QRectF(8, y, 34, 24), Qt.AlignCenter, "0 m")
        p.drawText(QRectF(right - 28, y, 56, 24), Qt.AlignCenter, f"{metres:g} m")
        p.end()


class _Name(QLabel):
    """Preserve the full file or joint name without pushing the mapping off the panel."""

    def __init__(self, text="", size=0):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setTextFormat(Qt.PlainText)
        if size:
            font = self.font()
            font.setPixelSize(size)
            self.setFont(font)
        self.set_name(text)

    def set_name(self, text, tooltip=None):
        self._full = text
        self.setAccessibleName(text)
        self.setToolTip(text if tooltip is None else tooltip)
        self._elide()

    def _elide(self):
        self.setText(self.fontMetrics().elidedText(self._full, Qt.ElideMiddle, self.width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._elide()


class Toggle(QCheckBox):
    def __init__(self, accent):
        super().__init__()
        self.setFixedSize(36, 24)
        self.setChecked(True)
        self.accent = accent

    def hitButton(self, point):
        return self.rect().contains(point)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(self.accent if self.isChecked() else "#71757a"))
        p.drawRoundedRect(QRectF(1, 3, 34, 18), 9, 9)
        p.setBrush(QColor("white"))
        p.drawEllipse(QRectF(19 if self.isChecked() else 3, 5, 14, 14))
        p.end()


class ImportDialog(QDialog):
    def __init__(self, host, model="go2"):
        super().__init__(host, Qt.Dialog | Qt.FramelessWindowHint)
        self.host = host
        self.setObjectName("importRobot")
        c = host.colors
        self.setStyleSheet(f"""
            QDialog#importRobot {{background:{c["panel"]};border:1px solid {c["line"]}}}
            QPushButton#primary:disabled {{background:{c["header"]};border:1px solid {c["line"]};color:{c["muted"]}}}
            QComboBox {{padding:0 0 0 7px}}
            QComboBox::drop-down {{border:0;width:26px}}
            QComboBox::down-arrow {{image:none;width:0;height:0}}
        """)
        self.setFixedSize(min(966, host.width() - 40), min(660, host.height() - 32))
        self.compact = compact = self.height() < 625
        self.t = t = host.t
        self.path = builtin(model)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        header, row = title(t("导入机器人", "Import Robot"))
        header.setFixedHeight(39 if compact else 47)
        row.addWidget(tool("x", self.reject, size=22))
        layout.addWidget(header)
        body, column_layout = panel(
            gap=10 if compact else 16, margins=(16, 10, 16, 9) if compact else (22, 19, 22, 17)
        )
        layout.addWidget(body, 1)
        bar, b = panel(horizontal=True, gap=16)
        bar.setFixedHeight(40)
        file, r = panel(horizontal=True, gap=10, name="dock", margins=(13, 0, 8, 0))
        r.addWidget(button_icon("file", c["text"], 22))
        self.file = _Name()
        r.addWidget(self.file, 1)
        self.format = line("MJCF")
        r.addWidget(self.format)
        self.builtin_button = tool(
            "chevron-down", self.builtin_menu, tip=t("内置模型", "Built-in models")
        )
        self.builtin_button.setAccessibleName(self.builtin_button.toolTip())
        r.addWidget(self.builtin_button)
        b.addWidget(file, 1)
        browse = QPushButton(t("浏览…", "Browse…"))
        browse.setObjectName("browseRobot")
        browse.setFixedSize(max(99, browse.sizeHint().width() + 4), 38)
        browse.clicked.connect(self.browse)
        b.addWidget(browse)
        column_layout.addWidget(bar)
        middle, m = panel(horizontal=True, gap=18)
        preview, v = panel()
        self.image = ImportView(host)
        self.finished.connect(lambda _: self.image.dispose())
        v.addWidget(self.image, 1)
        caption, cap = panel(horizontal=True, name="header", gap=12, margins=(14, 0, 12, 0))
        caption.setFixedHeight(35)
        self.name = _Name(size=16)
        self.count = line("", size=15)
        cap.addWidget(self.name, 1)
        cap.addWidget(self.count)
        v.addWidget(caption)
        m.addWidget(preview, 1)
        col, rail = panel(gap=6 if compact else 9)
        col.setFixedWidth(316)
        options, o = panel(name="dock")
        h, _ = title(t("导入选项", "Import Options"))
        if compact:
            h.setFixedHeight(34)
        o.addWidget(h)
        self.unit = Combo(c)
        self.unit.addItem(t("米 (m)", "Metres (m)"))
        self.up = Combo(c)
        self.up.addItem("Z")
        self.collisions = Toggle(c["accent"])
        self.limits = Toggle(c["accent"])
        for label, field in [
            (t("长度单位", "Length unit"), self.unit),
            (t("向上轴", "Up axis"), self.up),
            (t("导入碰撞体", "Import collisions"), self.collisions),
            (t("保留关节限位", "Keep joint limits"), self.limits),
        ]:
            wrap, form = panel(horizontal=True, margins=(12, 0, 10, 0))
            wrap.setFixedHeight(32 if compact else 35)
            form.addWidget(line(label))
            form.addStretch()
            field.setAccessibleName(label)
            if isinstance(field, Combo):
                field.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
                field.setFixedSize(155, 29 if compact else 30)
            form.addWidget(field)
            o.addWidget(wrap)
        self.mapping_button = tool(
            "chevron-down",
            self.fold,
            text=t(" 关节映射", " Joint Mapping"),
            w=0,
            h=34 if compact else 37,
        )
        self.mapping_button.setStyleSheet(
            f"text-align:left;padding-left:8px;background:{c['header']};border-top:1px solid {c['line']}"
        )
        o.addWidget(self.mapping_button)
        body_map, self.mapping = panel(
            margins=(24, 3, 10, 3) if compact else (24, 6, 10, 7), gap=2 if compact else 3
        )
        self.list_view = scroll(body_map)
        o.addWidget(self.list_view, 1)
        rail.addWidget(options, 1)
        self.result = tool(
            "circle-check",
            self.details,
            text=t(" 检查通过", " Verified"),
            color=c["green"],
            w=0,
            h=35 if compact else 42,
        )
        self.result.setStyleSheet("text-align:left;padding-left:12px")
        rail.addWidget(self.result)
        controls, buttons = panel(horizontal=True, gap=10)
        buttons.addStretch()
        cancel = QPushButton(t("取消", "Cancel"))
        self.apply_btn = QPushButton(t("导入", "Import"))
        self.apply_btn.setObjectName("primary")
        for btn, slot in [(cancel, self.reject), (self.apply_btn, self.commit)]:
            btn.setFixedSize(97, 37)
            btn.clicked.connect(slot)
            buttons.addWidget(btn)
        rail.addSpacing(4 if compact else 16)
        rail.addWidget(controls)
        v.addSpacing(36)
        m.addWidget(col)
        column_layout.addWidget(middle, 1)
        self.limits.toggled.connect(self.check)
        self.collisions.toggled.connect(self.check)
        self.check()

    def fold(self):
        self.list_view.setVisible(self.list_view.isHidden())
        self.mapping_button.setIcon(
            icon("chevron-right" if self.list_view.isHidden() else "chevron-down")
        )

    def builtin_menu(self):
        menu = QMenu(self)
        for name, key in (
            ("Unitree Go2", "go2"),
            ("Menagerie Go2", "go2_menagerie"),
            ("Franka Panda", "panda"),
            ("MJX Panda", "mjx_panda"),
        ):
            menu.addAction(name, lambda _checked=False, k=key: self.choose(builtin(k)))
        menu.exec(self.builtin_button.mapToGlobal(self.builtin_button.rect().bottomLeft()))
        menu.deleteLater()

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.t("导入机器人", "Import Robot"),
            str(self.host.project.root),
            "MJCF / URDF (*.xml *.mjcf *.urdf)",
        )
        if path:
            self.choose(Path(path))

    def choose(self, path):
        self.path = path
        self.check()

    def options(self):
        return dict(collisions=self.collisions.isChecked(), limits=self.limits.isChecked())

    @property
    def access(self):
        # Re-check the current grants at commit time, even if a preview was allowed earlier.
        return Access(self.host.project, self.host.prefs["plugins"])

    def _diagnostic(self, error):
        message = str(error)
        if not isinstance(error, PermissionError):
            return message
        first, separator, last = message.partition(" · ")
        key = first if first in ("mjcf", "urdf") else last
        if not separator or key not in ("mjcf", "urdf"):
            return message
        plugin = key.upper()
        self.format.setText(plugin)
        if not self.host.prefs["plugins"].get(key, {}).get("enabled"):
            return self.t(
                f"请在「设置 → 插件」中启用「{plugin} 导入」。",
                f"Enable {plugin} import in Settings → Plugins.",
            )
        internal = self.path.is_relative_to(self.host.project.root) or self.path.is_relative_to(
            builtin("go2").parent.parent
        )
        option = (
            self.t("仅项目目录", "Project only")
            if internal
            else self.t("项目与所选模型目录", "Project and selected folder")
        )
        return self.t(
            f"{plugin} 导入器没有读取权限。\n请在「设置 → 插件 → {plugin} 导入」中将「文件读取」设为「{option}」。",
            f"{plugin} import cannot read this file.\nIn Settings → Plugins → {plugin} import, set Read files to “{option}”.",
        )

    def _show_mapping(self, report):
        go2 = report["kind"] == "go2"
        joints = report["joints"]
        if go2:
            entries = [
                ("FR", self.t("右前腿", "Front right")),
                ("FL", self.t("左前腿", "Front left")),
                ("RR", self.t("右后腿", "Rear right")),
                ("RL", self.t("左后腿", "Rear left")),
            ]
        else:
            entries = [(joint["name"], joint["actuator"] or "—") for joint in joints]
        for name, desc in entries:
            bar, h = panel(horizontal=True, gap=6)
            bar.setFixedHeight(31 if self.compact else 32)
            h.addWidget(_Name(name, size=14), 1)
            combo = Combo(self.host.colors)
            combo.setAccessibleName(name)
            combo.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            combo.setFixedSize(201 if go2 else 138, 29 if self.compact else 30)
            short = combo.fontMetrics().elidedText(desc, Qt.ElideMiddle, combo.width() - 42)
            combo.addItem(short, desc)
            details = (
                [
                    f"{j['name']} → {j['actuator'] or '—'}"
                    for j in joints
                    if j["name"].startswith(name + "_")
                ]
                if go2
                else [f"{name} → {desc}"]
            )
            if details:
                combo.insertSeparator(1)
                for item in details:
                    combo.addItem(item)
                    row = combo.model().item(combo.count() - 1)
                    row.setEnabled(False)
                    row.setToolTip(item)
                width = max(combo.fontMetrics().horizontalAdvance(v) for v in details) + 46
                combo.view().setMinimumWidth(min(self.width() - 50, max(210, width)))
                combo.view().setTextElideMode(Qt.ElideMiddle)
                combo.setToolTip("\n".join(details))
            h.addWidget(combo)
            self.mapping.addWidget(bar)
        self.mapping.addStretch()

    def check(self, *_):
        t = self.t
        self.file.set_name(f"{self.path.parent.name} / {self.path.name}", str(self.path))
        self.format.setText("URDF" if self.path.suffix.lower() == ".urdf" else "MJCF")
        self.apply_btn.setEnabled(False)
        while self.mapping.count():
            item = self.mapping.takeAt(0)
            if widget := item.widget():
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        self.name.set_name("")
        self.image.clear()
        self.count.clear()
        try:
            robot = self.access.session(self.path, **self.options())
            r = robot.report
            self.report = r
            self.format.setText(r["format"])
            if not r["visible"]:
                raise ValueError(t("模型没有可见的机器人几何体。", "The robot has no visible geometry."))
            self.name.set_name(r["name"])
            joints, drives = len(r["joints"]), len(r["actuators"])
            self.count.setText(
                f"{joints} "
                + t("个关节", "joint" if joints == 1 else "joints")
                + "    │    "
                + f"{drives} "
                + t("个执行器", "actuator" if drives == 1 else "actuators")
            )
            if r["kind"] == "go2" and r["verified"]:
                robot.step(2.5)
            self.image.show_robot(robot)
            self._show_mapping(r)
            self.apply_btn.setEnabled(True)
            passed = r["verified"]
            msg = t(" 检查通过", " Verified") if passed else t(" 控制器未匹配", " Controller unmatched")
        except (ValueError, OSError, RuntimeError) as exc:
            self.image.error = self._diagnostic(exc)
            self.image.update()
            msg = t(" 检查失败", " Check failed")
            self.report = {"errors": [self.image.error]}
            passed = False

        color = self.host.colors["green" if passed else "accent"]
        self.result.setIcon(icon("circle-check" if passed else "circle-alert", color))
        self.result.setText(msg)
        self.result.setStyleSheet(f"text-align:left;padding-left:12px;color:{color}")
        self.result.setToolTip("\n".join(self._messages()))

    def _messages(self):
        messages = self.report.get("errors", []) + self.report.get("warnings", [])
        return [self.t(WARNING_TEXT.get(text, text), text) for text in messages]

    def details(self):
        box = QMessageBox(self)
        box.setWindowTitle(self.t("导入检查", "Import checks"))
        box.setTextFormat(Qt.PlainText)
        r = self.report
        box.setText(
            "\n".join(
                [
                    ("✓ " if r.get(k) else "– ") + label
                    for k, label in (
                        ("visible", self.t("可查看", "Visible")),
                        ("simulatable", self.t("可仿真", "Simulatable")),
                        ("verified", self.t("策略已验证", "Controller verified")),
                    )
                ]
                + self._messages()
            )
        )
        box.setDetailedText(json.dumps(r, ensure_ascii=False, indent=2))
        box.exec()

    def commit(self):
        if not self.apply_btn.isEnabled():
            return
        previous = self.host.project.state()["robot"] or {}
        try:
            # Check current grants and package the same bytes we compare to the preview.
            access = self.access
            source = access.source(self.path)
            if source.digest != self.report["digest"] or sorted(source.files) != self.report["files"]:
                raise ValueError(
                    self.t(
                        "模型或依赖文件已更改，请核对新的预览后重新导入。",
                        "The model or its dependencies changed. Review the new preview before importing.",
                    )
                )
            packaged = source.pack(asset_directory(access.project))
            imported = {**self.report, "path": str(packaged)}
            access.project.set_robot(imported)
        except (ValueError, RuntimeError, OSError) as exc:
            self.check()
            QMessageBox.warning(self, self.t("导入失败", "Import failed"), self._diagnostic(exc))
        else:
            if previous.get("digest") != imported["digest"]:
                reveal_robot(
                    self.host.ui,
                    previous,
                    panda=imported["kind"] == "panda" and imported["verified"],
                )
            self.accept()
