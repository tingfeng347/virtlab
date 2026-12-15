"""Import review backed by the same local asset guards and robot trial as the CLI."""

import json
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from ..access import Access
from ..robots import builtin
from .common import line, panel, tool
from .scene import button_icon, scroll, title
from .viewport import Viewport


class ImportView(Viewport):
    """Independent orbit camera over the exact validated pose."""

    def __init__(self, host):
        super().__init__(host, "import")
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
        self.display(robot.model, robot.frame())
        if self.view is not None and robot.kind == "go2":
            self._change(azimuth=237, elevation=-15, distance=1.44)

    def clear(self):
        self._draw_timer.stop()
        if self.renderer:
            self.renderer.close()
        self.renderer = self.frame = self.drag = self.view = None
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
        self.setStyleSheet(
            f"QDialog#importRobot{{background:{c['panel']};border:1px solid {c['line']}}}"
        )
        self.setFixedSize(min(966, host.width() - 40), min(660, host.height() - 32))
        self.access = Access(host.project, host.prefs["plugins"])
        self.t = t = host.t
        self.path = builtin(model)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        header, row = title(t("导入机器人", "Import Robot"))
        header.setFixedHeight(47)
        row.addWidget(tool("x", self.reject, size=22))
        layout.addWidget(header)
        body, column_layout = panel(gap=16, margins=(22, 19, 22, 17))
        layout.addWidget(body, 1)
        bar, b = panel(horizontal=True, gap=16)
        bar.setFixedHeight(40)
        file, r = panel(horizontal=True, gap=10, name="dock", margins=(13, 0, 8, 0))
        r.addWidget(button_icon("file", c["text"], 22))
        self.file = line("")
        self.file.setMinimumWidth(0)
        r.addWidget(self.file, 1)
        self.format = line("MJCF")
        r.addWidget(self.format)
        r.addWidget(tool("chevron-down", self.builtin_menu))
        b.addWidget(file, 1)
        browse = QPushButton(t("浏览…", "Browse…"))
        browse.setFixedSize(max(99, browse.sizeHint().width() + 4), 38)
        browse.clicked.connect(self.browse)
        b.addWidget(browse)
        column_layout.addWidget(bar)
        middle, m = panel(horizontal=True, gap=18)
        preview, v = panel()
        self.image = ImportView(host)
        self.finished.connect(lambda _: self.image.dispose())
        v.addWidget(self.image, 1)
        caption, cap = panel(horizontal=True, name="header", margins=(14, 0, 12, 0))
        caption.setFixedHeight(35)
        self.name = line("", size=16)
        self.count = line("", size=15)
        self.name.setMinimumWidth(0)
        cap.addWidget(self.name, 1)
        cap.addWidget(self.count)
        v.addWidget(caption)
        m.addWidget(preview, 1)
        col, rail = panel(gap=9)
        col.setFixedWidth(316)
        options, o = panel(name="dock")
        h, _ = title(t("导入选项", "Import Options"))
        o.addWidget(h)
        self.unit = QComboBox()
        self.unit.addItem(t("米 (m)", "Metres (m)"))
        self.up = QComboBox()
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
            wrap.setFixedHeight(35)
            form.addWidget(line(label))
            form.addStretch()
            if isinstance(field, QComboBox):
                field.setFixedWidth(155)
            form.addWidget(field)
            o.addWidget(wrap)
        self.mapping_button = tool(
            "chevron-down", self.fold, text=t(" 关节映射", " Joint Mapping"), w=0, h=37
        )
        self.mapping_button.setStyleSheet(
            f"text-align:left;padding-left:8px;background:{c['header']};border-top:1px solid {c['line']}"
        )
        o.addWidget(self.mapping_button)
        body_map, self.mapping = panel(margins=(24, 6, 10, 7), gap=3)
        self.list_view = scroll(body_map)
        o.addWidget(self.list_view, 1)
        rail.addWidget(options, 1)
        self.result = tool(
            "circle-check", self.details, text=t(" 检查通过", " Verified"), color=c["green"], w=0, h=42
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
        rail.addSpacing(16)
        rail.addWidget(controls)
        v.addSpacing(36)
        m.addWidget(col)
        column_layout.addWidget(middle, 1)
        self.limits.toggled.connect(self.check)
        self.collisions.toggled.connect(self.check)
        self.check()

    def fold(self):
        self.list_view.setVisible(self.list_view.isHidden())

    def builtin_menu(self):
        from PySide6.QtGui import QCursor
        from PySide6.QtWidgets import QMenu

        menu = QMenu(self)
        for name, key in (
            ("Unitree Go2", "go2"),
            ("Menagerie Go2", "go2_menagerie"),
            ("Franka Panda", "panda"),
            ("MJX Panda", "mjx_panda"),
        ):
            menu.addAction(name, lambda k=key: self.choose(builtin(k)))
        menu.exec(QCursor.pos())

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

    def check(self, *_):
        t = self.t
        self.file.setText(f"{self.path.parent.name} / {self.path.name}")
        self.file.setToolTip(str(self.path))
        self.format.setText("URDF" if self.path.suffix.lower() == ".urdf" else "MJCF")
        self.apply_btn.setEnabled(False)
        while self.mapping.count():
            item = self.mapping.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.name.clear()
        self.image.clear()
        self.count.clear()
        try:
            robot = self.access.session(self.path, **self.options())
            r = robot.report
            self.report = r
            self.format.setText(r["format"])
            if not r["visible"]:
                raise ValueError("\n".join(r["errors"]))
            self.name.setText(r["name"])
            self.name.setToolTip(r["name"])
            self.count.setText(
                f"{len(r['joints'])} "
                + t("个关节", "joints")
                + "    │    "
                + f"{len(r['actuators'])} "
                + t("个执行器", "actuators")
            )
            if r["kind"] == "go2" and r["verified"]:
                robot.step(2.5)
            self.image.show_robot(robot)
            if r["kind"] == "go2":
                entries = [
                    ("FR", t("右前腿", "Front right")),
                    ("FL", t("左前腿", "Front left")),
                    ("RR", t("右后腿", "Rear right")),
                    ("RL", t("左后腿", "Rear left")),
                ]
            else:
                entries = [(j["name"], j["actuator"] or "—") for j in r["joints"]]
            for name, desc in entries:
                bar, h = panel(horizontal=True)
                bar.setFixedHeight(32)
                h.addWidget(line(name, size=14), 1)
                combo = QComboBox()
                combo.setFixedWidth(201 if r["kind"] == "go2" else 138)
                combo.addItem(desc)
                details = [
                    f"{j['name']} → {j['actuator'] or '—'}"
                    for j in r["joints"]
                    if (j["name"].startswith(name + "_") if r["kind"] == "go2" else j["name"] == name)
                ]
                if details:
                    combo.insertSeparator(1)
                    for item in details:
                        combo.addItem(item)
                        combo.model().item(combo.count() - 1).setEnabled(False)
                    combo.view().setMinimumWidth(
                        max(210, max(combo.fontMetrics().horizontalAdvance(v) for v in details) + 46)
                    )
                    combo.setToolTip("\n".join(details))
                h.addWidget(combo)
                self.mapping.addWidget(bar)
            self.mapping.addStretch()
            self.apply_btn.setEnabled(True)
            passed = r["verified"]
            msg = t(" 检查通过", " Verified") if passed else t(" 控制器未匹配", " Controller unmatched")
        except (ValueError, OSError, RuntimeError) as exc:
            self.image.error = str(exc)
            self.image.update()
            msg = t(" 检查失败", " Check failed")
            self.report = {"errors": [str(exc)]}
            passed = False
        from .common import icon

        color = self.host.colors["green" if passed else "accent"]
        self.result.setIcon(icon("circle-check" if passed else "circle-alert", color))
        self.result.setText(msg)
        self.result.setStyleSheet(f"text-align:left;padding-left:12px;color:{color}")
        self.result.setToolTip(
            "\n".join(self.report.get("errors", []) + self.report.get("warnings", []))
        )

    def details(self):
        box = QMessageBox(self)
        box.setWindowTitle(self.t("导入检查", "Import checks"))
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
                + r.get("errors", [])
                + r.get("warnings", [])
            )
        )
        box.setDetailedText(json.dumps(r, ensure_ascii=False, indent=2))
        box.exec()

    def commit(self):
        try:
            self.access.robot(self.path, save=True, **self.options())
        except (ValueError, RuntimeError, OSError) as exc:
            QMessageBox.warning(self, self.t("导入失败", "Import failed"), str(exc))
        else:
            self.accept()
