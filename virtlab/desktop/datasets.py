"""Synchronised RGB, depth and object-ID review over recorded simulation frames."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPoint, QRectF, Qt, QThread, QTimer
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHeaderView,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QProgressDialog,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
)

from ..access import Access
from ..sensors import export_dataset
from .charts import (
    CameraView,
    Item,
    PlaybackBar,
    Records,
    _font,
    _text,
    bottom,
    header,
    latest_event,
    search,
    sidebar,
)
from .common import icon, line, panel, tool
from .training import _buttons


def _result(host, label):
    if label == "success":
        return host.t("成功", "Success"), host.colors["green"]
    if label == "failure":
        return host.t("失败", "Failure"), "#F36B5E"
    return host.t("待标注", "Unlabelled"), host.colors["muted"]


def _translated(host, label, generated):
    # Keep user-defined annotations verbatim.
    if not generated:
        return label
    return host.t(
        label, {"接近": "Approach", "抓取": "Grasp", "移动": "Move", "放置": "Place"}.get(label, label)
    )


class _Strip(PlaybackBar):
    """Regenerate thumbnails from stored states, never from the editor camera."""

    thumbnail_count = 14

    def __init__(self, host, edit):
        super().__init__(host, "datasets")
        self.rid = None
        self.segments = []
        self.images = []
        self.edit = edit
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._thumbnail)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(lambda _: self.edit())

    def set_episode(self, rid, duration, segments):
        if self.rid != rid:
            self.images = []
            self.timer.stop()
        self.rid, self.duration, self.segments = rid, duration, segments
        self.timer.start(0)
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        self.timer.start(0)

    def _thumbnail(self):
        if not self.isVisible() or not self.rid or len(self.images) >= self.thumbnail_count:
            return
        t = self.duration * (len(self.images) + 0.5) / self.thumbnail_count
        try:
            image = self.host.picture(self.rid, t, "viewport", 160, 112)
        except (RuntimeError, ValueError, KeyError, OSError):
            image = QPixmap()
        self.images.append(image)
        self.update()
        self.timer.start(0)

    def mouseDoubleClickEvent(self, event):
        self.host.seek(self._time_at(event))
        self.edit()

    def paint_tracks(self, p, x, end, y, xmap):
        host = self.host
        event_height = min(30, max(18, int(0.21 * self.height())))
        padding = min(25, max(8, self.height() - 161))
        event_y = self.height() - event_height - padding
        film_h = max(5, event_y - y - 10)
        self.label(p, "film", "RGB", y + film_h / 2 + 4)
        self.label(p, "activity", host.t("事件", "Events"), event_y + event_height / 2)
        p.setPen(QColor(host.colors["line"]))
        p.drawLine(0, event_y - 4, self.width(), event_y - 4)
        p.drawLine(0, event_y + event_height + 3, self.width(), event_y + event_height + 3)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        for i, image in enumerate(self.images):
            w = (end - x) / self.thumbnail_count
            if image.isNull():
                continue
            region = QRectF(x + i * w + 1, y + 4, w - 2, film_h)
            scale = max(region.width() / image.width(), region.height() / image.height())
            sw, sh = region.width() / scale, region.height() / scale
            source = QRectF((image.width() - sw) / 2, (image.height() - sh) / 2, sw, sh)
            p.drawPixmap(region, image, source)
        colors = ["#566FA8", "#A47A40", "#377F81", "#52719B"]
        _font(p, 14)
        for i, seg in enumerate(self.segments):
            left, right = xmap(seg["start"]), xmap(seg["end"])
            width = max(1, right - left - 2)
            p.fillRect(QRectF(left, event_y, width, event_height), QColor(colors[i % len(colors)]))
            p.setPen(QColor("#FFFFFF"))
            title = p.fontMetrics().elidedText(seg["label"], Qt.ElideRight, int(width) - 4)
            _text(p, left, event_y, width, event_height, title)


class _AnnotationDialog(QDialog):
    def __init__(self, parent, row, at):
        super().__init__(parent)
        self.host, self.t = parent, parent.t
        self.duration = row["result"]["duration"]
        self.at = at
        t = self.t
        self.setWindowTitle(t("轨迹标注", "Episode labels") + " · " + row["id"])
        self.setMinimumSize(520, 390)
        body = QVBoxLayout(self)
        body.setContentsMargins(18, 18, 18, 14)
        body.setSpacing(12)
        top, layout = panel(horizontal=True, gap=10)
        self.outcome = QComboBox()
        for key in ["success", "failure", "unknown"]:
            self.outcome.addItem(_result(parent, key)[0], key)
        labels = row["labels"]
        self.outcome.setCurrentIndex(max(0, self.outcome.findData(labels.get("outcome", "unknown"))))
        layout.addWidget(line(t("结果", "Outcome")))
        layout.addWidget(self.outcome)
        layout.addStretch()
        self.selected = QCheckBox(t("用于模仿学习", "Use for imitation learning"))
        self.selected.setChecked(labels.get("selected", False))
        layout.addWidget(self.selected)
        body.addWidget(top)
        self.table = QTableWidget(0, 3)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setHorizontalHeaderLabels(
            [t("片段", "Segment"), t("开始", "Start"), t("结束", "End")]
        )
        self.table.verticalHeader().setDefaultSectionSize(35)
        for segment in labels.get("segments", []):
            self.add(segment)
        body.addWidget(self.table)
        tools, row = panel(horizontal=True, gap=6)
        row.addWidget(tool("plus", self.insert, text=t("添加片段", "Add segment"), w=0))
        row.addWidget(tool("minus", self.remove, text=t("移除片段", "Remove segment"), w=0))
        row.addStretch()
        row.addWidget(line(f"{at:.2f} s / {self.duration:.2f} s"))
        body.addWidget(tools)
        self.note = QLineEdit(labels.get("note", ""))
        self.note.setPlaceholderText(t("任务描述或备注", "Task description or notes"))
        body.addWidget(self.note)
        self.error = line(color="#E96250")
        self.error.hide()
        body.addWidget(self.error)
        buttons, _ = _buttons(parent, self, t("保存标注", "Save labels"))
        body.addWidget(buttons)

    def add(self, segment):
        i = self.table.rowCount()
        self.table.insertRow(i)
        self.table.setCellWidget(i, 0, QLineEdit(segment["label"]))
        for col, key in enumerate(("start", "end"), 1):
            field = QDoubleSpinBox()
            field.setDecimals(4)
            field.setRange(0, self.duration)
            field.setValue(segment[key])
            field.setSingleStep(0.02)
            field.setSuffix(" s")
            self.table.setCellWidget(i, col, field)

    def insert(self):
        start = min(self.at, max(0.0, self.duration - 0.02))
        end = self.duration
        for i in range(self.table.rowCount()):
            a = self.table.cellWidget(i, 1).value()
            b = self.table.cellWidget(i, 2).value()
            if a < start < b:
                self.table.cellWidget(i, 2).setValue(start)
                end = b
            if a > start:
                end = min(end, a)
        self.add({"label": "", "start": start, "end": end})
        self.table.setCurrentCell(self.table.rowCount() - 1, 0)
        self.table.cellWidget(self.table.rowCount() - 1, 0).setFocus()

    def remove(self):
        index = self.table.currentRow()
        if index < 0:
            index = self.table.rowCount() - 1
        if index >= 0:
            self.table.removeRow(index)

    def accept(self):
        segments = []
        for i in range(self.table.rowCount()):
            label = self.table.cellWidget(i, 0).text().strip()
            a = self.table.cellWidget(i, 1).value()
            b = self.table.cellWidget(i, 2).value()
            if not label or not 0 <= a < b <= self.duration + 1e-7:
                self.error.setText(
                    self.t(
                        "片段必须有名称，结束时间应晚于开始时间。",
                        "Name each segment and set a later end time.",
                    )
                )
                self.error.show()
                return
            segments.append({"label": label, "start": a, "end": b})
        self.labels = {
            "outcome": self.outcome.currentData(),
            "selected": self.selected.isChecked(),
            "segments": sorted(segments, key=lambda s: s["start"]),
            "note": self.note.text(),
        }
        super().accept()


class _Export(QThread):
    def __init__(self, project, rids, path, stride, camera):
        super().__init__()
        self.project, self.rids, self.path, self.stride = project, rids, path, stride
        self.camera = camera
        self.error = "Export interrupted"

    def run(self):
        try:
            export_dataset(
                self.project, self.rids, self.path, image_stride=self.stride, camera=self.camera
            )
            self.error = None
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, PermissionError) as exc:
            self.error = str(exc)


class Datasets:
    def __init__(self, host):
        self.host, self.project, self.ui, self.t = host, host.project, host.ui, host.t
        self.rows = {}
        self.current = None
        self.left = self._left()
        self.center = self._center()
        self.right = sidebar(host, self._right())
        self.strip = _Strip(host, self.edit)
        self.logs = QPlainTextEdit()
        self.logs.setReadOnly(True)
        self.bottom = bottom(
            host,
            [(None, self.t("时间轴", "Timeline")), (None, self.t("日志", "Logs"))],
            [self.strip, self.logs],
            "dataset_tab",
        )
        self.refresh()

    def _left(self):
        t, host = self.t, self.host
        left, layout = panel(name="dock")
        self.tree = Records(host, "datasets-tree", self.select, row_height=32)
        self.tree.itemDoubleClicked.connect(self._double)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context)
        self.search, toggle = search(host, "dataset_search", self._rows)
        layout.addWidget(
            header(
                host,
                t("数据集", "Datasets"),
                ("search", t("搜索", "Search"), toggle),
                ("plus", t("遥操作示范", "Record demonstration"), host.start_record),
            )
        )
        layout.addWidget(self.search)
        layout.addWidget(self.tree, 1)
        return left

    def _double(self, item):
        if item.data(Qt.UserRole) in self.rows:
            self.edit()

    def _rows(self):
        t = self.t
        query = self.search.text().strip().casefold()
        opened = bool(query) or not self.ui.get("dataset_folded")
        group = bool(query) or not self.ui.get("demos_folded")
        entries = [Item("root", self.project.name, "box", expanded=opened)]
        if opened:
            entries.append(Item("demos", t("示范轨迹", "Demonstrations"), "film", 1, expanded=group))
        if opened and group:
            for rid, row in self.rows.items():
                labels = row["labels"]
                outcome, color = _result(self.host, labels.get("outcome"))
                selected = (
                    t("用于模仿学习", "Selected for BC")
                    if labels.get("selected")
                    else t("未用于训练", "Not used in training")
                )
                hint = f"{rid} · {outcome} · {selected}\n" + t(
                    "双击编辑标注，右键选择训练用途。",
                    "Double-click to edit. Right-click to change training selection.",
                )
                if query and query not in f"{hint} {labels.get('note', '')}".casefold():
                    continue
                entries.append(Item(rid, rid, "film", 2, "dot", color, hint))
        self.tree.set_rows(entries, self.ui.get("demo"))

    def _context(self, pos):
        item = self.tree.itemAt(pos)
        if not item or item.data(Qt.UserRole) not in self.rows:
            return
        self.select(item.data(Qt.UserRole))
        menu = QMenu(self.host)
        menu.addAction(self.t("编辑标注…", "Edit labels…"), self.edit)
        action = menu.addAction(self.t("用于模仿学习", "Use for imitation learning"))
        action.setCheckable(True)
        action.setChecked(bool(self.current["labels"].get("selected")))
        action.toggled.connect(self._set_selected)
        menu.addAction(self.t("导出…", "Export…"), self.export)
        menu.exec(self.tree.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def _set_selected(self, selected):
        self.project.annotate(self.current["id"], selected=selected)
        self.refresh()

    def _center(self):
        host, t = self.host, self.t
        self.channels = {
            "viewport": t("全景相机 · RGB", "Studio camera · RGB"),
            "viewport_depth": t("深度", "Depth"),
            "viewport_segmentation": t("分割", "Segmentation"),
            "rgb": t("相机_01 · RGB", "Camera_01 · RGB"),
            "depth": t("相机_01 · 深度", "Camera_01 · Depth"),
            "segmentation": t("相机_01 · 分割", "Camera_01 · Segmentation"),
            "wrist": t("腕部相机", "Wrist camera"),
            "overhead": t("顶视相机", "Overhead camera"),
        }
        center, layout = panel(gap=5)
        lower, row = panel(horizontal=True, gap=5)
        self.views, self.titles = [], []
        self.channel_order = self.ui.setdefault(
            "dataset_channels", ["viewport", "viewport_depth", "viewport_segmentation"]
        )
        for i in range(3):
            dock, box = panel(name="dock")
            bar, title = panel(horizontal=True, name="header", margins=(12, 0, 5, 0))
            bar.setFixedHeight(35 if i == 0 else 30)
            label = line(self.channels[self.channel_order[i]], size=16)
            self.titles.append(label)
            title.addWidget(label, 1)
            button = tool("chevron-down", tip=t("切换观测", "Change observation"), size=17)
            button.clicked.connect(lambda _, index=i, b=button: self._channel_menu(index, b))
            title.addWidget(button)
            box.addWidget(bar)
            view = CameraView(host)
            self.views.append(view)
            box.addWidget(view, 1)
            if i == 0:
                layout.addWidget(dock, 63)
            else:
                row.addWidget(dock, 1)
        layout.addWidget(lower, 37)
        return center

    def _channel_menu(self, index, button):
        menu = QMenu(self.host)
        for key, name in self.channels.items():
            action = menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(key == self.channel_order[index])
            action.triggered.connect(lambda _, channel=key: self._change_channel(index, channel))
        menu.exec(button.mapToGlobal(QPoint(0, button.height())))
        menu.deleteLater()

    def _change_channel(self, index, channel):
        previous = self.channel_order[index]
        if channel in self.channel_order:
            self.channel_order[self.channel_order.index(channel)] = previous
        self.channel_order[index] = channel
        self.seek(self.ui.get("datasets_time", 0.0))

    def _right(self):
        host, t = self.host, self.t
        right, column = panel(gap=6)
        top, body = panel(name="dock")
        body.addWidget(header(host, t("轨迹信息", "Episode info")))
        info = QFormLayout()
        info.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        info.setContentsMargins(14, 9, 12, 13)
        info.setVerticalSpacing(9)
        info.setHorizontalSpacing(14)
        self.fields = []
        for key in [
            t("编号", "ID"),
            t("时长", "Duration"),
            t("帧率", "Frame rate"),
            t("来源", "Source"),
            t("结果", "Outcome"),
        ]:
            label = line(key)
            label.setMinimumWidth(72)
            if len(self.fields) < 4:
                field = QLineEdit()
                field.setReadOnly(True)
            else:
                field = QPushButton()
                field.setStyleSheet("text-align:left")
                field.setToolTip(t("编辑标注与训练选择", "Edit labels and training selection"))
                field.clicked.connect(self.edit)
            field.setFixedHeight(max(28, field.fontMetrics().height() + 6))
            field.setAccessibleName(key)
            info.addRow(label, field)
            self.fields.append(field)
        body.addLayout(info)
        column.addWidget(top)
        labels, box = panel(name="dock")
        bar, row = panel(horizontal=True, name="header", margins=(6, 0, 12, 0))
        bar.setFixedHeight(36)
        row.addWidget(
            tool("chevron-down", self._collapse, tip=t("展开或折叠", "Expand / collapse"), w=26)
        )
        row.addWidget(
            tool(None, self.edit, text=t("标注", "Labels"), w=0, tip=t("编辑标注", "Edit labels"))
        )
        row.addStretch()
        box.addWidget(bar)
        self.labels = Records(
            host, "episode-labels", self.locate, indent=False, row_height=41, dividers=True
        )
        self.labels.setMinimumHeight(self.labels.row_height * 2 + 4)
        self.labels.itemDoubleClicked.connect(lambda _: self.edit())
        self.labels.setContextMenuPolicy(Qt.CustomContextMenu)
        self.labels.customContextMenuRequested.connect(lambda _: self.edit())
        self.labels.setToolTip(t("双击编辑片段", "Double-click to edit segments"))
        self.labels.setVisible(not self.ui.get("labels_collapsed", False))
        box.addWidget(self.labels, 1)
        footer, row = panel(horizontal=True, margins=(14, 8, 16, 17))
        self.add_label = QPushButton(t("添加标注", "Add labels"))
        self.add_label.clicked.connect(self.edit)
        row.addWidget(self.add_label)
        row.addStretch()
        self.export_button = QPushButton(t("导出", "Export"))
        self.export_button.setMinimumWidth(88)
        self.export_button.clicked.connect(self.export)
        row.addWidget(self.export_button)
        box.addWidget(footer)
        column.addWidget(labels, 1)
        return right

    def _collapse(self):
        self.ui["labels_collapsed"] = not self.ui.get("labels_collapsed", False)
        self.labels.setVisible(not self.ui["labels_collapsed"])

    def select(self, key):
        if key in ("root", "demos"):
            flag = "dataset_folded" if key == "root" else "demos_folded"
            self.ui[flag] = not self.ui.get(flag, False)
            self._rows()
            return
        if key != self.ui.get("demo"):
            self.host.set_playing(False)
            self.ui.update(demo=key, segment=None)
            self.refresh()

    def refresh(self):
        self.revision = latest_event(self.project)
        self.rows = {r["id"]: r for r in self.project.runs() if r["kind"] == "demo"}
        example = self.project.get("example", {})
        rid = self.ui.get("demo") or example.get("demo")
        if rid not in self.rows:
            rid = next(reversed(self.rows), None)
        self.ui["demo"] = rid
        self.current = self.rows.get(rid)
        self._rows()
        segments, duration = [], 0
        data = ["—"] * 4
        result, color = "—", self.host.colors["muted"]
        self.logs.clear()
        if self.current:
            row = self.current
            definition = row["definition"]
            source = definition["controller"]
            labels = row["labels"]
            result, color = _result(self.host, labels.get("outcome"))
            duration = row["result"]["duration"]
            origin = {
                "manual": self.t("遥操作", "Teleoperation"),
                "expert": self.t("参考控制器", "Reference controller"),
                "policy": self.t("策略", "Policy"),
            }.get(source, source)
            frequency = definition["state"]["simulation"]["frequency"]
            data = [rid, f"{duration:.2f} s", f"{frequency:g} fps", origin]
            segments = [
                {**s, "label": _translated(self.host, s["label"], source == "expert")}
                for s in labels.get("segments", [])
            ]
            note = labels.get("note", "")
            self.logs.setPlainText(
                "\n".join(
                    [f"{rid}    {origin}    {result}    {note}"]
                    + [f"{s['start']:.2f} – {s['end']:.2f} s    {s['label']}" for s in segments]
                )
            )
        for field, value in zip(self.fields[:4], data, strict=True):
            field.setText(value)
        self.fields[4].setText(" " + result)
        self.fields[4].setIcon(
            icon(
                "circle-check"
                if self.current and self.current["labels"].get("outcome") == "success"
                else "circle",
                color,
                15,
            )
        )
        self.fields[4].setEnabled(bool(rid))
        self.export_button.setEnabled(bool(rid))
        self.add_label.setVisible(bool(rid) and not segments)
        self.labels.set_rows(
            [
                Item(str(i), s["label"], "flag", detail=f"{s['start']:.2f} s")
                for i, s in enumerate(segments)
            ],
            self.ui.get("segment"),
        )
        self.strip.set_episode(rid, duration, segments)
        at = min(self.ui.get("datasets_time", 4.2 if rid == example.get("demo") else 0.0), duration)
        self.ui["datasets_time"] = at
        self.seek(at)
        if getattr(self.host, "chat", None):
            self.host.chat.refresh()

    def tick(self):
        if latest_event(self.project) != self.revision:
            self.refresh()

    def seek(self, t):
        rid = self.ui.get("demo")
        if rid != (self.current and self.current["id"]):
            self.refresh()
            return
        for i, (channel, view) in enumerate(zip(self.channel_order, self.views, strict=True)):
            self.titles[i].setText(self.channels[channel])
            width, height = (960, 432) if i == 0 else (500, 240)
            view.picture(rid, t, channel, width, height)
        self.strip.seek(t)

    def locate(self, key):
        self.ui["segment"] = key
        self.host.set_playing(False)
        self.host.seek(self.strip.segments[int(key)]["start"])

    def edit(self):
        if not self.current:
            return
        self.host.set_playing(False)
        dialog = _AnnotationDialog(self.host, self.current, self.ui.get("datasets_time", 0.0))
        if dialog.exec() == QDialog.Accepted:
            try:
                self.project.annotate(self.current["id"], **dialog.labels)
                self.refresh()
            except (OSError, ValueError, PermissionError) as exc:
                self.host.message(str(exc))

    def export(self):
        if not self.current:
            return
        t, host = self.t, self.host
        try:
            Access(self.project, host.prefs.get("plugins")).require("export", "files", self.project.db)
        except PermissionError as exc:
            host.message(str(exc))
            return
        host.set_playing(False)
        dialog = QDialog(host)
        dialog.setWindowTitle(t("导出数据集", "Export dataset"))
        dialog.setMinimumWidth(415)
        form = QFormLayout(dialog)
        scope = QComboBox()
        selected = [rid for rid, record in self.rows.items() if record["labels"].get("selected")]
        scope.addItem(self.current["id"], [self.current["id"]])
        if selected:
            scope.addItem(t("已选训练示范", "Selected demonstrations") + f" ({len(selected)})", selected)
        scope.addItem(t("全部示范", "All demonstrations") + f" ({len(self.rows)})", list(self.rows))
        form.addRow(t("范围", "Scope"), scope)
        include = QCheckBox(t("包含 RGB、深度及分割", "Include RGB, depth and segmentation"))
        stride = QSpinBox()
        stride.setRange(1, 10000)
        stride.setValue(10)
        stride.setEnabled(False)
        stride.setSuffix(t(" 帧", " frames"))
        include.toggled.connect(stride.setEnabled)
        camera = QComboBox()
        for name in ("viewport", "camera", "wrist", "overhead"):
            camera.addItem(self.channels.get(name, self.channels["rgb"]), name)
        top = self.channel_order[0]
        camera.setCurrentIndex(0 if top.startswith("viewport") else max(1, camera.findData(top)))
        camera.setEnabled(False)
        include.toggled.connect(camera.setEnabled)
        form.addRow(include)
        form.addRow(t("相机", "Camera"), camera)
        form.addRow(t("图像间隔", "Image interval"), stride)
        buttons, _ = _buttons(host, dialog, t("导出", "Export"))
        form.addRow(buttons)
        if dialog.exec() != QDialog.Accepted:
            return
        # Capture the reviewed values before the file chooser runs its own
        # event loop and Qt releases the completed options dialog.
        rids = scope.currentData()
        image_stride = stride.value() if include.isChecked() else 0
        camera_name = camera.currentData()
        name = rids[0] if scope.currentIndex() == 0 else self.project.name
        path, _ = QFileDialog.getSaveFileName(
            host,
            t("导出数据集", "Export dataset"),
            str(self.project.root / (Path(name).name + ".zip")),
            "ZIP (*.zip)",
        )
        if not path:
            return
        progress = QProgressDialog(t("正在导出…", "Exporting…"), "", 0, 0, host)
        progress.setWindowModality(Qt.ApplicationModal)
        progress.setCancelButton(None)
        task = _Export(self.project, rids, path, image_stride, camera_name)
        task.finished.connect(progress.accept)
        task.start()
        progress.exec()
        task.wait()
        progress.deleteLater()
        if task.error:
            host.message(task.error)
        else:
            host.message(t("已导出", "Exported") + " · " + path)
