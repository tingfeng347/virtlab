"""Dock rows, SI-unit plots and simulation-time rulers for research workspaces."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QSizePolicy,
    QStyledItemDelegate,
    QToolTip,
    QWidget,
)

from .common import icon, line, mix, panel, tool
from .scene import scroll


def sidebar(host, inner):
    area = scroll(inner)
    key = host.mode + "_right_scroll"
    bar = area.verticalScrollBar()
    value = host.ui.get(key, 0)

    def remember(position):
        if area.isVisible():
            host.ui[key] = position

    bar.valueChanged.connect(remember)
    QTimer.singleShot(0, area, lambda: bar.setValue(value))
    return area


def latest_event(project):
    events = project.events(limit=1)
    return events[0]["id"] if events else 0


def header(host, title, *buttons, height=37):
    bar, row = panel(horizontal=True, name="header", margins=(14, 0, 3, 0), gap=4)
    bar.setFixedHeight(height)
    text = line(title, bold=True, size=17)
    row.addWidget(text)
    row.addStretch()
    for glyph, tip, slot in buttons:
        button = tool(glyph, slot, tip=tip, color=host.colors["text"], size=20, w=32)
        button.setAccessibleName(tip)
        row.addWidget(button)
    return bar


def bottom(host, titles, widgets, key):
    dock, body = panel(name="dock")
    bar, row = panel(horizontal=True, name="header", margins=(10, 0, 10, 0), gap=10)
    bar.setFixedHeight(36)
    buttons = []

    def switch(index):
        host.ui[key] = index
        for i, (button, widget) in enumerate(zip(buttons, widgets, strict=True)):
            widget.setVisible(index == i)
            color = host.colors["active"] if index == i else "transparent"
            button.setStyleSheet(f"border:0; border-radius:0; border-bottom:3px solid {color}")

    for i, (glyph, title) in enumerate(titles):
        button = tool(glyph, partial(switch, i), text=title, w=0, h=36)
        button.setMinimumWidth(button.fontMetrics().horizontalAdvance(title) + (44 if glyph else 26))
        row.addWidget(button)
        buttons.append(button)
    row.addStretch()
    body.addWidget(bar)
    for widget in widgets:
        body.addWidget(widget, 1)
    switch(min(len(widgets) - 1, host.ui.get(key, 0)))
    return dock


def _font(painter, size, weight=QFont.Normal):
    font = painter.font()
    font.setPixelSize(size)
    font.setWeight(weight)
    painter.setFont(font)


def _text(p, x, y, w, h, value, align=Qt.AlignCenter):
    p.drawText(QRectF(x, y, max(0, w), h), align, str(value))


def _glyph(p, name, color, x, y, size=18):
    if name == "dot":
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(color))
        p.drawEllipse(QPointF(x + size / 2, y), 4.6, 4.6)
    elif name:
        icon(name, color, size).paint(p, round(x), round(y - size / 2), size, size)


@dataclass(frozen=True)
class Item:
    key: str
    title: str
    glyph: str = ""
    level: int = 0
    trailing: str = ""
    color: str = ""
    tooltip: str = ""
    expanded: bool | None = None
    detail: str = ""


class _RecordPainter(QStyledItemDelegate):
    def paint(self, p, option, index):
        view = self.parent()
        item = view.rows[index.row()]
        c = view.host.colors
        rect = option.rect
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        active = index.row() == view.currentRow()
        bg = c["selected"] if active else c["hover"] if index.row() == view.hovered else c["panel"]
        p.fillRect(rect, QColor(bg))
        y = rect.y() + rect.height() / 2
        x = (13 if view.indent else 28) + item.level * 23
        if item.expanded is not None:
            points = [(0, -3), (10, -3), (5, 4)] if item.expanded else [(2, -5), (2, 5), (9, 0)]
            p.setBrush(QColor(c["text"]))
            p.setPen(Qt.NoPen)
            p.drawPolygon(QPolygonF([QPointF(x + dx, y + dy) for dx, dy in points]))
        x += 19 if view.indent else 0
        if item.glyph:
            _glyph(p, item.glyph, item.color if item.glyph == "dot" else c["text"], x, y, 19)
            x += 29
        right = rect.width() - 14
        if item.trailing:
            _glyph(p, item.trailing, item.color or c["text"], right - 14, y)
            right -= 22
        p.setPen(QColor(c["text"]))
        if item.detail:
            w = p.fontMetrics().horizontalAdvance(item.detail)
            _text(p, right - w, rect.y(), w, rect.height(), item.detail, Qt.AlignRight | Qt.AlignVCenter)
            right -= w + 9
        title = p.fontMetrics().elidedText(item.title, Qt.ElideRight, max(0, right - x))
        _text(p, x, rect.y(), right - x, rect.height(), title, Qt.AlignLeft | Qt.AlignVCenter)
        if view.dividers:
            p.setPen(QColor(c["line"]))
            p.drawLine(12, rect.bottom(), rect.right() - 12, rect.bottom())
        p.restore()


class Records(QListWidget):
    """Flat presentation of a filtered hierarchy with stable model identifiers."""

    def __init__(self, host, name, activate, *, indent=True, row_height=33, dividers=False):
        super().__init__()
        self.host = host
        self.setObjectName(name)
        self.setAccessibleName(name)
        self.activate = activate
        self.rows = []
        self.hovered = -1
        self.indent, self.dividers = indent, dividers
        self.row_height = row_height + getattr(host, "row", 33) - 33
        self.setItemDelegate(_RecordPainter(self))
        self.setStyleSheet("QListWidget { border:none; background:transparent; padding-top:4px }")
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setUniformItemSizes(True)
        self.setMouseTracking(True)
        self.setMinimumHeight(0)
        self.itemClicked.connect(lambda item: self.activate(item.data(Qt.UserRole)))
        self.scroll_key = f"{name}_scroll"
        self.verticalScrollBar().valueChanged.connect(self._scrolled)

    def _scrolled(self, value):
        if self.isVisible() and self.count() and not self.signalsBlocked():
            self.host.ui[self.scroll_key] = value

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space) and self.currentItem():
            self.activate(self.currentItem().data(Qt.UserRole))
            event.accept()
        else:
            super().keyPressEvent(event)

    def mouseMoveEvent(self, event):
        current = self.indexAt(event.pos()).row()
        if current != self.hovered:
            self.hovered = current
            self.viewport().update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self.hovered = -1
        self.viewport().update()
        super().leaveEvent(event)

    def set_rows(self, rows, selected=None):
        old_value = self.host.ui.get(self.scroll_key)
        self.blockSignals(True)
        self.setUpdatesEnabled(False)
        self.clear()
        self.rows = list(rows)
        selected_index = -1
        for i, row in enumerate(self.rows):
            widget = QListWidgetItem(row.title)
            widget.setData(Qt.UserRole, row.key)
            widget.setToolTip(row.tooltip or row.title)
            widget.setSizeHint(QSize(1, self.row_height))
            self.addItem(widget)
            if row.key == selected:
                selected_index = i
        self.setCurrentRow(selected_index)
        if old_value is not None:
            self.verticalScrollBar().setValue(old_value)
        self.setUpdatesEnabled(True)
        self.blockSignals(False)

    def showEvent(self, event):
        super().showEvent(event)
        if self.scroll_key in self.host.ui:
            self.verticalScrollBar().setValue(self.host.ui[self.scroll_key])
        elif self.currentItem():
            self.scrollToItem(self.currentItem(), QAbstractItemView.PositionAtCenter)


def search(host, name, update):
    field = QLineEdit()
    field.setPlaceholderText(host.t("搜索…", "Search…"))
    field.setClearButtonEnabled(True)
    field.setFixedHeight(30)
    field.setText(host.ui.get(name, ""))
    field.setVisible(bool(field.text()))

    def changed(text):
        host.ui[name] = text
        update()

    def toggle():
        if field.isHidden():
            field.show()
            field.setFocus()
        else:
            field.clear()
            field.hide()

    field.textChanged.connect(changed)
    return field, toggle


class CameraView(QWidget):
    """A display surface only. Resizing never changes the recorded camera stream."""

    def __init__(self, host):
        super().__init__()
        self.host = host
        self.frame = QPixmap()
        self.caption = ""
        self.request = None
        self.reflow = None
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(10, 10)
        self.zoom = 1.0
        self.pan = QPointF()
        self.reload_timer = QTimer(self)
        self.reload_timer.setSingleShot(True)
        self.reload_timer.timeout.connect(self.reload)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.reflow:
            self.reflow()
        elif self.request:
            self.reload_timer.start(80)

    def picture(self, rid, t, channel="viewport", width=720, height=480):
        key = (rid, t, channel, width, height)
        if key != self.request:
            self.request = key
            if self.isVisible():
                self.reload()

    def display(self, pixmap, caption=""):
        self.frame = pixmap
        self.caption = caption
        self.update()

    def reload(self):
        if self.request is None or not self.isVisible():
            return
        try:
            rid, t, channel, w, h = self.request
            # Fit the full vertical field of view on wide screens by rendering
            # additional horizontal coverage. No recorded sensor is modified.
            if channel.startswith("viewport"):
                h = min(h, max(64, round(w * self.height() / max(1, self.width()))))
            frame = self.host.picture(rid, t, channel, w, h) if rid else QPixmap()
            self.display(frame)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            self.display(QPixmap(), str(exc))

    def showEvent(self, event):
        super().showEvent(event)
        if self.reflow:
            self.reflow()
        else:
            self.reload_timer.start(0)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(self.host.colors["panel"]))
        if not self.frame.isNull():
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            w, h = self.width(), self.height()
            ratio = max(w / self.frame.width(), h / self.frame.height()) * self.zoom
            sw, sh = w / ratio, h / ratio
            sx, sy = (self.frame.width() - sw) / 2, (self.frame.height() - sh) / 2
            sx -= min(sx, max(-sx, self.pan.x() / ratio))
            sy -= min(sy, max(-sy, self.pan.y() / ratio))
            p.drawPixmap(QRectF(self.rect()), self.frame, QRectF(sx, sy, sw, sh))
        if self.caption:
            p.setPen(QColor(self.host.colors["muted"]))
            p.drawText(
                self.rect().adjusted(8, 8, -8, -8), Qt.AlignCenter | Qt.TextWordWrap, self.caption
            )
        p.end()


def nice_step(target):
    order = 10 ** math.floor(math.log10(max(1e-10, target)))
    return next(scale * order for scale in (1, 2, 2.5, 5, 10) if scale * order >= target - 1e-12)


def number(value):
    if abs(value) >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:g}"


def _polyline(p, points, color, width=1.7):
    if not points:
        return
    p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    if len(points) == 1:
        p.drawEllipse(points[0], 2.5, 2.5)
        return
    path = QPainterPath(points[0])
    for point in points[1:]:
        path.lineTo(point)
    p.drawPath(path)


class Plot(QWidget):
    """Time-aligned raw and smoothed curves, with exact raw-value inspection."""

    def __init__(self, host, title, *, training=False, percent=False, select=None):
        super().__init__()
        self.host, self.title = host, title
        self.training, self.percent, self.select = training, percent, select
        self.series = []
        self.limit, self.marker = 1, None
        self.hover = None
        self.setMouseTracking(True)
        self.setMinimumSize(90, 72)
        self.setAccessibleName(title)

    def curves(self, series, limit, marker=None):
        self.series = series
        self.limit, self.marker = max(1e-6, limit), marker
        self.update()

    def bounds(self):
        compact = self.height() < 125
        return QRectF(
            67 if self.training else 55,
            35 if compact else 41,
            max(1, self.width() - (84 if self.training else 69)),
            max(5, self.height() - (61 if compact else 74)),
        )

    def _at(self, mouse):
        rect = self.bounds()
        return max(0.0, min(1.0, (mouse.position().x() - rect.left()) / rect.width())) * self.limit

    def mousePressEvent(self, event):
        if self.select and self.series and event.button() == Qt.LeftButton:
            self.select(self._at(event))

    def mouseMoveEvent(self, event):
        if not self.series or not self.bounds().contains(event.position()):
            self.hover = None
            self.update()
            return
        self.hover = self._at(event)
        rows = []
        for name, _color, values in self.series:
            if values:
                x, y = min(values, key=lambda pair: abs(pair[0] - self.hover))
                value = f"{y:.1%}" if self.percent else f"{y:.4f}"
                rows.append(f"{name}   {number(x)}{' s' if not self.training else ''}   {value}")
        if rows:
            QToolTip.showText(event.globalPosition().toPoint(), "\n".join(rows), self)
        self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        c = self.host.colors
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(c["panel"]))
        p.setPen(QColor(c["text"]))
        _font(p, 17, QFont.DemiBold)
        _text(p, 15, 0, self.width() - 25, 37, self.title, Qt.AlignVCenter | Qt.AlignLeft)
        rect = self.bounds()
        raw = [v for _name, _color, points in self.series for _, v in points]
        if not raw or rect.height() < 18:
            p.end()
            return
        if not self.training:
            _font(p, 14)
            x = self.width() - 14
            for name, color, _ in reversed(self.series):
                x -= p.fontMetrics().horizontalAdvance(name)
                if x < 200:
                    break
                p.drawText(x, 23, name)
                x -= 34
                p.setPen(QPen(QColor(color), 2))
                p.drawLine(x, 18, x + 26, 18)
                x -= 16
                p.setPen(QColor(c["text"]))
        divisions = min(10, max(1, int(rect.height() / 21)))
        if self.percent:
            lo, hi, step = 0, 1, (0.1 if divisions >= 9 else 0.2 if divisions >= 5 else 0.5)
        else:
            lo, hi = min(0.0, min(raw)), max(0.0, max(raw))
            step = nice_step(max(0.001, (hi - lo) / divisions))
            lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
            hi = max(hi, lo + step)

        def xmap(x):
            return rect.left() + x * rect.width() / self.limit

        def ymap(y):
            return rect.bottom() - (y - lo) * rect.height() / (hi - lo)

        _font(p, 14 if self.training else 13)
        grid = QColor(mix(c["line"], c["muted"], 0.17))
        for i in range(round((hi - lo) / step) + 1):
            value = lo + i * step
            y = round(ymap(value))
            p.setPen(grid)
            p.drawLine(round(rect.left()) - 4, y, round(rect.right()), y)
            p.setPen(QColor(c["text"]))
            label = f"{value:.0%}" if self.percent else f"{value:g}" if self.training else f"{value:.2f}"
            _text(p, 0, y - 10, rect.left() - 9, 20, label, Qt.AlignRight | Qt.AlignVCenter)
        dx = nice_step(
            self.limit
            / (
                min(6, max(2, int(rect.width() / 92)))
                if self.training
                else min(10, max(2, int(rect.width() / 48)))
            )
        )
        for i in range(math.floor(self.limit / dx + 1e-7) + 1):
            x = round(xmap(i * dx))
            p.setPen(grid)
            p.drawLine(x, round(rect.top()), x, round(rect.bottom()) + 5)
            p.setPen(QColor(c["text"]))
            if self.marker is None or abs(x - xmap(self.marker)) > 37:
                label = number(i * dx) + ("" if self.training else " s")
                _text(p, min(x, self.width() - 25) - 30, rect.bottom() + 6, 60, 20, label)
        p.setPen(QColor(c["muted"]))
        p.drawLine(rect.bottomLeft(), rect.bottomRight())
        p.drawLine(rect.topLeft(), rect.bottomLeft())
        for _name, color, points in self.series:
            if self.training and len(points) > 2:
                _polyline(
                    p, [QPointF(xmap(x), ymap(y)) for x, y in points], mix(color, c["panel"], 0.62), 1.2
                )
                if len(points) > 4:
                    a = 0.65 if len(points) < 24 else 0.25
                    smooth = []
                    value = points[0][1]
                    for x, y in points:
                        value = a * y + (1 - a) * value
                        smooth.append((x, value))
                    points = smooth
            _polyline(
                p, [QPointF(xmap(x), ymap(y)) for x, y in points], color, 2.1 if self.training else 1.6
            )
        if self.marker is not None:
            x = xmap(self.marker)
            p.setPen(QPen(QColor(c["text"]), 1.5, Qt.DashLine))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            label = number(self.marker) if self.training else f"{self.marker:.2f} s"
            _text(p, min(x, self.width() - 35) - 35, rect.bottom() + 5, 70, 20, label)
        if self.hover is not None:
            p.setPen(QPen(QColor(c["muted"]), 1, Qt.DotLine))
            p.drawLine(QPointF(xmap(self.hover), rect.top()), QPointF(xmap(self.hover), rect.bottom()))
        p.end()


class PlaybackBar(QWidget):
    """Ruler shared by sensor episode strips and branch comparisons."""

    def __init__(self, host, kind):
        super().__init__()
        self.host = host
        self.kind = kind
        self.time = 0.0
        self.duration = 10.0
        self.marker = None
        self.setMouseTracking(True)
        self.setMinimumHeight(70)
        self.setAccessibleName(host.t("时间轴", "Timeline"))

    def bounds(self):
        return min(210, max(114, int(self.width() * 0.23))), max(1, self.width() - 50)

    def seek(self, t):
        self.time = max(0, min(t, self.duration))
        self.update()

    def _time_at(self, event):
        x, end = self.bounds()
        return self.duration * min(1.0, max(0.0, (event.position().x() - x) / max(1, end - x)))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and event.position().x() >= self.bounds()[0] - 6:
            self.host.seek(self._time_at(event))

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self.host.seek(self._time_at(event))
        else:
            self.setToolTip(
                f"{self._time_at(event):.2f} s" if event.position().x() >= self.bounds()[0] else ""
            )

    def label(self, p, glyph, text, y):
        color = self.host.colors["text"]
        compact = self.bounds()[0] < 165
        _glyph(p, glyph, color, 9 if compact else 31, y, size=15 if compact else 18)
        p.setPen(QColor(color))
        _font(p, 13 if compact else 15)
        x = 32 if compact else 65
        _text(p, x, y - 14, self.bounds()[0] - x - 5, 28, text, Qt.AlignVCenter | Qt.AlignLeft)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = self.host.colors
        p.fillRect(self.rect(), QColor(c["panel"]))
        x, end = self.bounds()
        y = min(50, max(33, int(self.height() * 0.35)))
        compact = y < 42
        length = end - x
        if self.duration <= 0 or length < 20:
            p.end()
            return

        def xmap(time):
            return x + length * time / self.duration

        step = nice_step(self.duration / min(10, max(2, int(length / 61))))
        _font(p, 12 if compact else 14)
        p.setPen(QColor(c["line"]))
        p.drawLine(0, y, self.width(), y)
        p.setPen(QColor(c["text"]))
        for i in range(math.floor(self.duration * 10 / step + 0.00001) + 1):
            xx = round(xmap(i * step / 10))
            p.drawLine(xx, y - 2, xx, y - (15 if i % 10 == 0 else 8 if i % 5 == 0 else 5))
            if (
                i % 10 == 0
                and (self.marker is None or abs(xmap(self.marker) - xx) > 36)
                and abs(xmap(self.time) - xx) >= 41
            ):
                _text(p, xx - 34, max(0, y - 43), 68, 20, f"{i * step / 10:g} s")
        if self.marker is not None and abs(xmap(self.marker) - xmap(self.time)) >= 50:
            _text(p, xmap(self.marker) - 38, max(0, y - 43), 76, 20, f"{self.marker:.2f} s")
        self.paint_tracks(p, x, end, y, xmap)
        xx = xmap(self.time)
        p.setPen(QPen(QColor(c["accent"]), 1.8))
        p.drawLine(QPointF(xx, 16), QPointF(xx, self.height() - 9))
        p.setBrush(QColor(c["accent"]))
        p.drawEllipse(QPointF(xx, y - 6), 3.4, 3.4)
        p.setPen(Qt.NoPen)
        _font(p, 13, QFont.DemiBold)
        title = f"{self.time:.2f} s"
        width = max(54, p.fontMetrics().horizontalAdvance(title) + 10)
        flag = QRectF(xx - width / 2, 0, width, 19)
        p.drawRoundedRect(flag, 3, 3)
        p.setPen(QColor(c["onAccent"]))
        p.drawText(flag, Qt.AlignCenter, title)
        p.end()
