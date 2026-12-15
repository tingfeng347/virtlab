"""Settings controls with native focus, hit testing, and logical pixel geometry."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .common import icon, theme

SWATCHES = ("#F78721", "#EDBB45", "#54BC69", "#29C7DF", "#3978E8", "#9C57E7")
HEX = re.compile(r"#?([0-9a-fA-F]{6})")


def _circle(painter, x, y, radius, fill, outline=None, thickness=1):
    painter.setPen(QPen(QColor(outline), thickness) if outline else Qt.NoPen)
    painter.setBrush(QColor(fill))
    painter.drawEllipse(QPointF(x, y), radius, radius)


class Toggle(QAbstractButton):
    def __init__(self, checked, colors):
        super().__init__()
        self.setCheckable(True)
        self.setChecked(checked)
        self.colors = colors
        self.setFocusPolicy(Qt.StrongFocus)
        self.setFixedSize(50, 28)
        self.setCursor(Qt.PointingHandCursor)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        color = (
            self.colors["accent"]
            if self.isChecked()
            else ("#5B5D61" if QColor(self.colors["panel"]).lightness() < 128 else "#B7BBC3")
        )
        p.setPen(QPen(QColor(self.colors["text"]), 1) if self.hasFocus() else Qt.NoPen)
        p.setBrush(QColor(color))
        p.drawRoundedRect(QRectF(1, 1.5, 48, 25), 12.5, 12.5)
        _circle(p, 37 if self.isChecked() else 13, 14, 10.3, "#FFFFFF", "#20000000")


class Combo(QComboBox):
    def __init__(self, colors):
        super().__init__()
        self.colors = colors
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

    def wheelEvent(self, event):
        if self.hasFocus() and self.view().isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(self.colors["muted" if not self.isEnabled() else "text"]))
        p.translate(self.width() - 17, self.height() / 2)
        p.drawPolygon(QPolygonF([QPointF(-5, -3), QPointF(5, -3), QPointF(0, 4)]))


class BackupCount(QSpinBox):
    """Use spinbox subcontrols for native stepping and draw the two small arrows."""

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(self.palette().text())
        painter.translate(self.width() - 16, self.height() / 2)
        for side in (1, -1):
            painter.drawPolygon(
                QPolygonF([QPointF(-5, 4 * side), QPointF(5, 4 * side), QPointF(0, 10 * side)])
            )


class Swatch(QAbstractButton):
    def __init__(self, color):
        super().__init__()
        self.color = color
        self.setFixedSize(32, 34)
        self.setCheckable(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName(color)
        self.setObjectName("swatch" + color[1:])

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        _circle(p, 16, 17, 12.5, self.color, "#22000000")
        if self.isChecked() or self.hasFocus():
            _circle(p, 16, 17, 15, "transparent", self.color, 1.5)
        if self.isChecked():
            icon("check", "#FFFFFF", 18).paint(p, 7, 8, 18, 18)


class ThemeTile(QAbstractButton):
    """Tiny workbench diagram drawn in both themes around a live project preview."""

    def __init__(self, mode, text, image, colors, *, compact=False):
        super().__init__()
        self.mode = mode
        self.colors = colors
        self.image = image
        self.setText(text)
        self.setAccessibleName(text)
        self.setObjectName("theme_" + mode)
        self.setFixedHeight(148 if compact else 168)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCheckable(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)

    def sizeHint(self):
        return QSize(188, self.height())

    def _workbench(self, p, mode):
        c = theme({"theme": mode})
        p.fillRect(0, 0, 182, 122, QColor(c["panel"]))
        p.fillRect(0, 0, 182, 12, QColor(c["header"]))
        p.fillRect(0, 97, 182, 25, QColor(c["header"]))
        p.fillRect(0, 24, 31, 6, QColor(c["selected"]))
        for y in range(15, 87, 7):
            p.fillRect(5, y, 3, 3, QColor(c["muted"]))
            p.fillRect(11, y, 11 + (y % 7), 1, QColor(c["muted"]))
            if y < 70:
                for x in (147, 157, 167):
                    p.fillRect(x, y, 8, 4, QColor(c["line"]))
        for x in range(6, 90, 12):
            p.fillRect(x, 4, 8, 2, QColor(c["muted"]))
        p.fillRect(25, 10, 12, 2, QColor(c["accent"]))
        p.fillRect(95, 3, 3, 4, QColor(c["accent"]))
        for y in (100, 107, 115):
            p.fillRect(1, y, 180, 1, QColor(c["line"]))
        p.fillRect(86, 99, 1, 22, QColor(c["accent"]))
        p.fillRect(83, 99, 7, 3, QColor(c["accent"]))
        if not self.image.isNull():
            p.drawPixmap(31, 12, 112, 84, self.image)
        if mode == "light":
            p.fillRect(31, 12, 112, 84, QColor(255, 255, 255, 42))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        r = QRectF(3, 3, self.width() - 6, self.height() - 45)
        clip = QPainterPath()
        clip.addRoundedRect(r, 4, 4)
        p.save()
        p.setClipPath(clip)
        p.translate(r.topLeft())
        p.scale(r.width() / 182, r.height() / 122)
        self._workbench(p, "dark" if self.mode == "system" else self.mode)
        if self.mode == "system":
            p.setClipPath(_diagonal(), Qt.IntersectClip)
            self._workbench(p, "light")
        p.restore()
        active = self.isChecked()
        p.setPen(
            QPen(QColor(self.colors["accent"] if active else self.colors["line"]), 2.5 if active else 1)
        )
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(r, 4, 4)
        if active:
            _circle(p, r.right() - 17, 20, 12, self.colors["accent"])
            icon("check", "#FFFFFF", 18).paint(p, int(r.right() - 26), 11, 18, 18)
        p.setPen(QColor(self.colors["active" if self.hasFocus() else "text"]))
        p.drawText(0, self.height() - 40, self.width(), 29, Qt.AlignCenter, self.text())


def _diagonal():
    path = QPainterPath()
    path.moveTo(0, 0)
    path.lineTo(142, 0)
    path.lineTo(45, 122)
    path.lineTo(0, 122)
    path.closeSubpath()
    return path


def thumbnail(host):
    run = getattr(host, "ui", {}).get("debug")
    if run:
        try:
            image = host.picture(run, 4.2, "viewport", 280, 210)
            if not image.isNull():
                return image
        except (OSError, RuntimeError, ValueError, KeyError):
            pass
    return QPixmap(str(Path(__file__).with_name("thumbs") / "panda.png"))


class ColorField(QLineEdit):
    requested = Signal()

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton and not self.hasSelectedText():
            self.requested.emit()


class ColorPlane(QWidget):
    changed = Signal(float, float)

    def __init__(self, hue_only=False):
        super().__init__()
        self.hue_only = hue_only
        self.setFixedHeight(22 if hue_only else 130)
        self.h = 0.6
        self.s = self.v = 1.0
        self.setCursor(Qt.CrossCursor)
        self.setFocusPolicy(Qt.StrongFocus)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        g = QLinearGradient(0, 0, w, 0)
        p.setPen(Qt.NoPen)
        if self.hue_only:
            for i in range(7):
                g.setColorAt(i / 6, QColor.fromHsvF(i / 6, 1, 1))
            p.setBrush(g)
            p.drawRoundedRect(QRectF(0, 5, w, h - 10), 6, 6)
            x, y = max(8, min(w - 8, self.h * w)), h / 2
            _circle(p, x, y, 8, QColor.fromHsvF(self.h, 1, 1), "#FFFFFF", 2)
        else:
            g.setColorAt(0, Qt.white)
            g.setColorAt(1, QColor.fromHsvF(self.h, 1, 1))
            p.setBrush(g)
            p.drawRoundedRect(self.rect(), 5, 5)
            b = QLinearGradient(0, 0, 0, h)
            b.setColorAt(0, QColor(0, 0, 0, 0))
            b.setColorAt(1, Qt.black)
            p.setBrush(b)
            p.drawRoundedRect(self.rect(), 5, 5)
            x, y = max(7, min(w - 7, w * self.s)), max(7, min(h - 7, h * (1 - self.v)))
            _circle(p, x, y, 6.5, "transparent", "#70000000", 3)
            _circle(p, x, y, 6.5, "transparent", "#FFFFFF", 1.7)

    def _pick(self, x, y):
        self.changed.emit(max(0, min(x, 1)), max(0, min(y, 1)))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._pick(
                event.position().x() / (self.width() - 1), event.position().y() / (self.height() - 1)
            )

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self.mousePressAt(event.position())

    def mousePressAt(self, pos):
        self._pick(pos.x() / (self.width() - 1), pos.y() / (self.height() - 1))

    def keyPressEvent(self, event):
        delta = {
            Qt.Key_Left: (-0.01, 0),
            Qt.Key_Right: (0.01, 0),
            Qt.Key_Up: (0, -0.01),
            Qt.Key_Down: (0, 0.01),
        }.get(event.key())
        if delta:
            self._pick((self.h if self.hue_only else self.s) + delta[0], 1 - self.v + delta[1])
        else:
            super().keyPressEvent(event)


class ColorPicker(QDialog):
    """Transient HSV picker. Esc or clicks outside only roll back this popover."""

    preview = Signal(str)

    def __init__(self, parent, initial, *, compact=False):
        super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint)
        self.setObjectName("colorPicker")
        self.setAttribute(Qt.WA_TranslucentBackground)
        self._plane_height = 118 if compact else 130
        self.setFixedSize(248, self._plane_height + 90)
        self.initial = self.value = initial
        self._accepted = False
        c = parent.colors
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        pane = QWidget()
        pane.setObjectName("pickerSurface")
        layout.addWidget(pane)
        v = QVBoxLayout(pane)
        v.setContentsMargins(11, 11, 11, 11)
        v.setSpacing(5)
        self.plane = ColorPlane()
        self.slider = ColorPlane(True)
        v.addWidget(self.plane)
        v.addWidget(self.slider)
        footer = QHBoxLayout()
        footer.setSpacing(9)
        self.patch = QLabel()
        self.patch.setFixedSize(32, 31)
        self.field = QLineEdit(initial)
        self.field.setObjectName("pickerHex")
        self.field.setMaxLength(7)
        self.field.setFixedHeight(32)
        self.confirm = QPushButton(parent.t("确定", "OK"))
        self.confirm.setObjectName("pickerOk")
        self.confirm.setDefault(True)
        self.confirm.setFixedSize(67, 32)
        footer.addWidget(self.patch)
        footer.addWidget(self.field, 1)
        footer.addWidget(self.confirm)
        v.addLayout(footer)
        self.error = QLabel(parent.t("请输入六位 HEX 颜色", "Enter a six-digit HEX color"))
        self.error.setObjectName("prefsError")
        self.error.setFixedHeight(16)
        self.error.hide()
        v.addWidget(self.error)
        self.confirm.clicked.connect(self.accept)
        self.field.textEdited.connect(self._typed)
        self.plane.changed.connect(self._plane)
        self.slider.changed.connect(self._hue)
        self.setStyleSheet(f"""
            QWidget#pickerSurface {{background:{c["panel"]};border:1px solid {c["line"]};border-radius:8px}}
            QLineEdit#pickerHex {{padding:1px 5px;font-size:16px}}
        """)
        self._typed(initial)

    def _plane(self, s, y):
        self.plane.s, self.plane.v = s, 1 - y
        self._refresh(True)

    def _hue(self, h, _):
        self.plane.h = h
        self._refresh(True)

    def _typed(self, text):
        if match := HEX.fullmatch(text):
            h, self.plane.s, self.plane.v, _ = QColor("#" + match[1]).getHsvF()
            if h >= 0:
                self.plane.h = h
            self._refresh(False)
        else:
            self.confirm.setEnabled(False)
            self.field.setStyleSheet("border:1px solid #D45B49")
            self.error.show()
            self.plane.setFixedHeight(self._plane_height - 21)

    def _refresh(self, write):
        self.slider.h = self.plane.h
        for box in (self.slider, self.plane):
            box.update()
        self.value = QColor.fromHsvF(self.plane.h, self.plane.s, self.plane.v).name().upper()
        self.confirm.setEnabled(True)
        self.field.setStyleSheet("")
        self.error.hide()
        self.plane.setFixedHeight(self._plane_height)
        if write:
            self.field.setText(self.value)
        c = theme({"theme": self.parent().draft["theme"], "accent": self.value})
        self.patch.setStyleSheet(
            f"background:{self.value};border-radius:4px;border:1px solid {c['line']}"
        )
        self.confirm.setStyleSheet(
            f"background:{c['accent']};color:{c['onAccent']};font-size:16px;padding:0;border-radius:4px"
        )
        if self.isVisible():
            self.preview.emit(self.value)

    def accept(self):
        if self.confirm.isEnabled():
            self._accepted = True
            super().accept()

    def hideEvent(self, event):
        self.preview.emit(self.value if self._accepted else self.initial)
        super().hideEvent(event)
