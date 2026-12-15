"""Shared Qt palette and line art. Dimensions use desktop logical pixels."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QFontMetrics, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

ICONS = json.loads(Path(__file__).with_name("icons.json").read_text())
ICONS["brand"] = (
    '<path fill="#ae551a" stroke="none" d="M0 5h5l7 11-3 4z"/><path fill="#f8881c" stroke="none" d="M9 20h5L24 5h-6z"/>'
)
ICONS["arm"] = (
    '<path d="M3 21h17M6 20l3-8 7-7 4 1m-4-1 1 4 4 2m-11 1 4 8M7 17h6"/><circle cx="9" cy="11" r="2.6"/><circle cx="16" cy="5" r="2.6"/>'
)
ICONS["gripper"] = '<path d="M9 2v6L5 11v9h3m7-18v6l4 3v9h-3m-4-18v17M5 12h14"/>'
ICONS["base"] = '<path d="M9 3h6v11l6 2v4H3v-4l6-2zM9 14h6"/>'
ICONS["tray"] = '<path d="M2 6l2 14h16l2-14-5-3H7zM2 6h20"/>'
ICONS["play-solid"] = '<path fill="currentColor" stroke="none" d="M5 2l17 10L5 22z"/>'
ICONS["back-solid"] = '<path fill="currentColor" stroke="none" d="M4 4h2v16H4zM20 4L7 12l13 8z"/>'
ICONS["next-solid"] = '<path fill="currentColor" stroke="none" d="M18 4h2v16h-2zM4 4l13 8-13 8z"/>'


def menu_arrow():
    # Noto Sans SC has the regular triangle but not the small triangle.
    metrics = QFontMetrics(QApplication.font())
    return "▾" if metrics.inFontUcs4(ord("▾")) else "▼"


@lru_cache(maxsize=1024)
def icon(name, color=None, size=18):
    color = color or QApplication.palette().windowText().color().name()
    if isinstance(color, QColor):
        color = color.name()
    content = ICONS.get(name, ICONS["circle-help"]).replace("currentColor", color)
    svg = (
        f'<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" fill="none" stroke="{color}" '
        f'stroke-width="1.65" stroke-linejoin="round" stroke-linecap="round">{content}</svg>'
    )
    pix = QPixmap(int(size * 2), int(size * 2))
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def mix(a, b, t):
    a, b = QColor(a), QColor(b)
    return QColor(*(round(x * (1 - t) + y * t) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3]))).name()


def theme(prefs):
    dark = prefs.get("theme", "dark") == "dark"
    if prefs.get("theme") == "system":
        dark = QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    c = (
        dict(
            bg="#1D1F24",
            panel="#1D1F24",
            bar="#1F2125",
            header="#282A2E",
            gap="#1B1C20",
            line="#42444A",
            text="#EEF0F1",
            muted="#ACB2C1",
            green="#57EF8D",
            blue="#88C1F5",
            field="#202227",
            hover="#33363D",
        )
        if dark
        else dict(
            bg="#F3F4F6",
            panel="#FFFFFF",
            bar="#F3F4F6",
            header="#EEF0F3",
            gap="#E6E8EC",
            line="#D4D7DB",
            text="#24272B",
            muted="#596477",
            green="#16864D",
            blue="#2464C6",
            field="#FFFFFF",
            hover="#EAEDF2",
        )
    )
    accent = prefs.get("accent", "#F78721")
    if not QColor(accent).isValid():
        accent = "#F78721"
    if accent.upper() == "#F78721":
        c.update(
            selected="#493528" if dark else "#FCE8D7",
            accent="#F78721" if dark else "#ED741D",
            active="#F48520" if dark else "#D96010",
        )
    else:
        c.update(selected=mix(c["panel"], accent, 0.22 if dark else 0.14), accent=accent, active=accent)
    r, g, b, _ = QColor(c["accent"]).getRgbF()
    c["onAccent"] = "#151719" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.56 else "#FFFFFF"
    return c


def panel(*, horizontal=False, gap=0, margins=(0, 0, 0, 0), name=""):
    box = QWidget()
    box.setObjectName(name)
    layout = (QHBoxLayout if horizontal else QVBoxLayout)(box)
    layout.setContentsMargins(*margins)
    layout.setSpacing(gap)
    return box, layout


def line(text="", *, bold=False, size=0, color=None):
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    font = label.font()
    if size:
        font.setPixelSize(size)
    font.setWeight(font.Weight.DemiBold if bold else font.Weight.Normal)
    label.setFont(font)
    if color:
        label.setStyleSheet(f"color:{color}")
    return label


def tool(name, slot=None, *, text="", tip="", color=None, size=18, w=32, h=30):
    btn = QToolButton()
    if name:
        btn.setIcon(icon(name, color, size))
        btn.setIconSize(QSize(size, size))
    btn.setText(text)
    btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon if name else Qt.ToolButtonTextOnly)
    btn.setToolTip(tip)
    if w:
        btn.setFixedWidth(w)
    else:
        btn.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
    btn.setFixedHeight(h)
    if slot:
        btn.clicked.connect(lambda _=False: slot())
    return btn
