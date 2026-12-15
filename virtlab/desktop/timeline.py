"""Interactive time ruler in simulation seconds, with true end-effector and jaw data."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QPlainTextEdit, QWidget

from .common import icon, panel, tool


def _timestamp(t):
    # High-rate control can put several distinct commands in one hundredth.
    return f"{t:.2f} s" if abs(t - round(t, 2)) < 1e-8 else f"{t:.4f} s"


class Timeline(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self._track_cache = None
        self._commands = []
        definition = {}
        if host.recording:
            definition = host.teleop.episode.definition
        elif host.ui.get("debug"):
            definition = host.media.run(host.ui["debug"])["definition"]
        self._manual_since = None
        if definition.get("controller") == "manual":
            self._manual_since = (
                definition.get("at", 0) if definition.get("modification", {}).get("manual") else 0
            )
        self.setMinimumHeight(76)
        self.setMouseTracking(True)
        self.setObjectName("timeline")

    def bounds(self):
        return min(210, max(120, int(self.width() * 0.23))), self.width() - 42

    def _command_at(self, pos):
        def distance(mark):
            return (mark[0] - pos).manhattanLength()

        mark = min(self._commands, key=distance, default=None)
        return mark if mark and distance(mark) <= 7 else None

    def mousePressEvent(self, event):
        mark = self._command_at(event.position())
        if mark and not self.host.recording:
            self.host.seek(mark[1])
        else:
            self.move_head(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self.move_head(event)
        else:
            mark = self._command_at(event.position())
            if mark:
                _, when, closing = mark
                t = self.host.t
                name = t("夹紧指令", "Close command") if closing else t("松开指令", "Open command")
                self.setToolTip(f"{name} · {_timestamp(when)}")
                return
            x, end = self.bounds()
            t = (event.position().x() - x) / (end - x) * self.host.duration()
            self.setToolTip(f"{t:.2f} s" if x <= event.position().x() <= end else "")

    def move_head(self, event):
        x, end = self.bounds()
        if event.position().x() >= x - 8 and not self.host.recording:
            self.host.seek((event.position().x() - x) / (end - x) * self.host.duration())

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        host = self.host
        c = host.colors
        x, end = self.bounds()
        length = end - x
        duration = host.duration() or 0.02
        height = self.height()
        tick = min(50, int(height * 0.37))
        row = min(36, int((height - tick - 4) / 2))
        data = host.frames
        active = c["accent"]
        p.setPen(QColor(c["line"]))
        for y in (tick, tick + row, tick + row * 2):
            p.drawLine(0, y, self.width(), y)
        p.drawLine(x, tick - 18, x, tick + row * 2)
        p.setPen(QColor(c["text"]))
        font = p.font()
        font.setPixelSize(14)
        p.setFont(font)
        t = host.current_time()
        px = x + length * min(t / duration, 1)
        major = next((step for step in (1, 2, 5, 10, 15, 30, 60) if step * length / duration >= 63), 60)
        for n in range(int(10 * duration / major) + 1):
            xx = round(x + n * major * 0.1 / duration * length)
            p.drawLine(xx, tick - 1, xx, tick - (13 if n % 10 == 0 else 7 if n % 5 == 0 else 5))
            if n % 10 == 0 and abs(xx - px) > 46:
                p.drawText(
                    QRectF(xx - 33, max(0, tick - 40), 66, 20), Qt.AlignCenter, f"{n // 10 * major} s"
                )
        # Recorded tracks are immutable. Keep the playhead and time labels
        # live while avoiding a full path rasterization on every scrub.
        if host.recording:
            self._tracks(p, x, length, tick, row, duration)
        else:
            ratio = self.devicePixelRatioF()
            key = (
                id(data),
                len(data),
                duration,
                host.selection,
                host.other_robot,
                self.width(),
                height,
                ratio,
                self.font().key(),
                host.prefs["lang"],
                c["text"],
                c["blue"],
                c["muted"],
            )
            if self._track_cache is None or key != self._track_cache[0]:
                image = QPixmap(self.size() * ratio)
                image.setDevicePixelRatio(ratio)
                image.fill(Qt.transparent)
                brush = QPainter(image)
                try:
                    brush.setRenderHint(QPainter.Antialiasing)
                    brush.setFont(self.font())
                    self._tracks(brush, x, length, tick, row, duration)
                finally:
                    brush.end()
                self._track_cache = (key, image)
            p.drawPixmap(0, 0, self._track_cache[1])
        p.setPen(QPen(QColor(active), 1.8))
        p.drawLine(QPointF(px, 18), QPointF(px, tick + 2 * row))
        p.setBrush(QColor(active))
        p.drawEllipse(QPointF(px, tick - 6), 3.5, 3.5)
        p.setPen(Qt.NoPen)
        font.setPixelSize(13)
        font.setBold(True)
        p.setFont(font)
        label = _timestamp(t)
        width = max(64 if t >= 100 else 54, p.fontMetrics().horizontalAdvance(label) + 10)
        rect = QRectF(px - width / 2, 1, width, 19)
        p.drawRoundedRect(rect, 4, 4)
        p.setPen(QColor(c["onAccent"]))
        p.drawText(rect, Qt.AlignCenter, label)
        p.end()

    def _tracks(self, p, x, length, tick, row, duration):
        host = self.host
        self._commands.clear()
        c, data, font = host.colors, host.frames, p.font()
        robot = host.other_robot
        tracks = [
            ("trending-up", host.t("末端轨迹", "Tool height"), "ee", c["blue"]),
            ("gripper", host.t("夹爪开合", "Grip width"), "grip", c["muted"]),
        ]
        if robot and data and "hand" in data[0]:
            tracks = [
                ("trending-up", host.t("末端轨迹", "Hand height"), "hand", c["blue"]),
                ("gripper", host.t("夹爪开合", "Grip width"), "gripper", c["muted"]),
            ]
        elif robot:
            tracks = [
                ("activity", host.t("机身高度", "Body height"), "height", c["blue"]),
                ("waves", host.t("关节位置", "Joint angle"), "axis", c["muted"]),
            ]
        for i, (glyph, title, key, color) in enumerate(tracks):
            y = tick + i * row
            compact = x < 190
            icon(glyph, c["text"], 18).paint(p, 8 if compact else 30, round(y + row / 2 - 9), 18, 18)
            p.setPen(QColor(c["text"]))
            font.setPixelSize(13 if compact else 15)
            p.setFont(font)
            start = 31 if compact else 64
            p.drawText(QRectF(start, y, x - start - 2, row), Qt.AlignVCenter | Qt.AlignLeft, title)
            if not data:
                continue
            if key in ("ee", "hand"):
                values = [f.get(key, [0, 0, 0])[2] for f in data]
            elif key == "axis":
                index = next(
                    (j["qpos"] for j in host.robot["joints"] if j["name"] == host.selection), None
                )
                values = [
                    f["qpos"][index if index is not None else 7 if len(f["qpos"]) > 7 else 0]
                    if f["qpos"]
                    else 0
                    for f in data
                ]
            else:
                values = [f.get(key, 0) for f in data]
            low, high = min(values), max(values)
            curve = QPainterPath()
            marks = []
            for j, (v, f) in enumerate(zip(values, data)):
                xx = x + length * f["time"] / duration
                yy = y + row * 0.78 - (v - low) / max(1e-9, high - low) * row * 0.56
                if not j:
                    curve.moveTo(xx, yy)
                else:
                    curve.lineTo(xx, yy)
                if key == "grip" and self._manual_since is not None:
                    # The outgoing action occurs at this frame. The measured
                    # jaw width reacts later and may be limited by the cube.
                    before, after = f.get("previous_action"), f.get("action")
                    if f["time"] >= self._manual_since and before and after and before[3] != after[3]:
                        marks.append((xx, yy))
                        self._commands.append((QPointF(xx, yy), f["time"], after[3] < before[3]))
                elif (
                    j > 0
                    and int(f["time"] + 0.001) % 2 == 1
                    and int(f["time"] + 0.001) != int(data[j - 1]["time"] + 0.001)
                ):
                    marks.append((xx, yy))
            p.setPen(QPen(QColor(color), 1.55))
            p.setBrush(Qt.NoBrush)
            p.drawPath(curve)
            p.setBrush(QColor(c["text"]))
            for xx, yy in marks:
                p.drawPolygon(
                    QPolygonF(
                        [
                            QPointF(xx - 4, yy),
                            QPointF(xx, yy - 4),
                            QPointF(xx + 4, yy),
                            QPointF(xx, yy + 4),
                        ]
                    )
                )


def bottom(host):
    widget, layout = panel(name="dock")
    header, row = panel(horizontal=True, name="header", margins=(10, 0, 14, 0), gap=12)
    header.setFixedHeight(36)
    timeline = Timeline(host)
    log = QPlainTextEdit()
    log.setReadOnly(True)
    log.setPlainText(
        "\n".join(
            f"{e['created'][:19]}    {e['actor']}    {e['action']}    {e['data'].get('id', '')}"
            for e in host.project.events(100)
        )
    )

    def switch(show):
        timeline.setVisible(not show)
        log.setVisible(show)
        for b, selected in ((a, not show), (b_log, show)):
            b.setStyleSheet(
                "border-radius:0; border-bottom:3px solid "
                + (host.colors["active"] if selected else "transparent")
            )

    a = tool(None, lambda: switch(False), text=host.t("时间轴", "Timeline"), w=82, h=36)
    b_log = tool(None, lambda: switch(True), text=host.t("日志", "Logs"), w=65, h=36)
    row.addWidget(a)
    row.addWidget(b_log)
    row.addStretch()
    button = tool(
        "git-branch",
        lambda: host.branch(host.ui.get("debug"), host.current_time()),
        text=host.t(" 新建分支", " Branch"),
        w=116,
        h=34,
    )
    button.setEnabled(not host.other_robot and bool(host.ui.get("debug")) and not host.recording)
    row.addWidget(button)
    layout.addWidget(header)
    layout.addWidget(timeline, 1)
    layout.addWidget(log, 1)
    switch(False)
    return widget, timeline
