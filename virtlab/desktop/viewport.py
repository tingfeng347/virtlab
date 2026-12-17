"""Interactive Scene / Debug viewport using the exact saved MuJoCo poses."""

from __future__ import annotations

import math
from functools import partial

import mujoco as mj
import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QFrame, QMenu, QSizePolicy, QToolButton, QWidget

from ._view_render import ViewRenderer, default_view
from .common import icon, menu_arrow

_AXIS = ("#FA5349", "#68D467", "#4A92FF")
_TOOLS = (
    ("select", "mouse-pointer-2", "选择", "Select"),
    ("move", "move", "移动", "Move"),
    ("rotate", "rotate-cw", "旋转", "Rotate"),
    ("measure", "ruler", "测量", "Measure"),
    ("camera", "camera", "相机", "Camera"),
)


def _length(point):
    return math.hypot(point.x(), point.y())


def _arrow(painter, start, end, color, width, tip):
    delta = end - start
    length = _length(delta)
    if length < 2:
        return
    tangent = delta / length
    normal = QPointF(-tangent.y(), tangent.x())
    head = end - tangent * tip
    painter.setPen(QPen(color, width))
    painter.drawLine(start, head + tangent)
    painter.setPen(Qt.NoPen)
    painter.setBrush(color)
    painter.drawPolygon(QPolygonF([end, head + normal * tip * 0.47, head - normal * tip * 0.47]))


class Viewport(QWidget):
    def __init__(self, host, mode):
        super().__init__()
        self.host, self.mode, self.tr2 = host, mode, host.t
        self.setObjectName("viewport")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(140, 125)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.renderer = self.frame = self.view = self.drag = self.preview = None
        self._surface_key = self._surface = None
        self.error = ""
        self.measurements = []
        self.handles = {}
        self.image = QImage()
        self.active = "select"
        self._disposed = False
        self._frame_pending = self._draw_dirty = False
        self.displayed_time = None
        # Counts describe observer work only; no control or simulation clock
        # depends on how many display requests are combined.
        self.draw_stats = dict(requested=0, coalesced=0, completed=0, hidden=0)
        self._draw_timer = QTimer(self)
        self._draw_timer.setSingleShot(True)
        self._draw_timer.timeout.connect(self._flush_draw)
        self._toolbar()

    @property
    def selected(self):
        return self.host.ui.get(self.mode + "_selection", getattr(self.host, "selection", None))

    @property
    def editable(self):
        return self.mode == "scene" and self.renderer and self.renderer.panda

    def _toolbar(self):
        c = self.host.colors
        backdrop = c["panel"] if QColor(c["panel"]).lightnessF() > 0.5 else "#25262A"
        self.menus = []
        for i, show in enumerate((self._projection_menu, self._style_menu)):
            button = QToolButton(self)
            button.setObjectName(("projection", "displayStyle")[i])
            button.setStyleSheet(
                f"QToolButton{{background:{backdrop};color:{c['text']};border-radius:4px;padding:0 4px}}"
                "QToolButton[compact=true]{font-size:13px;padding:0 1px}"
                f"QToolButton:hover{{background:{c['hover']}}}"
            )
            button.clicked.connect(show)
            self.menus.append(button)
        self.strip = QFrame(self)
        self.strip.setObjectName("viewTools")
        self.strip.setStyleSheet(
            f"QFrame#viewTools{{background:{backdrop};border-radius:4px}}"
            "QToolButton{background:transparent;border-radius:4px;border:1px solid transparent}"
            f"QToolButton:hover{{background:{c['hover']}}}"
            f"QToolButton:checked{{border:2px solid {c['accent']}}}"
        )
        self.buttons = {}
        for i, (name, glyph, zh, en) in enumerate(_TOOLS):
            button = QToolButton(self.strip)
            button.setObjectName(f"view-{name}")
            button.setAccessibleName(self.tr2(zh, en))
            button.setToolTip(self.tr2(zh, en))
            button.setCheckable(name != "camera")
            button.setIcon(icon(glyph, c["text"], 22))
            button.setIconSize(QSize(22, 22))
            button.setGeometry(4, 4 + 39 * i, 35, 36)
            button.clicked.connect(partial(self._button, name))
            self.buttons[name] = button
        self.buttons["select"].setChecked(True)
        self.strip.setGeometry(12, 59, 43, 198)
        self._labels()

    def _labels(self):
        view = self.view or {}
        t = self.tr2
        label = t("正交", "Ortho") if view.get("ortho") else t("透视", "Perspective")
        if view.get("camera"):
            label = t("相机", "Camera")
        style = {
            "solid": t("实体", "Solid"),
            "wire": t("线框", "Wireframe"),
            "collision": t("碰撞", "Collisions"),
            "joint": t("关节", "Joints"),
        }[view.get("style", "solid")]
        compact = self.width() < max(850, self.height() * 1.35)
        x = 8 if compact else 12
        arrow = menu_arrow()
        for button, text in zip(self.menus, [label, style], strict=True):
            if button.property("compact") != compact:
                button.setProperty("compact", compact)
                button.style().unpolish(button)
                button.style().polish(button)
            button.setToolTip(text)
            button.setAccessibleName(text)
            if compact:
                short = {"Perspective": "Persp", "Wireframe": "Wire", "Collisions": "Coll."}
                button.setText(short.get(text, text) + " " + arrow)
            else:
                button.setText(text + "   " + arrow)
            width = max(
                54 if compact else 79,
                button.fontMetrics().horizontalAdvance(button.text()) + (8 if compact else 22),
            )
            button.setGeometry(x, 14, width, 27)
            x += width + (5 if compact else 11)
        self.menus[1].setVisible(
            not self.menus[0].isHidden() and self.width() > self.menus[1].geometry().right() + 4
        )

    def _button(self, name, _checked=False):
        if name == "camera":
            self._camera_menu()
        else:
            self.tool(name)

    def _menu(self, button, entries):
        menu = QMenu(self)
        menu.setAttribute(Qt.WA_DeleteOnClose)
        for item in entries:
            if item is None:
                menu.addSeparator()
                continue
            title, fn = item[:2]
            action = menu.addAction(title)
            if len(item) == 3:
                action.setCheckable(True)
                action.setChecked(bool(item[2]))
            action.triggered.connect(lambda _=False, fn=fn: fn())
        menu.popup(button.mapToGlobal(QPoint(0, button.height() + 2)))

    def _projection_menu(self):
        if not self.view:
            return
        t = self.tr2
        self._menu(
            self.menus[0],
            [
                (t("透视", "Perspective"), partial(self._change, ortho=False), not self.view["ortho"]),
                (t("正交", "Orthographic"), partial(self._change, ortho=True), self.view["ortho"]),
                None,
                (t("前视", "Front"), partial(self._change, azimuth=90.0, elevation=0.0)),
                (t("顶视", "Top"), partial(self._change, azimuth=90.0, elevation=-89.99)),
                (t("右视", "Right"), partial(self._change, azimuth=180.0, elevation=0.0)),
                (t("聚焦所选", "Frame selection"), partial(self.tool, "focus")),
                (t("恢复视角", "Reset view"), self.reset_view),
            ],
        )

    def _style_menu(self):
        if not self.view:
            return
        t = self.tr2
        entries = [
            (label, partial(self._change, style=k), self.view["style"] == k)
            for k, label in (
                ("solid", t("实体", "Solid")),
                ("wire", t("线框", "Wireframe")),
                ("collision", t("碰撞体", "Collisions")),
                ("joint", t("关节轴", "Joint axes")),
            )
        ]
        entries.append(None)
        for key, label in (
            ("grid", t("显示网格", "Grid")),
            ("shadows", t("阴影", "Shadows")),
            ("ao", t("环境光遮蔽", "Ambient occlusion")),
        ):
            checked = self._prefs().get(key, key != "ao")
            entries.append((label, partial(self._toggle, key, not checked), checked))
        self._menu(self.menus[1], entries)

    def _camera_menu(self):
        if not self.renderer:
            return
        t = self.tr2
        entries = [(t("恢复视角", "Reset view"), self.reset_view)]
        labels = {
            "camera": self.host.scene.get("camera", {}).get("name", "Camera"),
            "wrist": t("腕部相机", "Wrist camera"),
            "overhead": t("俯视相机", "Overhead camera"),
        }
        for i in range(self.renderer.model.ncam):
            name = self.renderer.model.camera(i).name
            if name and name != "viewport":
                entries.append(
                    (
                        labels.get(name, name),
                        partial(self._change, camera=name),
                        self.view.get("camera") == name,
                    )
                )
        self._menu(self.buttons["camera"], entries)

    def _prefs(self):
        # Local display toggles persist through a language/theme rebuild. A
        # global setting taking the same value releases the local override.
        overrides = (self.view or {}).get("overrides", {})
        for key in tuple(overrides):
            if overrides[key] == self.host.prefs.get(key, key != "ao"):
                del overrides[key]
        return {**self.host.prefs, **overrides}

    def _toggle(self, key, value):
        self.view.setdefault("overrides", {})[key] = value
        self._request_draw()

    def _change(self, **params):
        if "style" not in params:
            self.view.pop("camera", None)
        self.view.update(params)
        self._labels()
        self._request_draw()

    def _initial_view(self):
        r = self.renderer
        return default_view(r.model, r.data, tabletop=r.panda and self.mode in ("scene", "debug"))

    def reset_view(self):
        if self.renderer:
            self._update_frame()
            self._change(**self._initial_view())
            self.view.pop("camera", None)
            self._labels()

    def sync_positions(self):
        # MSAA overrides can leave the viewport with a private model copy.
        r = self.renderer
        if r and r.model is not r.source:
            r.model.body_pos[:] = r.source.body_pos

    def display(self, model, frame):
        """Display a frame without stepping the world or touching its data."""
        if self._disposed:
            return
        try:
            if not self.renderer or self.renderer.source is not model:
                if self.renderer:
                    self.renderer.close()
                    self.renderer = None
                self.renderer = ViewRenderer(
                    model, self.host.prefs, tabletop=self.mode in ("scene", "debug")
                )
                # The initial camera needs the first pose immediately. Further
                # display requests replay only the final pose of the burst.
                self.renderer.update(frame)
                self._frame_pending = False
                family = "table" if self.renderer.panda else "robot"
                key = f"{self.mode}_{family}_view"
                self.view = self.host.ui.setdefault(key, self._initial_view())
                self._labels()
                self.measurements.clear()
                self.drag = self.preview = None
            else:
                self._frame_pending = True
            self.frame = frame
            self._request_draw()
        except Exception as exc:
            self._failed(exc)

    def _request_draw(self):
        if not self.renderer or self._disposed:
            return
        self.draw_stats["requested"] += 1
        self.draw_stats["coalesced"] += int(self._draw_dirty)
        self._draw_dirty = True
        if not self.isVisible() or self.window().isMinimized():
            self.draw_stats["hidden"] += 1
            return
        if not self._draw_timer.isActive():
            self._draw_timer.start(0)

    def _flush_draw(self):
        if self.isVisible() and not self.window().isMinimized():
            self._draw()

    def _update_frame(self):
        if self.renderer and self._frame_pending:
            self.renderer.update(self.frame)
            self._frame_pending = False

    def _failed(self, exc):
        self.image = QImage()
        self.error = self.tr2("视口无法显示", "Viewport unavailable") + " · " + str(exc)
        self.update()

    def _draw(self):
        # Explicit screenshots and picking may consume the same request before
        # Qt dispatches its timer. Do not render it a second time afterward.
        self._draw_timer.stop()
        if not self.renderer or self._disposed or not self.frame:
            return
        self._draw_dirty = False
        try:
            r, key = self.renderer, self.selected
            self._update_frame()
            # Only the scene and debug pages have a visibility tree. Import
            # previews and replay records may refer to entirely different worlds.
            hidden = self.host.ui.get("hidden", []) if self.mode in ("scene", "debug") else []
            pixels = r.draw(
                (max(1, self.width()), max(1, self.height())),
                self.view,
                self._prefs(),
                hidden,
                self.preview,
            )
            if self.mode == "scene" and key and key != "project" and key not in hidden:
                r.outline(pixels, key, QColor(self.host.colors["accent"]).getRgb()[:3])
            self.image = QImage(pixels.data, r.w, r.h, pixels.strides[0], QImage.Format_RGB888).copy()
            self.error = ""
            self.displayed_time = self.frame.get("time")
            self.draw_stats["completed"] += 1
            self.update()
        except Exception as exc:
            self._failed(exc)

    def dispose(self):
        self._disposed = True
        self._surface_key = self._surface = None
        self.drag = self.preview = None
        self._draw_timer.stop()
        if self.renderer:
            self.renderer.close()
            self.renderer = None
        self.image = QImage()

    def closeEvent(self, event):
        self.dispose()
        super().closeEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        if self._draw_dirty or self.image.isNull():
            self._request_draw()

    def hideEvent(self, event):
        self._draw_timer.stop()
        super().hideEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.strip.setVisible(self.height() > 260)
        self._labels()
        self._request_draw()

    def _pivot(self, key):
        if self.preview and key == self.preview[0] and "position" in self.preview[2]:
            return np.asarray(self.preview[2]["position"])
        r = self.renderer
        if key in ("project", "robot"):
            return r.model.stat.center.copy()
        if key == "camera" and r.panda:
            return r.data.camera("camera").xpos.copy()
        name = (
            {"panda": "link0", "base": "link0", "arm": "link4", "gripper": "hand"}.get(key, key)
            if r.panda
            else key
        )
        if not name:
            return None
        body = mj.mj_name2id(r.model, mj.mjtObj.mjOBJ_BODY, name)
        if body < 0:
            joint = mj.mj_name2id(r.model, mj.mjtObj.mjOBJ_JOINT, name)
            return r.data.xanchor[joint].copy() if joint >= 0 else None
        return r.data.xpos[body].copy()

    def tool(self, name):
        if name == "focus":
            if self.renderer:
                self._update_frame()
                pivot = self._pivot(self.selected)
                if self.selected == "panda" and self.renderer.panda:
                    pivot += [0, 0, 0.34]
                if pivot is not None:
                    dims = self.host.scene.get(self.selected, {}).get("size", [0.4])
                    self._change(target=pivot.tolist(), distance=max(0.22, 2.5 * max(dims)))
            return
        if name not in ("select", "move", "rotate", "scale", "measure"):
            return
        self.active = name
        self.drag = self.preview = None
        if name != "measure":
            self.measurements.clear()
        for key, button in self.buttons.items():
            button.setChecked(key == name or (key == "move" and name == "scale"))
        self.buttons["move"].setIcon(
            icon("scale-3d" if name == "scale" else "move", self.host.colors["text"], 22)
        )
        self.setCursor(Qt.CrossCursor if name == "measure" else Qt.ArrowCursor)
        self._request_draw()

    def _display_image(self):
        # Qt's smooth raster scaling can round differently for each dirty
        # rectangle. Scale once in device pixels so partial paints only copy.
        ratio = self.devicePixelRatioF()
        size = QSize(math.ceil(self.width() * ratio), math.ceil(self.height() * ratio))
        key = self.image.cacheKey(), size, ratio
        if self._surface_key != key:
            image = self.image.scaled(size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            image.setDevicePixelRatio(ratio)
            self._surface = image
            self._surface_key = key
        return self._surface

    def paintEvent(self, _event):
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        if self.image.isNull() or not self.renderer or not self.renderer.projection:
            q.fillRect(self.rect(), QColor(self.host.colors["panel"]))
            q.setPen(QColor(self.host.colors["muted"]))
            q.drawText(
                self.rect().adjusted(60, 50, -20, -20), Qt.AlignCenter | Qt.TextWordWrap, self.error
            )
            q.end()
            return
        q.drawImage(QPoint(0, 0), self._display_image())
        self.handles = {}
        proj = self.renderer.projection
        if self.width() > 330 and self.height() > 135:
            inset, radius = (54, 30) if self.mode == "experiments" else (75, 42)
            origin = QPointF(self.width() - inset, inset)
            self._axes(q, origin, radius, label=True)
        if self.renderer.panda and self._prefs().get("grid", True) and not self.view.get("camera"):
            self._labels_grid(q)
        if self.mode == "scene":
            key = self.selected
            hidden = self.host.ui.get("hidden", [])
            if (
                self.editable
                and key in self.host.scene
                and key not in hidden
                and self.active != "measure"
            ):
                pivot = self._pivot(key)
                center = proj.point(pivot) if pivot is not None else None
                if center is not None:
                    self._axes(q, center, 78, label=False)
        elif self.renderer.panda:
            self._trajectory(q)
        if self.measurements:
            self._ruler(q)
        q.end()

    def _labels_grid(self, q):
        q.save()
        font = q.font()
        font.setPixelSize(13)
        q.setFont(font)
        q.setPen(QColor("#E1E5EB"))
        for x, y in ((-0.35, 0), (-0.35, 0.5), (1.1, 0.5), (1.1, 1.0)):
            world = np.array([x, y, 0.0])
            point = self.renderer.projection.point(world)
            if point is None or self.renderer.occluded(point, world):
                continue
            box = QRectF(point.x() - 21, point.y() - 9, 42, 18)
            if self.rect().contains(box.toRect()):
                q.drawText(box, Qt.AlignCenter, f"{y:.1f} m" if y else "0 m")
        q.restore()

    def _axes(self, q, center, radius, *, label):
        p = self.renderer.projection
        q.save()
        font = q.font()
        font.setPixelSize(14)
        q.setFont(font)
        for axis, color in enumerate(_AXIS):
            direction = QPointF(float(p.right[axis]), -float(p.up[axis]))
            length = _length(direction)
            if length < 0.015:
                continue
            unit = direction / length
            end = center + unit * radius * max(0.6, length)
            _arrow(q, center, end, QColor(color), 1.75 if label else 3, 10 if label else 16)
            if label:
                anchor = end + unit * 10
                q.setPen(QColor("#F4F6FA"))
                q.drawText(QRectF(anchor.x() - 8, anchor.y() - 10, 16, 20), Qt.AlignCenter, "XYZ"[axis])
            else:
                self.handles[axis] = (center, end)
        if not label:
            q.setPen(Qt.NoPen)
            q.setBrush(QColor("#F4F5F7"))
            q.drawEllipse(center, 5, 5)
        q.restore()

    def _trajectory(self, q):
        hidden = self.host.ui.get("hidden", [])
        if "cube" in hidden or "bin" in hidden:
            return
        frame = self.frame
        if frame.get("cube") is None or frame.get("ee") is None:
            return
        cube = np.asarray(frame["cube"])
        if cube[2] < 0.058 or np.linalg.norm(np.subtract(frame["ee"], cube)) > 0.046:
            return
        p = self.renderer.projection
        start = p.point(cube)
        bin_body = self.renderer.data.body("bin")
        height = self.host.scene["bin"]["size"][2]
        goal = bin_body.xpos + bin_body.xmat.reshape(3, 3)[:, 2] * (height * 0.38)
        end = p.point(goal)
        if start is None or end is None or _length(end - start) < 40:
            return
        sign = 1 if end.x() >= start.x() else -1
        start += QPointF(sign * 22, 0)
        path = QPainterPath(start)
        path.cubicTo(
            start + QPointF(0.48 * (end.x() - start.x()), -2),
            end - QPointF(sign * 12, 0.68 * (end.y() - start.y())),
            end,
        )
        color = QColor("#FF961C")
        pen = QPen(color, 2.4)
        pen.setDashPattern([2.2, 2.7])
        q.setPen(pen)
        q.setBrush(Qt.NoBrush)
        q.drawPath(path)
        _arrow(q, path.pointAtPercent(0.95), end, color, 2.4, 12)

    def _ruler(self, q):
        points = [self.renderer.projection.point(v) for v in self.measurements]
        if None in points:
            return
        q.setPen(QPen(QColor("#FFFFFF"), 2))
        q.setBrush(QColor(self.host.colors["accent"]))
        for point in points:
            q.drawEllipse(point, 4, 4)
        if len(points) == 2:
            q.drawLine(*points)
            mid = sum(points, QPointF()) / 2
            distance = np.linalg.norm(np.subtract(*self.measurements))
            box = QRectF(mid.x() - 55, mid.y() - 35, 110, 26)
            q.setPen(Qt.NoPen)
            q.setBrush(QColor("#CF212329"))
            q.drawRoundedRect(box, 3, 3)
            q.setPen(Qt.white)
            q.drawText(box, Qt.AlignCenter, f"{distance:.4f} m")

    def _handle(self, pos):
        pos = QPointF(pos)
        for i, (start, end) in self.handles.items():
            delta = end - start
            t = QPointF.dotProduct(pos - start, delta) / max(1.0, _length(delta) ** 2)
            if 0.23 <= t <= 1.12 and _length(pos - (start + t * delta)) < 10:
                return i
        return None

    def mousePressEvent(self, event):
        if self._frame_pending:
            self._draw()
        if not self.renderer or not self.renderer.projection:
            return
        self.setFocus(Qt.MouseFocusReason)
        pos, mods = event.position(), event.modifiers()
        self.drag = {"origin": pos, "view": dict(self.view)}
        if event.button() == Qt.MiddleButton or mods & Qt.ShiftModifier:
            self.drag["kind"] = "pan"
        elif event.button() == Qt.RightButton or mods & Qt.AltModifier:
            self.drag["kind"] = "orbit"
        elif (
            self.mode == "debug"
            and self.host.recording
            and self.renderer.panda
            and self.active != "measure"
            and "ee" in self.frame
        ):
            self.drag.update(kind="teleop", z=self.frame["ee"][2])
            self._teleop(pos)
        elif not self.editable and self.active in ("move", "rotate", "scale"):
            self.drag["kind"] = {"move": "pan", "rotate": "orbit", "scale": "zoom"}[self.active]
        else:
            axis = self._handle(pos)
            key, hit = self.renderer.pick(pos)
            if self.active == "measure":
                if hit is not None:
                    if len(self.measurements) >= 2:
                        self.measurements.clear()
                    self.measurements.append(hit)
                    self.update()
                self.drag = None
                return
            if axis is not None:
                key = self.selected
            if (
                key
                and self.editable
                and key in self.host.scene
                and (self.active != "select" or key == self.selected)
            ):
                self.drag.update(
                    kind="transform",
                    key=key,
                    axis=axis,
                    pivot=self._pivot(key),
                    item=self.host.scene[key],
                )
            else:
                self.drag.update(kind="orbit", key=key)
        event.accept()

    def _teleop(self, pos, height_delta=0.0):
        # Pointer motion sets XY. Use the latest keyboard/gamepad target as
        # the plane height, not the lagging measured pose at mouse-down.
        target = getattr(self.host.teleop, "command", None)
        height = target[2] if target is not None else self.drag["z"]
        self.drag["z"] = float(np.clip(height + height_delta, 0.008, 0.9))
        point = self.renderer.projection.on_plane(pos, self.drag["z"])
        if point is not None:
            self.host.teleop_target(*point.tolist())

    def mouseMoveEvent(self, event):
        # A queued native input can arrive after page replacement or renderer
        # initialization failure. It must not resume an abandoned edit.
        if self._disposed or not self.renderer or not self.renderer.projection:
            self.drag = self.preview = None
            return
        pos = event.position()
        if not self.drag:
            if self.active != "measure":
                self.setCursor(Qt.OpenHandCursor if self._handle(pos) is not None else Qt.ArrowCursor)
            return
        drag = self.drag
        delta = pos - drag["origin"]
        if _length(delta) < 3 and not drag.get("moved"):
            return
        drag["moved"] = True
        old = drag["view"]
        p = self.renderer.projection
        if drag["kind"] == "orbit":
            self._change(
                azimuth=old["azimuth"] - delta.x() * 0.32,
                elevation=max(-89.99, min(89.99, old["elevation"] - delta.y() * 0.32)),
            )
        elif drag["kind"] == "pan":
            shift = (delta.y() * p.up - delta.x() * p.right) / p.scale
            target = old["target"] + shift * (1 if p.ortho else old["distance"])
            self._change(target=target.tolist())
        elif drag["kind"] == "zoom":
            factor = math.exp(float(np.clip(delta.y() * 0.007, -5, 5)))
            self._change(distance=max(0.05, min(20.0, old["distance"] * factor)))
        elif drag["kind"] == "teleop":
            self._teleop(pos)
        elif drag["kind"] == "transform":
            self._preview(pos)

    def _preview(self, pos):
        d = self.drag
        delta, pivot, axis, item = pos - d["origin"], d["pivot"], d["axis"], d["item"]
        p = self.renderer.projection
        if self.active == "rotate":
            field = "rotation"
            values = np.array(item[field], dtype=float)
            values[axis if axis is not None else 2] += 0.5 * (delta.x() - delta.y())
        elif self.active == "scale":
            if item["kind"] in ("robot", "camera"):
                return
            field = "size"
            values = np.array(item[field], dtype=float)
            factor = math.exp(max(-2.0, min(2.0, (delta.x() - delta.y()) * 0.006)))
            values[slice(None) if axis is None else axis] *= factor
        else:
            field = "position"
            values = np.array(item[field], dtype=float)
            if axis is not None:
                a, b = p.point(pivot), p.point(pivot + np.eye(3)[axis] * 0.05)
                if a is None or b is None:
                    return
                v = b - a
                values[axis] += 0.05 * QPointF.dotProduct(delta, v) / max(1.0, _length(v) ** 2)
            else:
                a, b = p.on_plane(d["origin"], pivot[2]), p.on_plane(pos, pivot[2])
                if a is None or b is None:
                    return
                values[:2] += (b - a)[:2]
        patch = {field: values.round(5).tolist()}
        self.preview = (d["key"], pivot, patch, item)
        self._request_draw()

    def mouseReleaseEvent(self, event):
        drag, preview = self.drag, self.preview
        self.drag = self.preview = None
        if not drag:
            return
        if preview:
            self._request_draw()
            self.host.edit(preview[0], preview[2])
        elif not drag.get("moved") and drag.get("key") and event.button() == Qt.LeftButton:
            self.host.select(drag["key"])

    def wheelEvent(self, event):
        if not self.view:
            return
        amount = event.angleDelta().y() / 120 or event.pixelDelta().y() / 45
        if self.drag and self.drag["kind"] == "teleop":
            self._teleop(event.position(), amount * 0.012)
        else:
            self._change(distance=max(0.05, min(20.0, self.view["distance"] * math.exp(-0.12 * amount))))
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if self._frame_pending:
            self._draw()
        if self.renderer and self.renderer.projection and not self.host.recording:
            key, _ = self.renderer.pick(event.position())
            self.drag = self.preview = None
            if key:
                self.host.select(key)
                self.tool("focus")
            else:
                self.reset_view()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.tool("select")
            event.accept()
        else:
            super().keyPressEvent(event)
