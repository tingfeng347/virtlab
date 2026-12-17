"""Linked 3D replay, branch history and comparison of immutable runs."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QLineEdit,
    QMenu,
    QPushButton,
)

from ..access import Access
from ..runs import nearest
from ..storage import atomic, export_path
from .charts import Item, PlaybackBar, Plot, Records, bottom, header, latest_event, search, sidebar
from .common import icon, line, panel, tool
from .viewport import Viewport


def _title(host, rid):
    if not rid:
        return "—"
    if rid.startswith("BR_") and rid[3:].isdigit():
        return host.t("分支", "Branch") + f"_{int(rid[3:]):02d}"
    if rid.startswith("RUN_"):
        return host.t("实验", "Run") + rid[3:]
    return rid


def _label(host, record, independent=False):
    if not record:
        return "—"
    if independent or record["kind"] == "branch":
        return _title(host, record["id"])
    return host.t("原始运行", "Original")


def _description(host, record):
    if not record:
        return ""
    d = record["definition"]
    state = d["state"]
    src = d.get("source")
    if record["kind"] == "robot":
        robot = state["robot"]
        return "\n".join(
            [
                record["id"] + " · " + robot["name"],
                robot["digest"][:12],
                d.get("task", "robot") + " · " + record["result"].get("reason", ""),
            ]
        )
    role = {
        "evaluation": host.t("正式评测", "Formal evaluation"),
        "branch": host.t("调试分支", "Debug branch"),
        "debug": host.t("调试", "Debug"),
        "demo": host.t("示范", "Demonstration"),
    }[record["kind"]]
    parts = [
        record["id"] + " · " + role + " · " + record["result"].get("reason", ""),
        host.t("随机种子 ", "Seed ") + str(d.get("seed", 0)),
        host.t("评测规则 ", "Protocol ") + f"v{state['protocol']['version']}",
    ]
    if isinstance(src, dict) and src.get("job"):
        parts.append(
            src["job"]
            + host.t(" · 第 ", " · update ")
            + str(src.get("iteration", 0))
            + host.t(" 轮", "")
        )
    if d.get("policy_sha256"):
        parts.append(host.t("策略版本 ", "Policy version ") + d["policy_sha256"][:12])
    return "\n".join(parts)


def _result(host, record):
    if not record or "success" not in record["result"]:
        return "—", host.colors["muted"]
    if record["result"]["success"]:
        return host.t("成功", "Success"), host.colors["green"]
    return host.t("失败", "Failure"), "#F05E52"


def _series(row):
    points = []
    for f in row["frames"] if row else []:
        if "ee" in f:
            points.append((f["time"], f["ee"][2]))
        elif "height" in f:
            points.append((f["time"], f["height"]))
        elif "hand" in f:
            points.append((f["time"], f["hand"][2]))
    return points


def _checkpoints(row):
    return sorted(float(c["time"]) for c in row["checkpoints"].values()) if row else []


def export_comparison(path, original, branch):
    """Export recorded values and lineage without absolute paths or credentials."""
    path = Path(path)
    if not original or not branch:
        raise ValueError("Both runs are required")
    if path.suffix.lower() == ".csv":
        buf = io.StringIO(newline="")
        out = csv.writer(buf)
        out.writerow(
            ["run", "parent", "branch_time_s", "time_s", "height_m", "success", "collision", "reason"]
        )
        for row in [original, branch]:
            d, r = row["definition"], row["result"]
            for time, height in _series(row):
                out.writerow(
                    [
                        row["id"],
                        d.get("parent", ""),
                        d.get("at", ""),
                        time,
                        height,
                        r.get("success", ""),
                        int(r["collision"]) if "collision" in r else "",
                        r.get("reason", ""),
                    ]
                )
        data = buf.getvalue().encode("utf-8-sig")
    else:
        rows = []
        for row in [original, branch]:
            d = row["definition"]
            rows.append(
                {
                    "id": row["id"],
                    "kind": row["kind"],
                    "digest": row["digest"],
                    "result": row["result"],
                    "parent": d.get("parent"),
                    "branch_time_s": d.get("at"),
                    "modification": d.get("modification"),
                    "scene_sha256": d.get("scene_sha256"),
                    "policy_sha256": d.get("policy_sha256"),
                    "seed": d.get("seed"),
                    "protocol": d["state"]["protocol"] if row["kind"] != "robot" else None,
                    "task": d.get("task"),
                    "model_sha256": (d["state"]["robot"] or {}).get("digest"),
                    "checkpoints_s": _checkpoints(row),
                    "height_time_series_m": _series(row),
                }
            )
        data = json.dumps(
            {"format": "virtlab-comparison/1", "runs": rows},
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    atomic(path, data)


class _Replay(Viewport):
    """Read-only experiment camera. Both panes share the same view dictionary."""

    def __init__(self, host, first):
        super().__init__(host, "experiments")
        self.first = first
        self.peer = None
        self.record = self.world = None
        self.strip.move(9, 13)
        self.setMinimumSize(80, 75)
        self._trim()

    def _initial_view(self):
        if not self.renderer.panda:
            return super()._initial_view()
        # Look through the open end of the gripper. A straight-on view
        # hides the landing behind the bin rim, a steeper one behind a finger.
        return {
            "target": [0.25, -0.125, 0.195],
            "distance": 2.4,
            "azimuth": 16.0,
            "elevation": -37.0,
            "fovy": 21.5,
            "min_aspect": 1.1,
            "ortho": False,
            "style": "solid",
        }

    def _labels(self):
        for menu in self.menus:
            menu.hide()

    def _trim(self):
        self.strip.setVisible(self.first and self.height() > 220 and bool(self.record))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._trim()

    def _change(self, **params):
        super()._change(**params)
        if self.peer and self.peer.view is self.view:
            self.peer._request_draw()

    def mouseReleaseEvent(self, event):
        if self.drag and not self.drag.get("moved") and self.drag.get("key"):
            self.host.ui["experiments_selection"] = self.drag["key"]
        super().mouseReleaseEvent(event)

    def set_record(self, record):
        self.record = record
        self.world = None
        if record:
            d = record["definition"]
            try:
                self.world = self.host.media.world(
                    d["state"], d.get("seed", 0), standalone=record["kind"] == "robot"
                )
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                self._failed(exc)
        else:
            self._draw_timer.stop()
            self.frame = None
            if self.renderer:
                self.renderer.close()
                self.renderer = None
            self.image = type(self.image)()
            self.error = (
                self.host.t("暂无实验记录", "No run selected")
                if self.first
                else self.host.t("尚未创建分支", "No branch yet")
            )
            self.update()
        self._trim()

    def seek(self, t):
        if self.record and self.world:
            frames = self.record["frames"]
            self.index = nearest(frames, t)
            frame = frames[self.index]
            if frame is not self.frame or not self.renderer or self.renderer.source is not self.world.model:
                self.display(self.world.model, frame)

    def _trajectory(self, p):
        if not self.record or not self.renderer or not self.view:
            return
        # Draw only the measured recent path, up to this replay frame.
        frames = self.record["frames"]
        projection = self.renderer.projection
        start = nearest(frames, max(0, self.frame["time"] - 3.0))
        path = QPainterPath()
        for f in frames[start : self.index + 1]:
            if "cube" not in f:
                continue
            pt = projection.point(f["cube"])
            if pt is None:
                continue
            if path.elementCount() == 0:
                path.moveTo(pt)
            elif (pt - path.currentPosition()).manhattanLength() > 0.9:
                path.lineTo(pt)
        if path.elementCount() < 2:
            return
        color = QColor("#FF961C")
        pen = QPen(color, 1.9)
        pen.setDashPattern([2.2, 2.5])
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)


class _ComparisonBar(PlaybackBar):
    def __init__(self, host):
        super().__init__(host, "experiments")
        self.rows = (None, None)

    def records(self, original, branch, marker):
        self.rows = original, branch
        self.marker = marker
        self.duration = max((row["frames"][-1]["time"] for row in self.rows if row), default=0.0)
        self.update()

    def paint_tracks(self, p, x, end, y, xmap):
        c = self.host.colors
        row_h = min(37, (self.height() - y - 6) / 2)
        p.setPen(QColor(c["line"]))
        p.drawLine(x, y, x, round(y + 2 * row_h))
        for i, row in enumerate(self.rows):
            cy = y + (i + 0.5) * row_h
            p.setPen(QColor(c["line"]))
            p.drawLine(0, round(cy + row_h / 2), self.width(), round(cy + row_h / 2))
            if not row:
                continue
            independent = bool(self.rows[1]) and self.marker is None
            self.label(
                p,
                "git-branch" if row["kind"] == "branch" else "play",
                _label(self.host, row, independent),
                cy,
            )
            p.setPen(QPen(QColor(c["blue"]), 1.6))
            p.drawLine(QPointF(x, cy), QPointF(xmap(row["frames"][-1]["time"]), cy))
            p.setBrush(QColor(c["muted"]))
            # Dense recordings can have hundreds of checkpoints. Collapse
            # coincident diamonds visually without changing available points.
            last = -100
            for t in _checkpoints(row):
                xx = xmap(t)
                if xx - last < (end - x) / 5.2 or (
                    self.marker is not None and abs(xx - xmap(self.marker)) < 9
                ):
                    continue
                p.setPen(QPen(QColor(c["text"]), 1))
                p.drawPolygon(
                    QPolygonF(
                        [
                            QPointF(xx - 4, cy),
                            QPointF(xx, cy - 4),
                            QPointF(xx + 4, cy),
                            QPointF(xx, cy + 4),
                        ]
                    )
                )
                last = xx
        if self.marker is not None:
            pos = xmap(self.marker)
            p.setPen(QPen(QColor(c["text"]), 1.4, Qt.DashLine))
            p.drawLine(QPointF(pos, y - 19), QPointF(pos, y + 2 * row_h))
            p.fillRect(int(pos) - 9, round(y + row_h) - 10, 18, 20, QColor(c["panel"]))
            icon("git-branch", c["text"], 17).paint(p, round(pos) - 8, round(y + row_h) - 8, 17, 17)


class Experiments:
    def __init__(self, host):
        self.host, self.ui, self.t, self.project = host, host.ui, host.t, host.project
        self.rows = {}
        self.original = self.branch = None
        self.left = self._left()
        self.center = self._center()
        self.right = self._right()
        self.bar = _ComparisonBar(host)
        self.bottom = bottom(
            host, [("link-2", " " + self.t("同步回放", "Synced playback"))], [self.bar], "comparison_tab"
        )
        self.refresh()

    def _left(self):
        host, t = self.host, self.t
        left, layout = panel(gap=5)
        records, body = panel(name="dock")
        self.tree = Records(host, "experiment-tree", self.select, row_height=32)
        self.search, toggle = search(host, "experiment_search", self._tree)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context)
        body.addWidget(
            header(
                host,
                t("实验记录", "Experiments"),
                ("search", t("搜索", "Search"), toggle),
                ("plus", t("新建调试分支", "New debug branch"), self.new_branch),
            )
        )
        body.addWidget(self.search)
        body.addWidget(self.tree, 1)
        layout.addWidget(records, 61)
        self.lower, body = panel(name="dock")
        body.addWidget(
            header(
                host,
                t("保存点", "Checkpoints"),
                ("chevron-down", t("展开或折叠", "Expand / collapse"), self._collapse),
            )
        )
        self.points = Records(host, "experiment-checkpoints", self._jump, indent=False)
        self.points.itemDoubleClicked.connect(lambda _: self.new_branch())
        body.addWidget(self.points, 1)
        layout.addWidget(self.lower, 39)
        self._collapse(False)
        return left

    def _collapse(self, toggle=True):
        key = "experiment_cp_folded"
        if toggle:
            self.ui[key] = not self.ui.get(key)
        self.lower.setMaximumHeight(39 if self.ui.get(key) else 16777215)

    def _context(self, pos):
        item = self.tree.itemAt(pos)
        if not item:
            return
        rid = item.data(Qt.UserRole).removeprefix("group:")
        if rid not in self.rows:
            return
        menu = QMenu(self.host)
        menu.addAction(
            self.t("新建调试分支", "New debug branch"),
            lambda: self.host.branch(rid, self.ui.get("experiments_time", 0)),
        )
        menu.addAction(self.t("设为左侧运行", "Show on left"), lambda: self.select(rid, side=0))
        menu.addAction(self.t("设为右侧运行", "Show on right"), lambda: self.select(rid, side=1))
        menu.exec(self.tree.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def _tree(self):
        t, host = self.t, self.host
        query = self.search.text().strip().casefold()
        expanded = bool(query) or not self.ui.get("experiment_folded")
        entries = [Item("root", self.project.name, "box", trailing="eye", expanded=expanded)]
        grouped = {}
        for rid, row in self.rows.items():
            parent = row["definition"].get("parent")
            if parent:
                grouped.setdefault(parent, []).append(rid)
        opened = self.ui.get("experiment_open", [])
        if expanded:
            ids = [
                rid
                for rid in reversed(self.rows)
                if rid in grouped or not self.rows[rid]["definition"].get("parent")
            ]
            for rid in ids:
                row = self.rows[rid]
                label = _title(host, rid)
                children = grouped.get(rid, [])
                if (
                    query
                    and query
                    not in " ".join(
                        [label, rid, *children, *(_title(host, k) for k in children)]
                    ).casefold()
                ):
                    continue
                show = bool(query) or rid in opened
                hint = _description(host, row) + "\n" + row["created"]
                entries.append(
                    Item(
                        "group:" + rid,
                        label,
                        "git-branch" if children else "box",
                        1,
                        "eye",
                        tooltip=hint,
                        expanded=show,
                    )
                )
                if show:
                    entries.append(Item(rid, t("原始运行", "Original"), "play", 2, "eye", tooltip=hint))
                    for branch in children:
                        entries.append(
                            Item(
                                branch,
                                _title(host, branch),
                                "git-branch",
                                2,
                                "eye",
                                tooltip=_description(host, self.rows[branch]),
                            )
                        )
        selected = self.ui.get("experiment_selected")
        if not selected or selected not in (self.ui.get("original"), self.ui.get("branch")):
            selected = self.ui.get("branch") or self.ui.get("original")
        self.tree.set_rows(entries, selected)

    def _center(self):
        center, column = panel(gap=4)
        views, row = panel(horizontal=True, gap=4)
        self.panes, self.headers, self.dots = [], [], []
        for index in range(2):
            dock, box = panel(name="dock")
            bar, toolbar = panel(horizontal=True, name="header", margins=(7, 0, 7, 0), gap=4)
            bar.setFixedHeight(35)
            group, labels = panel(horizontal=True, margins=(9, 0, 6, 0), gap=8)
            group.setObjectName("record-picker")
            group.setStyleSheet(
                f"QWidget#record-picker{{background:{self.host.colors['panel']};border-radius:4px}}"
            )
            group.setFixedHeight(27)
            dot = line("●", size=13)
            button = tool(None, text="—", h=26, w=0)
            arrow = tool("chevron-down", w=20, h=24, size=16)
            for b in [button, arrow]:
                b.clicked.connect(lambda _, i=index: self._pick(i))
            labels.addWidget(dot)
            labels.addWidget(button)
            labels.addWidget(arrow)
            toolbar.addWidget(group)
            toolbar.addStretch()
            box.addWidget(bar)
            view = _Replay(self.host, index == 0)
            box.addWidget(view, 1)
            self.panes.append(view)
            self.headers.append(button)
            self.dots.append(dot)
            row.addWidget(dock, 1)
        self.panes[0].peer, self.panes[1].peer = self.panes[1], self.panes[0]
        column.addWidget(views, 70)
        graph, layout = panel(name="dock")
        self.chart = Plot(self.host, self.t("夹爪高度 (m)", "Gripper height (m)"), select=self.host.seek)
        layout.addWidget(self.chart)
        column.addWidget(graph, 30)
        return center

    def _pick(self, index):
        if not self.rows:
            self.host.notice(self.t("请先运行一次仿真。", "Run a simulation first."))
            return
        menu = QMenu(self.host)
        for rid, row in reversed(self.rows.items()):
            label = _title(self.host, rid)
            state = _result(self.host, row)[0]
            act = menu.addAction(f"{label}  ·  {state}")
            act.setCheckable(True)
            act.setChecked(rid == self.ui.get("branch" if index else "original"))
            act.triggered.connect(lambda _, key=rid: self.select(key, side=index))
        button = self.headers[index]
        menu.exec(button.mapToGlobal(QPoint(0, button.height() + 3)))
        menu.deleteLater()

    def _right(self):
        host, t, c = self.host, self.t, self.host.colors
        right, column = panel(name="dock")
        column.addWidget(header(host, t("分支对比", "Comparison")))
        body, layout = panel(margins=(13, 17, 13, 14))
        grid = QGridLayout()
        grid.setSpacing(0)
        self.cells = []
        for i, title in enumerate(
            [t("指标", "Metric"), t("结果", "Result"), t("碰撞", "Collision"), t("用时", "Time")]
        ):
            cells = []
            for j in range(3):
                text = (
                    title
                    if j == 0
                    else ([None, t("原始", "Original"), t("分支", "Branch")][j] if not i else "—")
                )
                cell = line(text, bold=not i)
                border = "border-left:1px solid " + c["line"] + ";" if not j else ""
                if not i:
                    border += "border-top:1px solid " + c["line"] + ";"
                if not j:
                    border += "padding-left:10px;"
                cell.setStyleSheet(
                    f"border-right:1px solid {c['line']};border-bottom:1px solid {c['line']};background:{c['header'] if not i else c['panel']};"
                    + border
                )
                cell.setAlignment((Qt.AlignLeft | Qt.AlignVCenter) if not j else Qt.AlignCenter)
                cell.setFixedHeight(max(36, cell.fontMetrics().height() + 8))
                grid.addWidget(cell, i, j)
                grid.setColumnStretch(j, 1)
                cells.append(cell)
            self.cells.append(cells)
        layout.addLayout(grid)
        layout.addSpacing(20)
        divider = line()
        divider.setFixedHeight(1)
        divider.setStyleSheet(f"background:{c['line']}")
        layout.addWidget(divider)
        row, title = panel(horizontal=True, margins=(0, 0, 0, 0))
        row.setFixedHeight(54)
        title.addWidget(tool("chevron-down", self._toggle_changes, w=26))
        title.addWidget(line(t("变更记录", "Changes"), bold=True, size=17))
        title.addStretch()
        layout.addWidget(row)
        self.details, changes = panel(gap=9, margins=(7, 10, 0, 12))
        self.changes = []
        self.change_labels = []
        for key in [t("放置偏移 X", "Offset X"), t("放置偏移 Y", "Offset Y"), t("保存点", "Checkpoint")]:
            wrap, fields = panel(horizontal=True)
            self.change_labels.append(line(key))
            fields.addWidget(self.change_labels[-1])
            fields.addStretch()
            value = QLineEdit()
            value.setFixedWidth(125)
            value.setFixedHeight(29)
            value.setAlignment(Qt.AlignCenter)
            value.setReadOnly(True)
            value.setAccessibleName(key)
            fields.addWidget(value)
            changes.addWidget(wrap)
            self.changes.append((wrap, value))
        self.details.setVisible(not self.ui.get("changes_folded"))
        layout.addWidget(self.details)
        divider = line()
        divider.setFixedHeight(1)
        divider.setStyleSheet(f"background:{c['line']}")
        layout.addWidget(divider)
        layout.addSpacing(27)
        self.export_button = QPushButton(t("  导出对比", "  Export comparison"))
        self.export_button.setIcon(icon("upload", c["text"], 18))
        self.export_button.setMinimumSize(155, 36)
        self.export_button.clicked.connect(self.export)
        layout.addWidget(self.export_button, 0, Qt.AlignHCenter)
        layout.addStretch()
        column.addWidget(sidebar(host, body), 1)
        return right

    def _toggle_changes(self):
        self.ui["changes_folded"] = not self.ui.get("changes_folded")
        self.details.setVisible(not self.ui["changes_folded"])

    def _update_details(self, marker):
        independent = bool(self.branch) and marker is None
        titles = (
            [self.t("左侧", "Left"), self.t("右侧", "Right")]
            if independent
            else [self.t("原始", "Original"), self.t("分支", "Branch")]
        )
        for i, record in enumerate((self.original, self.branch), 1):
            label, color = _result(self.host, record)
            self.dots[i - 1].setStyleSheet("color:" + color)
            self.cells[0][i].setText(titles[i - 1])
            self.headers[i - 1].setText(_label(self.host, record, independent))
            self.headers[i - 1].setToolTip(_description(self.host, record))
            self.cells[1][i].setText(label)
            result = record["result"] if record else {}
            self.cells[1][i].setToolTip(result.get("reason", ""))
            self.cells[2][i].setText(str(int(result["collision"])) if "collision" in result else "—")
            duration = result.get("completion_time") or result.get("duration")
            self.cells[3][i].setText(f"{duration:.2f} s" if duration is not None else "—")
        d = self.branch["definition"] if self.branch else {}
        change = d.get("modification", {}) if marker is not None else {}
        delta = change.get("offset", [0, 0])
        manual = change.get("manual", False)
        first = self.t("控制方式", "Control") if manual else self.t("放置偏移 X", "Offset X")
        self.change_labels[0].setText(first)
        self.changes[0][1].setAccessibleName(first)
        for i, (row, field) in enumerate(self.changes):
            if manual and i < 2:
                row.setVisible(i == 0)
                field.setText(self.t("手动接管", "Manual") if i == 0 else "")
            elif i < 2:
                value = delta[i]
                field.setText(f"{value:+.2f} m" if round(value, 2) == value else f"{value:+.3f} m")
                row.setVisible(
                    marker is not None and (abs(delta[i]) > 1e-8 or not any(delta) and i == 0)
                )
            else:
                field.setText(f"{marker:.2f} s" if marker is not None else "—")
        self.export_button.setEnabled(bool(self.branch and self.original))

    def _jump(self, key):
        self.host.set_playing(False)
        self.ui["experiment_checkpoint"] = key
        self.host.seek(float(key))

    def select(self, key, side=None):
        if key == "root":
            self.ui["experiment_folded"] = not self.ui.get("experiment_folded", False)
            self._tree()
            return
        if key.startswith("group:"):
            rid = key.removeprefix("group:")
            opened = self.ui.setdefault("experiment_open", [])
            if rid in opened:
                opened.remove(rid)
                self._tree()
                return
            opened.append(rid)
            key = rid
        if key not in self.rows:
            return
        self.host.set_playing(False)
        self.ui["experiment_selected"] = key
        if side is not None:
            target, other = ("branch", "original") if side else ("original", "branch")
            if key == self.ui.get(other):
                self.ui[other] = self.ui.get(target)
            self.ui[target] = key
        elif self.rows[key]["kind"] == "branch":
            self.ui.update(original=self.rows[key]["definition"]["parent"], branch=key)
        else:
            branches = [rid for rid, r in self.rows.items() if r["definition"].get("parent") == key]
            self.ui.update(original=key, branch=branches[-1] if branches else None)
        self.ui.pop("experiment_checkpoint", None)
        self.ui.pop("experiment-checkpoints_scroll", None)
        self.refresh()

    def new_branch(self):
        if not self.original:
            self.host.message(self.t("请先运行一次仿真。", "Run a simulation first."))
            return
        self.host.branch(self.original["id"], self.ui.get("experiments_time", 0.0))

    def refresh(self):
        self.revision = latest_event(self.project)
        host = self.host
        records = self.project.runs()
        parents = {r["definition"].get("parent") for r in records if r["kind"] == "branch"}
        # A demonstration replayed in Debug can itself be the source of a fork.
        # Keep unrelated training inputs in Datasets.
        self.rows = {
            r["id"]: r
            for r in records
            if r["kind"] in ("debug", "evaluation", "branch", "robot") or r["id"] in parents
        }
        example = self.project.get("example", {})
        original = self.ui.get("original")
        branch = self.ui.get("branch")
        if original not in self.rows:
            original = example.get("original")
            if original not in self.rows:
                original = next(
                    (rid for rid in reversed(self.rows) if self.rows[rid]["kind"] != "branch"), None
                )
        if branch not in self.rows:
            branch = next(
                (
                    rid
                    for rid in reversed(self.rows)
                    if self.rows[rid]["definition"].get("parent") == original and original
                ),
                None,
            )
        if original == branch:
            branch = None
        self.original = host.media.run(original) if original else None
        self.branch = host.media.run(branch) if branch else None
        self.ui.update(original=original, branch=branch)
        opened = self.ui.setdefault("experiment_open", [])
        if original and original != self.ui.get("experiment_shown"):
            if original not in opened:
                opened.append(original)
            self.ui["experiment_shown"] = original
        self._tree()
        marker = (
            self.branch["definition"].get("at")
            if self.branch and self.branch["definition"].get("parent") == original
            else None
        )
        points = _checkpoints(self.original)
        selected = self.ui.get("experiment_checkpoint")
        if selected not in {str(x) for x in points}:
            selected = str(marker) if marker is not None else None
        self.points.set_rows([Item(str(time), f"{time:.2f} s", "clock") for time in points], selected)
        self.bar.records(self.original, self.branch, marker)
        self._update_details(marker)
        curves = []
        for i, (row, color) in enumerate(
            zip((self.original, self.branch), ("blue", "accent"), strict=True)
        ):
            self.panes[i].set_record(row)
            if row:
                curves.append((self.headers[i].text(), host.colors[color], _series(row)))
        records = [r for r in (self.original, self.branch) if r]
        if any(r["kind"] == "robot" for r in records):
            go2 = all((r["definition"]["state"]["robot"] or {}).get("kind") == "go2" for r in records)
            self.chart.title = (
                self.t("机身高度 (m)", "Body height (m)") if go2 else self.t("高度 (m)", "Height (m)")
            )
        else:
            self.chart.title = self.t("夹爪高度 (m)", "Gripper height (m)")
        self.chart.setAccessibleName(self.chart.title)
        self.chart.curves(curves, self.bar.duration, marker)
        at = max(0.0, min(self.bar.duration, self.ui.get("experiments_time", 8.2)))
        self.ui["experiments_time"] = at
        self.seek(at)
        if getattr(host, "chat", None):
            host.chat.refresh()

    def seek(self, t):
        if self.ui.get("branch") != (self.branch and self.branch["id"]) or self.ui.get("original") != (
            self.original and self.original["id"]
        ):
            self.refresh()
            return
        self.bar.seek(t)
        for view in self.panes:
            view.seek(t)

    def tick(self):
        if latest_event(self.project) != self.revision:
            self.refresh()

    def dispose(self):
        for pane in self.panes:
            pane.peer = None
            pane.dispose()

    def export(self):
        if not self.original or not self.branch:
            return
        try:
            Access(self.project, self.host.prefs.get("plugins")).require(
                "export", "files", self.project.db
            )
            path, _ = QFileDialog.getSaveFileName(
                self.host,
                self.t("导出对比", "Export comparison"),
                str(self.project.root / f"{self.original['id']}-{self.branch['id']}.json"),
                "JSON (*.json);;CSV (*.csv)",
            )
            if path:
                export_comparison(export_path(self.project, path), self.original, self.branch)
                self.host.message(self.t("已导出", "Exported") + " · " + path)
        except (OSError, ValueError) as exc:
            self.host.message(str(exc))
