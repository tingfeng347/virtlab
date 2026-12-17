"""Training dock. Read progress and immutable snapshots from the detached worker."""

from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLineEdit,
    QMenu,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import compute, cuda_env, jobs, runs
from ..learning import SkillLibrary
from ..learning.policy import INTERFACE
from ..learning.sampling import cpu_budget
from ..learning.train import DEFAULTS
from ..project import Conflict
from ..storage import child
from .charts import CameraView, Item, Plot, Records, bottom, header, latest_event, sidebar
from .common import icon, line, panel

_probes = ThreadPoolExecutor(max_workers=1, thread_name_prefix="training-device")


def _device_name(key):
    if key == "torch:cpu":
        return "PyTorch CPU"
    family, sep, index = key.partition(":")
    return {"rocm": "ROCm", "npu": "Ascend NPU"}.get(family, family.upper()) + sep + index


def _device_field(host):
    """Keep CPU usable while an isolated process checks the optional runtimes."""
    t = host.t
    field = QComboBox()
    field.setObjectName("training-device")
    field.addItem("CPU", "cpu")
    field.activated.connect(lambda: field.setProperty("chosenByUser", True))
    note = t(
        "只用于更新策略参数。物理仿真和评测在 CPU 运行。",
        "Policy updates only. Simulation and evaluation run on CPU.",
    )
    field.setToolTip(note + "\n" + t("正在检查可用设备…", "Checking available devices…"))
    pending = _probes.submit(compute.devices)
    timer = QTimer(field)

    def refresh():
        nonlocal pending
        field.clear()
        field.addItem("CPU", "cpu")
        field.setProperty("chosenByUser", False)
        pending = _probes.submit(compute.devices)
        timer.start(80)
        populate()

    field.refresh_devices = refresh

    def populate():
        if not pending.done():
            return
        timer.stop()
        if pending.exception():
            field.setToolTip(note + "\n" + str(pending.exception()))
            return
        report = pending.result()
        available = [d for d in report["devices"] if d["device"] != "cpu"]
        preferred = compute.preferred(report)["device"]
        if preferred != "cpu":
            field.addItem(t("自动", "Auto") + " · " + _device_name(preferred), "auto")
        if available:
            for item in available:
                field.addItem(_device_name(item["device"]), item["device"])
                field.setItemData(
                    field.count() - 1, item["name"] + " · " + item["precision"], Qt.ToolTipRole
                )
            field.setToolTip(note + "\n" + "\n".join(d["name"] for d in available))
            if (
                preferred.startswith("cuda:")
                and not field.property("chosenByUser")
                and not field.view().isVisible()
            ):
                field.setCurrentIndex(field.findData(preferred))
        else:
            if report.get("nvidia"):
                field.setItemText(0, t("CPU · 可配置 CUDA", "CPU · Set up CUDA"))
                field.setToolTip(note + "\n" + report["nvidia"])
                return
            field.setToolTip(
                note + "\n" + t("未检测到可用的加速设备。", "No supported accelerator detected.")
            )

    timer.timeout.connect(populate)
    timer.start(80)
    populate()
    return field


def _buttons(host, dialog, text):
    box = QDialogButtonBox()
    accept = box.addButton(text, QDialogButtonBox.AcceptRole)
    accept.setObjectName("primary")
    accept.setDefault(True)
    box.addButton(host.t("取消", "Cancel"), QDialogButtonBox.RejectRole)
    box.accepted.connect(dialog.accept)
    box.rejected.connect(dialog.reject)
    dialog.finished.connect(dialog.deleteLater)
    return box, accept


def _integers(lo, hi, value):
    field = QSpinBox()
    field.setRange(lo, hi)
    field.setValue(value)
    return field


def _step(metric):
    count = metric["steps"]
    return f"step_{count // 1000:03d}k" if count and count % 1000 == 0 else f"step_{count:06d}"


def _samples(history, field):
    """Use a trailing four-episode mean where exact per-rollout data exists.

    Older checkpoints and BC log a single update mean. Never interpolate
    episodes for those rows. The x-axis is the actual number of controls.
    """
    recent = deque(maxlen=4)
    key = "success" if field == "success_rate" else "reward"
    for metric in history:
        batch = metric.get("rollouts")
        if not batch:
            yield metric["steps"], metric[field]
            recent.clear()
            continue
        step = metric["steps"] - sum(row["steps"] for row in batch)
        for row in batch:
            step += row["steps"]
            recent.append(row[key])
            yield step, sum(recent) / len(recent)


def _status(host, state):
    return host.t(
        *{
            "queued": ("等待中", "Queued"),
            "running": ("训练中", "Training"),
            "pausing": ("正在暂停", "Pausing"),
            "paused": ("已暂停", "Paused"),
            "stopping": ("正在停止", "Stopping"),
            "stopped": ("已停止", "Stopped"),
            "completed": ("训练完成", "Completed"),
            "failed": ("训练失败", "Failed"),
            "interrupted": ("已中断", "Interrupted"),
        }.get(state, ("未开始", "Not started"))
    )


def _preview_definition(host, form, state):
    """Show the environment the worker and formal evaluator will actually receive."""
    protocol = state["protocol"]
    t = host.t
    robot_name = (state["robot"] or {}).get("kind", "panda").upper()
    form.addRow(
        t("运行位置", "Location"),
        line(
            t("本地", "Local")
            + t(" · 物理仿真 CPU", " · Physics on CPU")
            + f" · {robot_name} · "
            + t("版本", "Revision")
            + f" {state['revision']}"
        ),
    )
    obs = line(", ".join(protocol["observations"]))
    obs.setObjectName("experiment-observations")
    obs.setWordWrap(True)
    form.addRow(t("授权观测", "Observations"), obs)
    rules = line(
        f"v{protocol['version']} · {protocol['timeout']:g} s · "
        + t("稳定 ", "stable ")
        + f"{protocol['stable_time']:g} s"
    )
    rules.setObjectName("experiment-protocol")
    form.addRow(t("评测规则", "Protocol"), rules)
    note = line(
        t(
            "双指夹起至少 5 cm，方块完全入盒后松夹，保持稳定，全程不碰盒沿。",
            "Lift at least 5 cm with both fingers, release fully inside the bin and settle without rim contact.",
        )
        if protocol.get("release_in_bin")
        else t(
            "旧规则 · 双指夹起至少 5 cm，松手后在盒底保持稳定，全程不碰盒沿。",
            "Legacy rule · Lift at least 5 cm with both fingers, release and settle in the bin without rim contact.",
        )
    )
    note.setWordWrap(True)
    form.addRow(note)


def _report(host, title, results):
    t = host.t
    times = [row["completion_time"] for row in results if row["success"]]
    ids, seeds = results[0]["id"], str(results[0]["seed"])
    if len(results) > 1:
        ids += f" – {results[-1]['id']}"
        seeds += f" – {results[-1]['seed']}"
    parts = [
        f"{title}   {len(times)}/{len(results)}   ·   {ids}",
        t("测试种子 ", "Test seeds ") + seeds,
    ]
    if times:
        parts.append(t("平均成功用时 ", "Mean success time ") + f"{sum(times) / len(times):.2f} s")
    reasons = Counter(r["reason"] for r in results if not r["success"])
    if reasons:
        parts.append(
            t("失败原因 ", "Failures ")
            + " · ".join(f"{reason} × {count}" for reason, count in reasons.items())
        )
    return "\n".join(parts)


def _separator(host):
    separator = line()
    separator.setFixedHeight(1)
    separator.setStyleSheet(f"background:{host.colors['line']}; margin:0 10px")
    return separator


def _table(host, columns):
    table = QTableWidget(0, columns)
    table.verticalHeader().hide()
    table.horizontalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    table.verticalHeader().setDefaultSectionSize(36)
    table.setShowGrid(False)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
    table.setStyleSheet(
        "QTableWidget {border:0; background:transparent}"
        "QTableWidget::item {padding:0 10px; border-bottom:1px solid " + host.colors["line"] + "}"
    )
    return table


class _ProgressHeader(QWidget):
    """Reserve full button hit areas even with an open Agent on a small screen."""

    def __init__(self, page):
        super().__init__()
        self.page = page
        self.setObjectName("header")
        self.setAttribute(Qt.WA_StyledBackground)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(15, 0, 12, 0)
        layout.setSpacing(10)
        self.setFixedHeight(43)

    def fit(self):
        page = self.page
        app_scale = max(1.0, self.fontMetrics().height() / 20)
        compact = self.width() < 590 * app_scale
        for button in (page.primary, page.secondary):
            button.setText("" if compact else button.accessibleName())
            button.setMinimumWidth(36 if compact else 75)
        page.steps.setVisible(self.width() >= app_scale * 440)
        page.progress.setVisible(self.width() >= app_scale * 290)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()


class Training:
    def __init__(self, host):
        self.host, self.project, self.ui, self.t = host, host.project, host.ui, host.t
        self.task = None
        self.tasks = []
        self.history = []
        self._log_revision = None
        self._recovery_key = None
        self._evaluations = {}
        self._preview_world = None
        self._preview_key = None
        self._world_job = None
        self.left = self._left()
        self.center = self._center()
        self.right = sidebar(host, self._right())
        self.logs = _table(host, 2)
        self.logs.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.logs.setColumnWidth(0, 160)
        self.bottom = bottom(host, [(None, self.t("日志", "Logs"))], [self.logs], "training_tab")
        self.refresh()

    def _left(self):
        host, t = self.host, self.t
        left, column = panel(gap=6)
        top, box = panel(name="dock")
        box.addWidget(
            header(
                host,
                t("训练任务", "Training jobs"),
                ("plus", t("新建训练", "New training"), self.new_job),
            )
        )
        self.job_list = Records(host, "training-jobs", self.select_job)
        self.job_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.job_list.customContextMenuRequested.connect(self._context)
        box.addWidget(self.job_list, 1)
        column.addWidget(top, 56)
        lower, box = panel(name="dock")
        self.snapshots = Records(host, "training-checkpoints", self.select_checkpoint, indent=False)
        self.snapshots.setContextMenuPolicy(Qt.CustomContextMenu)
        self.snapshots.customContextMenuRequested.connect(lambda pos: self._context(pos, True))
        self.snapshots.itemDoubleClicked.connect(lambda _: self.compare())
        self._lower = lower
        box.addWidget(
            header(
                host,
                t("检查点", "Checkpoints"),
                ("chevron-down", t("展开或折叠", "Expand / collapse"), self._collapse),
            )
        )
        box.addWidget(self.snapshots, 1)
        column.addWidget(lower, 44)
        self._collapse(toggle=False)
        return left

    def _collapse(self, toggle=True):
        key = "checkpoints_collapsed"
        if toggle:
            self.ui[key] = not self.ui.get(key)
        self._lower.setMaximumHeight(39 if self.ui.get(key) else 16777215)

    def _center(self):
        host, t, c = self.host, self.t, self.host.colors
        center, body = panel(name="dock")
        self.header = bar = _ProgressHeader(self)
        row = bar.layout()
        self.job_name = line(size=18)
        self.steps = line()
        self.progress = QProgressBar()
        self.progress.setRange(0, 10000)
        self.progress.setTextVisible(False)
        self.progress.setMinimumWidth(24)
        self.progress.setMaximumWidth(310)
        self.progress.setFixedHeight(5)
        self.progress.setStyleSheet(
            "QProgressBar{border:0;border-radius:2px;background:" + c["line"] + "}"
            "QProgressBar::chunk{border-radius:2px;background:" + c["accent"] + "}"
        )
        row.addWidget(self.job_name, 1)
        row.addWidget(self.steps)
        row.addWidget(self.progress, 2)
        self.primary, self.secondary = QPushButton(), QPushButton()
        for button, slot in ((self.primary, self._primary), (self.secondary, self._secondary)):
            button.setMinimumWidth(75)
            button.setFixedHeight(30)
            button.clicked.connect(slot)
            row.addWidget(button)
        body.addWidget(bar)
        self.reward = Plot(
            host, t("平均回报", "Mean return"), training=True, select=self._graph_selected
        )
        self.success = Plot(
            host, t("成功率", "Success rate"), training=True, percent=True, select=self._graph_selected
        )
        body.addWidget(self.reward, 52)
        body.addWidget(_separator(host))
        body.addWidget(self.success, 48)
        return center

    def _right(self):
        host, t = self.host, self.t
        right, column = panel(gap=6)
        top, box = panel(name="dock")
        box.addWidget(header(host, t("训练配置", "Training setup")))
        self.fields = []
        form = QFormLayout()
        form.setContentsMargins(14, 10, 10, 16)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        for i, name in enumerate(
            [
                t("算法", "Algorithm"),
                t("并行环境", "Environments"),
                t("学习率", "Learning rate"),
                t("批量大小", "Batch size"),
                t("设备", "Device"),
                t("随机种子", "Random seed"),
            ]
        ):
            label = line(name)
            label.setMinimumWidth(104)
            field = QComboBox() if i in (0, 4) else QLineEdit()
            if isinstance(field, QLineEdit):
                field.setReadOnly(True)
            else:
                field.setEnabled(False)
            field.setAccessibleName(name)
            field.setFixedHeight(max(27, field.fontMetrics().height() + 5))
            field.setToolTip(
                t(
                    "已固定的训练配置。新建训练可修改。",
                    "Frozen configuration. Create a job to change it.",
                )
            )
            self.fields.append(field)
            form.addRow(label, field)
        box.addLayout(form)
        column.addWidget(top)
        preview, box = panel(name="dock")
        bar = header(
            host,
            t("训练预览", "Training preview"),
            ("chevron-down", t("展开或折叠", "Expand / collapse"), self._toggle_preview),
        )
        box.addWidget(bar)
        surface, layout = panel(margins=(5, 7, 5, 4))
        self.preview = CameraView(host)
        self.preview.setMinimumHeight(160)
        self.preview.setAccessibleName(t("训练预览", "Training preview"))
        self.preview_timer = QTimer(self.preview)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self._render)
        self.preview.reflow = lambda: self.preview_timer.start(70)
        layout.addWidget(self.preview, 1)
        box.addWidget(surface, 1)
        self.preview_surface = surface
        surface.setVisible(not self.ui.get("hide_training_preview", False))
        column.addWidget(preview, 1)
        return right

    def _toggle_preview(self):
        hide = self.ui["hide_training_preview"] = not self.ui.get("hide_training_preview", False)
        self.preview_surface.setVisible(not hide)
        if not hide:
            self.preview_timer.start(0)

    def _context(self, position, snapshot=False):
        view = self.snapshots if snapshot else self.job_list
        item = view.itemAt(position)
        if item is None:
            return
        key = item.data(Qt.UserRole)
        if key == "root":
            return
        if snapshot:
            self.select_checkpoint(key)
        else:
            self.select_job(key)
        menu = QMenu(self.host)
        for title, slot in [
            (self.t("对比检查点", "Compare checkpoints"), self.compare),
            (self.t("独立评测", "Evaluate policy"), self.evaluate),
            (self.t("发布为技能", "Publish skill"), self.publish),
            (self.t("导出 PyTorch 权重…", "Export PyTorch weights…"), self.export_weights),
        ]:
            menu.addAction(title, slot).setEnabled(bool(self.history))
        menu.exec(view.viewport().mapToGlobal(position))

    def _primary(self):
        # Buttons and shortcuts share this last check, including files changed
        # since the previous UI tick. Never let a stale button start a worker.
        if self._recovery_key is not None:
            self.refresh()
        else:
            self.tick()
        if not self.primary.isEnabled():
            return
        if not self.task:
            self.new_job()
        elif self.task["status"] == "completed":
            self.evaluate()
        else:
            action = "pause" if self.task["status"] in jobs.ACTIVE else "resume"
            self._request(action)

    def _secondary(self):
        if self.task and self.task["status"] in jobs.ACTIVE | {"paused"}:
            self._request("stop")
        else:
            self.new_job()

    def _request(self, action):
        try:
            jobs.request(self.project, self.task["id"], action)
            self.refresh()
        except (OSError, ValueError, RuntimeError) as exc:
            self.host.message(str(exc))

    def select_job(self, key):
        if key == "root":
            self.ui["training_folded"] = not self.ui.get("training_folded", False)
        else:
            self.ui.update(job=key, checkpoint=None)
        self.refresh()

    def select_checkpoint(self, key):
        self.ui["checkpoint"] = key
        self._curves()
        self.preview_timer.start(0)

    def _graph_selected(self, x):
        if self.history:
            best = min(self.history, key=lambda m: abs(m["steps"] - x))
            self.snapshots.setCurrentRow(len(self.history) - self.history.index(best) - 1)
            self.select_checkpoint(best["checkpoint"])

    def _metric(self):
        if not self.history:
            return None
        key = self.ui.get("checkpoint")
        return next((m for m in self.history if m["checkpoint"] == key), self.history[-1])

    def _curves(self):
        current = self._metric()
        marker = current["steps"] if current and self.ui.get("checkpoint") else None
        for chart, field, color in (
            (self.reward, "reward", "accent"),
            (self.success, "success_rate", "blue"),
        ):
            values = list(_samples(self.history, field))
            caption = chart.title
            if self.history and self.history[-1].get("rollouts"):
                caption += self.t("（最近 4 回合均值）", " (trailing 4 episodes)")
            chart.curves(
                [(caption, self.host.colors[color], values)] if values else [],
                values[-1][0] if values else 1,
                marker,
            )

    def _policy(self, job, metric):
        return jobs.verified_policy(self.project, job, metric)

    def _render(self):
        if not self.preview.isVisible():
            return
        if not self.history:
            self._preview_key = None
            demos = [r["id"] for r in self.project.runs() if r["kind"] == "demo"]
            if demos:
                self.preview.picture(demos[-1], 4.2, "viewport", 480, 380)
                self.preview.caption = self.t("示范", "Demo") + " · " + demos[-1]
            else:
                self.preview.request = None
                self.preview.display(QPixmap(), self.t("等待检查点", "Waiting for checkpoint"))
            return
        metric = self._metric()
        w, h = max(60, self.preview.width()), max(60, self.preview.height())
        key = self.task["id"], metric["policy_sha256"], w, h
        if key == self._preview_key:
            return
        try:
            policy = self._policy(key[0], metric)
            definition = self.task["definition"]
            if self._world_job != key[0]:
                self._preview_world = runs.make_world(
                    self.project, definition["state"], definition["seed"]
                )
                self._base_fovy = self._preview_world.model.camera("viewport").fovy[0]
                self._world_job = key[0]
            world = self._preview_world
            world.reset()
            until = min(4.2, definition["state"]["protocol"]["timeout"])
            while world.time < until - 1e-8:
                world.step(policy(runs.observe(world, definition["state"]["protocol"])))
            world.model.camera("viewport").fovy[0] = min(68.0, self._base_fovy * max(1.0, 1.13 * h / w))
            pix = self.host.media.render(
                world.model, world.frame(), "viewport", int(w * 1.6), int(h * 1.6)
            )
            self.preview.request = None
            self.preview.display(pix)
            self.preview.setToolTip(f"{key[0]} · {_step(metric)} · {world.time:.2f} s")
            self._preview_key = key
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            self._preview_key = None
            self.preview.display(QPixmap(), str(exc))

    def _evaluation_logs(self):
        # Only formal runs contribute here. In particular, never copy a
        # learner's batch success rate into the independent evaluation log.
        revision = latest_event(self.project)
        if revision != self._log_revision:
            self._log_revision = revision
            self._evaluations.clear()
            t = self.t
            for run in self.project.runs():
                if run["kind"] != "evaluation":
                    continue
                definition = run["definition"]
                source = definition.get("source")
                policy = definition.get("policy")
                if not isinstance(source, dict) or not isinstance(source.get("job"), str):
                    continue
                if not isinstance(policy, dict) or "iteration" not in policy:
                    continue
                iteration = policy["iteration"]
                stage = (
                    t("训练前", "Initial")
                    if iteration == 0
                    else t(f"第 {iteration} 轮", f"Update {iteration}")
                )
                result = run["result"]
                outcome = (
                    t("成功", "Success")
                    if result["success"]
                    else t("失败", "Failure") + f" ({result['reason']})"
                )
                text = " · ".join(
                    [
                        t("独立评测", "Evaluation"),
                        stage,
                        t("测试种子 ", "Test seed ") + str(definition["seed"]),
                        run["id"],
                        outcome,
                    ]
                )
                self._evaluations.setdefault(source["job"], []).append((run["created"], text))
        return self._evaluations.get(self.task["id"], [])

    def _log(self):
        t = self.t
        logs = []
        if self.task:
            # Timestamps from the actual worker. The elapsed timer excludes pauses.
            for metric in self.history:
                elapsed = metric.get("seconds")
                at = f"+{elapsed:.2f} s" if elapsed is not None else "—"
                logs.append((at, t("已保存检查点 ", "Checkpoint saved ") + _step(metric)))
            message = _status(self.host, self.task["status"])
            if self.task["error"]:
                message += " · " + self.task["error"]
            events = [*self._evaluation_logs(), (self.task["updated"], message)]
            for date, text in sorted(events, key=lambda event: event[0]):
                at = datetime.fromisoformat(date).astimezone().strftime("%H:%M:%S")
                logs.append((at, text))
        self.logs.setRowCount(len(logs))
        for row, (stamp, message) in enumerate(logs):
            for col, text in enumerate((stamp, message)):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                if not col:
                    item.setTextAlignment(Qt.AlignCenter)
                self.logs.setItem(row, col, item)
        self.logs.scrollToBottom()
        QTimer.singleShot(0, self.logs, self.logs.scrollToBottom)

    def _recovery_stamp(self):
        if not self.task or self.task["status"] in jobs.ACTIVE | {"completed"}:
            return None
        job = self.task["id"]
        key = [job, self.task["updated"]]
        try:
            root = jobs.folder(self.project, job)
        except (OSError, ValueError):
            return key
        directory = root / "checkpoints"
        step = self.task["progress"].get("iteration", 1)
        for path in (root / "policy.json", directory, directory / f"step_{step:06d}.json"):
            try:
                stat = path.stat()
                key.append((stat.st_mtime_ns, stat.st_size))
            except OSError:
                key.append(None)
        return key

    def tick(self):
        fresh = jobs.jobs(self.project)
        if self._recovery_stamp() != self._recovery_key or [
            (j["updated"], j["status"]) for j in fresh
        ] != [(j["updated"], j["status"]) for j in self.tasks]:
            self.refresh(fresh)
        elif self.task and latest_event(self.project) != self._log_revision:
            self._log()

    def refresh(self, tasks=None):
        t, c = self.t, self.host.colors
        self.tasks = jobs.jobs(self.project) if tasks is None else tasks
        current = self.ui.get("job")
        self.task = next(
            (j for j in self.tasks if j["id"] == current), self.tasks[-1] if self.tasks else None
        )
        job = self.task and self.task["id"]
        self.ui["job"] = job
        self.history = jobs.metrics(self.project, job) if self.task else []
        if not any(m["checkpoint"] == self.ui.get("checkpoint") for m in self.history):
            self.ui["checkpoint"] = None
        opened = not self.ui.get("training_folded", False)
        rows = [Item("root", self.project.name, expanded=opened)]
        if opened:
            for item in reversed(self.tasks):
                color = (
                    c["green"]
                    if item["status"] in jobs.ACTIVE
                    else "#EC695E"
                    if item["status"] == "failed"
                    else c["muted"]
                )
                rows.append(
                    Item(
                        item["id"],
                        item["id"],
                        "dot",
                        0,
                        "eye",
                        color,
                        _status(self.host, item["status"]),
                    )
                )
        self.job_list.set_rows(rows, job)
        self.snapshots.set_rows(
            [
                Item(
                    m["checkpoint"], _step(m), "file", tooltip=f"{_step(m)}  ·  {m['success_rate']:.1%}"
                )
                for m in reversed(self.history)
            ],
            self.ui.get("checkpoint"),
        )
        self.job_name.setText(job or "—")
        status = self.task["status"] if self.task else ""
        metrics = self.task["progress"] if self.task else {}
        definition = self.task["definition"] if self.task else {}
        iteration, total = metrics.get("iteration", 0), definition.get("iterations", 1)
        self.progress.setValue(round(10000 * iteration / total))
        if iteration:
            steps = metrics["steps"]
            unit = t("样本", "samples") if metrics.get("step_unit") == "samples" else t("步", "steps")
            self.steps.setText(f"{steps:,} / {round(steps * total / iteration):,} {unit}")
        else:
            self.steps.setText(f"0 / {total} " + t("轮", "updates") if self.task else "")
        self.progress.setToolTip(f"{iteration}/{total} · " + _status(self.host, status))
        active = status in jobs.ACTIVE
        reason = ""
        if not self.task:
            action = "plus", t("新建", "New")
        elif status == "completed":
            action = "chart-line", t("评测", "Evaluate")
        elif active:
            action = "pause", t("暂停", "Pause")
        else:
            from ..archive import resume_status

            # Other workers may refresh the job list every 600 ms. Rebuild the
            # selected trainer's identity only on change or an explicit refresh.
            key = self._recovery_stamp()
            if tasks is None or key != self._recovery_key:
                self._recovery = resume_status(self.project, self.task)
            self._recovery_key = key
            mode, reason = self._recovery
            action = (
                "play",
                t("从头重试", "Retry from start") if mode == "retry" else t("继续", "Resume"),
            )
        if not self.task or active or status == "completed":
            self._recovery_key = None
        self.primary.setIcon(icon(action[0], c["text"], 16))
        tip = t("无法续训", "Cannot resume") + " · " + reason if reason else action[1]
        for button in (self.primary, self.host.transport[1]):
            button.setAccessibleName(action[1])
            button.setToolTip(tip)
            button.setEnabled(not reason and status not in ("stopping", "pausing"))
        self.secondary.setVisible(bool(self.task))
        stop = active or status == "paused"
        self.secondary.setAccessibleName(t("停止", "Stop") if stop else t("新建", "New"))
        self.secondary.setToolTip(self.secondary.accessibleName())
        self.secondary.setIcon(icon("square" if stop else "plus", c["text"], 16))
        self.secondary.setEnabled(status != "stopping")
        self.header.fit()
        self.job_name.setToolTip(self.steps.text() + " · " + self.progress.toolTip())
        algorithm = definition.get("algorithm", "ppo")
        options = {**DEFAULTS[algorithm], **definition.get("options", {})}
        size = options["batch_size"]
        if algorithm == "bc" and type(size) is int:
            size = min(size, len(definition["demos"]))
        for field, value in zip(
            self.fields,
            [
                algorithm.upper(),
                definition.get("execution", {}).get("workers", 1),
                options["learning_rate"],
                size,
                _device_name(options.get("device", "cpu")),
                definition.get("seed", 42),
            ],
            strict=True,
        ):
            if isinstance(field, QComboBox):
                field.clear()
                field.addItem(str(value))
            else:
                field.setText(str(value))
        device = definition.get("compute", compute.CPU)
        self.fields[4].setToolTip(
            t("策略更新", "Policy updates")
            + f" · {device['name']} · {device['precision']}\n"
            + t("物理仿真和评测", "Simulation and evaluation")
            + " · CPU"
        )
        self._curves()
        self._log()
        self.preview_timer.start(0)
        if getattr(self.host, "page", None) is self:
            self.host.status()
        if getattr(self.host, "chat", None):
            self.host.chat.refresh()

    def seek(self, _t):
        self.preview_timer.start(0)

    def new_job(self):
        t = self.t
        dialog = QDialog(self.host)
        dialog.setWindowTitle(t("新建训练", "New training"))
        dialog.setMinimumWidth(470)
        form = QFormLayout(dialog)
        form.setContentsMargins(22, 18, 22, 16)
        form.setVerticalSpacing(10)
        algorithm = QComboBox()
        algorithm.addItems(["PPO", "BC"])
        rounds = _integers(1, 100000, 8)
        seed = _integers(0, 2**31 - 1, 42)
        batch = _integers(2, 4096, 8)
        workers = _integers(1, min(32, cpu_budget()), 1)
        workers.setObjectName("training-workers")
        workers.setToolTip(
            t(
                "并发采样的独立世界数量；不改变批量大小。多个训练任务共用 CPU 采样预算。",
                "Independent sampling worlds; batch size is unchanged. Jobs share a CPU sampling budget.",
            )
        )
        rate = QDoubleSpinBox()
        rate.setDecimals(6)
        rate.setRange(0.000001, 1.0)
        rate.setSingleStep(0.01)
        rate.setValue(0.18)
        device = _device_field(self.host)
        device_row = QHBoxLayout()
        device_row.addWidget(device, 1)
        if cuda_env.supported():
            from .cuda_setup import configure

            setup = QPushButton(t("配置 CUDA…", "Set up CUDA…"))
            setup.setObjectName("cuda-setup")
            setup.setAutoDefault(False)

            def configure_device():
                if configure(dialog, t):
                    device.refresh_devices()

            setup.clicked.connect(configure_device)
            device_row.addWidget(setup)
        for key, field in [
            (t("算法", "Algorithm"), algorithm),
            (t("训练轮数", "Updates"), rounds),
            (t("学习率", "Learning rate"), rate),
            (t("批量大小", "Batch size"), batch),
            (t("采样并发", "Sampling workers"), workers),
            (t("设备", "Device"), device),
            (t("随机种子", "Random seed"), seed),
        ]:
            field.setAccessibleName(key)
            form.addRow(key, device_row if field is device else field)
        state = self.project.state()
        _preview_definition(self.host, form, state)
        summary = line(color=self.host.colors["muted"])
        summary.setWordWrap(True)
        form.addRow(summary)
        buttons, start = _buttons(self.host, dialog, t("开始训练", "Start training"))
        form.addRow(buttons)
        demos = jobs.selected_demos(self.project)
        selected = len(demos)
        missing = sorted(set(INTERFACE["observations"]) - set(state["protocol"]["observations"]))
        robot = state["robot"]
        compatible = not robot or (robot.get("verified") and robot.get("kind") == "panda")

        def select():
            bc = algorithm.currentText() == "BC"
            workers.setEnabled(not bc)
            rounds.setValue(6 if bc else 8)
            defaults = DEFAULTS[algorithm.currentText().lower()]
            batch.setRange(1 if bc else 2, max(1, min(selected, 4096)) if bc else 4096)
            batch.setValue(defaults["batch_size"])
            rate.setValue(defaults["learning_rate"])
            message = (
                t(f"已选择 {selected} 条示范轨迹", f"{selected} selected demonstrations")
                if selected
                else t("请先在数据集中选择示范。", "Select demonstrations in Datasets first.")
            )
            summary.setText(
                message
                if bc
                else t(
                    "用物理回合学习夹爪开度和搬运高度。",
                    "Learn grip width and clearance from simulated rollouts.",
                )
            )
            if missing:
                summary.setText(t("缺少授权观测 ", "Missing observations ") + ", ".join(missing))
            if not compatible:
                summary.setText(
                    t("抓放训练需要已匹配的 Panda。", "Pick and place requires a verified Panda.")
                )
            start.setEnabled(compatible and not missing and (bool(selected) or not bc))

        algorithm.currentIndexChanged.connect(select)
        select()
        if dialog.exec() != QDialog.Accepted or not start.isEnabled():
            return
        try:
            job = jobs.submit(
                self.project,
                algorithm.currentText().lower(),
                seed=seed.value(),
                iterations=rounds.value(),
                workers=workers.value() if algorithm.currentText() == "PPO" else 1,
                options={
                    "batch_size": batch.value(),
                    "learning_rate": rate.value(),
                    "device": device.currentData(),
                },
                expected_revision=state["revision"],
                expected_demos=demos if algorithm.currentText() == "BC" else None,
            )
            self.ui.update(job=job, checkpoint=None)
            self.host.refresh()
        except Conflict:
            self.host.message(
                t(
                    "场景或示范已变更，请重新核对训练设置。",
                    "Scene or demos changed. Review the training setup again.",
                )
            )
        except (OSError, ValueError, RuntimeError) as exc:
            self.refresh()
            self.host.message(str(exc))

    def _need_policy(self):
        if not self.history:
            self.host.message(self.t("请先完成一轮训练。", "Complete a training update first."))
            return False
        return True

    def compare(self):
        if self.ui.get("job") != (self.task and self.task["id"]):
            self.refresh()
        if not self._need_policy():
            return
        history = self.history
        if len(history) == 1:
            return self.evaluate(before=True)
        t = self.t
        dialog = QDialog(self.host)
        dialog.setWindowTitle(t("对比检查点", "Compare checkpoints") + " · " + self.task["id"])
        dialog.setMinimumWidth(470)
        layout = QVBoxLayout(dialog)
        controls, row = panel(horizontal=True, gap=12)
        choices = []
        selected = history.index(self._metric())
        for default in [selected - 1, selected] if selected else [0, 1]:
            combo = QComboBox()
            combo.addItems([_step(m) for m in history])
            combo.setCurrentIndex(default)
            row.addWidget(combo, 1)
            choices.append(combo)
        layout.addWidget(controls)
        table = _table(self.host, 3)
        table.setRowCount(4)
        layout.addWidget(table)
        note = line(
            t(
                "训练采样指标。独立评测会使用新布局。",
                "Training samples only. Evaluation uses held-out layouts.",
            ),
            color=self.host.colors["muted"],
        )
        layout.addWidget(note)

        buttons, start = _buttons(self.host, dialog, t("评测两者", "Evaluate both"))
        layout.addWidget(buttons)

        def update():
            a, b = [history[combo.currentIndex()] for combo in choices]
            start.setEnabled(a["iteration"] != b["iteration"])
            for i, (title, key, fmt) in enumerate(
                [
                    (t("平均回报", "Mean return"), "reward", ".4f"),
                    (t("成功率", "Success rate"), "success_rate", ".1%"),
                    (t("损失", "Loss"), "loss", ".5g"),
                    (t("回合数", "Episodes"), "episodes", "d"),
                ]
            ):
                for j, value in enumerate([title, format(a[key], fmt), format(b[key], fmt)]):
                    table.setItem(i, j, QTableWidgetItem(value))

        for combo in choices:
            combo.currentIndexChanged.connect(update)
        update()
        if dialog.exec() == QDialog.Accepted and start.isEnabled():
            self.evaluate([history[c.currentIndex()] for c in choices])

    def evaluate(self, chosen=None, *, before=False):
        if not self._need_policy():
            return
        t = self.t
        dialog = QDialog(self.host)
        dialog.setWindowTitle(t("独立评测", "Independent evaluation"))
        dialog.setMinimumWidth(475)
        form = QFormLayout(dialog)
        job = self.task["id"]
        state = self.task["definition"]["state"]
        current = self._metric()
        initial_sha = self.task["progress"].get("initial_sha256")
        options = QComboBox()
        options.setObjectName("evaluation-policy")
        options.addItem(f"{job} · {_step(current)}")
        options.addItem(t("训练前后对比", "Before and after training") + f" · {_step(current)}")
        if before:
            options.setCurrentIndex(1)
        # Freeze the exact policy versions at dialog creation. Another worker may
        # save new checkpoints before the evaluation is confirmed.
        candidates = []
        for other in reversed(self.tasks):
            if other["id"] == job or not other["progress"]:
                continue
            previous = other["definition"]["state"]
            if any(previous[k] != state[k] for k in ("robot", "scene", "simulation", "protocol")):
                continue
            metric = other["progress"]
            candidates.append((other["id"], metric))
            options.addItem(f"{job} · {_step(current)} ↔ {other['id']} · {_step(metric)}")
        if chosen:
            form.addRow(t("检查点", "Checkpoints"), line(" / ".join(_step(v) for v in chosen)))
        else:
            form.addRow(t("检查点", "Checkpoints"), options)
        count, first_seed = _integers(1, 64, 3), _integers(0, 2**30, 101)
        form.addRow(t("测试布局数", "Test cases"), count)
        form.addRow(t("起始种子", "First seed"), first_seed)
        _preview_definition(self.host, form, state)
        buttons, _ = _buttons(self.host, dialog, t("开始评测", "Evaluate"))
        form.addRow(buttons)
        if dialog.exec() != QDialog.Accepted:
            return
        if chosen:
            policies = [(job, metric) for metric in chosen]
        elif options.currentIndex() == 1:
            policies = [(job, None), (job, current)]
        elif options.currentIndex() >= 2:
            policies = [(job, current), candidates[options.currentIndex() - 2]]
        else:
            policies = [(job, current)]
        seeds = range(first_seed.value(), first_seed.value() + count.value())
        progress = QProgressDialog(
            t("评测中…", "Evaluating…"), t("取消", "Cancel"), 0, len(seeds) * len(policies), self.host
        )
        progress.setWindowModality(Qt.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.show()
        summaries, completed = [], 0
        try:
            # Load both frozen versions before creating any permanent records.
            verified = [(name, m, self._policy(name, m)) for name, m in policies]
            if verified[0][1] is None:
                initial, target = verified[0][2], verified[1][2]
                jobs.verify_initial(initial, target, initial_sha)
            for policy_job, metric, policy in verified:
                results = []
                for seed in seeds:
                    progress.setValue(completed)
                    QApplication.processEvents()
                    if progress.wasCanceled():
                        break
                    source = {
                        "job": policy_job,
                        "iteration": policy.iteration,
                        "file": metric["checkpoint"] if metric else "initial.json",
                        "policy_sha256": policy.sha256,
                    }
                    results.extend(
                        runs.evaluate(self.project, policy.as_dict(), [seed], state=state, source=source)
                    )
                    completed += 1
                if results:
                    title = _step(metric) if metric else t("训练前", "Initial")
                    summaries.append(_report(self.host, f"{policy_job} · {title}", results))
                if progress.wasCanceled():
                    summaries.append(
                        t("已取消，保留已完成的记录。", "Cancelled. Completed runs were saved.")
                    )
                    break
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
            summaries.append(str(exc))
        finally:
            progress.close()
            progress.deleteLater()
        if completed:
            self._log()
        if summaries:
            self.host.message("\n\n".join(summaries))

    def export_weights(self):
        from .weights import export_weights

        if self._need_policy():
            export_weights(self.host, self.task["id"], self._metric()["iteration"])

    def publish(self):
        if not self._need_policy():
            return
        t = self.t
        metric = self._metric()
        job = self.task["id"]
        name, ok = QInputDialog.getText(
            self.host,
            t("发布为技能", "Publish skill") + f" · {job} · {_step(metric)}",
            t("技能名称", "Skill name"),
            text=t("放入盒子", "Place in bin"),
        )
        if not ok:
            return
        try:
            policy = self._policy(job, metric)
            library = SkillLibrary(child(self.project.root, "skills"))
            version = library.publish(name, policy)
            self.host.message(t("已保存技能", "Saved skill") + f" · {name} · {version[:12]}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.host.message(str(exc))
