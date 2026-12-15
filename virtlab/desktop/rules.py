"""Review the next experiment's observation boundary and scoring conditions."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QMessageBox,
    QVBoxLayout,
)

from ..project import OBSERVATIONS
from .common import line


class Rules(QDialog):
    def __init__(self, host):
        super().__init__(host)
        self.host = host
        t = host.t
        self.state = state = host.project.state()
        protocol = state["protocol"]
        self.setWindowTitle(t("评测规则", "Evaluation Rules") + f" · v{protocol['version']}")
        box = QVBoxLayout(self)
        box.setContentsMargins(22, 20, 22, 18)
        box.setSpacing(14)
        box.addWidget(
            line(t("Panda · 将方块放入收纳盒", "Panda · Place the block in the bin"), bold=True)
        )
        summary = line(
            t(
                "双指夹起至少 5 cm，方块完全入盒后松夹，在盒底保持稳定，全程不碰盒沿。",
                "Lift at least 5 cm with both fingers. Release only when fully inside the bin, then settle without rim contact.",
            )
            if protocol.get("release_in_bin")
            else t(
                "旧规则 · 双指夹起至少 5 cm，松手后在盒底保持稳定，全程不碰盒沿。",
                "Legacy rule · Lift at least 5 cm with both fingers, release and settle in the bin without rim contact.",
            )
        )
        summary.setWordWrap(True)
        box.addWidget(summary)
        self.changes = QComboBox()
        self.changes.addItem(t("当前规则", "Current rules"), {})
        for item in host.project.events(250):
            if item["action"] == "protocol_proposal":
                self.changes.addItem(
                    t("研究 Agent 提议", "Research agent proposal")
                    + f"  #{item['id']}   {item['created'][:19]} UTC",
                    item["data"],
                )
        self.changes.setVisible(self.changes.count() > 1)
        self.changes.currentIndexChanged.connect(self.populate)
        box.addWidget(self.changes)
        form = QFormLayout()
        form.setVerticalSpacing(10)
        self.timeout = QDoubleSpinBox()
        self.stability = QDoubleSpinBox()
        for label, key, field, limit in [
            (t("时限", "Time limit"), "timeout", self.timeout, 120),
            (t("稳定时长", "Stability window"), "stable_time", self.stability, 119.99),
        ]:
            field.setRange(0.01, limit)
            field.setSingleStep(0.1)
            field.setSuffix(" s")
            field.setObjectName(key)
            field.setMinimumHeight(32)
            form.addRow(label, field)
        box.addLayout(form)
        box.addWidget(line(t("授权给策略的观测", "Observations shared with the policy"), bold=True))
        self.keys = {}
        grid = QGridLayout()
        for i, (key, caption) in enumerate(
            zip(
                OBSERVATIONS,
                (
                    t("仿真时间", "Time"),
                    t("关节位置", "Joint positions"),
                    t("末端位置", "Tool position"),
                    t("夹爪开度", "Gripper width"),
                    t("抓点测量", "Measured pick"),
                    t("放置点测量", "Measured place"),
                ),
                strict=True,
            )
        ):
            button = self.keys[key] = QCheckBox(caption)
            button.setObjectName("obs_" + key)
            grid.addWidget(button, i // 2, i % 2)
        box.addLayout(grid)
        note = line(
            t(
                "参考策略、BC 和 PPO 需要时间、抓点与放置点测量。修改仅用于后续新运行，历史成绩仍按原版本计算。",
                "The reference, BC and PPO policies need time and both measured targets. Changes affect new runs only. Existing scores keep their original rules.",
            ),
            size=14,
            color=host.colors["muted"],
        )
        note.setWordWrap(True)
        box.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal)
        buttons.button(QDialogButtonBox.Ok).setText(t("确认新版本", "Confirm new version"))
        buttons.button(QDialogButtonBox.Cancel).setText(t("取消", "Cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)
        self.populate()
        self.resize(min(550, host.width() - 48), self.sizeHint().height())

    def populate(self, *_):
        data = {**self.state["protocol"], **self.changes.currentData()}
        self.timeout.setValue(data["timeout"])
        self.stability.setValue(data["stable_time"])
        for key, button in self.keys.items():
            button.setChecked(key in data["observations"])

    def accept(self):
        proposed = {
            "observations": [k for k, b in self.keys.items() if b.isChecked()],
            "timeout": self.timeout.value(),
            "stable_time": self.stability.value(),
        }
        existing = self.state["protocol"]
        if existing != {**existing, **proposed}:
            try:
                self.host.project.configure(protocol=proposed, base=self.state["revision"])
            except ValueError as exc:
                QMessageBox.warning(self, self.windowTitle(), str(exc))
                return
        super().accept()
