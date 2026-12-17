"""Windows accelerator setup. No downloads until the user confirms."""

from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from .. import compute, cuda_env
from .common import line

_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cuda-setup")


def watch_device(label, t):
    """The label owns the timer, so changing settings pages cancels UI callbacks."""
    timer = QTimer(label)
    pending = None

    def display(text, detail=""):
        label.full_text = text
        label.setAccessibleName(text)
        label.setToolTip(detail or text)
        label.setText(label.fontMetrics().elidedText(text, Qt.ElideRight, label.width()))

    def poll():
        if not pending.done():
            return
        timer.stop()
        try:
            report = pending.result()
            target = compute.preferred(report)
            name = target["device"].upper()
            detail = report.get("nvidia") or target["name"]
            if name != "CPU":
                detail += "\n" + report.get("python", "")
            display(t("训练设备 · ", "Training · ") + name, detail)
        except Exception as exc:
            display(t("训练设备 · CPU", "Training · CPU"), str(exc))

    def refresh():
        nonlocal pending
        display(t("检测训练设备…", "Checking training device…"))
        pending = _pool.submit(compute.devices)
        timer.start(100)

    timer.timeout.connect(poll)
    refresh()
    return refresh


def configure(parent, t):
    dialog = QDialog(parent)
    dialog.setWindowTitle(t("训练环境", "Training environment"))
    dialog.setMinimumWidth(440)
    layout = QVBoxLayout(dialog)
    layout.setSpacing(12)
    heading = line(t("正在检测 NVIDIA 显卡…", "Checking NVIDIA GPUs…"), bold=True)
    heading.setWordWrap(True)
    layout.addWidget(heading)
    status = line()
    status.setWordWrap(True)
    layout.addWidget(status)
    auto = QPushButton(t("重新检测已有环境", "Detect environments again"))
    existing = QPushButton(t("选择已有环境的 python.exe…", "Choose an existing python.exe…"))
    install = QPushButton(
        t("创建专用环境并安装 CUDA 版 PyTorch…", "Create environment and install CUDA PyTorch…")
    )
    cpu = QPushButton(t("仅使用 CPU", "Use CPU only"))
    close = QPushButton(t("关闭", "Close"))
    for button in (auto, existing, install, cpu, close):
        button.setAutoDefault(False)
        layout.addWidget(button)
    info = line(
        t(
            "环境选择立即保存，供新任务使用。物理仿真仍使用 CPU。",
            "Changes are saved immediately for new jobs. Physics stays on CPU.",
        )
    )
    info.setWordWrap(True)
    layout.addWidget(info)
    timer = QTimer(dialog)
    nvidia, devices = cuda_env.nvidia, compute.devices
    pending = _pool.submit(lambda: (nvidia(), devices()))
    working = False

    def show(report):
        preferred = compute.preferred(report)
        if preferred["device"] != "cpu":
            status.setText(
                t("已验证 ", "Verified ") + preferred["name"] + "\n" + report.get("python", "")
            )
        else:
            status.setText(
                t(
                    "当前使用 CPU。可选择已安装 NumPy 和 CUDA 版 PyTorch 的可信环境，或按需安装。",
                    "Using CPU. Choose a trusted environment with NumPy and CUDA PyTorch, or install on demand.",
                )
            )

    def poll():
        if not pending.done():
            return
        timer.stop()
        try:
            if working:
                show(pending.result())
                dialog.accept()
            else:
                name, report = pending.result()
                heading.setText(name or t("未识别到 NVIDIA 驱动", "NVIDIA driver not detected"))
                show(report)
        except Exception as exc:
            status.setText(
                t("环境不可用，仍可使用 CPU。", "Environment unavailable. CPU is still available.")
                + "\n"
                + str(exc)
            )
        finally:
            for button in (auto, existing, install, cpu):
                button.setEnabled(True)

    def start(action, message):
        nonlocal pending, working
        working = True
        for button in (auto, existing, install, cpu):
            button.setEnabled(False)
        status.setText(message)
        pending = _pool.submit(action)
        timer.start(150)

    def choose():
        path, _ = QFileDialog.getOpenFileName(
            dialog, t("选择可信的 Python", "Choose trusted Python"), "", "Python (python.exe)"
        )
        if path:
            start(lambda: cuda_env.choose(path), t("正在验证 BC 和 PPO…", "Checking BC and PPO…"))

    def setup():
        text = t(
            "将按需下载 uv、Python 3.12、NumPy 和 PyTorch CUDA 12.6，需数 GB 空间。不会安装显卡驱动或修改已有 Python。关闭窗口后安装仍会继续。",
            "Downloads uv, Python 3.12, NumPy and PyTorch CUDA 12.6 as needed. Requires several GB. Existing Python and drivers stay unchanged. Installation continues if closed.",
        )
        if (
            QMessageBox.question(
                dialog,
                dialog.windowTitle(),
                text + "\n" + str(cuda_env.home() / "cu126"),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            == QMessageBox.Yes
        ):
            start(cuda_env.install, t("正在安装并验证…", "Installing and verifying…"))

    def disable():
        cuda_env.save(None)
        dialog.accept()

    cpu.clicked.connect(disable)
    auto.clicked.connect(lambda: start(cuda_env.detect, t("正在检测…", "Checking…")))
    existing.clicked.connect(choose)
    install.clicked.connect(setup)
    close.clicked.connect(dialog.reject)
    timer.timeout.connect(poll)
    timer.start(100)
    return dialog.exec() == QDialog.Accepted
