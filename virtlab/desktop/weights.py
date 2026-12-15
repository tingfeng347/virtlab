"""Keep third-party PyTorch loaders out of the GUI process."""

from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import QProcess, QProcessEnvironment, QTimer
from PySide6.QtWidgets import QDialog, QFileDialog, QProgressDialog

from .. import compute
from ..access import Access
from ..learning import load_policy
from ..storage import export_path


def _convert(host, *args):
    t = host.t
    dialog = QProgressDialog(
        t("正在转换 PyTorch 权重…", "Converting PyTorch weights…"),
        t("取消", "Cancel"),
        0,
        0,
        host,
    )
    dialog.setWindowTitle("VirtLab")
    dialog.setAutoClose(False)
    dialog.setAutoReset(False)
    dialog.setMinimumDuration(0)
    dialog.canceled.connect(dialog.reject)
    process = QProcess(dialog)
    cmd = compute.cli_command(*map(str, args))
    env = QProcessEnvironment.systemEnvironment()
    env.insert("PYINSTALLER_RESET_ENVIRONMENT", "1")
    env.insert("PYTHONIOENCODING", "utf-8")
    process.setProcessEnvironment(env)
    process.setWorkingDirectory(str(Path(__file__).resolve().parents[2]))
    process.finished.connect(lambda *_: dialog.accept())
    process.errorOccurred.connect(lambda *_: dialog.accept())
    timer = QTimer(dialog)
    timer.setSingleShot(True)
    timer.timeout.connect(dialog.accept)
    timer.start(90000)
    QTimer.singleShot(0, dialog, lambda: process.start(cmd[0], cmd[1:]))
    try:
        accepted = host.modal(dialog) == QDialog.Accepted
        if process.state() != QProcess.NotRunning:
            process.kill()
            process.waitForFinished(3000)
            if accepted:
                raise RuntimeError(t("权重转换超时。", "Weight conversion timed out."))
        if not accepted:
            return False
        if (
            process.error() == QProcess.FailedToStart
            or process.exitStatus() != QProcess.NormalExit
            or process.exitCode()
        ):
            lines = bytes(process.readAllStandardError()).decode("utf-8", "replace").strip().splitlines()
            raise RuntimeError(lines[-1][:500] if lines else process.errorString())
        return True
    finally:
        timer.stop()
        dialog.deleteLater()


def open_weights(host, source):
    with TemporaryDirectory(prefix="virtlab-weights-") as folder:
        dest = Path(folder) / "policy.json"
        if _convert(host, "torch-import", source, dest):
            return load_policy(dest).as_dict()
    return None


def export_weights(host, job, iteration):
    t = host.t
    try:
        project = host.project
        Access(project, host.prefs.get("plugins")).require("export", "files", project.db)
        target, _ = QFileDialog.getSaveFileName(
            host,
            t("导出 PyTorch 权重", "Export PyTorch weights"),
            str(project.root / f"{job}-{iteration}.pt"),
            "VirtLab PyTorch (*.pt)",
        )
        if not target:
            return
        target = export_path(project, target if target.lower().endswith(".pt") else target + ".pt")
        if _convert(host, "-p", project.root, "torch-export", job, target, "--iteration", iteration):
            host.message(t("权重已保存", "Weights saved") + " · " + str(target))
    except (OSError, ValueError, RuntimeError) as exc:
        host.message(str(exc))
