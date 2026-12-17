"""Run the real GUI entry point twice with a temporary user profile."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def launch_once(out, second):
    sys.path.insert(0, str(ROOT))
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    from virtlab import graphics
    from virtlab.access import Preferences
    from virtlab.desktop import launch
    from virtlab.desktop.window import Workbench

    app = QApplication(["VirtLab"])
    profile = Preferences()
    if not second:
        profile.save({"confirm_exit": False, "restore_layout": True})
    expected = Path.home() / "VirtLab" / "桌面抓放"
    inspected = []
    failures = []

    def exercise():
        try:
            active = app.activeModalWidget()
            if isinstance(active, QMessageBox):
                message = active.text()
                active.reject()
                raise RuntimeError(message)
            windows = [w for w in app.topLevelWidgets() if isinstance(w, Workbench) and w.isVisible()]
            if not windows:
                QTimer.singleShot(100, exercise)
                return
            [w] = windows
            assert w.project.root == expected.resolve()
            assert w.mode == "debug" and w.selection == "cube" and not w.page.center.error
            if w.page.center.image.isNull():
                QTimer.singleShot(100, exercise)
                return
            if second:
                assert w.chat and w.chat.input.toPlainText() == "暂存的草稿"
                assert abs(w.current_time() - 3.8) < 1e-6
                w.toggle_agent()
            else:
                assert abs(w.current_time() - 4.2) < 1e-6
                assert w.ui["debug"] == "RUN_002"
            assert w.grab().save(str(out / ("reopened.png" if second else "startup.png")))
            inspected.append(
                {
                    "qt_platform": app.platformName(),
                    "renderer": graphics.current().get("renderer"),
                    "project": w.project.name,
                    "width": w.width(),
                    "height": w.height(),
                    "window_scale": w.devicePixelRatioF(),
                    "time": w.current_time(),
                    "run": w.ui["debug"],
                    "reopened": second,
                }
            )
            if not second:
                w.seek(3.8)
                w.toggle_agent()
                w.chat.input.setPlainText("暂存的草稿")
            w.close()
        except BaseException:
            failures.append(traceback.format_exc())
            app.exit(2)

    QTimer.singleShot(650, exercise)
    QTimer.singleShot(30000, lambda: app.exit(3))
    result = launch()
    if result or failures or not inspected:
        raise RuntimeError(f"Launch {result} {failures}")
    assert Path(profile.read()["last_project"]) == expected.resolve()
    target = out / ("reopened.json" if second else "startup.json")
    target.write_text(json.dumps(inspected[0], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(inspected[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--native", action="store_true", help="Exercise the operating system window manager"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        profile = Path(tmp).resolve()
        env = {**os.environ, "HOME": str(profile), "USERPROFILE": str(profile)}
        if args.native:
            env.pop("QT_QPA_PLATFORM", None)
        else:
            env["QT_QPA_PLATFORM"] = "offscreen"
        for second in (False, True):
            # Run independent event loops. Keep the temporary HOME across both launches.
            command = (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from check_launch import launch_once, Path; "
                "launch_once(Path(sys.argv[2]), sys.argv[3]=='reopen')"
            )
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    command,
                    str(ROOT / "scripts"),
                    str(out),
                    "reopen" if second else "open",
                ],
                env=env,
                cwd=tmp,
                timeout=60,
                check=True,
            )


if __name__ == "__main__":
    main()
