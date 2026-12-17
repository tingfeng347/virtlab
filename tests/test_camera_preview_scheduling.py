"""Side-camera work follows actual visibility, including minimized windows."""

from types import SimpleNamespace

from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QMainWindow

from virtlab.desktop.scene import _CameraPreview


def test_minimized_side_camera_skips_sampling_and_refreshes_on_restore(qtbot):
    calls = []
    host = SimpleNamespace(
        world=SimpleNamespace(model=object()),
        frame={"time": 0.0},
        media=SimpleNamespace(render=lambda *args: calls.append(args[1]) or QPixmap(4, 4)),
    )
    inspector = SimpleNamespace(host=host, combo=SimpleNamespace(currentData=lambda: "rgb"))
    host.page = SimpleNamespace(inspector=inspector)
    preview = _CameraPreview(inspector)
    window = QMainWindow()
    qtbot.addWidget(window)
    window.setCentralWidget(preview)
    window.show()
    qtbot.waitUntil(lambda: len(calls) == 1)
    window.showMinimized()
    QApplication.processEvents()
    assert window.isMinimized()
    host.frame = {"time": 2.0}
    preview.request()
    QApplication.processEvents()
    assert len(calls) == 1
    window.showNormal()
    qtbot.waitUntil(lambda: len(calls) == 2)
    assert calls[-1] is host.frame
