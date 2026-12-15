from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics

from virtlab.desktop import style


def test_prefer_native_families_without_loading_fallback(qapp, monkeypatch):
    class Native:
        @staticmethod
        def families():
            return ["Arial", "Noto Sans CJK SC", "Microsoft YaHei UI", "PingFang SC"]

    monkeypatch.setattr(style, "QFontDatabase", Native)
    assert style.ui_families() == ["PingFang SC", "Microsoft YaHei UI", "Noto Sans CJK SC", "Arial"]


def test_windowless_font_database_loads_bundled_chinese_glyphs(qapp, monkeypatch):
    loaded = []

    class Empty:
        @staticmethod
        def families():
            return []

        @staticmethod
        def addApplicationFont(path):
            assert Path(path).is_absolute()
            loaded.append(QFontDatabase.addApplicationFont(path))
            return loaded[-1]

        applicationFontFamilies = staticmethod(QFontDatabase.applicationFontFamilies)

    monkeypatch.setattr(style, "QFontDatabase", Empty)
    try:
        assert style.ui_families() == ["Noto Sans SC"]
        metrics = QFontMetrics(QFont("Noto Sans SC", 16))
        assert all(metrics.inFontUcs4(ord(c)) for c in "VirtLab 场景调试训练数据集实验 4.20")
    finally:
        for index in loaded:
            if index >= 0:
                QFontDatabase.removeApplicationFont(index)
