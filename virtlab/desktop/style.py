from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from .common import icon, theme


def ui_families():
    available = set(QFontDatabase.families())
    preferred = ("PingFang SC", "Microsoft YaHei UI", "Noto Sans CJK SC", "Noto Sans SC")
    families = [name for name in preferred if name in available]
    if not families:
        # The Windows offscreen plugin can start with an empty font database.
        # Register a private application font without changing the host OS.
        path = Path(__file__).resolve().with_name("NotoSansSC-Regular.otf")
        index = QFontDatabase.addApplicationFont(str(path))
        if index >= 0:
            families = QFontDatabase.applicationFontFamilies(index)
    if "Arial" in available:
        families.append("Arial")
    return families


def apply_style(host, prefs):
    app = QApplication.instance()
    c = host.colors = theme(prefs)
    icon.cache_clear()
    scale = prefs.get("scale", 100) / 100
    host.row = round({"compact": 28, "normal": 33, "loose": 37}.get(prefs["density"], 33) * scale)
    font = QFont()
    font.setFamilies(ui_families())
    font.setPixelSize(round(16 * scale))
    app.setFont(font)
    pal = QPalette()
    for role, key in (
        ("Window", "panel"),
        ("Base", "field"),
        ("Button", "header"),
        ("ButtonText", "text"),
        ("WindowText", "text"),
        ("Text", "text"),
        ("PlaceholderText", "muted"),
        ("ToolTipBase", "panel"),
        ("ToolTipText", "text"),
        ("Highlight", "selected"),
        ("HighlightedText", "text"),
        ("AlternateBase", "header"),
        ("Link", "active"),
    ):
        pal.setColor(getattr(QPalette, role), QColor(c[key]))
    app.setPalette(pal)
    host.setStyleSheet(
        """
    QMainWindow, QWidget#surface {background:%(gap)s}
    QWidget {color:%(text)s;selection-background-color:%(selected)s;selection-color:%(text)s}
    QWidget#modalShade {background-color:rgba(0,0,0,%(shade)d)}
    QWidget#dock {background:%(panel)s;border:1px solid %(line)s}
    QWidget#header {background:%(header)s;border-bottom:1px solid %(line)s}
    QWidget#toolbar {background:%(bar)s;border-bottom:1px solid %(line)s}
    QWidget#footer {background:%(bar)s;border-top:1px solid %(line)s}
    QWidget#treeRow:hover {background:%(hover)s}
    QScrollArea {background:transparent;border:none}
    QToolTip {color:%(text)s;background:%(header)s;border:1px solid %(line)s;padding:4px}
    QMenu {background:%(panel)s;padding:5px;border:1px solid %(line)s}
    QMenu::item {padding:6px 26px 6px 15px}
    QMenu::item:selected {background:%(selected)s}
    QMenu::separator {height:1px;background:%(line)s;margin:5px}
    QMenu::item:disabled, QToolButton:disabled, QPushButton:disabled {color:%(muted)s}
    QPushButton {border:1px solid %(line)s;background:%(field)s;border-radius:4px;padding:4px 10px}
    QPushButton#primary {color:%(onAccent)s;background:%(accent)s;border:1px solid %(accent)s}
    QToolButton {background:transparent;border:none;border-radius:3px;padding:0}
    QToolButton:hover, QPushButton:hover {background:%(hover)s}
    QToolButton:pressed, QPushButton:pressed {background:%(selected)s}
    QToolButton::menu-indicator {width:0;height:0}
    QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox, QTextEdit, QPlainTextEdit {background:%(field)s;border:1px solid %(line)s;border-radius:3px;padding:2px 6px}
    QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus, QTextEdit:focus, QPlainTextEdit:focus {border:1px solid %(active)s}
    QComboBox {padding-right:20px;min-height:21px}
    QComboBox QAbstractItemView {background:%(panel)s;selection-background-color:%(selected)s}
    QSlider::groove:horizontal {background:%(line)s;height:5px;border-radius:2px}
    QSlider::sub-page:horizontal {background:%(accent)s;border-radius:2px}
    QSlider::handle:horizontal {width:15px;background:%(text)s;margin:-5px 0;border-radius:7px}
    QScrollBar:vertical {width:8px;background:transparent;margin:0}
    QScrollBar:horizontal {height:8px;background:transparent;margin:0}
    QScrollBar::handle {background:%(line)s;border-radius:4px;min-height:24px;min-width:24px}
    QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {width:0;height:0;background:transparent}
    """
        % {**c, "shade": 7 if c["panel"] == "#FFFFFF" else 36}
    )
