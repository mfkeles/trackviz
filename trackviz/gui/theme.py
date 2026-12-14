"""Visual theme for the trackviz GUI: color tokens, stylesheet, fonts and icons.

Refined-dark, instrument-like: cool graphite surfaces, one accent (the brand
sky blue) reserved for primary actions and active toggles, and data colors
(prediction / correction / class colors) as the only other saturated elements.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from PySide6 import QtCore, QtGui, QtWidgets

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

CANVAS = "#0B0D10"       # video letterbox / deepest surface
WINDOW = "#121419"       # window background
PANEL = "#171A20"        # sidebar, header and transport bars
RAISED = "#1F232B"       # buttons, inputs, list rows on hover
HOVER = "#272C35"
PRESSED = "#1A1D24"
BORDER = "#2A2F38"
BORDER_STRONG = "#3A404B"

TEXT = "#E6E8EC"
TEXT_2 = "#A3A9B5"
TEXT_3 = "#7C8494"       # muted labels; >= 4.5:1 on PANEL
TEXT_DISABLED = "#4B515C"

ACCENT = "#56B4E9"       # brand sky blue (logo trail)
ACCENT_HOVER = "#6FC1EE"
ACCENT_PRESSED = "#3D9AD1"
ACCENT_SOFT = "#16303F"  # accent-tinted background for checked toggles
ON_ACCENT = "#0B0D10"

DANGER = "#F07178"
DANGER_SOFT = "#3A1D22"

PLAYHEAD = "#F2F4F7"

RADIUS = 6

RESOURCES = (Path(__file__).with_name("resources")).as_posix()


def qcolor(hex_or_bgr) -> QtGui.QColor:
    """QColor from "#RRGGBB" or an OpenCV BGR tuple."""
    if isinstance(hex_or_bgr, str):
        return QtGui.QColor(hex_or_bgr)
    b, g, r = hex_or_bgr
    return QtGui.QColor(int(r), int(g), int(b))


def text_on(color: QtGui.QColor) -> QtGui.QColor:
    """Black or white, whichever reads better on *color* (relative luminance)."""
    def lin(c: float) -> float:
        c /= 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    lum = 0.2126 * lin(color.red()) + 0.7152 * lin(color.green()) + 0.0722 * lin(color.blue())
    return QtGui.QColor(CANVAS) if lum > 0.22 else QtGui.QColor("#FFFFFF")


# ---------------------------------------------------------------------------
# Fonts
# ---------------------------------------------------------------------------

def mono_font(point_delta: float = 0.0, weight: QtGui.QFont.Weight = QtGui.QFont.Normal) -> QtGui.QFont:
    f = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
    base = QtWidgets.QApplication.font().pointSizeF() if QtWidgets.QApplication.instance() else 12.0
    f.setPointSizeF(max(6.0, base + point_delta))
    f.setWeight(weight)
    f.setStyleHint(QtGui.QFont.Monospace)
    return f


def ui_font(point_delta: float = 0.0, weight: QtGui.QFont.Weight = QtGui.QFont.Normal) -> QtGui.QFont:
    f = QtGui.QFont(QtWidgets.QApplication.font()) if QtWidgets.QApplication.instance() else QtGui.QFont()
    f.setPointSizeF(max(6.0, f.pointSizeF() + point_delta))
    f.setWeight(weight)
    return f


# ---------------------------------------------------------------------------
# Stylesheet
# ---------------------------------------------------------------------------

STYLESHEET = f"""
QMainWindow, QDialog {{ background-color: {WINDOW}; }}
QWidget {{ color: {TEXT}; font-size: 13px; }}
QToolTip {{
    background-color: {RAISED}; color: {TEXT}; border: 1px solid {BORDER_STRONG};
    padding: 4px 6px; border-radius: 4px;
}}

/* ── Regions ─────────────────────────────────────────────────────── */
QWidget#headerBar   {{ background-color: {PANEL}; border-bottom: 1px solid {BORDER}; }}
QWidget#transportBar {{ background-color: {PANEL}; border-top: 1px solid {BORDER}; }}
QWidget#sidePanel   {{ background-color: {PANEL}; border-left: 1px solid {BORDER}; }}
QWidget#stage       {{ background-color: {CANVAS}; }}

QLabel#appName      {{ font-size: 14px; font-weight: 600; color: {TEXT}; }}
QLabel#fileName     {{ color: {TEXT_2}; }}
QLabel#modeChip {{
    font-size: 10px; font-weight: 700; letter-spacing: 1px;
    padding: 3px 8px; border-radius: 9px;
    color: {TEXT_2}; background-color: {RAISED}; border: 1px solid {BORDER_STRONG};
}}
QLabel#modeChip[labeling="true"] {{
    color: {ACCENT}; background-color: {ACCENT_SOFT}; border-color: {ACCENT_PRESSED};
}}
QLabel#sectionHeader {{
    color: {TEXT_3}; font-size: 10px; font-weight: 700; letter-spacing: 1.2px;
}}
QLabel#sectionCount {{ color: {TEXT_3}; font-size: 11px; }}
QLabel#frameTotal, QLabel#timecode {{ color: {TEXT_3}; }}
QLabel#frameState   {{ color: {TEXT_2}; font-size: 12px; }}
QLabel#statusMeta   {{ color: {TEXT_3}; font-size: 11px; padding: 0 8px; }}
QLabel#keycap {{
    color: {TEXT_2}; background-color: {RAISED}; border: 1px solid {BORDER_STRONG};
    border-bottom-width: 2px; border-radius: 4px; padding: 0px 5px; font-size: 11px;
}}
QLabel#keyDesc      {{ color: {TEXT_3}; font-size: 11px; }}

/* ── Buttons ─────────────────────────────────────────────────────── */
QPushButton, QToolButton {{
    background-color: {RAISED}; color: {TEXT};
    border: 1px solid {BORDER}; border-radius: {RADIUS}px;
    padding: 5px 12px; min-height: 22px;
}}
QPushButton:hover, QToolButton:hover {{ background-color: {HOVER}; border-color: {BORDER_STRONG}; }}
QPushButton:pressed, QToolButton:pressed {{ background-color: {PRESSED}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {TEXT_DISABLED}; border-color: {BORDER}; }}

QToolButton#iconButton {{ padding: 4px; min-width: 24px; }}
QToolButton#playButton {{
    padding: 4px; min-width: 30px; background-color: {TEXT}; border-color: {TEXT};
}}
QToolButton#playButton:hover {{ background-color: #FFFFFF; }}
QToolButton#playButton:pressed {{ background-color: {TEXT_2}; }}
QToolButton#playButton:disabled {{ background-color: {RAISED}; border-color: {BORDER}; }}

QToolButton#toggle {{ padding: 4px 10px; }}
QToolButton#toggle:checked {{
    background-color: {ACCENT_SOFT}; border-color: {ACCENT_PRESSED}; color: {ACCENT};
}}
QToolButton#toggle:checked:hover {{ border-color: {ACCENT}; }}

QPushButton#primary {{
    background-color: {ACCENT}; border-color: {ACCENT}; color: {ON_ACCENT}; font-weight: 600;
    min-height: 26px;
}}
QPushButton#primary:hover   {{ background-color: {ACCENT_HOVER}; border-color: {ACCENT_HOVER}; }}
QPushButton#primary:pressed {{ background-color: {ACCENT_PRESSED}; }}
QPushButton#primary:disabled {{ background-color: {RAISED}; border-color: {BORDER}; color: {TEXT_DISABLED}; }}

QPushButton#ghostDanger {{
    background-color: transparent; border-color: transparent; color: {TEXT_3}; padding: 2px 8px;
}}
QPushButton#ghostDanger:hover {{ background-color: {DANGER_SOFT}; color: {DANGER}; }}
QPushButton#ghostDanger:disabled {{ color: {TEXT_DISABLED}; background-color: transparent; }}

/* ── Inputs ──────────────────────────────────────────────────────── */
QSpinBox, QDoubleSpinBox, QLineEdit, QComboBox {{
    background-color: {CANVAS}; color: {TEXT};
    border: 1px solid {BORDER}; border-radius: 4px; padding: 3px 6px;
    selection-background-color: {ACCENT_PRESSED}; selection-color: {ON_ACCENT};
}}
QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {{ color: {TEXT_DISABLED}; }}
QSpinBox#frameBox {{ padding: 2px 6px; }}
QComboBox QAbstractItemView {{
    background-color: {RAISED}; border: 1px solid {BORDER_STRONG};
    selection-background-color: {HOVER}; selection-color: {TEXT}; outline: none;
}}

QCheckBox {{ spacing: 8px; color: {TEXT_2}; }}
QCheckBox::indicator {{
    width: 14px; height: 14px; border-radius: 3px;
    border: 1px solid {BORDER_STRONG}; background: {CANVAS};
}}
QCheckBox::indicator:checked {{
    background-color: {ACCENT}; border-color: {ACCENT}; image: url("{RESOURCES}/check.svg");
}}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}

/* ── Lists ───────────────────────────────────────────────────────── */
QListWidget, QListView {{
    background-color: transparent; border: none; outline: none;
}}

/* ── Scrollbars ──────────────────────────────────────────────────── */
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER_STRONG}; border-radius: 3px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {TEXT_3}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

/* ── Separators / menus / status ─────────────────────────────────── */
QFrame#hsep {{ background-color: {BORDER}; max-height: 1px; min-height: 1px; border: none; }}
QFrame#vsep {{ background-color: {BORDER}; max-width: 1px; min-width: 1px; border: none; }}

QMenuBar {{ background-color: {PANEL}; color: {TEXT_2}; }}
QMenuBar::item:selected {{ background-color: {HOVER}; color: {TEXT}; }}
QMenu {{ background-color: {RAISED}; border: 1px solid {BORDER_STRONG}; padding: 4px; }}
QMenu::item {{ padding: 5px 18px; border-radius: 4px; }}
QMenu::item:selected {{ background-color: {HOVER}; }}
QMenu::item:disabled {{ color: {TEXT_DISABLED}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 6px; }}

QStatusBar {{ background-color: {PANEL}; color: {TEXT_2}; border-top: 1px solid {BORDER}; font-size: 12px; }}
QStatusBar::item {{ border: none; }}

QProgressBar {{
    background-color: {CANVAS}; border: 1px solid {BORDER}; border-radius: 4px;
    text-align: center; color: {TEXT_2}; min-height: 8px; max-height: 8px;
}}
QProgressBar::chunk {{ background-color: {ACCENT}; border-radius: 3px; }}

QGroupBox {{
    border: 1px solid {BORDER}; border-radius: {RADIUS}px; margin-top: 14px; padding: 10px 8px 8px 8px;
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 10px; padding: 0 4px;
    color: {TEXT_3}; font-size: 10px; font-weight: 700; letter-spacing: 1.2px;
}}
"""


# ---------------------------------------------------------------------------
# Small widgets
# ---------------------------------------------------------------------------

def hsep() -> QtWidgets.QFrame:
    line = QtWidgets.QFrame()
    line.setObjectName("hsep")
    return line


def vsep() -> QtWidgets.QFrame:
    line = QtWidgets.QFrame()
    line.setObjectName("vsep")
    line.setFixedHeight(20)
    return line


def section_header(text: str) -> QtWidgets.QLabel:
    lbl = QtWidgets.QLabel(text.upper())
    lbl.setObjectName("sectionHeader")
    return lbl


def keycap(text: str) -> QtWidgets.QLabel:
    lbl = QtWidgets.QLabel(text)
    lbl.setObjectName("keycap")
    lbl.setAlignment(QtCore.Qt.AlignCenter)
    return lbl


# ---------------------------------------------------------------------------
# Icons — drawn as vector paths on a 16×16 grid so they stay crisp at any DPI
# ---------------------------------------------------------------------------

def _path_play(p: QtGui.QPainterPath) -> None:
    p.moveTo(4.5, 2.5); p.lineTo(13, 8); p.lineTo(4.5, 13.5); p.closeSubpath()


def _paint_icon(name: str, painter: QtGui.QPainter, color: QtGui.QColor) -> None:
    pen = QtGui.QPen(color, 1.5, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.NoBrush)
    path = QtGui.QPainterPath()
    fill = False
    if name == "play":
        _path_play(path); fill = True
    elif name == "pause":
        path.addRoundedRect(QtCore.QRectF(4, 3, 3, 10), 0.8, 0.8)
        path.addRoundedRect(QtCore.QRectF(9, 3, 3, 10), 0.8, 0.8)
        fill = True
    elif name in ("step_back", "step_fwd"):
        if name == "step_fwd":
            path.moveTo(4, 3); path.lineTo(10.5, 8); path.lineTo(4, 13); path.closeSubpath()
            path.addRect(QtCore.QRectF(11, 3, 1.8, 10))
        else:
            path.moveTo(12, 3); path.lineTo(5.5, 8); path.lineTo(12, 13); path.closeSubpath()
            path.addRect(QtCore.QRectF(3.2, 3, 1.8, 10))
        fill = True
    elif name == "shuffle":
        path.moveTo(2, 4.5); path.cubicTo(7, 4.5, 8, 11.5, 13, 11.5)
        path.moveTo(2, 11.5); path.cubicTo(7, 11.5, 8, 4.5, 13, 4.5)
        path.moveTo(11, 2.5); path.lineTo(13.2, 4.5); path.lineTo(11, 6.5)
        path.moveTo(11, 9.5); path.lineTo(13.2, 11.5); path.lineTo(11, 13.5)
    elif name == "camera":
        path.addRoundedRect(QtCore.QRectF(2, 4.5, 12, 8.5), 1.5, 1.5)
        path.moveTo(5.5, 4.5); path.lineTo(6.5, 2.8); path.lineTo(9.5, 2.8); path.lineTo(10.5, 4.5)
        path.addEllipse(QtCore.QPointF(8, 8.7), 2.4, 2.4)
    elif name == "export":
        path.addRoundedRect(QtCore.QRectF(2, 3.5, 12, 9), 1.5, 1.5)
        path.moveTo(6.5, 6); path.lineTo(10.5, 8); path.lineTo(6.5, 10); path.closeSubpath()
    elif name == "overlay":
        path.moveTo(5, 2.5); path.lineTo(2.5, 2.5); path.lineTo(2.5, 5)
        path.moveTo(11, 2.5); path.lineTo(13.5, 2.5); path.lineTo(13.5, 5)
        path.moveTo(13.5, 11); path.lineTo(13.5, 13.5); path.lineTo(11, 13.5)
        path.moveTo(5, 13.5); path.lineTo(2.5, 13.5); path.lineTo(2.5, 11)
        path.addEllipse(QtCore.QPointF(8, 8), 2.2, 2.2)
    elif name == "heatmap":
        path.moveTo(8, 2); path.cubicTo(11, 5, 13, 7.5, 13, 10)
        path.cubicTo(13, 12.8, 10.8, 14.5, 8, 14.5); path.cubicTo(5.2, 14.5, 3, 12.8, 3, 10)
        path.cubicTo(3, 8, 4.5, 6.5, 5.5, 5.5); path.cubicTo(5.8, 7.2, 6.5, 8, 7.2, 8.2)
        path.cubicTo(7, 6, 7.2, 4, 8, 2)
    elif name == "edit":
        path.moveTo(3, 13); path.lineTo(3.6, 10.4); path.lineTo(10.8, 3.2)
        path.cubicTo(11.4, 2.6, 12.4, 2.6, 13, 3.2); path.cubicTo(13.6, 3.8, 13.6, 4.8, 13, 5.4)
        path.lineTo(5.8, 12.6); path.closeSubpath()
        path.moveTo(9.6, 4.4); path.lineTo(11.8, 6.6)
    elif name == "folder":
        path.moveTo(2, 4); path.lineTo(6, 4); path.lineTo(7.5, 5.5); path.lineTo(14, 5.5)
        path.lineTo(14, 12.5); path.lineTo(2, 12.5); path.closeSubpath()
    elif name == "trash":
        path.moveTo(3, 4.5); path.lineTo(13, 4.5)
        path.moveTo(6.5, 4.5); path.lineTo(6.5, 3); path.lineTo(9.5, 3); path.lineTo(9.5, 4.5)
        path.moveTo(4.5, 4.5); path.lineTo(5.2, 13.5); path.lineTo(10.8, 13.5); path.lineTo(11.5, 4.5)
    elif name == "drop":
        path.moveTo(8, 2.5); path.lineTo(8, 10)
        path.moveTo(5, 7); path.lineTo(8, 10); path.lineTo(11, 7)
        path.moveTo(2.5, 10.5); path.lineTo(2.5, 13.5); path.lineTo(13.5, 13.5); path.lineTo(13.5, 10.5)
    if fill:
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(color)
    painter.drawPath(path)


_ICON_CACHE: Dict[tuple, QtGui.QIcon] = {}


def icon(name: str, color: str = TEXT_2, checked_color: Optional[str] = None,
         disabled_color: str = TEXT_DISABLED) -> QtGui.QIcon:
    """A crisp vector icon; *checked_color* tints the On state of checkable buttons."""
    key = (name, color, checked_color, disabled_color)
    if key in _ICON_CACHE:
        return _ICON_CACHE[key]
    ico = QtGui.QIcon()
    for size in (16, 32, 48):
        for mode, state, col in (
            (QtGui.QIcon.Normal, QtGui.QIcon.Off, color),
            (QtGui.QIcon.Active, QtGui.QIcon.Off, color),
            (QtGui.QIcon.Disabled, QtGui.QIcon.Off, disabled_color),
            (QtGui.QIcon.Normal, QtGui.QIcon.On, checked_color or color),
            (QtGui.QIcon.Active, QtGui.QIcon.On, checked_color or color),
            (QtGui.QIcon.Disabled, QtGui.QIcon.On, disabled_color),
        ):
            pm = QtGui.QPixmap(size, size)
            pm.fill(QtCore.Qt.transparent)
            painter = QtGui.QPainter(pm)
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            painter.scale(size / 16.0, size / 16.0)
            _paint_icon(name, painter, QtGui.QColor(col))
            painter.end()
            ico.addPixmap(pm, mode, state)
    _ICON_CACHE[key] = ico
    return ico


def app_icon() -> QtGui.QIcon:
    """The trackviz app icon bundled with the package (empty icon if unavailable)."""
    path = Path(__file__).with_name("resources") / "trackviz-icon-simple.svg"
    return QtGui.QIcon(str(path)) if path.exists() else QtGui.QIcon()


def apply_app_palette(app: QtWidgets.QApplication) -> None:
    """Dark base palette so native-drawn bits (dialogs, menus) match the stylesheet."""
    pal = QtGui.QPalette()
    roles = {
        QtGui.QPalette.Window: WINDOW, QtGui.QPalette.WindowText: TEXT,
        QtGui.QPalette.Base: CANVAS, QtGui.QPalette.AlternateBase: PANEL,
        QtGui.QPalette.Text: TEXT, QtGui.QPalette.Button: RAISED,
        QtGui.QPalette.ButtonText: TEXT, QtGui.QPalette.Highlight: ACCENT_PRESSED,
        QtGui.QPalette.HighlightedText: ON_ACCENT, QtGui.QPalette.ToolTipBase: RAISED,
        QtGui.QPalette.ToolTipText: TEXT, QtGui.QPalette.PlaceholderText: TEXT_3,
        QtGui.QPalette.Link: ACCENT,
    }
    for role, col in roles.items():
        pal.setColor(role, QtGui.QColor(col))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, QtGui.QColor(TEXT_DISABLED))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, QtGui.QColor(TEXT_DISABLED))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.WindowText, QtGui.QColor(TEXT_DISABLED))
    app.setPalette(pal)
