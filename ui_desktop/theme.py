"""How the program looks: one set of colors, one font size, one kind of button. ``apply_theme`` sets it for the whole program.

The boxes for numbers and the lists to choose from are drawn by Qt's own "Fusion" style with the colors of the palette (a style
sheet on them takes their arrows away). There is one blue button at most in a panel or dialog: the one that does what the panel
is for (``main_button``); all others are grey.
"""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QPushButton, QWidget

BACK = "#1E232B"  # panels
DEEP = "#161A20"  # lists, number boxes, the menu bar
RAISED = "#2A313C"  # buttons, titles
RAISED_HOVER = "#364050"
LINE = "#39424F"
TEXT = "#E6EAF0"
DIM = "#A3AEBD"  # explanations
OFF = "#6B7583"
ACCENT = "#2F6FB0"  # the main button, what is selected in a list
ACCENT_HOVER = "#3B82CB"
LINK = "#7DB7EE"
GOOD = "#6CCB7F"
WARN = "#F2B457"
BAD = "#F0706A"

FONT_PT = 9.5

STYLESHEET = f"""
QMenuBar {{ background-color: {DEEP}; border-bottom: 1px solid {LINE}; }}
QMenuBar::item {{ padding: 5px 9px; background: transparent; }}
QMenuBar::item:selected, QMenu::item:selected {{ background-color: {ACCENT}; }}
QMenu {{ background-color: {BACK}; border: 1px solid {LINE}; padding: 4px 0; }}
QMenu::item {{ padding: 5px 24px 5px 10px; }}
QMenu::item:disabled {{ color: {OFF}; }}
QMenu::separator {{ height: 1px; background: {LINE}; margin: 4px 8px; }}
QMenu::icon {{ padding-left: 8px; }}
QToolBar {{ background-color: {BACK}; border: none; border-bottom: 1px solid {LINE}; spacing: 2px; padding: 3px 4px; }}
QToolBar::separator {{ width: 1px; background: {LINE}; margin: 4px 5px; }}
QToolButton {{ border: 1px solid transparent; border-radius: 4px; padding: 4px 5px; }}
QToolButton:hover {{ background-color: {RAISED_HOVER}; }}
QToolButton:pressed, QToolButton:checked {{ background-color: #28476A; border-color: {ACCENT_HOVER}; }}
QToolButton:disabled {{ color: {OFF}; }}
QToolButton[open="true"], QToolButton[open="true"]:disabled {{ background-color: #28476A; border-color: {ACCENT_HOVER}; color: {TEXT}; }}
QDockWidget {{ font-weight: 600; }}
QDockWidget::title {{ background-color: {RAISED}; padding: 6px 8px; }}
QMainWindow::separator {{ background: {DEEP}; width: 5px; height: 5px; }}
QMainWindow::separator:hover {{ background: {ACCENT}; }}
QTabWidget::pane {{ background: {BACK}; border: 1px solid {LINE}; }}
QTabBar::tab {{ background: {DEEP}; color: {DIM}; padding: 6px 10px; border: none; border-top: 2px solid transparent; }}
QTabBar::tab:selected {{ background: {RAISED}; color: {TEXT}; border-top-color: {ACCENT_HOVER}; }}
QTabBar::tab:hover:!selected {{ color: {TEXT}; }}
QHeaderView::section {{ background-color: {RAISED}; color: {DIM}; padding: 4px 6px; border: none; border-right: 1px solid {LINE}; }}
QTreeView::item, QListView::item {{ padding: 2px 0; }}
QGroupBox {{ border: 1px solid {LINE}; border-radius: 5px; margin-top: 9px; padding-top: 9px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 9px; padding: 0 4px; color: {DIM}; }}
QPushButton {{ background-color: {RAISED}; border: 1px solid {LINE}; border-radius: 4px; padding: 5px 12px; color: {TEXT}; }}
QPushButton:hover {{ background-color: {RAISED_HOVER}; }}
QPushButton:pressed {{ background-color: {DEEP}; }}
QPushButton:focus {{ border-color: {ACCENT_HOVER}; }}
QPushButton[main="true"] {{ background-color: {ACCENT}; border-color: {ACCENT_HOVER}; color: #FFFFFF; font-weight: 600; }}
QPushButton[main="true"]:hover {{ background-color: {ACCENT_HOVER}; }}
QPushButton:disabled, QPushButton[main="true"]:disabled {{ background-color: {BACK}; border-color: #2D3440; color: {OFF}; }}
QStatusBar {{ background-color: {DEEP}; border-top: 1px solid {LINE}; color: {DIM}; }}
QStatusBar::item {{ border: none; }}
QToolTip {{ background-color: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; padding: 4px; }}
"""


def _palette(base: QPalette) -> QPalette:
    role, group = QPalette.ColorRole, QPalette.ColorGroup
    pal = QPalette(base)
    for r, color in (
        (role.Window, BACK), (role.WindowText, TEXT), (role.Base, DEEP), (role.AlternateBase, BACK), (role.Text, TEXT),
        (role.Button, RAISED), (role.ButtonText, TEXT), (role.BrightText, "#FFFFFF"), (role.Highlight, ACCENT),
        (role.HighlightedText, "#FFFFFF"), (role.ToolTipBase, RAISED), (role.ToolTipText, TEXT), (role.PlaceholderText, OFF),
        (role.Link, LINK), (role.LinkVisited, LINK), (role.Light, "#3A4452"), (role.Midlight, "#323B48"), (role.Mid, "#262D37"),
        (role.Dark, "#12151A"), (role.Shadow, "#0B0D10"),
    ):
        pal.setColor(r, QColor(color))
    for r in (role.WindowText, role.Text, role.ButtonText):
        pal.setColor(group.Disabled, r, QColor(OFF))
    pal.setColor(group.Disabled, role.Highlight, QColor(LINE))
    return pal


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    font = app.font()
    font.setPointSizeF(FONT_PT)
    app.setFont(font)
    app.setPalette(_palette(app.palette()))
    app.setStyleSheet(STYLESHEET)


def main_button(button: QPushButton) -> QPushButton:
    """Make this the blue one: what the panel or dialog is for."""
    button.setProperty("main", True)
    return button


def dim(widget: QWidget) -> None:
    """The color of explanations."""
    widget.setStyleSheet(f"color:{DIM};")
