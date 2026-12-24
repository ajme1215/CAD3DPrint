"""Application bootstrap and native dark CAD stylesheet for CAD3DPrint."""

from __future__ import annotations

import os
import sys

from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from ui_desktop.crash_guard import install_crash_guard
from ui_desktop.main_window import CadMainWindow
from ui_desktop.worker_utils import leave_program

_CAD_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #1B1F26;
    color: #E4E8EE;
    font-family: "Segoe UI", sans-serif;
    font-size: 9.5pt;
}
QMenuBar {
    background-color: #161920;
    border-bottom: 1px solid #2B323D;
}
QMenuBar::item:selected, QMenu::item:selected {
    background-color: #2E5B88;
}
QMenu {
    background-color: #212630;
    border: 1px solid #353D4B;
}
QToolBar {
    background-color: #20252E;
    border-bottom: 1px solid #2E3542;
    spacing: 4px;
    padding: 3px;
}
QDockWidget::title {
    background-color: #232933;
    padding: 5px 8px;
    font-weight: 600;
    border-bottom: 1px solid #313947;
}
QTreeWidget, QScrollArea {
    background-color: #181C22;
    border: 1px solid #2B323D;
}
QHeaderView::section {
    background-color: #232933;
    color: #C7D0DB;
    padding: 4px;
    border: none;
    border-right: 1px solid #2F3745;
}
QGroupBox {
    border: 1px solid #323A48;
    border-radius: 4px;
    margin-top: 8px;
    padding-top: 10px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: #8FB8DE;
}
QPushButton {
    background-color: #2D5C8A;
    border: 1px solid #3D73A8;
    border-radius: 3px;
    padding: 5px 10px;
    color: #FFFFFF;
}
QPushButton:hover {
    background-color: #366EA4;
}
QPushButton:disabled {
    background-color: #272D37;
    border-color: #323946;
    color: #6E7785;
}
QDoubleSpinBox, QComboBox {
    background-color: #15191E;
    border: 1px solid #363F4D;
    border-radius: 3px;
    padding: 3px 6px;
}
QStatusBar {
    background-color: #161920;
    border-top: 1px solid #2B323D;
    color: #A8B3C2;
}
"""


def create_application(argv: list[str] | None = None) -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("CAD3DPrint")
    app.setOrganizationName("CAD3DPrint")
    app.setStyle("Fusion")
    pal = app.palette()
    pal.setColor(QPalette.ColorRole.Window, QColor("#1B1F26"))
    pal.setColor(QPalette.ColorRole.WindowText, QColor("#E4E8EE"))
    app.setPalette(pal)
    app.setStyleSheet(_CAD_STYLESHEET)
    return app


def use_x11_for_the_3d_view() -> None:
    """On Linux under Wayland, let Qt open X11 windows (XWayland), unless the user chose a platform.

    VTK draws into an X11 window. Given a native Wayland one it ends the program with "BadWindow (X_ConfigureWindow)".
    Must run before the QApplication is made.
    """
    env = os.environ
    if sys.platform.startswith("linux") and env.get("WAYLAND_DISPLAY") and env.get("DISPLAY"):
        env.setdefault("QT_QPA_PLATFORM", "xcb")


def main() -> int:
    use_x11_for_the_3d_view()
    app = create_application()
    # Unhandled exceptions -> logs/cad3dprint.log + a friendly dialog (installed here only, never at import)
    guard = install_crash_guard(app)
    try:
        win = CadMainWindow(init_vtk=True)
    except Exception:
        guard.report_exception(*sys.exc_info(), source="startup", fatal=True)
        return 1
    win.show()
    # Smoke-test hook: CAD3DPRINT_EXIT_AFTER_MS=<ms> closes the app after that delay
    exit_after = os.environ.get("CAD3DPRINT_EXIT_AFTER_MS", "").strip()
    if exit_after.isdigit():
        QTimer.singleShot(int(exit_after), win.close)
        QTimer.singleShot(int(exit_after) + 200, app.quit)
    code = app.exec()
    guard.logger.info("CAD3DPrint exited with code %s", code)
    leave_program(code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
