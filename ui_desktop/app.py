"""Application bootstrap (the look is in ``ui_desktop/theme.py``) for CAD3DPrint."""

from __future__ import annotations

import os
import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from ui_desktop.crash_guard import install_crash_guard
from ui_desktop.main_window import CadMainWindow
from ui_desktop.theme import apply_theme
from ui_desktop.worker_utils import leave_program


def create_application(argv: list[str] | None = None) -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("CAD3DPrint")
    app.setOrganizationName("CAD3DPrint")
    apply_theme(app)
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
        win.remember_layout()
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
