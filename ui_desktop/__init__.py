"""ui_desktop — Native Windows Qt 6 + VTK 9.6 OpenGL desktop CAD interface."""

from ui_desktop.app import create_application, main
from ui_desktop.main_window import CadMainWindow

__all__ = ["CadMainWindow", "create_application", "main"]
