"""ui_desktop — Native Windows Qt 6 + VTK 9.6 OpenGL desktop CAD interface."""

from __future__ import annotations

from typing import Any

__all__ = ["CadMainWindow", "create_application", "main"]


def __getattr__(name: str) -> Any:
    # Lazy: importing the package must not import ui_desktop.app, or `python -m ui_desktop.app` warns
    # (runpy: "found in sys.modules ... prior to execution") and runs a second copy of the module.
    if name in ("create_application", "main"):
        from ui_desktop import app

        return getattr(app, name)
    if name == "CadMainWindow":
        from ui_desktop.main_window import CadMainWindow

        return CadMainWindow
    raise AttributeError(f"module 'ui_desktop' has no attribute {name!r}")
