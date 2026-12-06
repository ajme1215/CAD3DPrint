"""Global crash guard: unhandled exceptions go to ``logs/cad3dprint.log`` plus a friendly dialog.

Never a silent failure. ``install_crash_guard(app)`` (called from ``ui_desktop.app.main`` only, never at
import time, so pytest's own exception handling is untouched) hooks:

- ``sys.excepthook``: PySide6 routes exceptions raised in Qt slots, event handlers and VTK observer
  callbacks there; the event loop keeps running afterwards.
- ``threading.excepthook``: exceptions escaping ``threading.Thread.run``.
- the Qt message handler: ``qWarning`` / ``qCritical`` / ``qFatal`` go to the log as well (and still to
  the previous handler / stderr).

Every report is written with timestamp, app version, platform and the full traceback to a rotating log.
The dialog (a ``QMessageBox`` with the traceback under "Show Details...") is shown on the GUI thread only
(reports from other threads are queued to it), is never re-entrant (an exception while it is open is just
logged), and identical errors repeated within ``dialog_cooldown_s`` are logged as one line without a new
dialog. Without a ``QApplication`` the friendly message goes to stderr instead. ``KeyboardInterrupt`` goes
to the previous (default) hook.

Log folder: ``$CAD3DPRINT_LOG_DIR`` if set, else ``<repo>/logs`` when running from a source checkout
(the folder holding ``pyproject.toml`` next to the packages), else ``%LOCALAPPDATA%/CAD3DPrint/logs``
(``~/.cad3dprint/logs`` off Windows), falling back to the temp folder if that cannot be created.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import platform
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Any

from PySide6.QtCore import QCoreApplication, QObject, QtMsgType, Signal, qInstallMessageHandler

LOG_DIR_ENV = "CAD3DPRINT_LOG_DIR"
LOG_FILE_NAME = "cad3dprint.log"
LOGGER_NAME = "cad3dprint"
LOG_MAX_BYTES = 1_000_000
LOG_BACKUP_COUNT = 3

# show_dialog(title, text, details, log_path)
DialogFn = Callable[[str, str, str, Path], None]

_LOG_FORMAT = "%(asctime)s %(levelname)-8s [%(threadName)s] %(name)s: %(message)s"

_ACTIVE_GUARD: CrashGuard | None = None


def get_logger(name: str | None = None) -> logging.Logger:
    """The app logger (``cad3dprint``) or one of its children (``cad3dprint.<name>``); the guard's file handler sits on it."""
    return logging.getLogger(LOGGER_NAME if not name else f"{LOGGER_NAME}.{name}")


def app_version() -> str:
    try:
        from importlib.metadata import version

        return version("cad3dprint")
    except Exception:
        return "unknown"


def default_log_dir() -> Path:
    """Where ``cad3dprint.log`` goes (see the module docstring); the folder is not created here."""
    env = os.environ.get(LOG_DIR_ENV, "").strip()
    if env:
        return Path(env).expanduser()
    root = Path(__file__).resolve().parent.parent
    if (root / "pyproject.toml").is_file():
        return root / "logs"
    local = os.environ.get("LOCALAPPDATA", "").strip()
    if local:
        return Path(local) / "CAD3DPrint" / "logs"
    return Path.home() / ".cad3dprint" / "logs"


def environment_summary() -> str:
    try:
        from PySide6 import __version__ as pyside_version
        from PySide6.QtCore import qVersion

        qt = f"PySide6 {pyside_version} / Qt {qVersion()}"
    except Exception:
        qt = "Qt unknown"
    return (
        f"CAD3DPrint {app_version()} | Python {platform.python_version()} | {platform.platform()} | {qt}"
    )


def show_error_dialog(title: str, text: str, details: str, log_path: Path) -> None:
    """Default dialog: a modal critical ``QMessageBox`` with the traceback under "Show Details..."."""
    from PySide6.QtWidgets import QApplication, QMessageBox

    box = QMessageBox(QApplication.activeWindow())
    box.setIcon(QMessageBox.Icon.Critical)
    box.setWindowTitle(title)
    box.setText(text)
    box.setInformativeText(f"Details were saved to:\n{log_path}")
    box.setDetailedText(details)
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    box.exec()


class _DialogBridge(QObject):
    """Lives on the GUI thread: reports from other threads reach the dialog through a queued signal."""

    requested = Signal(str, str, str)

    def __init__(self, guard: CrashGuard) -> None:
        super().__init__()
        self._guard = guard
        self.requested.connect(self._on_requested)

    def _on_requested(self, title: str, text: str, details: str) -> None:
        self._guard._show_dialog_now(title, text, details)


class CrashGuard:
    """Logs unhandled exceptions with full tracebacks and tells the user once per distinct error."""

    def __init__(
        self,
        app: QCoreApplication | None = None,
        *,
        log_dir: str | os.PathLike[str] | None = None,
        show_dialog: DialogFn | None = show_error_dialog,
        dialog_cooldown_s: float = 30.0,
        echo_stderr: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.app = app
        self.log_dir = _ensure_dir(Path(log_dir) if log_dir is not None else default_log_dir())
        self.log_path = self.log_dir / LOG_FILE_NAME
        self.show_dialog = show_dialog
        self.dialog_cooldown_s = float(dialog_cooldown_s)
        self.echo_stderr = echo_stderr
        self._clock = clock
        self._lock = threading.Lock()
        self._last_seen: dict[tuple[str, str, str], float] = {}
        self._repeats: dict[tuple[str, str, str], int] = {}
        self._in_dialog = False
        self.installed = False
        self.report_count = 0
        self.logger = get_logger()
        self._handler: logging.Handler | None = None
        self._prev_logger_level = logging.NOTSET
        self._prev_excepthook: Callable[..., Any] | None = None
        self._prev_threading_hook: Callable[..., Any] | None = None
        self._prev_qt_handler: Callable[..., Any] | None = None
        self._bridge: _DialogBridge | None = None

    # ------------------------------------------------------------------
    # Install / uninstall
    # ------------------------------------------------------------------
    def install(self) -> CrashGuard:
        if self.installed:
            return self
        handler = logging.handlers.RotatingFileHandler(
            self.log_path, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUP_COUNT, encoding="utf-8", delay=True
        )
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        handler.setLevel(logging.INFO)
        self._handler = handler
        self._prev_logger_level = self.logger.level
        self.logger.setLevel(logging.INFO)
        self.logger.addHandler(handler)

        if _on_gui_thread():
            self._bridge = _DialogBridge(self)

        self._prev_excepthook = sys.excepthook
        self._prev_threading_hook = threading.excepthook
        sys.excepthook = self._sys_excepthook
        threading.excepthook = self._threading_excepthook
        self._prev_qt_handler = qInstallMessageHandler(self._qt_message_handler)
        self.installed = True
        self.logger.info("Crash guard installed: %s | log: %s", environment_summary(), self.log_path)
        return self

    def uninstall(self) -> None:
        """Restore the previous hooks and close the log file."""
        if not self.installed:
            return
        if sys.excepthook == self._sys_excepthook:
            sys.excepthook = self._prev_excepthook or sys.__excepthook__
        if threading.excepthook == self._threading_excepthook:
            threading.excepthook = self._prev_threading_hook or threading.__excepthook__
        qInstallMessageHandler(self._prev_qt_handler)
        if self._bridge is not None:
            self._bridge.deleteLater()
            self._bridge = None
        if self._handler is not None:
            self.logger.removeHandler(self._handler)
            self._handler.close()
            self._handler = None
        self.logger.setLevel(self._prev_logger_level)
        self.installed = False

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------
    def _sys_excepthook(
        self, exc_type: type[BaseException], exc: BaseException, tb: TracebackType | None
    ) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            (self._prev_excepthook or sys.__excepthook__)(exc_type, exc, tb)
            return
        self.report_exception(exc_type, exc, tb, source=f"thread {threading.current_thread().name}")

    def _threading_excepthook(self, args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit or issubclass(args.exc_type, KeyboardInterrupt):
            (self._prev_threading_hook or threading.__excepthook__)(args)
            return
        name = args.thread.name if args.thread is not None else "unknown"
        exc = args.exc_value if args.exc_value is not None else args.exc_type()
        self.report_exception(args.exc_type, exc, args.exc_traceback, source=f"thread {name}")

    def _qt_message_handler(self, mode: QtMsgType, context: Any, message: str) -> None:
        try:
            level = {
                QtMsgType.QtWarningMsg: logging.WARNING,
                QtMsgType.QtCriticalMsg: logging.ERROR,
                QtMsgType.QtFatalMsg: logging.CRITICAL,
            }.get(mode)
            if level is not None:
                where = ""
                if context is not None and getattr(context, "file", None):
                    where = f" ({context.file}:{context.line})"
                get_logger("qt").log(level, "%s%s", message, where)
                if mode == QtMsgType.QtFatalMsg and self._handler is not None:
                    self._handler.flush()
        except Exception:
            pass
        if self._prev_qt_handler is not None:
            self._prev_qt_handler(mode, context, message)
        elif sys.stderr is not None:
            try:
                sys.stderr.write(f"{message}\n")
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    def report_exception(
        self,
        exc_type: type[BaseException],
        exc: BaseException,
        tb: TracebackType | None,
        *,
        source: str = "main thread",
        fatal: bool = False,
    ) -> None:
        """Log the exception with its traceback and tell the user (dialog / stderr); never raises."""
        try:
            self._report(exc_type, exc, tb, source=source, fatal=fatal)
        except Exception:
            # Last resort: the guard itself must never turn one error into a silent one
            try:
                sys.__excepthook__(exc_type, exc, tb)
            except Exception:
                pass

    def _report(
        self,
        exc_type: type[BaseException],
        exc: BaseException,
        tb: TracebackType | None,
        *,
        source: str,
        fatal: bool,
    ) -> None:
        details = "".join(traceback.format_exception(exc_type, exc, tb))
        summary = traceback.format_exception_only(exc_type, exc)[-1].strip()
        key = _error_key(exc_type, exc, tb)
        now = self._clock()
        with self._lock:
            self.report_count += 1
            last = self._last_seen.get(key)
            repeated = last is not None and (now - last) < self.dialog_cooldown_s
            if repeated:
                self._repeats[key] = self._repeats.get(key, 0) + 1
                count = self._repeats[key]
            else:
                self._last_seen[key] = now
                self._repeats[key] = 0
                count = 0

        if repeated:
            self.logger.error("Repeated unhandled exception (%d more) in %s: %s", count, source, summary)
            return
        self.logger.error(
            "Unhandled exception in %s\n%s\n%s", source, environment_summary(), details.rstrip()
        )
        if self._handler is not None:
            self._handler.flush()
        if self.echo_stderr and sys.stderr is not None:
            try:
                sys.stderr.write(f"CAD3DPrint: unhandled exception in {source} (logged to {self.log_path})\n")
                sys.stderr.write(details)
            except Exception:
                pass

        if fatal:
            title = "CAD3DPrint could not continue"
            text = f"Something went wrong and CAD3DPrint has to stop.\n\n{summary}"
        else:
            title = "CAD3DPrint - Unexpected Error"
            text = (
                "Something went wrong, but your work is still open. You can keep working; saving a copy "
                f"of your project is a good idea.\n\n{summary}"
            )
        self._request_dialog(title, text, details)

    def _request_dialog(self, title: str, text: str, details: str) -> None:
        if self.show_dialog is None or _current_qapplication() is None:
            if sys.stderr is not None:
                sys.stderr.write(f"{text}\nDetails were saved to: {self.log_path}\n")
            return
        if _on_gui_thread():
            self._show_dialog_now(title, text, details)
        elif self._bridge is not None:
            self._bridge.requested.emit(title, text, details)  # queued to the GUI thread

    def _show_dialog_now(self, title: str, text: str, details: str) -> None:
        if self._in_dialog or self.show_dialog is None:
            self.logger.error("(Error dialog already open; this error was only logged.)")
            return
        self._in_dialog = True
        try:
            self.show_dialog(title, text, details, self.log_path)
        except Exception:
            self.logger.exception("The error dialog itself failed")
        finally:
            self._in_dialog = False


def _current_qapplication() -> Any:
    """The running `QApplication` (widgets available), or None (no app / a plain QCoreApplication)."""
    from PySide6.QtWidgets import QApplication

    app = QCoreApplication.instance()
    return app if isinstance(app, QApplication) else None


def _on_gui_thread() -> bool:
    # The QApplication is created on the Python main thread (ui_desktop.app.main); QThread workers and
    # threading.Thread workers are never the main thread.
    return threading.current_thread() is threading.main_thread()


def _error_key(
    exc_type: type[BaseException], exc: BaseException, tb: TracebackType | None
) -> tuple[str, str, str]:
    where = ""
    if tb is not None:
        last = traceback.extract_tb(tb)[-1]
        where = f"{last.filename}:{last.lineno}"
    return (f"{exc_type.__module__}.{exc_type.__qualname__}", str(exc), where)


def _ensure_dir(path: Path) -> Path:
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "CAD3DPrint" / "logs"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def install_crash_guard(
    app: QCoreApplication | None = None,
    log_dir: str | os.PathLike[str] | None = None,
    show_dialog: DialogFn | None = show_error_dialog,
    **kwargs: Any,
) -> CrashGuard:
    """Install the process-wide guard (replacing a previously installed one) and return it."""
    global _ACTIVE_GUARD
    if _ACTIVE_GUARD is not None:
        _ACTIVE_GUARD.uninstall()
    guard = CrashGuard(app, log_dir=log_dir, show_dialog=show_dialog, **kwargs).install()
    _ACTIVE_GUARD = guard
    return guard


def uninstall_crash_guard() -> None:
    global _ACTIVE_GUARD
    if _ACTIVE_GUARD is not None:
        _ACTIVE_GUARD.uninstall()
        _ACTIVE_GUARD = None


def active_crash_guard() -> CrashGuard | None:
    return _ACTIVE_GUARD


def log_handled_exception(message: str, logger_name: str | None = None) -> None:
    """For ``except`` blocks that show the user a short message: keep the full traceback in the log."""
    get_logger(logger_name).exception(message)
