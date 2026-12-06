"""Global crash guard: unhandled exceptions are logged with a traceback and reported once, never silently lost."""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication, QThread, QTimer
from PySide6.QtWidgets import QApplication

from ui_desktop import crash_guard as cg
from ui_desktop.app import create_application
from ui_desktop.crash_guard import LOG_FILE_NAME, install_crash_guard, uninstall_crash_guard


class _DialogRecorder:
    """Stands in for the modal QMessageBox (tests never show a real dialog)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str, Path]] = []
        self.on_call = None

    def __call__(self, title: str, text: str, details: str, log_path: Path) -> None:
        self.calls.append((title, text, details, log_path))
        if self.on_call is not None:
            self.on_call()


@pytest.fixture()
def app() -> QApplication:
    qapp = create_application([])
    assert isinstance(qapp, QApplication)
    return qapp


@pytest.fixture()
def guard_env(app, tmp_path):
    """A guard logging into tmp_path with an injected dialog; always uninstalled afterwards."""
    prev_sys, prev_thr = sys.excepthook, threading.excepthook
    dialog = _DialogRecorder()
    clock = [1000.0]
    guard = install_crash_guard(
        app, log_dir=tmp_path / "logs", show_dialog=dialog, echo_stderr=False, clock=lambda: clock[0]
    )
    try:
        yield guard, dialog, clock
    finally:
        uninstall_crash_guard()
        assert sys.excepthook is prev_sys
        assert threading.excepthook is prev_thr


def _raise_in_hook(exc: BaseException) -> None:
    try:
        raise exc
    except BaseException:
        sys.excepthook(*sys.exc_info())


def _log_text(guard) -> str:
    for h in guard.logger.handlers:
        h.flush()
    return guard.log_path.read_text(encoding="utf-8")


def test_hook_writes_traceback_to_log_and_shows_dialog_once(guard_env, tmp_path):
    guard, dialog, _clock = guard_env
    assert guard.log_path == tmp_path / "logs" / LOG_FILE_NAME
    _raise_in_hook(ValueError("boom in a slot"))
    text = _log_text(guard)
    assert "Unhandled exception" in text
    assert "Traceback (most recent call last)" in text
    assert "ValueError: boom in a slot" in text
    assert "CAD3DPrint" in text and "Python" in text  # version / platform header
    assert len(dialog.calls) == 1
    title, msg, details, log_path = dialog.calls[0]
    assert "your work is still open" in msg
    assert "ValueError: boom in a slot" in details
    assert log_path == guard.log_path


def test_dialog_is_not_reentrant(guard_env):
    guard, dialog, _clock = guard_env
    # A second (different) error raised while the dialog is up is only logged
    dialog.on_call = lambda: _raise_in_hook(RuntimeError("while the dialog is open"))
    _raise_in_hook(ValueError("first"))
    assert len(dialog.calls) == 1
    text = _log_text(guard)
    assert "RuntimeError: while the dialog is open" in text
    assert "only logged" in text
    # Once the dialog closed, a new distinct error gets its dialog again
    dialog.on_call = None
    _raise_in_hook(KeyError("later"))
    assert len(dialog.calls) == 2


def test_identical_errors_are_rate_limited(guard_env):
    guard, dialog, clock = guard_env

    def fail() -> None:
        raise ZeroDivisionError("same error")

    for _ in range(5):
        try:
            fail()
        except ZeroDivisionError:
            sys.excepthook(*sys.exc_info())
    assert len(dialog.calls) == 1
    text = _log_text(guard)
    assert text.count("Traceback (most recent call last)") == 1
    assert "Repeated unhandled exception (4 more)" in text
    # After the cool-down the same error is reported (and shown) again
    clock[0] += guard.dialog_cooldown_s + 1.0
    try:
        fail()
    except ZeroDivisionError:
        sys.excepthook(*sys.exc_info())
    assert len(dialog.calls) == 2


def test_uninstall_restores_previous_hooks(app, tmp_path):
    def my_hook(*args):
        pass

    def my_thread_hook(args):
        pass

    prev_sys, prev_thr = sys.excepthook, threading.excepthook
    sys.excepthook, threading.excepthook = my_hook, my_thread_hook
    try:
        guard = install_crash_guard(app, log_dir=tmp_path, show_dialog=_DialogRecorder(), echo_stderr=False)
        assert sys.excepthook == guard._sys_excepthook
        assert threading.excepthook == guard._threading_excepthook
        assert cg.active_crash_guard() is guard
        uninstall_crash_guard()
        assert sys.excepthook is my_hook
        assert threading.excepthook is my_thread_hook
        assert cg.active_crash_guard() is None
        assert guard._handler is None and not guard.installed
        assert not any(
            isinstance(h, logging.handlers.RotatingFileHandler) for h in logging.getLogger("cad3dprint").handlers
        )
    finally:
        uninstall_crash_guard()
        sys.excepthook, threading.excepthook = prev_sys, prev_thr


def test_keyboard_interrupt_goes_to_previous_hook(app, tmp_path):
    seen: list[type] = []
    prev_sys = sys.excepthook
    sys.excepthook = lambda t, v, tb: seen.append(t)
    dialog = _DialogRecorder()
    try:
        guard = install_crash_guard(app, log_dir=tmp_path, show_dialog=dialog, echo_stderr=False)
        _raise_in_hook(KeyboardInterrupt())
        assert seen == [KeyboardInterrupt]
        assert dialog.calls == [] and guard.report_count == 0
    finally:
        uninstall_crash_guard()
        sys.excepthook = prev_sys


def test_threading_exception_is_logged_and_dialog_queued_to_gui_thread(guard_env):
    guard, dialog, _clock = guard_env

    def worker() -> None:
        raise RuntimeError("background thread failure")

    t = threading.Thread(target=worker, name="cad-worker")
    t.start()
    t.join(5.0)
    text = _log_text(guard)
    assert "Unhandled exception in thread cad-worker" in text
    assert "RuntimeError: background thread failure" in text
    # The dialog is never shown from the worker thread: it is queued to the GUI thread
    deadline = time.monotonic() + 5.0
    while not dialog.calls and time.monotonic() < deadline:
        QCoreApplication.processEvents()
    assert len(dialog.calls) == 1


def test_slot_exception_reaches_guard_and_app_keeps_running(guard_env):
    guard, dialog, _clock = guard_env
    after: list[str] = []

    def bad_slot() -> None:
        raise LookupError("raised inside a Qt slot")

    QTimer.singleShot(0, bad_slot)
    QTimer.singleShot(5, lambda: after.append("still running"))
    deadline = time.monotonic() + 5.0
    while not after and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.005)
    assert after == ["still running"]
    assert len(dialog.calls) == 1
    assert "LookupError: raised inside a Qt slot" in dialog.calls[0][2]
    assert "bad_slot" in _log_text(guard)


def test_qthread_run_exception_reaches_guard(guard_env):
    guard, dialog, _clock = guard_env

    class _Bad(QThread):
        def run(self) -> None:
            raise OSError("escaped a QThread.run")

    th = _Bad()
    th.start()
    assert th.wait(5000)
    deadline = time.monotonic() + 5.0
    while not dialog.calls and time.monotonic() < deadline:
        QCoreApplication.processEvents()
    assert "OSError: escaped a QThread.run" in _log_text(guard)
    assert len(dialog.calls) == 1


def test_import_worker_failure_keeps_traceback_and_message(guard_env):
    from ui_desktop.sketch_import_dialog import _WorkerThread

    guard, dialog, _clock = guard_env
    errors: list[str] = []

    def failing_task():
        raise AssertionError()  # empty message: the dialog must still get something readable

    worker = _WorkerThread(failing_task)
    worker.failed.connect(errors.append)
    worker.start()
    assert worker.wait(5000)
    deadline = time.monotonic() + 5.0
    while not errors and time.monotonic() < deadline:
        QCoreApplication.processEvents()
    assert errors == ["AssertionError"]
    text = _log_text(guard)
    assert "Background sketch import task failed" in text
    assert "failing_task" in text  # full traceback kept in the log
    assert dialog.calls == []  # handled by the import dialog's own error message, not the crash dialog


def test_no_qapplication_falls_back_to_stderr(guard_env, monkeypatch, capsys):
    guard, dialog, _clock = guard_env
    monkeypatch.setattr(cg, "_current_qapplication", lambda: None)
    _raise_in_hook(ValueError("headless failure"))
    assert dialog.calls == []
    err = capsys.readouterr().err
    assert "Something went wrong" in err and str(guard.log_path) in err
    assert "ValueError: headless failure" in _log_text(guard)


def test_default_log_dir_env_override_and_repo_logs(monkeypatch, tmp_path):
    monkeypatch.setenv(cg.LOG_DIR_ENV, str(tmp_path / "custom"))
    assert cg.default_log_dir() == tmp_path / "custom"
    monkeypatch.delenv(cg.LOG_DIR_ENV)
    repo_root = Path(cg.__file__).resolve().parent.parent
    assert cg.default_log_dir() == repo_root / "logs"


def test_guard_is_not_installed_at_import():
    import ui_desktop.app  # noqa: F401

    assert cg.active_crash_guard() is None
    assert not (hasattr(sys.excepthook, "__self__") and isinstance(sys.excepthook.__self__, cg.CrashGuard))
