"""Nothing is cut off in the main window: at normal size, in a small window, and at 1.45x and 2x scaling (a scaled screen has fewer of
Qt's own pixels, so a window there is a smaller window here)."""

import time

import pytest
from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractScrollArea, QAbstractSpinBox, QApplication, QComboBox, QDockWidget, QLabel, QScrollArea, QTabBar, QToolBar, QWidget,
)

from tests.test_tools_core import face_at, plate
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.window_layout import ShortLabel

#: A big window, a laptop, 1920 x 1080 at 1.45x, 1920 x 1080 at 2x
SIZES = [(1600, 950), (1280, 720), (1324, 700), (960, 520)]


@pytest.fixture(scope="module")
def win():
    app = create_application([])
    before = app.styleSheet()
    w = CadMainWindow(init_vtk=False)
    w.load_document(plate())
    w.show()
    yield w
    w.close()
    app.setStyleSheet(before)


def seen(widget: QWidget, win: QWidget) -> QRect:
    """The part of ``widget`` that its parents leave visible. What can be scrolled to is not cut off upward or downward."""
    rect = QRect(widget.mapTo(win, QPoint(0, 0)), widget.size())
    parent = widget.parentWidget()
    while parent is not None and parent is not win:
        area = QRect(parent.mapTo(win, QPoint(0, 0)), parent.size())
        scroll = parent.parentWidget()
        if isinstance(scroll, QScrollArea) and scroll.viewport() is parent:
            return rect.intersected(QRect(area.left(), rect.top(), area.width(), rect.height()))
        rect = rect.intersected(area)
        parent = parent.parentWidget()
    return rect.intersected(win.rect())


def cut_off(win: CadMainWindow) -> list[str]:
    out = []
    for w in win.findChildren(QWidget):
        if not w.isVisible() or not w.width() or w.window() is not win:
            continue
        dock = next((d for d in win.findChildren(QDockWidget) if d.isAncestorOf(w)), None)
        if dock is not None and not dock.geometry().intersects(win.rect()):
            continue  # behind another tab
        words = getattr(w, "text", "")  # (some panels have a field of that name)
        name = f"{type(w).__name__} {words() if callable(words) else words!r:.60}"
        if isinstance(w, QToolBar):
            more = w.findChild(QAbstractButton, "qt_toolbar_ext_button")
            if more is not None and more.isVisible():
                out.append(f"{w.windowTitle()} toolbar hides buttons")
        elif isinstance(w, QScrollArea) and w.widget() is not None and w.widget().width() > w.viewport().width():
            out.append(f"{type(w.widget()).__name__} is wider than its frame: {w.widget().width()} > {w.viewport().width()}")
        elif isinstance(w, (QAbstractButton, QComboBox, QAbstractSpinBox, QLabel)) and not isinstance(w, ShortLabel):
            if isinstance(w.parentWidget(), (QAbstractSpinBox, QDockWidget, QTabBar, QAbstractScrollArea)) or not name:
                continue
            shown = seen(w, win)
            if shown.size() != w.size():
                out.append(f"{name}: only {shown.size().toTuple()} of {w.size().toTuple()} is visible")
            need = w.minimumSizeHint() if isinstance(w, QLabel) and w.wordWrap() else w.sizeHint()
            if isinstance(w, QLabel) and w.wordWrap():
                if w.heightForWidth(w.width()) > w.height() + 1:
                    out.append(f"{name}: needs {w.heightForWidth(w.width())} high, has {w.height()}")
            elif isinstance(w, (QAbstractButton, QLabel, QAbstractSpinBox)) and need.width() > w.width() + 1:
                out.append(f"{name}: needs {need.width()} wide, has {w.width()}")
    return out


def settle() -> None:
    for _ in range(4):
        QApplication.processEvents()


def _open(win, state: str) -> None:
    if state == "sketch":
        win.sketch_on_face_index(face_at(win._last_build.shape, z=10))
        win.quick_tips.show_panel()
    elif state in ("extrude", "hole", "fillet"):
        win.edit_solid_feature("ext_1" if state == "extrude" else "hole_1") if state != "fillet" else win.start_solid_feature("fillet")
    elif state.startswith("dock:"):
        dock = {"sizes": win.sizes_dock, "printing": win.print_dock, "printer": win.print_dock, "inspector": win.inspector_dock}[state[5:]]
        if state == "dock:printer":  # with everything about a printer of the user's own open
            win.print_panel.printer.choose("bambu_h2d")
            win.print_panel.printer.store.add("My printer with a rather long name")
            win.print_panel.printer.choose(win.print_panel.printer.store.chosen)
            win.print_panel.printer.btn_details.setChecked(True)
        dock.show()
        dock.raise_()
        win.viewport.entity_selected.emit(_an_edge(win)) if state.endswith("inspector") else None
    else:
        assert win.start_tool(state)


def _an_edge(win):
    from ui_desktop.viewport import SelectionInfo

    return SelectionInfo("edge", 0)


def _close(win) -> None:
    win.print_panel.printer.btn_details.setChecked(False)
    if win.print_panel.printer.store.is_mine:
        win.print_panel.printer.store.delete()
    for dock in (win.sizes_dock, win.print_dock):
        dock.hide()
    if win.sketch_state == "editing":
        win.quick_tips.hide()
        win.cancel_sketch(confirm=False)
    elif win.sketch_state == "feature":
        win.cancel_solid_feature()
    elif win.sketch_state == "tool":
        win.cancel_tool()


STATES = ["dock:inspector", "dock:sizes", "dock:printing", "dock:printer", "sketch", "extrude", "hole", "fillet", "measure", "mirror", "linear_pattern",
          "circular_pattern", "shell", "plane", "text", "thread", "move"]


@pytest.mark.parametrize("size", SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("state", STATES)
def test_nothing_is_cut_off(win, size, state):
    end = time.monotonic() + 5
    while (win.width(), win.height()) != size and time.monotonic() < end:  # it shrinks once the panels of the last test are gone
        win.resize(*size)
        settle()
    try:
        _open(win, state)
        settle()
        assert (win.width(), win.height()) == size, "the window grew"
        assert win.viewport.width() >= 0.35 * size[0] and win.viewport.height() >= 0.35 * size[1], "too little is left for the part"
        assert cut_off(win) == []
    finally:
        _close(win)
        settle()


@pytest.mark.parametrize("size", SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_nothing_is_cut_off_with_the_tools_on_top(win, size):
    win.act_tools_on_top.setChecked(True)
    try:
        for state in ("dock:inspector", "dock:printing", "sketch", "hole", "move"):
            end = time.monotonic() + 5
            while (win.width(), win.height()) != size and time.monotonic() < end:
                win.resize(*size)
                settle()
            _open(win, state)
            settle()
            assert (win.width(), win.height()) == size, f"{state}: the window grew"
            assert win.viewport.width() >= 0.3 * size[0] and win.viewport.height() >= 0.35 * size[1], state
            assert cut_off(win) == [], state
            _close(win)
            settle()
    finally:
        _close(win)
        win.act_tools_on_top.setChecked(False)
        win.reset_layout()
        settle()


@pytest.mark.parametrize("which", ["import", "studio", "ai"])
def test_the_drawing_windows_fit_a_scaled_screen(which):
    """Without any photo: the empty windows."""
    from ui_desktop.drawing_studio_dialog import BaseDrawingStudioDialog
    from ui_desktop.local_ai_settings_dialog import LocalAiSettingsDialog
    from ui_desktop.sketch_import_dialog import SketchImportDialog

    app = create_application([])
    dialog = {"import": SketchImportDialog, "studio": BaseDrawingStudioDialog, "ai": LocalAiSettingsDialog}[which]()
    dialog.resize(940, 640)
    dialog.show()
    settle()
    try:
        assert dialog.width() <= 940 and dialog.height() <= 640
        assert cut_off(dialog) == []
    finally:
        dialog.close()
        app.setStyleSheet("")
