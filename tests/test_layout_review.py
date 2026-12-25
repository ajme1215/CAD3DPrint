"""What the review of 2026-12-25 found in the window around the part: typed work that got lost, keys, and undo."""

from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox
from cad_core.sample_parts import create_flanged_pulley_document
from cad_core.sketch.editor import dimension_value
from tests.test_tools_core import plate
from ui_desktop.app import create_application
from ui_desktop.commands import Keymap
from ui_desktop.main_window import CadMainWindow
from ui_desktop.sizes_panel import COL_VALUE

ALL, CTRL = Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier


@pytest.fixture
def win(tmp_path, monkeypatch):
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    create_application([])
    w = CadMainWindow(init_vtk=False)
    w.load_document(plate())
    w.show()
    w.activateWindow()
    QApplication.processEvents()
    w.asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: (w.asked.append(a[2]), QMessageBox.StandardButton.No)[1])
    yield w
    w._remembers = False
    w.close()


def test_closing_asks_while_a_text_is_typed(win):
    win._remembers = True  # as in the program itself
    win.start_tool("text")
    win.tool_panel.focus_value()
    QTest.keyClicks(QApplication.focusWidget(), "Hello")
    assert not win.close() and win.asked


def test_closing_asks_while_a_size_is_typed_in_the_table(win):
    win._remembers = True
    win.panel_actions["Sizes"].trigger()
    table = win.sizes_panel.table
    table.setCurrentCell(0, COL_VALUE)
    table.editItem(table.item(0, COL_VALUE))
    QTest.keyClick(QApplication.focusWidget(), ALL, CTRL)
    QTest.keyClicks(QApplication.focusWidget(), "33")
    assert not win.close() and win.asked


def test_finish_keeps_the_size_that_is_being_typed(win):
    win.edit_sketch("sk_1")
    size = next(c for c in win.sketch_session.sketch.constraints if dimension_value(c))
    win.edit_dimension_inline(size.id)
    QTest.keyClick(win.inline_editor, ALL, CTRL)
    QTest.keyClicks(win.inline_editor, "77")
    QTest.keyClick(win.inline_editor, Qt.Key.Key_Return, CTRL)
    kept = next(c for c in win.document.get_feature("sk_1").sketch.constraints if c.id == size.id)
    assert win.sketch_state == "idle" and dimension_value(kept)[0] == pytest.approx(77)


def test_a_key_chosen_earlier_wins_over_a_new_default(tmp_path):
    s = QSettings(str(tmp_path / "old.ini"), QSettings.Format.IniFormat)
    s.setValue("shortcuts/extrude", "X")  # chosen before Cut existed
    keys = Keymap(s)
    assert keys.key("extrude") == "X" and keys.key("cut") != "X"


def test_letters_in_the_printer_list_start_no_tool(win):
    win.act_print_check.trigger()
    box = win.print_panel.printer.cmb_printer
    box.setFocus()
    QTest.keyClick(box, Qt.Key.Key_P)
    assert win.sketch_state == "idle"


def test_a_change_of_units_counts_as_not_saved(win):
    win._remembers = True
    win._cmb_units.setCurrentIndex(1)
    assert not win.close() and win.asked


def test_undo_says_the_truth_while_a_tool_is_open(win):
    win._on_feature_suppressed("hole_1", True)
    win.start_tool("measure")
    assert win.why_not("undo") != "There is nothing to undo."


def test_editing_a_revolve_without_its_sketch_does_not_get_stuck(win):
    win.load_document(create_flanged_pulley_document())
    win._on_feature_deleted("sk_profile")
    try:
        win.edit_solid_feature("rev_pulley")
    except KeyError:
        pass
    assert win.sketch_state == "idle" or win.act_sketch_escape.isEnabled()


def test_a_sketch_stays_open_while_what_is_typed_is_no_size(win):
    win.edit_sketch("sk_1")
    size = next(c for c in win.sketch_session.sketch.constraints if dimension_value(c))
    win.edit_dimension_inline(size.id)
    QTest.keyClick(win.inline_editor, ALL, CTRL)
    QTest.keyClicks(win.inline_editor, "7x")
    assert win.finish_sketch() is None and win.sketch_state == "editing" and "7x" in win._status_label.text()
    win.cancel_sketch(confirm=False)


def test_nothing_is_asked_when_nothing_would_be_lost(win):
    win._remembers = True
    win.start_tool("measure")
    assert win.close() and not win.asked


def test_a_default_key_comes_back_when_the_other_one_is_given_up(tmp_path):
    s = QSettings(str(tmp_path / "old.ini"), QSettings.Format.IniFormat)
    s.setValue("shortcuts/extrude", "X")
    keys = Keymap(s)
    keys.reset("extrude")
    assert keys.key("cut") == "X" and keys.key("extrude") != "X"
    keys.set("extrude", "X")
    assert keys.key("cut") == "" and Keymap(s).key("cut") == ""
