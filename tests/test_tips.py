"""Tips: the table of commands and its search, shortcuts that can be changed, the cards at the tools, the keys that help right now."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, QPoint, QSettings, Qt
from PySide6.QtGui import QHelpEvent, QImage, QKeyEvent, QKeySequence, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QToolButton

from cad_core.sample_parts import create_mounting_bracket_document
from cad_core.sketch.commands import SKETCH_COMMANDS
from cad_core.sketch.editor import ClickInfo
from ui_desktop import tip_pictures
from ui_desktop.app import create_application
from ui_desktop.commands import COMMANDS, FIXED_KEYS, SHORTCUT_ROWS, Keymap, find, key_words, meet
from ui_desktop.main_window import CadMainWindow


@pytest.fixture()
def win():
    create_application([])
    QSettings().clear()
    window = CadMainWindow(init_vtk=False)
    window.load_document(create_mounting_bracket_document())
    window.resize(1500, 900)
    window.show()
    QApplication.processEvents()
    yield window
    window.close()
    QSettings().clear()


def _keys(win) -> dict[str, str]:
    return dict(win.keys_now())


def _tip(widget, pos: QPoint) -> bool:
    return QApplication.sendEvent(widget, QHelpEvent(QEvent.Type.ToolTip, pos, widget.mapToGlobal(pos)))


# -- the table -------------------------------------------------------------------------------------------------------------


def test_every_command_has_a_name_a_sentence_and_a_key_of_its_own():
    for c in COMMANDS.values():
        assert c.name and c.sentence.endswith(".") and c.key and c.picture, c.id
        assert QKeySequence(c.key).toString() == c.key, f"{c.id}: Qt writes {c.key} another way"
    for a in COMMANDS.values():
        for b in COMMANDS.values():
            assert a.id == b.id or a.key != b.key or not meet(a.where, b.where), (a.id, b.id)
    # all sketch commands are in it (Undo and Redo are the same everywhere)
    assert {f"sketch.{k}" for k in SKETCH_COMMANDS if k not in ("undo", "redo")} == {c for c in COMMANDS if c.startswith("sketch.")}


@pytest.mark.parametrize(("asked", "first"), [
    ("round the corners", "fillet"), ("Fillet", "fillet"), ("fil", "fillet"), ("filet", "fillet"), ("drill a hole", "hole"), ("make it hollow", "shell"),
    ("bevel", "chamfer"), ("engrave my name", "text"), ("how big is it", "measure"), ("copy in a row", "linear_pattern"), ("send to printer", "export_3mf"),
    ("turn the part", "move"), ("same length", "sketch.equal"), ("right angle", "sketch.perpendicular"), ("print side", "lay_flat"),
    ("draw a circle", "sketch.circle"), ("draw a line", "sketch.line"), ("draw a square", "sketch.rectangle"), ("draw a hexagon", "sketch.polygon"),
    ("cut a hole", "hole"), ("make a hole in the part", "hole"), ("add text", "text"), ("change a size", "panel_sizes"), ("find a tool", "find"),
])
def test_a_tool_is_found_by_name_or_plain_words(asked, first):
    assert find(asked, lambda c: COMMANDS[c].where != "sketch")[0].id == first


def test_the_search_prefers_what_works_now_and_is_not_fooled_by_near_words():
    assert find("round the corners", lambda c: c.startswith("sketch."))[0].id == "sketch.fillet"
    assert {c.id for c in find("fillet")} == {"fillet", "sketch.fillet"}  # not every "file"
    assert find("") == [] and find("xyzzy") == []


# -- shortcuts --------------------------------------------------------------------------------------------------------------


def test_a_key_moves_from_one_command_to_another_and_is_kept():
    create_application([])
    keys = Keymap(QSettings())
    keys.reset_all()
    assert keys.key("fillet") == "F" and [c.id for c in keys.users("M", "fillet")] == ["move"]  # Mirror in a sketch may keep its M
    keys.set("fillet", "M")
    again = Keymap(QSettings())
    assert (again.key("fillet"), again.key("move"), again.key("sketch.mirror")) == ("M", "", "M") and again.is_changed("move")
    assert again.command_for("M", "part") == "fillet" and again.command_for("M", "sketch") == "sketch.mirror"
    again.reset("move")
    assert (again.key("move"), again.key("fillet")) == ("M", "")
    again.reset_all()
    assert not any(Keymap(QSettings()).is_changed(c) for c in COMMANDS)


def test_keys_that_always_do_the_same_are_refused():
    create_application([])
    keys = Keymap(QSettings())
    assert keys.refusal("Esc", "fillet") and keys.refusal("Return", "fillet") and keys.refusal("Alt+F", "fillet")
    assert keys.refusal("5", "sketch.line") and keys.refusal("5", "fit") and not keys.refusal("5", "fillet")
    assert keys.refusal("Tab", "next_thing") and not keys.refusal("G", "next_thing")


def test_menus_show_the_key_of_every_command(win):
    shown = {}

    def walk(menu):
        for a in menu.actions():
            if a.menu() is not None:
                walk(a.menu())
            elif not a.isSeparator():
                shown[a.text().split("\t")[0]] = a.shortcut().toString() or a.text().partition("\t")[2]
    for top in win.menuBar().actions():
        walk(top.menu())
    assert len(shown) > 60 and all(shown.values()), [t for t, k in shown.items() if not k]
    for command, act in win.command_actions.items():
        assert (act.shortcut().toString() or act.text().partition("\t")[2]) in (COMMANDS[command].key, key_words(COMMANDS[command].key))


def test_the_dialog_warns_about_a_conflict_and_the_new_key_works(win):
    dlg = win.show_shortcuts()
    assert dlg.table.rowCount() == len(COMMANDS) + len(FIXED_KEYS) == len(SHORTCUT_ROWS)
    dlg.choose("fillet")
    dlg.edit.setKeySequence(QKeySequence("M"))
    assert "Move / Rotate" in dlg.lbl_warning.text() and dlg.btn_use.isEnabled()
    assert win.keymap.key("fillet") == "F"  # nothing changed yet
    dlg.btn_use.click()
    assert win.act_fillet.shortcut().toString() == "M" and win.tool_actions["move"].shortcut().isEmpty()
    dlg.edit.setKeySequence(QKeySequence("Alt+F"))
    assert "File menu" in dlg.lbl_warning.text() and not dlg.btn_use.isEnabled()
    dlg.reset()
    assert win.act_fillet.shortcut().toString() == "F" and win.tool_actions["move"].shortcut().isEmpty()
    dlg.reset_all()
    assert win.tool_actions["move"].shortcut().toString() == "M"
    dlg.choose("sketch.select")
    assert not dlg.edit.isEnabled()


def test_the_list_of_shortcuts_can_be_searched(win):
    dlg = win.show_shortcuts()

    def rows() -> list[str]:
        return [dlg.table.item(r, 1).text() for r in range(dlg.table.rowCount()) if not dlg.table.isRowHidden(r)]
    everything = len(rows())
    dlg.search.setText("hollow")
    assert rows() == ["Shell"]
    dlg.search.setText("ctrl+z")
    assert "Undo" in rows()
    dlg.search.clear()
    assert len(rows()) == everything


def test_changed_letters_work_in_a_sketch(win):
    win.keymap.set("sketch.circle", "W")
    win.apply_keys()
    win.start_sketch_on_plane("XY")
    QTest.keyClick(win, Qt.Key.Key_W)
    assert win.sketch_tools.tool == "circle"
    QTest.keyClick(win, Qt.Key.Key_C)  # nobody's key now
    assert win.sketch_tools.tool == "circle"
    QTest.keyClick(win, Qt.Key.Key_G)
    assert win.sketch_tools.tool == "polygon"
    QTest.keyClick(win, Qt.Key.Key_E, Qt.KeyboardModifier.ShiftModifier)
    assert win.constraint_pick is not None and win.constraint_pick.kind == "equal"
    QTest.keyClick(win, Qt.Key.Key_L, Qt.KeyboardModifier.ShiftModifier)  # no such pair: the plain letter
    assert win.sketch_tools.tool == "line"
    win.cancel_sketch(confirm=False)


def test_the_next_key_can_be_another(win, monkeypatch):
    steps = []
    monkeypatch.setattr(win, "next_key_wanted", lambda _focus: True)
    monkeypatch.setattr(win, "next_under_mouse", lambda step=1: steps.append(step) or True)
    QTest.keyClick(win, Qt.Key.Key_Space)
    win.keymap.set("next_thing", "G")
    win.apply_keys()
    QTest.keyClick(win, Qt.Key.Key_Space)
    QTest.keyClick(win, Qt.Key.Key_G)
    QTest.keyClick(win, Qt.Key.Key_G, Qt.KeyboardModifier.ShiftModifier)
    assert steps == [1, 1, -1] and win.next_key_text() == "G" and win.act_next_thing.text().endswith("\tG")


def test_shift_and_the_next_key_go_back_also_with_a_real_keyboard(win):
    """Shift comes as a key of its own first."""
    top = win.viewport
    top.mouse_at, top.mouse_moved_at = (10.0, 10.0), win._key_typed_at + 1.0
    for key in (Qt.Key.Key_Shift, Qt.Key.Key_Control):
        QTest.keyClick(win, key)
        assert win.next_key_wanted(None)
    QTest.keyClick(win, Qt.Key.Key_7)
    assert not win.next_key_wanted(None)


def test_the_next_key_uses_up_its_shift_key_too():
    create_application([])
    keys = Keymap(QSettings())
    keys.reset_all()
    assert "sketch.vertical" in [c.id for c in keys.users("V", "next_thing")]
    keys.set("next_thing", "V")
    assert keys.key("sketch.vertical") == "" and [c.id for c in keys.users("Shift+V", "sketch.vertical")] == ["next_thing"]
    keys.reset_all()


def test_a_key_that_cannot_work_now_says_why(win):
    win.start_sketch_on_plane("XY")
    win.viewport.setFocus()
    QTest.keyClick(QApplication.focusWidget() or win, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
    assert "Save Project: finish or cancel" in win._status_label.text()
    win.cancel_sketch(confirm=False)


def test_the_x_of_the_window_asks_too(win, monkeypatch):
    answers = [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: answers.pop(0))
    win.document.name = "Changed"
    win._remembers = True  # as in the program itself
    win.windowHandle().close()
    assert win.isVisible() and len(answers) == 1
    win.windowHandle().close()
    assert not win.isVisible() and not answers


def test_new_asks_before_unsaved_work_is_lost(win, monkeypatch):
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No)
    win.run_command("new")
    assert not asked and not win.document.features  # nothing had been changed
    win.load_document(create_mounting_bracket_document())
    win.document.name = "Changed"
    n = len(win.document.features)
    win.run_command("new")
    assert len(asked) == 1 and len(win.document.features) == n


def test_exit_asks_for_an_open_sketch_and_for_a_part_from_a_drawing(win, monkeypatch):
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.StandardButton.No)
    win.start_sketch_on_plane("XY")
    assert win._may_replace_part() and not asked
    win.sketch_session.add_shape("circle", [ClickInfo((0.0, 0.0)), ClickInfo((5.0, 0.0))], {})
    win._remembers = True  # as in the program itself
    win.run_command("exit")
    assert len(asked) == 1 and win.isVisible() and win.sketch_state == "editing"
    win.cancel_sketch(confirm=False)
    win._new_empty_document()
    win.accept_imported_document(create_mounting_bracket_document())
    win.run_command("new")
    assert len(asked) == 2 and win.document.features
    win._remembers = False


# -- the cards --------------------------------------------------------------------------------------------------------------


def test_a_tool_shows_its_card(win):
    btn = win.solid_toolbar.widgetForAction(win.act_fillet)
    assert _tip(btn, QPoint(5, 5)) and win.tip_card.isVisible()
    text = win.tip_card.words.text()
    assert "Fillet" in text and ">F<" in text and COMMANDS["fillet"].sentence in text and win.tip_card.picture.picture == "solid_fillet"
    QApplication.sendEvent(btn, QEvent(QEvent.Type.Leave))
    assert not win.tip_card.isVisible()
    _tip(btn, QPoint(5, 5))
    QApplication.sendEvent(win, QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_E, Qt.KeyboardModifier.NoModifier))  # all Qt sends for a shortcut
    assert not win.tip_card.isVisible()


def test_cards_in_menus_and_why_a_tool_cannot_be_used(win):
    menu = next(a.menu() for a in win.menuBar().actions() if a.text() == "&Sketch")
    menu.popup(win.mapToGlobal(QPoint(100, 30)))
    spot = menu.actionGeometry(win.act_look_at).center()
    assert _tip(menu, spot) and win.tip_card.command == "sketch.look_at" and "Works in a sketch" in win.tip_card.words.text()
    menu.hide()
    QApplication.processEvents()
    assert not win.tip_card.isVisible()
    assert isinstance(menu, QMenu)


def test_every_button_of_a_tool_has_a_card(win):
    win.start_sketch_on_plane("XY")
    QApplication.processEvents()
    without = [b.text() for b in win.findChildren(QToolButton) if b.defaultAction() is not None and b.isVisible() and not b.defaultAction().property("command")]
    assert not without
    win.cancel_sketch(confirm=False)


def test_the_pictures_move_and_stay_in_their_frame():
    create_application([])
    w, h = tip_pictures.SIZE

    def moment(name: str, t: float) -> QImage:
        image = QImage(w + 40, h + 40, QImage.Format.Format_ARGB32)
        image.fill(0)
        painter = QPainter(image)
        painter.translate(20, 20)
        assert tip_pictures.paint(painter, name, t)
        painter.end()
        return image

    for name in tip_pictures.PICTURES:
        start, end = moment(name, 0.05), moment(name, 0.95)
        assert start != end, name
        for t in (0.05, 0.3, 0.5, 0.95):
            image = moment(name, t)
            outside = [(x, y) for x in range(w + 40) for y in (*range(20), *range(h + 20, h + 40)) if image.pixel(x, y)]
            outside += [(x, y) for y in range(h + 40) for x in (*range(20), *range(w + 20, w + 40)) if image.pixel(x, y)]
            assert not outside, (name, t, outside[0])
    drawn = [c.id for c in COMMANDS.values() if c.picture not in tip_pictures.PICTURES]
    assert not [c for c in drawn if c.startswith("sketch.") and c not in ("sketch.finish", "sketch.cancel", "sketch.delete")]


# -- the search box ----------------------------------------------------------------------------------------------------------


def test_the_search_box_starts_the_tool(win):
    box = win.tool_search
    win.focus_search()
    QTest.keyClicks(box, "round the corners")
    assert box.list.isVisible() and box.list.item(0).text().startswith("Fillet  (F)\n")
    QTest.keyClick(box, Qt.Key.Key_Return)
    assert win.sketch_state == "feature" and win.feature_session.kind == "fillet" and not box.list.isVisible() and box.text() == ""
    # Enter and Esc in the box are not for the open tool
    win.focus_search()
    QTest.keyClicks(box, "zzzz")
    QTest.keyClick(box, Qt.Key.Key_Return)
    QTest.keyClick(box, Qt.Key.Key_Escape)
    assert win.sketch_state == "feature" and box.text() == ""
    win.cancel_solid_feature()


def test_the_search_says_why_a_tool_does_not_start(win):
    win.run_command("sketch.line")
    assert win.sketch_state == "idle" and "start or open one first" in win._status_label.text()


# -- the bottom bar -----------------------------------------------------------------------------------------------------------


def test_the_bottom_bar_shows_the_keys_that_help_now(win):
    assert "Space" in _keys(win) and win.command_line.keys == win.keys_now()
    win.start_solid_feature("fillet")
    assert "Enter" not in _keys(win) and _keys(win)["Esc"] == "cancel"  # nothing to round yet
    win.feature_panel.btn_ok.setEnabled(True)
    assert _keys(win)["Enter"] == "OK" and win.command_line.keys == win.keys_now()
    assert "Enter" in win.command_line.keys_label.text() and "Enter" not in win.command_line.text  # said once
    win.cancel_solid_feature()
    win.start_lay_flat()
    assert _keys(win)["Esc"] == "cancel"
    win.cancel_lay_flat()
    win.start_sketch_on_plane("XY")
    assert _keys(win)["L"] == "line"
    win.set_sketch_tool("rectangle")
    assert _keys(win)["Esc"] == "back to Select"
    win.sketch_click_display(*win.display_point_for_uv(0.0, 0.0))
    win.sketch_hover_display(*win.display_point_for_uv(10.0, 5.0))
    now = _keys(win)
    assert now["Tab"] == "next size" and now["Enter"] == "finish" and now["Esc"] == "cancel"
    assert win.command_line.keys == win.keys_now()
    win.sketch_escape()
    win.set_sketch_tool("polyline")
    win.sketch_click_display(*win.display_point_for_uv(0.0, 0.0))
    assert _keys(win)["A"] == "line / arc" and _keys(win)["Enter"] == "end the chain"
    win.cancel_sketch(confirm=False)


def test_the_search_box_is_inside_the_window(win):
    for width in (1500, 960):
        win.resize(width, 600)
        QApplication.processEvents()
        box = win.tool_search
        assert box.width() == 230 and box.mapTo(win, QPoint(box.width(), 0)).x() <= win.width()


def test_the_bottom_bar_stays_as_high_and_shows_a_key_in_a_narrow_window(win):
    for width in (1500, 960):
        win.resize(width, 600)
        QApplication.processEvents()
        tall = win.command_line.height()
        for start, stop in ((lambda: win.start_solid_feature("fillet"), win.cancel_solid_feature), (lambda: win.start_tool("move"), win.cancel_tool)):
            start()
            QApplication.processEvents()
            assert win.command_line.height() == tall and win.command_line.keys_label.text(), width
            stop()
            QApplication.processEvents()
            assert win.command_line.height() == tall
