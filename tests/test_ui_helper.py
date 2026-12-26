"""The AI helper in the window (offscreen): the line, the card, the clicks in the view and the filled-in Hole panel.

The model is replaced: each sentence has its form, as the model would fill it in. Everything after that is the real program.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QSettings, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import ui_desktop.helper_mode as helper_mode
from assistant.engine import HelperCancelled, HelperNoModel, HelperNotReady, HelperSwitch
from assistant.edges import read
from cad_core import PartDocument
from cad_core.modeling.features import ExtrudeExtent, HoleFeature, HoleType
from cad_core.modeling.hole_standards import hole_preset
from cad_core.units import Unit
from sketch_ingest.local_ai import LocalAiSettingsManager, QtSettingsAdapter
from tests.test_helper_order import form
from tests.test_tools_core import edge_at, face_at, plate
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.viewport import SelectionInfo

INCH = 25.4
CORNERS = "add a 5 mm hole in each corner 5 mm from the edges all the way through"
FORMS = {
    CORNERS: form(size="5 mm", depth="through", edge="5 mm", place="each_corner"),
    "add a 5 mm hole in each corner": form(size="5 mm", place="each_corner"),
    "a hole in the middle": form(place="middle"),
    "a hole here": form(place="here"),
    "a 4 mm hole here 3 mm deep": form(size="4 mm", depth="3 mm", place="here"),
    "an M3 hole in the middle, through": form(size="M3", depth="through", place="middle"),
    "round the edges": form(action="round_edges"),
    "hollow it out": form(action="hollow"),
    "3 holes in a row": form(place="row"),
    "a grid of 5 mm holes": form(size="5 mm", place="row"),
    "a 4 mm hole 10 mm from the left edge, through": form(size="4 mm", depth="through", edge="10 mm", place="from_one_edge"),
    "a counterbored hole for a #8 screw in the middle, through": form(size="#8", depth="through", place="middle"),
    "a countersunk hole for a #8 screw in the middle, 8 mm deep": form(size="#8", depth="8 mm", place="middle"),
    "a counterbored 4 mm hole in the middle, 8 mm deep": form(size="4 mm", depth="8 mm", place="middle"),
    'a 1/4" hole in the middle, through': form(size='1/4"', depth="through", place="middle"),
}


class FakeEngine:
    """Answers at once, or waits until it is let go."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []
        self.downloaded, self.running, self.stops = True, False, 0
        self.gate: threading.Event | None = None
        self.error: Exception | None = None

    def ask(self, sentence, unit):
        self.asked.append((sentence, unit))
        stops = self.stops
        if self.gate is not None:
            assert self.gate.wait(10)
        if self.stops != stops:
            raise HelperCancelled("Cancelled.")
        if not self.downloaded:
            raise HelperNoModel("The AI model is not on this computer yet.")
        if self.error is not None:
            raise self.error
        return read(sentence, FORMS[sentence], unit)

    def stop(self):
        self.stops += 1
        if self.gate is not None:
            self.gate.set()

    def stop_if_idle(self):
        return False


@pytest.fixture
def win(tmp_path):
    create_application([])
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "settings"))
    QSettings().clear()
    w = CadMainWindow(init_vtk=False)
    w.helper_engine = FakeEngine()
    w.helper_switch.turn_on()
    w.helper_confirm = lambda *_a: pytest.fail("nothing to ask")
    w.load_document(plate(holes=()))
    w.resize(1200, 800)
    w.show()
    w.activateWindow()
    QApplication.processEvents()
    yield w
    w.close()


def pump(check_, limit=10.0):
    end = time.monotonic() + limit
    while not check_():
        assert time.monotonic() < end, "too slow"
        QApplication.processEvents()
        time.sleep(0.002)


def say(win, sentence):
    """Typed into the line, with a real Enter."""
    win.helper_line.edit.setFocus()
    win.helper_line.edit.setText(sentence)
    QTest.keyClick(win.helper_line.edit, Qt.Key.Key_Return)
    pump(lambda: win._helper_worker is None)


def click_face(win, point=None, **where):
    win._on_entity_selected(SelectionInfo("face", face_at(win._last_build.shape, **where), world_mm=point))


def type_in(win, field, text, enter=True):
    box = win.helper_card.boxes[field]
    box.setText(text)
    if enter:
        QTest.keyClick(box, Qt.Key.Key_Return)


def centers(win):
    pl = win.feature_session.placement
    return sorted(tuple(float(c) for c in np.round(pl.plane.to_world((u, v)), 3)) for u, v in pl.centers_uv)


def holes(win) -> list[HoleFeature]:
    return [f for f in win.document.features if isinstance(f, HoleFeature)]


def said(win) -> str:
    return "\n".join(win.helper_card.said)


# -- the whole way ----------------------------------------------------------------------------------------------------------------------


def test_from_the_sentence_to_one_undo_step(win):
    steps, before = win.doc_history.undo_depth, win.document.to_dict()
    say(win, CORNERS)  # no side was typed or clicked: the top, and the panel says so
    assert "so it is the top" in win._panel_note(win.feature_session)
    assert win.sketch_state == "feature" and not win.helper_dock.isVisible() and win.document.to_dict() == before
    assert centers(win) == [(5, 5, 10), (5, 15, 10), (35, 5, 10), (35, 15, 10)]
    f = win.feature_session.feature
    assert f.diameter.mm == 5 and f.extent == ExtrudeExtent.THROUGH_ALL and win.feature_panel.btn_ok.isEnabled()
    assert CORNERS in win._panel_note(win.feature_session)
    win.commit_solid_feature()
    assert win.sketch_state == "idle" and len(holes(win)) == 1 and win.doc_history.undo_depth == steps + 1
    assert win.doc_history.undo_label == "Helper: 4 holes, 5 mm" and win.helper_line.edit.text() == ""
    assert win._last_build.metrics.volume_mm3 == pytest.approx(40 * 20 * 10 - 4 * np.pi * 2.5**2 * 10, rel=1e-6)
    win.undo()
    assert win.document.to_dict() == before


def test_cancel_in_the_hole_panel_changes_nothing(win):
    before, steps = win.document.to_dict(), win.doc_history.undo_depth
    click_face(win, z=10)
    say(win, CORNERS)
    assert win.sketch_state == "feature"  # the side was clicked before: nothing to ask
    win.cancel_solid_feature()
    assert win.document.to_dict() == before and win.doc_history.undo_depth == steps and win.helper_line.edit.text() == CORNERS


@pytest.mark.parametrize("presses", [1, 2, 5])
def test_enter_in_the_line_never_presses_ok(win, presses):
    click_face(win, z=10)
    win.helper_line.edit.setFocus()
    win.helper_line.edit.setText(CORNERS)
    for _ in range(presses):
        QTest.keyClick(win.helper_line.edit, Qt.Key.Key_Return)
    pump(lambda: win.sketch_state == "feature")
    for _ in range(presses):
        QTest.keyClick(QApplication.focusWidget() or win, Qt.Key.Key_Return)
    assert win.sketch_state == "feature" and not holes(win) and len(win.helper_engine.asked) == 1


def test_an_early_enter_in_the_panel_or_the_view_waits_and_a_later_one_is_ok(win, monkeypatch):
    click_face(win, z=10)
    say(win, CORNERS)
    for widget in (win.feature_panel, win.viewport):
        widget.setFocus()
        win.eventFilter(widget, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
        assert win.sketch_state == "feature" and not holes(win)
    win._helper_opened_at -= helper_mode.ENTER_WAIT_S
    held = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier, "\r", True)
    assert win.eventFilter(win.feature_panel, held) and not holes(win)  # a key that is still held down
    win.eventFilter(win.feature_panel, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
    assert len(holes(win)) == 1


def test_two_quick_enters_in_the_last_box_of_the_card(win):
    click_face(win, z=10)
    say(win, "add a 5 mm hole in each corner")
    assert list(win.helper_card.boxes) == ["depth", "edge"]
    type_in(win, "depth", "4", enter=False)
    type_in(win, "edge", "5")
    QTest.keyClick(QApplication.focusWidget() or win, Qt.Key.Key_Return)
    assert win.sketch_state == "feature" and not holes(win) and win.feature_session.feature.depth.mm == 4


# -- rows, edges and room for the screw head --------------------------------------------------------------------------------------------


def test_a_row_from_the_card_to_undo(win):
    before = win.document.to_dict()
    say(win, "3 holes in a row")
    assert list(win.helper_card.boxes) == ["size", "depth", "spacing"] and "Which way does the row run?" in said(win)
    win.helper_card.buttons["along"][0].click()
    type_in(win, "size", "4", enter=False)
    type_in(win, "depth", "3", enter=False)
    win.helper_card.buttons["spacing"][0].click()  # evenly; what stands in the boxes is kept
    assert win.sketch_state == "feature" and centers(win) == [(10, 10, 10), (20, 10, 10), (30, 10, 10)]
    note = win._panel_note(win.feature_session)
    assert "10 mm from middle to middle" in note and "through the middle of the side" in note
    win.commit_solid_feature()
    assert win.doc_history.undo_label == "Helper: 3 holes, 4 mm" and win._last_build.metrics.volume_mm3 == pytest.approx(8000 - 3 * np.pi * 4 * 3, rel=1e-6)
    win.undo()
    assert win.document.to_dict() == before


def test_a_hole_from_an_edge(win):
    say(win, "a 4 mm hole 10 mm from the left edge, through")
    assert [b.text() for b in win.helper_card.buttons["other_edge"]] == ["In the middle", "From the front edge", "From the back edge"]
    win.helper_card.buttons["other_edge"][2].click()
    type_in(win, "edge2", "6")
    assert centers(win) == [(10, 14, 10)] and '"10 mm from left edge": distance from the left edge, 10 mm' in win._panel_note(win.feature_session)


def test_a_recess_for_a_us_screw(win):
    say(win, "a counterbored hole for a #8 screw in the middle, through")
    f, p = win.feature_session.feature, hole_preset("#8", "normal")
    assert (f.hole_type, f.diameter.mm, f.cbore_diameter.mm, f.cbore_depth.mm) == (HoleType.COUNTERBORE, p.diameter_mm, p.cbore_diameter_mm, p.cbore_depth_mm)
    assert win.feature_session.preset_state() == ("#8", "normal") and "socket head #8" in win._panel_note(win.feature_session)
    assert win.feature_panel.cmb_size.currentText() == "#8" and win.feature_panel.hole_spins["cbore_depth"].isVisibleTo(win.feature_panel)
    win.commit_solid_feature()
    gone = np.pi / 4 * (p.cbore_diameter_mm**2 * p.cbore_depth_mm + p.diameter_mm**2 * (10 - p.cbore_depth_mm))
    assert win._last_build.metrics.volume_mm3 == pytest.approx(8000 - gone, rel=1e-6)
    again = PartDocument.from_dict(win.document.to_dict())
    assert again.rebuild().metrics.volume_mm3 == pytest.approx(8000 - gone, rel=1e-6)


def test_a_slanted_rim_for_a_us_screw_is_82_degrees(win):
    say(win, "a countersunk hole for a #8 screw in the middle, 8 mm deep")
    f, p = win.feature_session.feature, hole_preset("#8", "normal")
    assert (f.hole_type, f.csk_diameter.mm, f.csk_angle.degrees, f.depth.mm) == (HoleType.COUNTERSINK, p.csk_diameter_mm, 82, 8)
    assert f.extent == ExtrudeExtent.BLIND


def test_a_recess_with_typed_sizes(win):
    say(win, "a counterbored 4 mm hole in the middle, 8 mm deep")
    assert list(win.helper_card.boxes) == ["rim_width", "rim_depth"]
    type_in(win, "rim_width", "3", enter=False)
    type_in(win, "rim_depth", "2")
    assert "wider than the hole" in said(win) and win.sketch_state == "idle"
    type_in(win, "rim_width", "7")
    f = win.feature_session.feature
    assert (f.hole_type, f.diameter.mm, f.cbore_diameter.mm, f.cbore_depth.mm, f.depth.mm, f.size) == (HoleType.COUNTERBORE, 4, 7, 2, 8, "")
    assert win.feature_panel.btn_ok.isEnabled()


# -- the card ---------------------------------------------------------------------------------------------------------------------------


def test_the_card_asks_for_everything_that_is_missing(win):
    say(win, "a hole in the middle")
    assert '"middle" = in the middle' in said(win) and list(win.helper_card.boxes) == ["size", "depth"]
    type_in(win, "size", "wide")
    assert "Type one size" in said(win) and win.helper_card.boxes["size"].text() == "wide"
    type_in(win, "size", "6", enter=False)
    win.helper_card.buttons["depth"][0].click()  # all the way through; the size in the other box is kept
    assert win.sketch_state == "feature" and centers(win) == [(20, 10, 10)] and win.feature_session.feature.diameter.mm == 6


def test_what_was_typed_stays_when_the_side_is_clicked(win):
    say(win, "a hole in the middle")
    type_in(win, "size", "6", enter=False)
    click_face(win, x=40)
    assert win._helper_order.size == 6 and list(win.helper_card.boxes) == ["depth"] and "the middle of" in said(win)
    type_in(win, "depth", "3 mm")
    assert centers(win) == [(40, 10, 5)] and win.feature_session.feature.depth.mm == 3


def test_a_hole_where_it_is_clicked(win):
    say(win, "a 4 mm hole here 3 mm deep")
    assert win.viewport._selection_mode == "face"
    click_face(win, (12.0, 7.0, 10.0), z=10)
    assert centers(win) == [(12, 7, 10)] and win.feature_session.feature.depth.mm == 3
    assert win._helper_saved_pick is None


def test_the_point_is_right_while_the_part_lies_on_the_printer_bed(win):
    win.document.lay_flat = None
    assert win.start_lay_flat()
    click_face(win, x=0)
    assert win.on_bed
    say(win, "a 4 mm hole here 3 mm deep")
    click_face(win, win._placement.point((12.0, 7.0, 10.0)), z=10)
    assert centers(win) == [(12, 7, 10)]


def test_a_screw_and_an_inch_part(win):
    click_face(win, z=10)
    say(win, "an M3 hole in the middle, through")
    assert win.feature_session.preset_state() == ("M3", "normal")
    win.cancel_solid_feature()
    win._cmb_units.setCurrentIndex(win._cmb_units.findData(Unit.INCH.value))
    click_face(win, z=10)
    say(win, 'a 1/4" hole in the middle, through')
    assert win.helper_engine.asked[-1][1] == "in" and win.feature_session.feature.diameter.mm == pytest.approx(INCH / 4)
    win.commit_solid_feature()
    assert win.doc_history.undo_label == 'Helper: 1 hole, 1/4"'


def test_it_never_takes_over_a_sketch_that_lies_around(win):
    from cad_core.modeling.features import SketchFeature
    from cad_core.modeling.planes import SketchPlane
    from cad_core.sketch.solver import Sketch

    sk = Sketch(id="sk_9", name="Loose")
    sk.add_circle(sk.add_point(30, 10), 3.0)
    win.document.add_feature(SketchFeature("sk_9", "Loose", SketchPlane.XY(10.0), sk))
    win.rebuild_document()
    click_face(win, z=10)
    say(win, CORNERS)
    assert len(centers(win)) == 4 and win.feature_session.feature.sketch_id != "sk_9"


@pytest.mark.parametrize("sentence, words", [("hollow it out", "Use Shell"), ("a grid of 5 mm holes", "only make one row")])
def test_what_it_cannot_do_it_says(win, sentence, words):
    say(win, sentence)
    assert words in said(win) and words in win._status_label.text() and not win.helper_card.btn_go.isVisible()
    click_face(win, z=10)
    assert win.sketch_state == "idle" and words in said(win)
    win.helper_card.btn_close.click()
    assert not win.helper_dock.isVisible()


def test_what_was_typed_is_never_read_as_markup(win, monkeypatch):
    sentence = "<b>round</b> the edges"
    monkeypatch.setitem(FORMS, sentence, form(action="round_edges"))
    say(win, sentence)
    assert sentence in said(win)


@pytest.mark.parametrize("sentence", ["a hole in the middle", "round the edges", "hollow it out"])
def test_escape_closes_the_card_wherever_the_focus_is(win, sentence):
    for widget in (win.viewport, win.helper_line.edit, None):
        say(win, sentence)
        assert win.helper_dock.isVisible()
        (widget or next(iter(win.helper_card.boxes.values()), win.helper_card.btn_close)).setFocus()
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Escape)
        assert not win.helper_dock.isVisible() and win.sketch_state == "idle" and not win.act_sketch_escape.isEnabled()


def test_the_line_under_the_view_and_the_height_of_the_card(win):
    say(win, "a 4 mm hole here 3 mm deep")
    assert "Click on the part" in win.command_line.text
    win.cancel_helper()
    assert "Helper" not in win.command_line.text
    say(win, "a hole in the middle")
    pump(lambda: win.helper_dock.height() > 300)
    win.cancel_helper()
    say(win, "hollow it out")
    pump(lambda: win.helper_dock.height() < 200)


def test_the_line_is_always_there_but_for_a_sketch_in_a_low_window(win):
    for height, there in ((800, True), (540, False)):
        win.resize(1200, height)
        QApplication.processEvents()
        assert win.helper_bar.isVisible()
        win.start_sketch_on_plane("XY")
        assert win.helper_bar.isVisible() is there
        win.resize(1200, 800)
        QApplication.processEvents()
        assert win.helper_bar.isVisible()
        win.cancel_sketch(confirm=False)
        assert win.helper_bar.isVisible()


def test_a_size_that_is_no_screw_is_shown_as_such(win):
    say(win, CORNERS)
    assert win.feature_panel.cmb_size.currentText() == "(custom)" and "M3" not in win._hole_custom_note(win.feature_session)
    win.commit_solid_feature()
    assert holes(win)[0].size == "" and PartDocument.from_dict(win.document.to_dict()).rebuild().metrics.is_valid


def test_the_panel_says_which_words_became_which_size(win):
    say(win, CORNERS)
    note = win._panel_note(win.feature_session)
    assert '"5 mm": width of the hole, 5 mm' in note and '"5 mm from edges": distance from the edges, 5 mm' in note and '"all way through": all the way through' in note


def test_a_side_that_is_no_longer_lit_does_not_count(win):
    click_face(win, x=40)
    win.viewport.clear_selection()
    say(win, CORNERS)
    assert {z for _x, _y, z in centers(win)} == {10}


def test_a_hidden_part_gets_no_holes(win):
    say(win, "a hole in the middle")
    (body,) = win.displayed_body_names()
    win.set_body_visible(body, False)
    assert not win.helper_dock.isVisible() and not win.ask_helper(CORNERS) and "hidden" in win._status_label.text()
    win.set_body_visible(body, True)
    say(win, CORNERS)
    assert win.sketch_state == "feature"


def test_no_material_in_the_middle_and_another_place_is_clicked(win, monkeypatch):
    monkeypatch.setitem(FORMS, "a 5 mm hole in the middle, through", form(size="5 mm", depth="through", place="middle"))
    win.load_document(plate(holes=((20.0, 10.0),)))
    say(win, "a 5 mm hole in the middle, through")
    assert "no material" in said(win)
    click_face(win, (8.0, 8.0, 10.0), z=10)
    assert centers(win) == [(8, 8, 10)]


def test_what_is_typed_while_the_panel_is_open_stays(win):
    say(win, CORNERS)
    win.helper_line.edit.setText("round the edges")
    win.commit_solid_feature()
    assert win.helper_line.edit.text() == "round the edges"


# -- in the middle of something ---------------------------------------------------------------------------------------------------------


def test_cancel_while_it_thinks(win):
    win.helper_engine.gate = threading.Event()
    win.helper_line.edit.setText(CORNERS)
    win.helper_line.button.click()
    assert win.helper_line.busy and win.helper_line.button.text() == "Cancel" and not win.ask_helper(CORNERS)
    win.helper_line.button.click()
    assert not win.helper_line.busy and win.helper_engine.stops == 1 and "cancelled" in win._status_label.text()
    QApplication.processEvents()
    assert win._helper_order is None and win.sketch_state == "idle" and win.helper_line.edit.text() == CORNERS


@pytest.mark.parametrize("change", ["part", "tool", "unit"])
def test_an_answer_for_a_part_that_has_changed_is_dropped(win, change):
    win.helper_engine.gate = threading.Event()
    click_face(win, z=10)
    win.ask_helper(CORNERS)
    if change == "part":
        win.load_document(plate())
    elif change == "tool":
        win.start_solid_feature("hole")
    else:
        win._cmb_units.setCurrentIndex(win._cmb_units.findData(Unit.INCH.value))
    session = win.feature_session
    win.helper_engine.gate.set()
    pump(lambda: win._helper_worker is None)
    assert win._helper_order is None and win.feature_session is session and "dropped" in win._status_label.text()


def test_the_card_closes_when_the_part_changes_or_a_tool_opens(win):
    for change in (win.rebuild_document, win.start_sketch_on_face, lambda: win.load_document(plate())):
        say(win, "add a 5 mm hole in each corner")
        assert win.helper_dock.isVisible()
        change()
        assert not win.helper_dock.isVisible() and win._helper_order is None and win._helper_saved_pick is None
        if win.sketch_state != "idle":
            win.sketch_escape()
    assert win.sketch_state == "idle"


def test_a_face_of_the_part_before_is_not_used(win):
    click_face(win, x=0)
    win.load_document(plate(holes=()))
    say(win, CORNERS)
    assert {z for _x, _y, z in centers(win)} == {10}


def test_it_waits_while_something_is_open(win):
    win.start_solid_feature("hole")
    session = win.feature_session
    assert not win.ask_helper(CORNERS) and "finish or cancel" in win._status_label.text() and win.feature_session is session
    assert not win.helper_engine.asked


def test_an_empty_part_and_an_empty_line(win):
    assert not win.ask_helper("  ") and "for example" in win._status_label.text()
    win.load_document(PartDocument(name="Empty"))
    assert not win.ask_helper(CORNERS) and "no part" in win._status_label.text() and not win.helper_engine.asked


def test_an_error_leaves_the_program_as_it_was(win, monkeypatch):
    win.helper_engine.error = HelperNotReady("A drawing is being read. Try again when it is done.")
    say(win, CORNERS)
    assert "drawing is being read" in win._status_label.text() and not win.helper_line.busy
    win.helper_engine.error = RuntimeError("boom")
    say(win, CORNERS)
    assert "error came up" in win._status_label.text() and win.sketch_state == "idle"
    win.helper_engine.error = None
    monkeypatch.setattr(helper_mode, "find", lambda *a, **k: 1 / 0)
    say(win, CORNERS)
    assert win._helper_order is None and "Use Hole" in win._status_label.text()


def test_closing_the_program_while_it_thinks(win):
    win.helper_engine.gate = threading.Event()
    win.ask_helper(CORNERS)
    win.close()
    assert win.helper_engine.stops and win._helper_worker is None


def test_an_edge_that_is_clicked_is_no_side(win):
    click_face(win, x=0)
    win._on_entity_selected(SelectionInfo("edge", edge_at(win._last_build.shape, 20, 0, 10)))
    say(win, CORNERS)
    assert {z for _x, _y, z in centers(win)} == {10}


# -- the switch -------------------------------------------------------------------------------------------------------------------------


def test_off_until_the_warning_is_accepted(win):
    asked = []
    QSettings().clear()
    LocalAiSettingsManager(QtSettingsAdapter(win.settings)).enable_local_ai(warning_acknowledged=True)  # the AI for drawings
    win.helper_confirm = lambda title, text: asked.append((title, text)) or False
    say(win, CORNERS)
    assert len(asked) == 1 and "never leave it" in asked[0][1] and not win.helper_engine.asked and not win.helper_switch.on
    win.helper_confirm = lambda title, text: asked.append((title, text)) or True
    say(win, CORNERS)
    win.cancel_solid_feature()
    say(win, CORNERS)
    assert len(asked) == 2 and len(win.helper_engine.asked) == 2 and win.helper_switch.on


def test_without_the_model_the_download_window_is_only_offered(win, monkeypatch):
    opened, asked = [], []
    monkeypatch.setattr(helper_mode, "LocalAiSettingsDialog", lambda parent: type("D", (), {"exec": lambda self: opened.append(1)})())
    win.helper_engine.downloaded = False
    win.helper_confirm = lambda title, text: asked.append(title) or False
    say(win, CORNERS)
    assert asked == ["Get the AI model?"] and not opened and win._helper_order is None
    win.helper_confirm = lambda *_a: True
    say(win, CORNERS)
    assert opened == [1] and win._helper_order is None and win.sketch_state == "idle"


def test_the_switch_in_the_settings(win):
    win.show_settings()
    dialog = win.settings_dialog
    assert dialog.chk_helper.isChecked()
    say(win, "add a 5 mm hole in each corner")
    dialog.chk_helper.setChecked(False)
    assert not win.helper_switch.on and win.helper_engine.stops and not win.helper_dock.isVisible()
    dialog.confirm = lambda: pytest.fail("the warning was read before")
    dialog.chk_helper.setChecked(True)
    assert win.helper_switch.on
    QSettings().clear()
    dialog.confirm = lambda: False
    dialog.chk_helper.setChecked(False)
    dialog.chk_helper.setChecked(True)
    assert not dialog.chk_helper.isChecked() and not HelperSwitch(QtSettingsAdapter(win.settings)).on
