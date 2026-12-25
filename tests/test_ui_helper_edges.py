"""The AI helper rounds and slants edges in the window (offscreen): card, clicks, and the Fillet and Chamfer panels filled in. The model is replaced."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cad_core.modeling.features import ChamferFeature, FilletFeature
from tests import test_ui_helper
from tests.test_helper_order import form
from tests.test_tools_core import edge_at, face_at, plate
from tests.test_ui_helper import FORMS, click_face, pump, said, say, type_in, win  # noqa: F401 (win is the fixture)
from ui_desktop.viewport import SelectionInfo

ROUND, SLANT = form(action="round_edges"), form(action="bevel_edges")


@pytest.fixture(autouse=True)
def _forms(monkeypatch):
    for text in ("round all edges 2 mm", "round the top edges 2 mm", "round the edges", "round this edge 2 mm", "round the edges of this side 2 mm", "round all edges 40 mm", "round the corners 3 mm"):
        monkeypatch.setitem(FORMS, text, ROUND)
    monkeypatch.setitem(FORMS, "chamfer the bottom edges 1 mm", SLANT)


def edges_of(win, kind=FilletFeature):  # noqa: F811
    return [f for f in win.document.features if isinstance(f, kind)]


def click_edge(win, *mid):  # noqa: F811
    win._on_entity_selected(SelectionInfo("edge", edge_at(win._last_build.shape, *mid)))


def volume(win):  # noqa: F811
    return win._last_build.metrics.volume_mm3


@pytest.mark.parametrize("sentence, kind, n, mm", [("round all edges 2 mm", FilletFeature, 12, 2), ("round the top edges 2 mm", FilletFeature, 4, 2), ("chamfer the bottom edges 1 mm", ChamferFeature, 4, 1)])
def test_a_clear_sentence_opens_the_panel_with_a_preview_and_ok_is_one_undo_step(win, sentence, kind, n, mm):  # noqa: F811
    before, steps = volume(win), len(win.document.features)
    say(win, sentence)
    session = win.feature_session
    assert win.sketch_state == "feature" and session.kind == ("fillet" if kind is FilletFeature else "chamfer") and session.edge_count() == n
    assert win.last_feature_preview.ok and win.feature_panel.btn_ok.isEnabled()
    assert len(win.document.features) == steps and volume(win) == before  # nothing is done yet
    assert f'"{sentence}"' in win._panel_note(session) and f"{mm} mm" in win._panel_note(session)
    win.commit_solid_feature()
    (made,) = edges_of(win, kind)
    assert (made.radius if kind is FilletFeature else made.distance).mm == mm and volume(win) < before
    assert win.helper_line.edit.text() == "" and f"Helper: {n} edges" in win._status_label.text()
    win.undo()
    assert not edges_of(win, kind) and volume(win) == pytest.approx(before)


def test_an_enter_that_comes_too_soon_does_not_press_ok(win):  # noqa: F811
    say(win, "round all edges 2 mm")
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Return)
    assert win.sketch_state == "feature" and not edges_of(win)


def test_what_is_missing_is_asked_on_the_card(win):  # noqa: F811
    say(win, "round the edges")
    assert win.sketch_state == "idle" and "What radius" in said(win) and "Which edges" in said(win)
    win.helper_card.boxes["size"].setText("2 mm")
    win.helper_card.buttons["which"][0].click()  # the size that was typed counts too
    assert win.sketch_state == "feature" and win.feature_session.edge_count() == 12 and win.feature_session.feature.radius.mm == 2


def test_a_bad_size_says_why(win):  # noqa: F811
    say(win, "round the edges")
    type_in(win, "size", "a lot")
    assert "Type one size" in said(win) and win.sketch_state == "idle"


def test_the_edge_that_is_clicked(win):  # noqa: F811
    say(win, "round this edge 2 mm")
    assert "Click the edge" in said(win) and "Click the edge" in win.command_line.text and win.viewport._selection_mode == "edge"
    click_edge(win, 20, 0, 10)
    assert win.sketch_state == "feature" and win.feature_session.edge_count() == 1
    win.cancel_solid_feature()
    assert win.viewport._selection_mode != "edge" and not edges_of(win)


def test_the_edge_that_is_lit_already(win):  # noqa: F811
    click_edge(win, 20, 0, 10)
    say(win, "round this edge 2 mm")
    assert win.sketch_state == "feature" and win.feature_session.edge_count() == 1
    win.cancel_solid_feature()
    click_edge(win, 20, 0, 10)
    win.viewport.clear_selection()
    say(win, "round this edge 2 mm")
    assert win.sketch_state == "idle" and "Click the edge" in said(win)


def test_the_side_that_is_clicked(win):  # noqa: F811
    say(win, "round the edges of this side 2 mm")
    assert win.viewport._selection_mode == "face"
    click_face(win, x=40)
    assert win.sketch_state == "feature" and win.feature_session.edge_count() == 4


def test_a_side_that_was_clicked_before_does_not_change_what_was_typed(win):  # noqa: F811
    click_face(win, x=40)
    say(win, "round all edges 2 mm")
    assert win.feature_session.edge_count() == 12


def test_holes_are_asked_about(win):  # noqa: F811
    win.load_document(plate())
    say(win, "round the top edges 2 mm")
    assert "holes" in said(win) and win.sketch_state == "idle"
    win.helper_card.buttons["inner"][0].click()
    assert win.sketch_state == "feature" and win.feature_session.edge_count() == 4


def test_the_edges_themselves_are_lit_not_the_side(win, monkeypatch):  # noqa: F811
    lit = []
    monkeypatch.setattr(win.viewport, "set_lit_marks", lambda areas, points, lines=(): lit.append((areas, points, lines)))
    win.load_document(plate())
    lit.clear()
    say(win, "chamfer the bottom edges 1 mm")
    areas, points, lines = lit[-1]
    assert len(areas) == len(points) == 0 and {z for line in lines for z in line[:, 2]} == {0}
    length = sum(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() for line in lines)
    assert length == pytest.approx(2 * (40 + 20) + 2 * np.pi * 4, rel=0.02)  # around the plate and around both holes


def test_a_size_that_does_not_fit_is_said_in_the_panel(win):  # noqa: F811
    say(win, "round all edges 40 mm")
    assert win.sketch_state == "feature" and not win.last_feature_preview.ok and "smaller" in win.last_feature_preview.message
    assert not win.feature_panel.btn_ok.isEnabled()
    win.commit_solid_feature()
    assert not edges_of(win)


def test_escape_closes_the_card(win):  # noqa: F811
    say(win, "round the corners 3 mm")
    assert win.helper_dock.isVisible()
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Escape)
    assert not win.helper_dock.isVisible() and win.sketch_state == "idle"


def test_the_line_and_the_texts_say_that_it_can(win):  # noqa: F811
    assert "edges" in win.helper_line.edit.toolTip()


def test_the_test_helpers_are_the_same():
    assert test_ui_helper.win is win and face_at and pump
