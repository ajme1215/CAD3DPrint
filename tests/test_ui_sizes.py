"""The Sizes panel in the window (made-up sizes)."""

from __future__ import annotations

import pytest

from cad_core.modeling.sizes import get_size, list_sizes
from cad_core.units import DocumentUnits, Unit
from sketch_ingest.solid_builder import build_solid_part
from sketch_ingest.solid_parts import THROUGH
from test_sizes import ref_of
from test_solid_builder import bracket, cylinder
from test_ui_solids import _window
from ui_desktop.sizes_panel import COL_VALUE


def type_size(win, ref, text: str) -> None:
    """Like typing in the box: the text of the cell changes."""
    win.sizes_panel.table.item(win.sizes_panel.row_of(ref), COL_VALUE).setText(text)


def shown(win, ref) -> str:
    return win.sizes_panel.table.item(win.sizes_panel.row_of(ref), COL_VALUE).text()


@pytest.fixture
def win():
    window = _window(build_solid_part(cylinder(THROUGH, hole_diameter=12.0)))
    yield window
    window.close()


def test_a_typed_size_changes_the_part_and_is_one_undo_step(win):
    ref = ref_of(win.document, "ext_base", "Distance")
    old, depth = shown(win, ref), win.doc_history.undo_depth
    assert win.sizes_panel.table.rowCount() == len(list_sizes(win.document))
    type_size(win, ref, "33.25")
    assert get_size(win.document, ref) == 33.25 and shown(win, ref) == "33.25 mm"
    assert win._last_build.metrics.bbox_max_mm[2] == pytest.approx(33.25)
    assert win.doc_history.undo_depth == depth + 1 and win.doc_history.undo_label == "Change Size"
    assert win.undo() and shown(win, ref) == old
    assert win.redo() and shown(win, ref) == "33.25 mm"


@pytest.mark.parametrize("text, words", [("abc", "is not a size"), ("", "is not a size"), ("0", "more than 0"), ("-3", "more than 0"), ("90", "would not work")])
def test_a_wrong_size_is_refused_with_the_reason(win, text, words):
    ref = ref_of(win.document, "hole_1", "Diameter")
    before, depth, old = win.document.to_dict(), win.doc_history.undo_depth, shown(win, ref)
    type_size(win, ref, text)
    assert win.document.to_dict() == before and win.doc_history.undo_depth == depth
    assert shown(win, ref) == old
    assert words in win.sizes_panel.lbl_message.text() and "Not changed" in win.sizes_panel.lbl_message.text()
    type_size(win, ref, "11")
    assert not win.sizes_panel.lbl_message.text()


def test_inches_with_fractions_and_an_unchanged_box_keeps_the_exact_size(win):
    win.document.units = DocumentUnits(Unit.INCH)
    win._refresh_sizes()
    ref = ref_of(win.document, "ext_base", "Distance")
    exact = get_size(win.document, ref)
    type_size(win, ref, shown(win, ref) + " ")
    assert get_size(win.document, ref) == exact
    type_size(win, ref, "1 1/2")
    assert get_size(win.document, ref) == pytest.approx(38.1) and shown(win, ref) == '1 1/2"'
    type_size(win, ref, "20 mm")
    assert get_size(win.document, ref) == 20.0


def test_the_panel_is_locked_while_something_is_open(win):
    ref = ref_of(win.document, "ext_base", "Distance")
    assert win.edit_solid_feature("ext_base")
    assert not win.sizes_panel.isEnabled() and not win.change_size(ref, "12")
    win.cancel_solid_feature()
    assert win.edit_sketch("sk_base")
    assert not win.sizes_panel.isEnabled() and not win.change_size(ref, "12")
    win.cancel_sketch(confirm=False)
    assert win.sizes_panel.isEnabled() and win.change_size(ref, "12")


def test_a_hole_that_no_longer_fits_is_said_in_the_panel():
    win = _window(build_solid_part(bracket(0.0, [(40.0, 15.0)])))
    ref = ref_of(win.document, "sk_base", "lying_leg")
    type_size(win, ref, "42")
    assert get_size(win.document, ref) == 42.0
    assert "crosses an edge" in win.sizes_panel.lbl_message.text()
    win.close()


def test_the_list_follows_every_other_change(win):
    win._on_feature_deleted("hole_1")
    assert not [r for r in win.sizes_panel._rows if r.ref.feature_id == "hole_1"]
    win.undo()
    assert [r for r in win.sizes_panel._rows if r.ref.feature_id == "hole_1"]
    win._new_empty_document()
    assert win.sizes_panel.table.rowCount() == 0 and "no sizes yet" in win.sizes_panel.lbl_hint.text()


def test_the_panel_has_a_place_in_the_view_menu_and_comes_back(win):
    assert "Sizes" in win.panel_actions
    win.show()
    win.sizes_dock.hide()
    win.reset_layout()
    assert not win.sizes_dock.isHidden() and win.sizes_dock in win.tabifiedDockWidgets(win.inspector_dock)
