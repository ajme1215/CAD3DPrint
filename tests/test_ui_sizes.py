"""The Sizes panel in the window (made-up sizes)."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QDoubleSpinBox, QInputDialog, QLabel

from cad_core.modeling.document import PartDocument
from cad_core.modeling.operations import analyze_shape
from cad_core.modeling.sizes import get_size, list_sizes, name_size, type_name_value
from cad_core.modeling.sizes import type_size as type_size_text
from cad_core.units import DocumentUnits, Length, Unit
from sketch_ingest.solid_builder import build_solid_part
from sketch_ingest.solid_parts import FROM_END, THROUGH
from test_sizes import ref_of
from test_solid_builder import bracket, cylinder
from test_ui_solids import _window
from ui_desktop.sizes_panel import COL_FORMULA, COL_SIZE, COL_VALUE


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


@pytest.mark.parametrize("text, words", [("abc", "no size with the name abc"), ("", "type a size"), ("2 ft", "use mm, cm or in"), ("0", "more than 0"), ("-3", "more than 0"), ("90", "would not work")])
def test_a_wrong_size_is_refused_with_the_reason(win, text, words):
    ref = ref_of(win.document, "hole_1", "Diameter")
    before, depth, old = win.document.to_dict(), win.doc_history.undo_depth, shown(win, ref)
    type_size(win, ref, text)
    assert win.document.to_dict() == before and win.doc_history.undo_depth == depth
    assert shown(win, ref) == old
    assert words in win.sizes_panel.lbl_message.text().replace("Type", "type") and "Not changed" in win.sizes_panel.lbl_message.text()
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
    assert not [r for r in win.sizes_panel._rows if getattr(r.key, "feature_id", "") == "hole_1"]
    win.undo()
    assert [r for r in win.sizes_panel._rows if getattr(r.key, "feature_id", "") == "hole_1"]
    win._new_empty_document()
    assert win.sizes_panel.table.rowCount() == 0 and "no sizes yet" in win.sizes_panel.lbl_hint.text()


def test_the_panel_has_a_place_in_the_view_menu_and_comes_back(win):
    assert "Sizes" in win.panel_actions
    win.show()
    win.sizes_dock.hide()
    win.reset_layout()
    assert win.sizes_dock.isHidden()  # it opens when it is asked for, in one place with the Inspector
    win.panel_actions["Sizes"].trigger()
    win.panel_actions["Inspector"].trigger()
    assert not win.sizes_dock.isHidden() and win.sizes_dock in win.tabifiedDockWidgets(win.inspector_dock)


# ---- Names and formulas ---------------------------------------------------------------------------------------


@pytest.fixture
def named(win):
    """The bushing with ``wall`` = its hole and a length of ``wall * 2 + 1``, as two undo steps."""
    hole, length = ref_of(win.document, "hole_1", "Diameter"), ref_of(win.document, "ext_base", "Distance")
    assert name_size(win.document, hole, "wall").ok
    win._commit_document("Name Size")
    assert type_size_text(win.document, length, "wall * 2 + 1", "mm").ok
    win.rebuild_document()
    win._commit_document("Change Size")
    return win, hole, length


def sizes_of(win, *refs):
    return [get_size(win.document, r) for r in refs]


def test_undo_takes_back_names_and_links_one_step_at_a_time(named):
    win, hole, length = named
    win.undo()
    assert list(win.document.size_links.links) == [hole]
    win.undo()
    assert not win.document.size_links and get_size(win.document, length) != 25.0
    win.redo()
    win.redo()
    assert win.document.size_links.links.keys() == {hole, length} and sizes_of(win, hole, length) == [12.0, 25.0]


def test_a_number_typed_in_the_inspector_wins_and_undo_brings_the_link_back(named):
    win, _hole, length = named
    win.inspector.set_feature(win.document, win.document.get_feature("ext_base"))
    spin = next(s for s in win.inspector.findChildren(QDoubleSpinBox) if s.value() == 25.0 and s is not win.inspector._edge_op_spin)
    spin.setValue(31.0)
    win.inspector._on_apply_clicked()
    assert get_size(win.document, length) == 31.0 and length not in win.document.size_links.links
    assert "It was wall * 2 + 1 mm" in win.sizes_panel.lbl_message.text() and "has a plain number now" in win._status_label.text()
    win.undo()
    assert get_size(win.document, length) == 25.0 and length in win.document.size_links.links


def test_a_number_typed_in_a_feature_panel_wins_and_is_shown_in_the_preview(named):
    win, _hole, length = named
    assert win.edit_solid_feature("ext_base")
    win.feature_panel.spin_distance.setValue(33.0)
    win.update_feature_preview()
    assert analyze_shape(win.last_feature_preview.shape).bbox_max_mm[2] == pytest.approx(33.0, abs=0.05)  # a box around a curved shape is a little loose
    assert length in win.document.size_links.links  # nothing is decided before OK
    assert win.commit_solid_feature()
    assert get_size(win.document, length) == 33.0 and length not in win.document.size_links.links
    assert "has a plain number now" in win._status_label.text()


def test_a_feature_panel_that_changes_something_else_keeps_the_link(named):
    win, _hole, length = named
    win.document.units.display_unit = Unit.INCH
    assert win.edit_solid_feature("ext_base")
    win.feature_session.set_fields(direction="reverse", distance=25.0 + 1e-10)
    assert win.commit_solid_feature()
    assert get_size(win.document, length) == 25.0 and length in win.document.size_links.links


def test_a_dimension_typed_in_a_sketch_wins_and_one_only_looked_at_keeps_its_link(win):
    win.document.units.display_unit = Unit.INCH
    ref = ref_of(win.document, "sk_base", "outer_diameter")
    assert name_size(win.document, ref, "across").ok
    assert type_name_value(win.document, "across", "4 / 3", "in").ok
    win.rebuild_document()
    win._commit_document("Name Size")
    exact, cid = get_size(win.document, ref), ref.key.removeprefix("dim:")
    assert win.edit_sketch("sk_base") and win.edit_dimension_inline(cid)
    win._on_inline_accepted(win.inline_editor.text())
    win.set_sketch_dimension_value(cid, 40.0)
    win.sketch_session.undo()
    win.finish_sketch()
    assert get_size(win.document, ref) == exact and ref in win.document.size_links.links
    assert win.edit_sketch("sk_base")
    win.set_sketch_dimension_value(cid, 41.0)
    win.finish_sketch()
    assert get_size(win.document, ref) == 41.0 and ref not in win.document.size_links.links


def test_an_edit_in_a_sketch_that_is_rolled_back_keeps_the_link(win):
    ref = ref_of(win.document, "sk_base", "outer_diameter")
    assert name_size(win.document, ref, "across").ok
    win._commit_document("Name Size")
    assert win.edit_sketch("sk_base")
    win.set_sketch_dimension_value(ref.key.removeprefix("dim:"), -5.0)
    win.finish_sketch()
    assert ref in win.document.size_links.links


def test_a_new_feature_with_the_id_of_a_deleted_one_has_no_link(named):
    win, hole, length = named
    win._on_feature_deleted("hole_1")
    assert hole not in win.document.size_links.links and length in win.document.size_links.links
    win.undo()
    assert hole in win.document.size_links.links


def test_a_new_part_from_a_sketch_has_no_old_links_and_undo_brings_them_back(named):
    win, hole, length = named
    win.accept_imported_document(build_solid_part(cylinder(THROUGH, hole_diameter=12.0)))
    assert not win.document.size_links
    win.undo()
    assert win.document.size_links.links.keys() == {hole, length}


def test_a_file_that_does_not_fit_its_formulas_is_said_after_opening(named):
    win, _hole, length = named
    data = win.document.to_dict()
    next(f for f in data["features"] if f["id"] == "ext_base")["distance"] = {"mm": 30.0}
    win.load_document(PartDocument.from_dict(data))
    assert get_size(win.document, length) == 30.0
    assert "the file has another size" in win.sizes_panel.lbl_message.text() and "Sizes panel" in win._status_label.text()
    assert win.doc_history.undo_depth == 0


# ---- Names and formulas in the panel ----------------------------------------------------------------------------


def cell(win, key, col):
    return win.sizes_panel.table.item(win.sizes_panel.row_of(key), col)


def select(win, key):
    win.sizes_panel.table.setCurrentCell(win.sizes_panel.row_of(key), COL_VALUE)


def test_naming_a_size_and_using_the_name_in_the_panel(win, monkeypatch):
    hole, length = ref_of(win.document, "hole_1", "Diameter"), ref_of(win.document, "ext_base", "Distance")
    panel = win.sizes_panel
    assert not panel.btn_name.isEnabled()
    select(win, hole)
    monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: ("wall", True))
    depth = win.doc_history.undo_depth
    panel.btn_name.click()
    assert panel._rows[0].key == "wall" and cell(win, hole, COL_FORMULA).text() == "wall"
    cell(win, length, COL_FORMULA).setText("wall*2+1")
    assert cell(win, length, COL_FORMULA).text() == "wall * 2 + 1 mm" and shown(win, length) == "25 mm"
    cell(win, "wall", COL_VALUE).setText("10")
    assert sizes_of(win, hole, length) == [10.0, 21.0] and shown(win, length) == "21 mm"
    assert win._last_build.metrics.bbox_max_mm[2] == pytest.approx(21.0)
    assert win.doc_history.undo_depth == depth + 3
    win.undo()
    assert sizes_of(win, hole, length) == [12.0, 25.0] and cell(win, "wall", COL_VALUE).text() == "12 mm"


def test_renaming_in_place_and_deleting(named):
    win, hole, length = named
    cell(win, "wall", COL_SIZE).setText("bore")
    assert cell(win, length, COL_FORMULA).text() == "bore * 2 + 1 mm"
    cell(win, "bore", COL_SIZE).setText("in")
    assert "is a unit" in win.sizes_panel.lbl_message.text() and cell(win, "bore", COL_SIZE).text() == "bore"
    select(win, "bore")
    assert not win.sizes_panel.btn_delete.isHidden() and win.sizes_panel.btn_name.isHidden()
    win.sizes_panel.btn_delete.click()
    assert "still used by" in win.sizes_panel.lbl_message.text() and "bore" in win.document.size_links.names
    for ref in (hole, length):
        select(win, ref)
        win.sizes_panel.btn_plain.click()
    select(win, "bore")
    win.sizes_panel.btn_delete.click()
    assert not win.document.size_links and sizes_of(win, hole, length) == [12.0, 25.0]


def test_a_link_that_ended_is_shown_and_can_come_back(named):
    win, _hole, length = named
    win.document.get_feature("ext_base").distance = Length.from_mm(31.0)
    win._on_inspector_modified()
    assert cell(win, length, COL_FORMULA).text() == "was wall * 2 + 1 mm"
    select(win, length)
    assert not win.sizes_panel.btn_again.isHidden() and win.sizes_panel.btn_plain.isHidden()
    win.sizes_panel.btn_again.click()
    assert get_size(win.document, length) == 25.0 and cell(win, length, COL_FORMULA).text() == "wall * 2 + 1 mm"
    win.undo()
    cell(win, length, COL_FORMULA).setText("was wall * 3")  # typed over what is shown
    assert get_size(win.document, length) == 36.0


def test_an_emptied_formula_keeps_the_number(named):
    win, _hole, length = named
    cell(win, length, COL_FORMULA).setText("")
    assert get_size(win.document, length) == 25.0 and length not in win.document.size_links.links
    before = win.document.to_dict()
    cell(win, length, COL_FORMULA).setText(" ")
    assert win.document.to_dict() == before


def test_names_that_lead_back_to_themselves_are_refused_in_the_panel(named):
    win, _hole, length = named
    assert win.name_size(length, "total")
    before = win.document.to_dict()
    cell(win, "wall", COL_FORMULA).setText("total / 2")
    text = win.sizes_panel.lbl_message.text()
    assert "wall uses total" in text and "total uses wall" in text and win.document.to_dict() == before
    assert cell(win, "wall", COL_FORMULA).text() == ""


def test_a_mixed_number_with_a_dash_is_a_size_here_too(win):
    length = ref_of(win.document, "ext_base", "Distance")
    cell(win, length, COL_VALUE).setText("1-1/2 in")
    assert get_size(win.document, length) == pytest.approx(38.1)


def test_switching_units_changes_the_numbers_shown_and_no_size(named):
    win, hole, length = named
    before = win.document.to_dict()["features"]
    win._cmb_units.setCurrentIndex(win._cmb_units.findData("in"))
    assert cell(win, hole, COL_VALUE).text().endswith('"') and cell(win, length, COL_FORMULA).text() == "wall * 2 + 1 mm"
    assert win.document.to_dict()["features"] == before
    cell(win, "wall", COL_VALUE).setText("1/2")
    assert get_size(win.document, hole) == pytest.approx(12.7) and get_size(win.document, length) == pytest.approx(26.4)


def test_naming_is_locked_while_something_is_open(named):
    win, _hole, length = named
    assert win.edit_solid_feature("ext_base")
    before = win.document.to_dict()
    assert not win.name_size(length, "total") and not win.change_size("wall", "9")
    assert win.document.to_dict() == before
    win.cancel_solid_feature()


# ---- Formulas shown where a size is edited ------------------------------------------------------------------------


def label_texts(widget) -> str:
    return "\n".join(w.text() for w in widget.findChildren(QLabel))


def test_the_inspector_and_the_panels_show_what_a_size_follows(named):
    win, hole, _length = named
    win.inspector.set_feature(win.document, win.document.get_feature("ext_base"))
    assert "Distance = wall * 2 + 1 mm" in label_texts(win.inspector)
    win.inspector.set_feature(win.document, win.document.get_feature("sk_base"))
    assert "wall" not in label_texts(win.inspector)
    for fid, text in (("ext_base", "Distance = wall * 2 + 1 mm"), (hole.feature_id, "Diameter = wall")):
        assert win.edit_solid_feature(fid)
        assert text in win.feature_panel.note_label.text() and "ends the formula" in win.feature_panel.note_label.text()
        win.cancel_solid_feature()


def test_the_table_of_a_sketch_shows_what_a_dimension_follows(named):
    win, *_ = named
    ref = ref_of(win.document, "sk_base", "outer_diameter")
    assert win.change_size(ref, "wall * 3") and win.edit_sketch("sk_base")
    names = [win.sketch_panel.table.item(r, 0).text() for r in range(win.sketch_panel.table.rowCount())]
    assert "outer_diameter = wall * 3" in names
    win.cancel_sketch(confirm=False)


def test_a_wall_of_a_shell_follows_and_a_number_typed_in_its_panel_wins(win):
    from test_tools_ui import click, face_at

    win._on_feature_deleted("hole_1")
    win.tool_actions["shell"].trigger()
    click(win, "face", face_at(win.tool_session.pick_shape(), z=win._last_build.metrics.bbox_max_mm[2]))
    win.tool_panel.spins["thickness"].setValue(2.0)
    shell = win.commit_tool()
    ref = ref_of(win.document, shell, "Wall thickness")
    assert win.name_size(ref, "wall") and win.change_size("wall", "2.5") and get_size(win.document, ref) == 2.5
    assert win.edit_tool(shell) and "Wall thickness = wall" in label_texts(win.tool_panel)
    win.tool_panel.spins["thickness"].setValue(3.0)
    assert win.commit_tool() == shell
    assert get_size(win.document, ref) == 3.0 and ref not in win.document.size_links.links
    assert "has a plain number now" in win.sizes_panel.lbl_message.text()


def test_holes_of_one_leg_from_both_ends_keep_one_diameter():
    part = bracket(0.0, [(20.0, 15.0), (40.0, 15.0)])
    part.choices["lying_2_measured"] = FROM_END
    part.sizes["lying_2_from_end"] = 50.0 - part.sizes.pop("lying_2_from_corner")
    win = _window(build_solid_part(part))
    assert list(win.document.size_links.names) == ["lying_hole"]
    assert win.change_size("lying_hole", "7")
    assert {win.document.get_feature(f).diameter.mm for f in ("hole_lying", "hole_lying_end")} == {7.0}
    assert not build_solid_part(bracket(0.0, [(20.0, 15.0), (40.0, 15.0)])).size_links
    win.close()
