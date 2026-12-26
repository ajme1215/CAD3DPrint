"""Found by the fresh review of named sizes (made-up sizes)."""

from __future__ import annotations

import json
import random
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cad_core.modeling.document import PartDocument
from cad_core.modeling.features import ExtrudeExtent, HoleType, PlaneFeature
from cad_core.modeling.formulas import FormulaError, check_name, parse_formula, read_formula
from cad_core.modeling.references import FaceRef
from cad_core.modeling.sizes import check_opened, delete_name, get_size, name_size, reconcile, rename_size, type_name_value, type_size
from cad_core.units import Length, Unit
from sketch_ingest.size_text import size_text
from sketch_ingest.solid_builder import build_solid_part
from sketch_ingest.solid_parts import BLIND, THROUGH
from test_size_links import linked
from test_sizes import BOX_HOLE, ref_of
from test_solid_builder import box, cylinder
from test_ui_sizes import cell, named, shown, win  # noqa: F401 (fixtures)
from test_ui_solids import _window
from ui_desktop.sizes_panel import COL_FORMULA, COL_VALUE

# ---- 1. A formula means the same when its stored text is read again ----------------------------------------------


def again(doc: PartDocument) -> PartDocument:
    out = PartDocument.from_dict(json.loads(json.dumps(doc.to_dict())))
    assert check_opened(out) == []
    return out


@pytest.mark.parametrize("text, wall, mm", [
    ("wall * 2 / (4 mm) * 5 mm", 3.0, 7.5), ("wall * (30 mm / 9 / (4 mm))", 12.0, 10.0), ("wall / (1/2 in) * 1 in", 3.0, 6.0),
    ("wall * (9 mm / 4 / (3 mm))", 4.0, 3.0), ("-" * 20 + "wall", 3.0, 3.0), ("+".join(["1"] * 60) + "+wall", 3.0, 63.0),
])
def test_a_formula_means_the_same_after_saving_and_opening(text, wall, mm):
    doc, _hole, length = linked()
    assert type_name_value(doc, "wall", str(wall), "mm").ok and type_size(doc, length, text, "mm").ok
    assert get_size(doc, length) == pytest.approx(mm)
    opened = again(doc)
    assert opened.to_dict() == doc.to_dict() and opened.size_links == doc.size_links
    assert type_name_value(opened, "wall", str(wall * 1.25), "mm").ok and type_name_value(doc, "wall", str(wall * 1.25), "mm").ok
    assert get_size(opened, length) == get_size(doc, length)


def test_a_long_name_does_not_make_a_formula_too_long_to_open():
    doc, _hole, length = linked()
    assert type_size(doc, length, "+".join(["wall"] * 38) + "-" + "wall*37", "mm").ok
    assert rename_size(doc, "wall", "the_diameter_of_the_hole_in_the_middle").ok
    assert again(doc).size_links == doc.size_links


@pytest.mark.parametrize("name", ["a½", "a²", "½", "x¼"])
def test_a_name_a_formula_cannot_use_is_refused(name):
    with pytest.raises(FormulaError):
        check_name(name)
    doc, *_ = linked()
    before = doc.to_dict()
    assert not rename_size(doc, "wall", name).ok and doc.to_dict() == before


def test_random_formulas_with_units_everywhere_read_back_the_same():
    rng, sizes, good = random.Random(11), {"wall": 3.0, "w": 80.0}, 0
    leaves = ["wall", "w", "2", "9", "1 1/2", "3/4 in", "2.5 mm", "4 mm", "3/8", '1/4"', "30 mm"]

    def any_of(depth: int) -> str:
        if depth == 0 or rng.random() < 0.2:
            return rng.choice(leaves)
        text = f"{any_of(depth - 1)} {rng.choice('+-*//')} {any_of(depth - 1)}"
        return rng.choice([text, f"({text})", f"({text})", f"-({text})"])

    for _ in range(20000):
        try:
            formula = parse_formula(any_of(4), "mm")
            value = formula.value_mm(sizes)
        except FormulaError:
            continue
        good += 1
        assert read_formula(formula.text) == formula and read_formula(formula.text).value_mm(sizes) == value, formula.text
    assert good > 1500


def test_undo_keeps_the_formula_itself(named):  # noqa: F811
    window, _hole, length = named
    assert window.change_size(length, "wall * 2 / (4 mm) * 5 mm") and window.change_size("wall", "10") and window.undo()
    assert get_size(window.document, length) == 30.0
    assert length in window.document.size_links.links
    assert window.change_size("wall", "8") and get_size(window.document, length) == 20.0


# ---- 2. Lengths that are switched off -----------------------------------------------------------------------------


def test_a_length_that_is_switched_off_lets_go_of_its_name():
    doc = build_solid_part(box(BLIND, hole_depth=9.0, **BOX_HOLE))
    ref = ref_of(doc, "hole_1", "Depth")
    assert name_size(doc, ref, "deep").ok and type_size(doc, ref, "deep - 2 mm", "mm").ok
    hole = doc.get_feature("hole_1")
    hole.extent = ExtrudeExtent.THROUGH_ALL
    ended = reconcile(doc)
    assert len(ended) == 1 and "not used now" in ended[0] and "deep - 2 mm" in ended[0]
    assert type_name_value(doc, "deep", "1", "mm").ok and hole.depth.mm == 7.0
    assert delete_name(doc, "deep").ok


def test_a_counterbore_that_comes_back_shows_what_it_followed():
    doc, *_ = linked()
    hole = doc.get_feature("hole_1")
    hole.hole_type, hole.cbore_diameter, hole.cbore_depth = HoleType.COUNTERBORE, Length.from_mm(16.0), Length.from_mm(3.0)
    ref = ref_of(doc, "hole_1", "Counterbore diameter")
    assert type_size(doc, ref, "wall + 4", "mm").ok
    hole.hole_type, hole.cbore_diameter, hole.cbore_depth = HoleType.SIMPLE, None, None
    assert "wall + 4 mm" in reconcile(doc)[0]
    assert reconcile(doc) == []
    hole.hole_type, hole.cbore_diameter, hole.cbore_depth = HoleType.COUNTERBORE, Length.from_mm(16.0), Length.from_mm(3.0)
    assert reconcile(doc) == [] and doc.size_links.dropped[ref].text == "wall + 4 mm"


# ---- 3. to 8. What is shown and said ------------------------------------------------------------------------------


@pytest.mark.parametrize("inches, text", [(-1.5, '-1 1/2"'), (-0.5, '-1/2"'), (-2.0, '-2"'), (1.5, '1 1/2"'), (-0.1, '-0.1"')])
def test_negative_inches_are_shown_right(inches, text):
    assert size_text(inches * 25.4, "in") == text


def test_a_plane_on_the_other_side_in_inches():
    doc = build_solid_part(box())
    base = FaceRef.from_dict(doc.rebuild().face_ref(0).to_dict())
    doc.add_feature(PlaneFeature("plane_1", "Plane 1", base, Length.from_mm(-38.1)))
    doc.units.display_unit = Unit.INCH
    window = _window(doc)
    ref = ref_of(doc, "plane_1", "Offset")
    assert shown(window, ref) == '-1 1/2"' and window.change_size(ref, "-1/2") and get_size(doc, ref) == pytest.approx(-12.7)
    window.close()


def test_emptying_the_formula_of_a_name_keeps_the_exact_size(named):  # noqa: F811
    window, _hole, length = named
    assert window.name_size(length, "total") and window.change_size("total", "wall * 47 / 28")
    exact = get_size(window.document, length)
    cell(window, "total", COL_FORMULA).setText("")
    assert get_size(window.document, length) == exact and not window.document.size_links.names["total"].names


def test_typing_a_formula_with_the_keyboard_opens_no_tool(named):  # noqa: F811
    window, _hole, length = named
    window.show()
    window.sizes_dock.raise_()
    window.activateWindow()
    table = window.sizes_panel.table
    table.setFocus()
    table.setCurrentCell(window.sizes_panel.row_of(length), COL_FORMULA)
    QApplication.processEvents()
    QTest.keyClick(table, Qt.Key.Key_H, Qt.KeyboardModifier.NoModifier)
    QApplication.processEvents()
    assert window.sketch_state == "idle"
    editor = QApplication.focusWidget()
    assert editor is not None and editor is not table and editor.text() == "h"
    QTest.keyClick(editor, Qt.Key.Key_Escape)


def test_a_number_typed_while_a_tool_opens_does_not_stay_in_the_table(named):  # noqa: F811
    window, _hole, length = named
    assert window.edit_solid_feature("ext_base")
    cell(window, length, COL_VALUE).setText("44")
    assert shown(window, length) == "25 mm" and "Not changed" in window.sizes_panel.lbl_message.text()
    window.cancel_solid_feature()


def test_a_plain_number_typed_in_the_panel_says_what_it_replaced(named):  # noqa: F811
    window, _hole, length = named
    cell(window, length, COL_VALUE).setText("26")
    assert "It was wall * 2 + 1 mm" in window.sizes_panel.lbl_message.text()
    assert cell(window, length, COL_FORMULA).text() == "was wall * 2 + 1 mm"
    cell(window, length, COL_FORMULA).setText("")
    assert cell(window, length, COL_FORMULA).text() == "" and not window.sizes_panel.lbl_message.text()
    assert get_size(window.document, length) == 26.0


def test_the_cell_that_was_edited_stays_the_current_one(named):  # noqa: F811
    window, _hole, length = named
    window.sizes_panel.table.setCurrentCell(window.sizes_panel.row_of(length), COL_FORMULA)
    cell(window, length, COL_FORMULA).setText("wall * 3")
    assert window.sizes_panel.table.currentColumn() == COL_FORMULA


@pytest.mark.parametrize("text, mm", [("3-inch", 76.2), ("30 mm.", 30.0), ("1-1/2", 1.5), ("2½ in", 63.5)])
def test_sizes_are_read_as_everywhere_else(named, text, mm):  # noqa: F811
    window, _hole, length = named
    assert window.change_size(length, text) and get_size(window.document, length) == pytest.approx(mm)
    assert window.name_size(length, "total") and window.change_size("total", text) and get_size(window.document, length) == pytest.approx(mm)


def test_a_file_with_a_bad_name_gives_the_right_reason():
    doc, _hole, length = linked()
    data = doc.to_dict()
    data["sizes"]["names"] = []
    data["sizes"]["links"].append({"feature": "gone", "size": "distance", "formula": "2 mm", "mm": 2.0})
    opened = PartDocument.from_dict(data)
    notes = check_opened(opened)
    assert get_size(opened, length) == 25.0 and not opened.size_links.links
    assert any("no size with the name wall" in n for n in notes) and not any("another size" in n for n in notes)
    assert any("not in the part" in n for n in notes)


def test_many_names_open_quickly():
    doc, *_ = linked()
    data = doc.to_dict()
    data["sizes"]["names"] += [{"name": f"n{i}", "formula": f"n{i + 1} + 1 mm"} for i in range(1500)] + [{"name": "n1500", "formula": "wall"}]
    data["sizes"]["names"] += [{"name": "x", "formula": "y"}, {"name": "y", "formula": "x"}, {"name": "z", "formula": "x + 1 mm"}]
    opened = PartDocument.from_dict(data)
    start = time.perf_counter()
    notes = check_opened(opened)
    assert time.perf_counter() - start < 2.0
    assert len(notes) == 3 and len(opened.size_links.names) == 1502


def test_a_plain_cylinder_is_not_touched_by_any_of_this():
    doc = build_solid_part(cylinder(THROUGH, hole_diameter=12.0))
    before = doc.to_dict()
    assert reconcile(doc) == [] and check_opened(doc) == [] and doc.to_dict() == before
