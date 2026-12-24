"""Wrong, stale and missing sizes in the shape form: every case here once built or offered something nobody had said.

Found by a review of the solid parts work (2026-12-23). The model is a double, sheets and sizes are made up.
"""

from __future__ import annotations

import copy
import json

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from sketch_ingest.local_ai.runtime import LocalVlmClient
from sketch_ingest.size_text import typed_size_mm
from sketch_ingest.solid_parts import (
    BENT_BRACKET, BOX, CONE, CYLINDER, OTHER, PYRAMID, RIM_OR_HEAD, SolidPart, SolidReading, prefill, reasons_not_to_build_solid,
)
from sketch_ingest.solid_reader import read_solid
from solid_sheets import draw_sheet
from test_solid_reading import BUSHING, Model, reading_of, said
from test_ui_solid_form import BRACKET, CANCEL, _app, _press, answer, choose, form, studio, type_into  # noqa: F401 (fixtures)

IMAGE = [np.zeros((50, 50, 3), np.uint8)]
BARE = [said("30", 30, "outer_diameter"), said("20", 20, "length"), said("10", 10, "hole_diameter")]


def without_unit(kind=CYLINDER, sizes=BARE, unit="mm") -> SolidReading:
    return reading_of(kind, *sizes, unit=unit, unit_written=False)


def inches(dlg) -> None:
    dlg.cmb_unit.setCurrentIndex(dlg.cmb_unit.findData("in"))


# ---- A page without a unit: after the units are changed, every number keeps its digits ------------------


def test_a_size_that_is_not_shown_yet_follows_the_units_too(form):
    dlg = form(without_unit())
    inches(dlg)
    answer(dlg, "hole", "through")
    assert [dlg.edit(k).text() for k in ("outer_diameter", "length", "hole_diameter")] == ['30"', '20"', '10"']


def test_another_shape_after_the_units_were_changed(form):
    dlg = form(without_unit(RIM_OR_HEAD))
    inches(dlg)
    choose(dlg, CYLINDER)
    assert dlg.edit("outer_diameter").text() == '30"'


def test_the_units_can_be_changed_after_opening_the_form_again(form):
    reading = without_unit()
    again = form(reading, part=form(reading).part)
    inches(again)
    assert again.edit("outer_diameter").text() == '30"'


def test_a_guess_of_centimeters_is_no_unit_on_the_page(form):
    dlg = form(without_unit(sizes=[said("3", 3, "outer_diameter")], unit="cm"))
    assert dlg.edit("outer_diameter").text() == "30 mm"
    inches(dlg)
    assert dlg.edit("outer_diameter").text() == '3"'


def test_the_middle_follows_the_units_like_the_side_it_came_from(form):
    sizes = [said("60", 60, "width"), said("40", 40, "depth"), said("20", 20, "height"), said("5", 5, "hole_diameter")]
    dlg = form(without_unit(BOX, sizes))
    answer(dlg, "hole", "through")
    _press(dlg, "Middle")
    inches(dlg)
    assert (dlg.edit("hole_from_left").text(), dlg.edit("hole_from_front").text()) == ('30"', '20"')


# ---- What was typed ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, page, mm",
    [("5-mm", "in", 5), ("10.mm", "in", 10), ("3/8-inch", "mm", 9.525), ("1-1/2-in", "mm", 38.1), ("6 in.", "mm", 152.4), ("0,125", "in", 3.175)],
)
def test_the_unit_that_was_typed_counts(text, page, mm):
    assert typed_size_mm(text, page) == pytest.approx(mm)


@pytest.mark.parametrize("text", ["6'", "6 ft", "2 m", "45°", "5,mm", "1' 6\"", "5 -"])
def test_a_unit_that_is_not_known_is_no_size(text):
    assert typed_size_mm(text, "mm") is None and typed_size_mm(text, "in") is None


def test_text_that_cannot_be_read_is_not_called_empty(form):
    dlg = form()
    choose(dlg, CYLINDER)
    answer(dlg, "hole", "none")
    type_into(dlg, "outer_diameter", "30")
    assert "Still empty: Length." in dlg.lbl_problem.text()
    type_into(dlg, "length", "6 ft")
    assert not dlg.btn_build.isEnabled() and "empty" not in dlg.lbl_problem.text() and "6 ft" in dlg.lbl_problem.text()


def test_a_limit_in_a_message_is_really_the_limit():
    def part(edge):
        return SolidPart(PYRAMID, {"base_width": 30.0, "base_depth": 30.0, "corner_edge": edge}, {"slope": "corner_edge"})

    said_ = " ".join(reasons_not_to_build_solid(part(21.21)))
    limit = float(said_.split("must be more than ")[1].split(" mm")[0])
    assert limit > 21.21 and not reasons_not_to_build_solid(part(limit + 0.001))


def test_a_size_that_is_too_small_to_build_is_refused_in_the_form():
    tiny = SolidPart(CYLINDER, {"outer_diameter": 1e-5, "length": 5.0}, {"hole": "none"})
    assert "too small" in " ".join(reasons_not_to_build_solid(tiny))
    legs = {"lying_leg": 50.0, "standing_leg": 45.0, "strip_width": 30.0, "thickness": 3.0}
    for radius, fits in ((0.0, True), (1e-5, False), (0.05, True)):  # 1e-5 built a part that could not be exported
        bracket = SolidPart(BENT_BRACKET, {**legs, "bend_radius": radius}, {"lying_holes": "0", "standing_holes": "0"})
        assert (not reasons_not_to_build_solid(bracket)) == fits


def test_the_wheel_scrolls_the_form_and_changes_no_answer(form):
    dlg = form(reading_of(BENT_BRACKET, *BRACKET))
    answer(dlg, "lying_holes", "2")
    dlg.show()
    dlg.edit("strip_width").setFocus()
    for combo in (dlg.choice("lying_holes"), dlg.cmb_kind, dlg.cmb_unit):
        before, at = combo.currentIndex(), QPointF(combo.rect().center())
        for step in (120, -120):
            wheel = QWheelEvent(
                at, combo.mapToGlobal(at), QPoint(), QPoint(0, step), Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
            )
            QApplication.sendEvent(combo, wheel)
            assert combo.currentIndex() == before
    assert dlg.part.kind == BENT_BRACKET and dlg.part.choices["lying_holes"] == "2"


def test_corrected_sizes_are_still_there_after_a_look_at_another_shape(form):
    dlg = form(reading_of(CYLINDER, *BUSHING))
    type_into(dlg, "outer_diameter", "31")
    answer(dlg, "hole", "none")
    choose(dlg, BOX)
    choose(dlg, CYLINDER)
    assert dlg.part.sizes["outer_diameter"] == 31.0 and dlg.part.choices["hole"] == "none"


def test_the_form_opens_again_in_the_same_units(form):
    dlg = form()
    inches(dlg)
    choose(dlg, CYLINDER)
    type_into(dlg, "outer_diameter", "3")
    again = form(part=dlg.part)
    assert again.unit == "in" and again.edit("outer_diameter").text() == '3"'


def test_a_size_that_was_read_but_not_asked_for_yet_is_there_when_the_form_opens_again(form):
    reading = reading_of(CYLINDER, *BUSHING)
    first = form(reading)
    type_into(first, "length", "")
    first.edit("length").clear()
    first.edit("length").textEdited.emit("")
    again = form(reading, part=first.part)
    assert again.edit("length").text() == ""  # emptied by the owner: not filled in again
    answer(again, "hole", "through")
    assert again.edit("hole_diameter").text() == "12 mm"


# ---- What the AI copied --------------------------------------------------------------------------------


@pytest.mark.parametrize("label, value", [("6'", 6), ("6 ft", 6), ("2 m", 2), ("45°", 45), ("1' 6\"", 18), ("1' 6\"", 6)])
def test_a_label_in_other_units_fills_no_box_and_is_shown(form, label, value):
    sizes = [said("2 in", 2, "outer_diameter", "in"), said(label, value, "length", "in")]
    dlg = form(read_solid(IMAGE, Model("cylinder", sizes)))
    answer(dlg, "hole", "none")
    assert dlg.part.sizes["length"] is None and not dlg.btn_build.isEnabled()
    assert label in dlg._fill.notes["length"]


@pytest.mark.parametrize("label, value", [("M6 thread", 6), ("1/4-20 tapped", 0.25)])
def test_a_thread_in_a_size_is_not_a_plain_hole(label, value):
    reading = read_solid(IMAGE, Model("block", [said("40 mm", 40, "width"), said(label, value, "hole_diameter")]))
    assert reading.kind == OTHER


@pytest.mark.parametrize("label, value", [("M6", 6), ("1/4-20", 0.25)])
def test_a_size_that_looks_like_a_thread_has_to_be_checked(label, value):
    fill = prefill(read_solid(IMAGE, Model("block", [said("40 mm", 40, "width"), said(label, value, "hole_diameter")])))
    assert "hole_diameter" in fill.doubtful and "thread" in fill.notes["hole_diameter"]


@pytest.mark.parametrize("turned", [False, True])
def test_a_bare_number_on_a_page_with_two_units_has_to_be_checked(turned):
    sizes = [said("2 in", 2, "outer_diameter", "in"), said("40 mm", 40, "length")]
    model = Model("tube", [*(sizes[::-1] if turned else sizes), said("5", 5, "hole_diameter", "none")])
    fill = prefill(read_solid(IMAGE, model))
    assert "hole_diameter" in fill.doubtful and not {"outer_diameter", "length"} & fill.doubtful


def test_a_unit_named_for_the_page_comes_before_the_word_in():
    reading = read_solid(IMAGE, Model("cylinder", [said("30", 30, "length", "none")], words="2 in PVC, all sizes in mm"))
    assert (reading.unit, reading.unit_written) == ("mm", True)


def test_labels_that_could_not_be_used_are_saved_with_the_reading():
    reading = read_solid(IMAGE, Model("cylinder", [said("6 ft", 6, "length")]))
    assert SolidReading.from_dict(reading.to_dict()) == reading and reading.unusable == [("6 ft", "length")]


@pytest.mark.parametrize("label", ["1" * 400 + "/3", "1" * 400])
def test_a_number_without_end_is_no_size(label):
    reading = read_solid(IMAGE, Model("cylinder", [said(label, 5, "length")]))
    assert reading.sizes == [] and typed_size_mm(label, "mm") is None


# ---- In the studio -------------------------------------------------------------------------------------


def test_a_flat_part_is_kept_when_the_question_about_the_shape_fails(studio):
    from test_no_guessed_parts import SIZES

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def read(self):
            cut_off = {"message": {"content": '{"words": "note note'}, "finish_reason": "length"}
            return json.dumps({"choices": [cut_off]}).encode()

    client = LocalVlmClient("http://127.0.0.1:9")
    client._opener = type("Opener", (), {"open": lambda self, *a, **k: Reply()})()
    model, flat = Model("plate"), {"labels": [said(f"{v} mm", v, k) for k, v in SIZES.items()], "objects": []}
    model.chat_json = lambda s, p, **kw: client.chat_json(s, p, **kw) if "single object" in p else flat
    dlg, asked = studio("plate", model)
    assert dlg.btn_build_3d.isEnabled() and not asked, dlg.lbl_status.text()
    assert dlg.source_blueprint.solid is None and any("what the object is" in w for w in dlg.source_blueprint.warnings)


FILLED = SolidPart(CYLINDER, {"outer_diameter": 28.0, "length": 20.0}, {"hole": "none"})


def another_photo(tmp_path):
    path = tmp_path / "other.png"
    cv2.imwrite(str(path), draw_sheet("pyramid"))
    return path


def test_the_shape_of_the_last_drawing_is_not_offered_for_a_new_one(studio, tmp_path):
    dlg, asked = studio("bushing", Model("tube", BUSHING), answer=lambda r, p: (CANCEL, FILLED))
    dlg.clear_photos()
    dlg.load_image_paths([another_photo(tmp_path)])
    dlg.btn_solid.click()
    assert asked[-1] == (None, None)


def test_the_form_is_about_the_photo_that_is_selected(studio, tmp_path):
    dlg, asked = studio("bushing", Model("tube", BUSHING), answer=lambda r, p: (CANCEL, FILLED))
    dlg.load_image_paths([another_photo(tmp_path)])
    dlg.photo_list.setCurrentRow(1)
    dlg.btn_solid.click()
    assert asked[-1] == (None, None)
    dlg.photo_list.setCurrentRow(0)
    dlg.btn_solid.click()
    assert asked[-1][0] is not None and asked[-1][1] == FILLED


def test_what_was_filled_in_for_one_part_is_not_offered_for_the_next(studio):
    dlg, _ = studio("bushing", Model("tube", BUSHING))
    first = copy.deepcopy(dlg.source_blueprint)
    second = copy.deepcopy(first)
    first.name, second.name, first.other_parts = "A 1", "A 2", [second]
    dlg.load_blueprint(first)
    asked = []
    dlg._solid_form_fn = lambda reading, part: (asked.append(part), (CANCEL, FILLED))[1]
    dlg.open_solid_form()
    dlg.cmb_part.setCurrentIndex(1)
    dlg.open_solid_form()
    dlg.cmb_part.setCurrentIndex(0)
    dlg.open_solid_form()
    assert asked == [None, None, FILLED]


def test_without_a_reading_the_form_starts_in_the_units_of_the_studio(studio):
    dlg, _ = studio("bushing", Model("tube", BUSHING))
    dlg.source_blueprint.solid = None
    dlg.cmb_unit.setCurrentIndex(dlg.cmb_unit.findData("in"))
    dlg._solid_form_fn = None
    seen = []

    def look():
        window = QApplication.activeModalWidget()
        seen.append(window.unit)
        window.reject()

    QTimer.singleShot(0, look)
    dlg.btn_solid.click()
    assert seen == ["in"]
