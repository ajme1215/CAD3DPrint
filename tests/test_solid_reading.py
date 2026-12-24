"""What the local AI says about a sheet: it is only a proposal, and a number it did not copy is not used.

The sheets are made up and the model is a double that gives answers like those of the real one.
"""

from __future__ import annotations

import pytest

from sketch_ingest import DrawingBlueprint, DrawingIngestHarness
from sketch_ingest.size_text import numbers_in, size_text, typed_size_mm
from sketch_ingest.solid_parts import (
    BENT_BRACKET,
    BOX,
    CONE,
    CYLINDER,
    FLAT_PART,
    KIND_NAMES,
    OTHER,
    PYRAMID,
    SolidPart,
    SolidReading,
    cannot_build_reason,
    prefill,
    sizes_not_shown,
    slope_hint,
)
from sketch_ingest.solid_reader import WHAT_IS_IT_PROMPT, WHAT_IS_IT_SCHEMA, read_label, read_solid, sizes_schema
from solid_sheets import SHEETS, draw_sheet


def said(text, value, measures, unit="mm") -> dict:
    return {"handwriting": text, "value": value, "unit": unit, "measures": measures}


class Model:
    """Names the object, lists the sizes, and has nothing to say to the questions about a flat part."""

    def __init__(self, kind, sizes=(), words="", unit="mm") -> None:
        self.name = {"words": words, "kind": kind, "unit": unit}
        self.sizes = list(sizes)
        self.pictures = 0
        self.asked_for_sizes = 0

    def chat_json(self, _system, prompt, *, images=(), **_kw):
        if prompt == WHAT_IS_IT_PROMPT:
            self.pictures = len(images)
            return dict(self.name)
        if "This sketch shows" in prompt:
            self.asked_for_sizes += 1
            return {"sizes": list(self.sizes)}
        return {"labels": [], "objects": []}


BUSHING = [
    said("OD 28 mm", 28, "outer_diameter"),
    said("20 mm", 20, "length"),
    said("ID 12 mm", 12, "hole_diameter"),
]


# ---- Numbers in a label -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("OD 28 mm", [(28.0, "mm")]),
        ("ID 12", [(12.0, "")]),
        ('7 3/4"', [(7.75, "in")]),
        ("7¾ in", [(7.75, "in")]),
        ("3/8 inch", [(0.375, "in")]),
        ("h = 2,5 cm", [(2.5, "cm")]),
        ("12 mm hole, 10 mm deep", [(12.0, "mm"), (10.0, "mm")]),
        ("Diameter", []),
    ],
)
def test_the_numbers_and_units_of_a_label(text, expected):
    assert numbers_in(text) == expected


@pytest.mark.parametrize(
    "text, unit, mm",
    [("30", "mm", 30.0), ("30", "in", 762.0), ("1 1/2", "in", 38.1), ("1/2 in", "mm", 12.7), ("3,5", "mm", 3.5), ("2 cm", "in", 20.0), ("0", "mm", 0.0)],
)
def test_a_typed_size(text, unit, mm):
    assert typed_size_mm(text, unit) == pytest.approx(mm)


@pytest.mark.parametrize("text", ["", " ", "-5", "abc", "5 6", "2x4", "1,000", "12 mm hole", "nan", "1e3", "5 mm mm"])
def test_text_that_is_not_one_size_is_no_size(text):
    assert typed_size_mm(text, "mm") is None


@pytest.mark.parametrize("mm, unit, text", [(30.0, "mm", "30 mm"), (21.21320344, "mm", "21.2132 mm"), (196.85, "in", '7 3/4"'), (25.4, "in", '1"'), (10.0, "in", '0.3937"'), (0.0, "mm", "0 mm")])
def test_a_size_is_shown_the_way_it_is_typed(mm, unit, text):
    assert size_text(mm, unit) == text
    assert typed_size_mm(text, unit) == pytest.approx(mm, abs=0.002)


# ---- One label ----------------------------------------------------------------------------------------


def test_a_number_that_is_not_in_the_copied_text_is_not_used():
    assert read_label(said("Diameter", 7.75, "hole_diameter", "in")) is None
    assert read_label(said("40 x 30", 7.75, "width")) is None  # which of the two is meant is not known
    assert read_label("30 mm") is None and read_label(said("30", None, "width")) is None


def test_the_text_wins_over_the_number_and_the_difference_is_said():
    size = read_label(said("35 mm", 85, "length"))
    assert size is not None and size.value == 35.0 and "85" in size.doubtful


def test_a_radius_becomes_a_diameter_and_says_so():
    size = read_label(said("R 10", 10, "outer_diameter"))
    assert size is not None and size.value == 20.0 and "radius" in size.doubtful
    assert read_label(said("dia 10", 10, "outer_diameter")).value == 10.0


# ---- The whole sheet ----------------------------------------------------------------------------------


def test_a_flat_part_needs_no_second_question():
    model = Model("plate")
    reading = read_solid([draw_sheet("plate")], model)
    assert reading is not None and reading.kind == FLAT_PART and not reading.sizes
    assert model.asked_for_sizes == 0


def test_a_bushing_with_its_sizes():
    reading = read_solid([draw_sheet("bushing")], Model("tube", BUSHING, "Bushing"))
    assert reading is not None and (reading.kind, reading.words, reading.unit) == (CYLINDER, "Bushing", "mm")
    assert [(s.measures, s.mm(reading.unit)) for s in reading.sizes] == [
        ("outer_diameter", 28.0), ("length", 20.0), ("hole_diameter", 12.0),
    ]


def test_the_unit_comes_from_the_page_and_not_from_what_the_model_claims():
    bare = [said("6", 6, "base_side"), said("5", 5, "height")]
    written = read_solid([draw_sheet("pyramid")], Model("pyramid", bare, "in inches", unit="mm"))
    assert written is not None and (written.unit, written.unit_written) == ("in", True)
    assert written.sizes[0].mm(written.unit) == pytest.approx(152.4)
    claimed = read_solid([draw_sheet("pyramid")], Model("pyramid", bare, "", unit="in"))
    assert claimed is not None and (claimed.unit, claimed.unit_written) == ("in", False)


def test_a_threaded_hole_is_not_taken_for_a_plain_one():
    reading = read_solid([draw_sheet("box with hole")], Model("block", BUSHING, "Box, 5/8 threaded hole"))
    assert reading is not None and reading.kind == OTHER and cannot_build_reason(reading.kind)


def test_an_answer_that_is_no_shape_is_no_answer():
    assert read_solid([draw_sheet("box")], Model("spaceship")) is None


def test_every_answer_leads_to_a_kind_of_the_form():
    for code in WHAT_IS_IT_SCHEMA["properties"]["kind"]["enum"]:  # type: ignore[index]
        reading = read_solid([draw_sheet("box")], Model(code))
        assert reading is not None and reading.kind in KIND_NAMES
    assert {kind for kind, _ in SHEETS.values()} <= set(KIND_NAMES)
    assert "other" in str(sizes_schema(CYLINDER))


def test_the_harness_asks_once_for_all_photos_and_keeps_the_answer(tmp_path):
    import cv2

    paths = []
    for name in ("bushing", "bushing front and side"):
        paths.append(tmp_path / f"{name}.png")
        cv2.imwrite(str(paths[-1]), draw_sheet(name))
    model = Model("tube", BUSHING, "Bushing")
    bp = DrawingIngestHarness(vlm_client=model).ingest(paths)
    assert model.pictures == 2 and bp.solid is not None and bp.solid.kind == CYLINDER
    again = DrawingBlueprint.from_json(bp.to_json())
    assert again.solid == bp.solid
    old = bp.to_dict()
    del old["solid"]  # a blueprint saved by an earlier version
    assert DrawingBlueprint.from_dict(old).solid is None


def test_a_saved_kind_that_is_not_known_is_something_else():
    assert SolidReading.from_dict({"kind": "teapot"}).kind == OTHER


# ---- From the reading into the form -------------------------------------------------------------------


def reading_of(kind, *sizes, **kw) -> SolidReading:
    return SolidReading(kind, sizes=[s for s in map(read_label, sizes) if s is not None], **kw)


def test_what_was_read_is_filled_in_and_the_hole_is_left_to_the_owner():
    fill = prefill(reading_of(CYLINDER, *BUSHING))
    assert fill.part.sizes == {"outer_diameter": 28.0, "length": 20.0, "hole_diameter": 12.0}
    assert fill.part.choices == {} and not fill.doubtful
    assert "20 mm" in fill.notes["length"]


def test_two_sizes_for_one_box_leave_it_empty_and_name_both():
    fill = prefill(reading_of(CYLINDER, said("34mm", 34, "outer_diameter"), said("26mm", 26, "outer_diameter")))
    assert "outer_diameter" not in fill.part.sizes and "outer_diameter" in fill.doubtful
    assert "34mm" in fill.notes["outer_diameter"] and "26mm" in fill.notes["outer_diameter"]


def test_one_label_in_two_boxes_is_marked_in_both():
    fill = prefill(reading_of(CYLINDER, said("17mm", 17, "outer_diameter"), said("41mm", 41, "length"), said("17mm", 17, "hole_depth")))
    assert fill.doubtful == {"outer_diameter", "hole_depth"} and "Check it" in fill.notes["hole_depth"]


def test_a_label_that_no_box_asks_for_is_still_named():
    reading = reading_of(CYLINDER, *BUSHING)
    assert sizes_not_shown(reading, SolidPart(CYLINDER, choices={"hole": "none"})) == ["ID 12 mm"]
    assert sizes_not_shown(reading, SolidPart(CYLINDER, choices={"hole": "through"})) == []
    assert sizes_not_shown(reading, SolidPart(BOX)) == ["OD 28 mm", "20 mm", "ID 12 mm"]


def test_the_hole_size_of_a_bracket_fills_both_legs_without_a_warning():
    fill = prefill(reading_of(BENT_BRACKET, said("2x dia 8", 8, "hole_diameter"), said("50 mm", 50, "lying_leg")))
    assert fill.part.sizes == {"lying_leg": 50.0, "lying_hole_diameter": 8.0, "standing_hole_diameter": 8.0}
    assert not fill.doubtful


def test_two_sizes_in_one_label_are_not_one_size_used_twice():
    label = "12 mm hole, 10 mm deep"
    fill = prefill(reading_of(BOX, said(label, 12, "hole_diameter"), said(label, 10, "hole_depth")))
    assert fill.part.sizes == {"hole_diameter": 12.0, "hole_depth": 10.0} and not fill.doubtful


def test_a_label_that_a_box_shows_is_not_listed_as_unused():
    reading = reading_of(BENT_BRACKET, said('7"', 7, "standing_leg"), said('7"', 7, "hole_position"), said('5"', 5, "other"))
    assert sizes_not_shown(reading, SolidPart(BENT_BRACKET)) == ['5"']


def test_one_side_of_a_base_is_not_taken_for_both():
    fill = prefill(reading_of(PYRAMID, said("40 mm", 40, "base_side"), said("40 mm", 40, "base_side")))
    assert fill.part.sizes == {"base_width": 40.0} and "Only one side" in fill.notes["base_depth"]


def test_two_sides_of_a_base_are_marked_to_check():
    fill = prefill(reading_of(PYRAMID, said("60 mm", 60, "base_side"), said("18 mm", 18, "base_side")))
    assert fill.part.sizes == {"base_width": 60.0, "base_depth": 18.0}
    assert fill.doubtful == {"base_width", "base_depth"}


def test_what_the_model_took_a_slope_for_is_only_a_hint():
    reading = reading_of(PYRAMID, said("35 mm", 35, "corner_edge"), said("35 mm", 35, "face_slant"))
    fill = prefill(reading)
    assert fill.part.choices == {}  # the line is never chosen for the owner
    assert fill.part.sizes == {"corner_edge": 35.0, "face_front": 35.0, "face_side": 35.0}
    assert {"corner_edge", "face_front", "face_side"} == fill.doubtful
    hint = slope_hint(reading, PYRAMID)
    assert "'35 mm' for a corner edge and '35 mm' for the middle of a face" in hint
    assert "No height or slope" in slope_hint(reading_of(CONE, said("40 mm", 40, "base_diameter")), CONE)
