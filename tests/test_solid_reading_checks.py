"""Sizes that cannot belong to the part, and the picture the local AI gets to name the part. Only made-up sizes."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from sketch_ingest import DrawingIngestHarness
from sketch_ingest.solid_parts import BENT_BRACKET, BOX, CYLINDER, KIND_NAMES, RIM_OR_HEAD, ReadSize, SolidReading, prefill
from sketch_ingest.solid_reader import read_solid
from more_solid_sheets import MORE_SHEETS, draw_more, rough_photo
from solid_sheets import draw_sheet, paper
from test_solid_reading import BUSHING, Model, said


def fill(kind, *sizes, unit="in"):
    return prefill(SolidReading(kind, unit=unit, sizes=[ReadSize(text, value, unit, key) for text, value, key in sizes]))


def test_a_hole_wider_than_the_part_is_left_empty_and_both_boxes_are_marked():
    got = fill(CYLINDER, ("OD 20 mm", 20, "outer_diameter"), ("ID 32 mm", 32, "hole_diameter"), unit="mm")
    assert {"outer_diameter", "hole_diameter"} <= got.doubtful
    assert "hole_diameter" not in got.part.sizes and got.part.sizes["outer_diameter"] == 20
    assert "'ID 32 mm'. Not used" in got.notes["hole_diameter"] and "Outer diameter (20 mm)" in got.notes["hole_diameter"]
    assert "Smaller than" in got.notes["outer_diameter"]
    assert ".." not in got.notes["hole_diameter"] + got.notes["outer_diameter"]


def test_a_diameter_sign_read_as_a_nine_is_named():
    got = fill(BENT_BRACKET, ('9 3/4"', 9.75, "hole_diameter"), ('11"', 11, "standing_leg"), ('14"', 14, "lying_leg"))
    for key in ("standing_hole_diameter", "lying_hole_diameter"):
        assert key in got.doubtful
        assert key not in got.part.sizes and key not in got.bare
        assert "'9 3/4\"'. Not used" in got.notes[key] and "more than half of" in got.notes[key]
        assert 'Ø 3/4"' in got.notes[key] and "circle of the hole" in got.notes[key]


def test_a_nine_in_front_of_a_fraction_is_marked_without_other_sizes():
    got = fill(CYLINDER, ("9 5/8", 9.625, "outer_diameter"))
    assert "outer_diameter" in got.doubtful and "Ø 5/8" in got.notes["outer_diameter"]


@pytest.mark.parametrize("text, value", [("832 mm", 832), ("032 mm", 32), ("632 mm", 632)])
def test_other_digits_are_only_suspected_when_the_size_does_not_fit(text, value):
    fits = fill(CYLINDER, (text, value, "hole_diameter"), ("900 mm", 900, "outer_diameter"), unit="mm")
    assert "hole_diameter" not in fits.doubtful
    wrong = fill(CYLINDER, (text, value, "hole_diameter"), ("30 mm", 30, "outer_diameter"), unit="mm")
    assert "Ø 32 mm" in wrong.notes["hole_diameter"]


@pytest.mark.parametrize("text, value", [("Ø 9 3/4", 9.75), ("dia 9 3/4", 9.75), ("1 3/4", 1.75), ("3/4", 0.75), ("9", 9)])
def test_a_clear_diameter_is_not_suspected(text, value):
    assert not fill(CYLINDER, (text, value, "outer_diameter")).doubtful


def test_only_a_diameter_can_hide_a_sign():
    assert not fill(CYLINDER, ("9 3/4", 9.75, "length")).doubtful


def test_sizes_that_fit_are_not_marked():
    assert not fill(BOX, ("40", 40, "width"), ("30", 30, "depth"), ("20", 20, "height"), ("12", 12, "hole_diameter"), unit="mm").doubtful
    assert not fill(
        BENT_BRACKET, ("50", 50, "standing_leg"), ("45", 45, "lying_leg"), ("25", 25, "strip_width"), ("8", 8, "hole_diameter"),
        ("3", 3, "thickness"), unit="mm",
    ).doubtful - {"standing_hole_diameter", "lying_hole_diameter"}


def test_a_hole_deeper_than_the_box_and_wider_than_the_strip():
    box = fill(BOX, ("20", 20, "height"), ("35", 35, "hole_depth"), unit="mm")
    assert {"height", "hole_depth"} <= box.doubtful
    strip = fill(BENT_BRACKET, ("25", 25, "strip_width"), ("28", 28, "hole_diameter"), ("90", 90, "standing_leg"), unit="mm")
    assert {"strip_width", "standing_hole_diameter"} <= strip.doubtful


def test_the_whole_page_is_used_to_name_the_part(tmp_path):
    """The cut around the drawing once lost the faint view and the labels of a bushing with a rim."""
    page = np.full((1200, 1600, 3), 235, np.uint8)
    page[100:550, 100:700] = cv2.resize(draw_sheet("bushing"), (600, 450), interpolation=cv2.INTER_AREA)
    path = tmp_path / "sheet.png"
    cv2.imwrite(str(path), page)
    seen = []

    class Watching(Model):
        def chat_json(self, system, prompt, *, images=(), **kw):
            answer = super().chat_json(system, prompt, images=images, **kw)
            if "words" in answer:
                seen.extend(np.asarray(i).shape[:2] for i in images)
            return answer

    solid = DrawingIngestHarness(vlm_client=Watching("tube", BUSHING, "Bushing")).ingest(path).solid
    assert solid is not None and solid.kind == CYLINDER
    assert seen and all(w / h == pytest.approx(1600 / 1200, rel=0.02) for h, w in seen)


@pytest.mark.parametrize("name", MORE_SHEETS)
def test_the_sheets_for_trying_the_real_model_can_be_drawn(name):
    assert MORE_SHEETS[name][0] in KIND_NAMES
    sheet = draw_more(name)
    assert np.count_nonzero(sheet != paper()) > 5000
    assert rough_photo(sheet, 1).shape == sheet.shape


# ---- A rim or a head --------------------------------------------------------------------------------------


def test_the_sizes_of_a_rim_land_in_their_boxes_and_the_questions_stay_open():
    said_sizes = [
        said("52 mm", 52, "rim_diameter"), said("7 mm", 7, "rim_thickness"), said("31 mm", 31, "outer_diameter"),
        said("38 mm", 38, "length"), said("hole 17 mm", 17, "hole_diameter"),
    ]
    got = prefill(read_solid([draw_sheet("bushing with rim")], Model("rimmed_tube", said_sizes)))
    assert got.part.sizes == {
        "rim_diameter": 52, "rim_thickness": 7, "outer_diameter": 31, "length": 38, "hole_diameter": 17,
    }
    assert got.part.choices == {} and not got.doubtful


def test_a_rim_narrower_than_the_part_marks_both_boxes():
    got = fill(RIM_OR_HEAD, ("31", 31, "outer_diameter"), ("26", 26, "rim_diameter"), unit="mm")
    assert {"outer_diameter", "rim_diameter"} <= got.doubtful


def test_a_rim_that_is_a_plain_bushing_keeps_its_sizes():
    reading = SolidReading(RIM_OR_HEAD, sizes=[ReadSize("31", 31, "mm", "outer_diameter"), ReadSize("38", 38, "mm", "length")])
    assert prefill(reading, CYLINDER).part.sizes == {"outer_diameter": 31, "length": 38}
