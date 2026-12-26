"""Reading a sketch with the local model: real recorded answers, real photos, and the deterministic checks."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from cad_core.units import Unit
from sketch_ingest import DrawingIngestHarness, generate_drawing_variants, prepare_harness_image
from sketch_ingest.sketch_reader import (
    LABELS_JSON_SCHEMA,
    choose_overall_size,
    find_loops,
    find_outlines,
    match_holes,
    parse_labels,
    read_view,
)
from sketch_ingest.solid_reader import WHAT_IS_IT_PROMPT

ROOT = Path(__file__).resolve().parent.parent
RECORDED = json.loads((ROOT / "tests" / "fixtures" / "qwen3vl_4b_answers.json").read_text(encoding="utf-8"))


class _Replay:
    """Gives back recorded answers in order; no model needed."""

    def __init__(self, answers) -> None:
        self.answers = list(answers)
        self.asked: list[tuple[str, int]] = []

    def chat_json(self, _system, prompt, *, images=(), **_kw):
        if prompt == WHAT_IS_IT_PROMPT:
            return {}  # these tests are about flat parts: no answer to what the object is
        self.asked.append((prompt, max(images[0].shape[:2])))
        return self.answers.pop(0)


def _label(text, value, measures, unit="mm"):
    return {"handwriting": text, "value": value, "unit": unit, "measures": measures}


# ---- What Qwen3-VL really answered for the three sample photos ----------------------------------------


@pytest.mark.parametrize(
    "photo, thickness, diameter",
    [("IMG_5988.jpeg", 20.0, 10.0), ("IMG_5991.jpg", 20.0, 10.0), ("IMG_5992.jpg", None, None)],
)
def test_recorded_model_answers_give_the_written_part(photo, thickness, diameter):
    client = _Replay(RECORDED["photos"][photo])
    bp = DrawingIngestHarness(vlm_client=client).ingest(ROOT / photo)
    assert len(client.asked) == 2 and not client.answers  # two questions, and no extra re-reads

    view = bp.views[0]
    assert (view.profile.width_mm, view.profile.height_mm) == (80.0, 50.0)
    assert view.profile.shape == "rectangle"
    assert bp.part_thickness_mm == thickness

    # One hole near each corner, not one of the zeros in the labels
    assert len(view.features) == 4
    corners = {(f.center_mm[0] > 40.0, f.center_mm[1] > 25.0) for f in view.features}
    assert len(corners) == 4
    for f in view.features:
        assert min(f.center_mm[0], 80.0 - f.center_mm[0]) < 12.0
        assert min(f.center_mm[1], 50.0 - f.center_mm[1]) < 12.0

    sizes = [d for d in view.dimensions if d.kind == "diameter"]
    if diameter is None:
        assert all(d.provenance == "inferred" and d.needs_review for d in sizes)
        assert any("No hole size is written" in w for w in bp.warnings)
        assert any("thickness" in m.lower() for m in bp.missing_dimensions)
    else:
        assert {f.diameter_mm for f in view.features} == {diameter}
        assert all(d.provenance == "written" for d in sizes)

    # The recommended version keeps the holes inside the part
    bundle = generate_drawing_variants(bp)
    best = next(v for v in bundle.variants if v.id == bundle.recommended_variant_id)
    assert best.metrics.conflict_errors == 0 and best.metrics.min_wall_margin_mm >= 3.0


# ---- Labels -------------------------------------------------------------------------------------------


def test_copied_text_wins_over_the_number_and_unwritten_sizes_are_dropped():
    labels = parse_labels(
        [
            _label("50 mm", 500, "overall_height"),  # seen with the real model
            _label("80 mm", 80, "overall_width"),
            _label("part_thickness", 0, "part_thickness"),  # its way of saying "not written"
            _label("overall_width", 30, "other"),
            _label("2 cm", 2, "part_thickness", "cm"),
            "junk",
        ],
        Unit.MM,
    )
    assert [(lb.mm, lb.measures) for lb in labels] == [
        (50.0, "overall_height"), (80.0, "overall_width"), (30.0, "other"), (20.0, "part_thickness")
    ]
    assert labels[0].confidence < 0.8 < labels[1].confidence
    assert parse_labels(None, Unit.MM) == []


def test_text_comes_before_the_number_in_the_answer_format():
    props = LABELS_JSON_SCHEMA["properties"]["labels"]["items"]["properties"]
    assert list(props).index("handwriting") < list(props).index("value")


def test_width_and_height_follow_the_drawn_proportions():
    def pick(*raw, aspect=1.6):
        w, h, notes = choose_overall_size(parse_labels(list(raw), Unit.MM), aspect)
        return (w and w.mm, h and h.mm, notes)

    w80, h50 = _label("80 mm", 80, "overall_width"), _label("50 mm", 50, "overall_height")
    assert pick(w80, h50) == (80.0, 50.0, [])
    # A misread thickness offered as a second width (8B model on IMG_5991)
    assert pick(_label("26 mm", 26, "overall_width"), h50, w80) == (80.0, 50.0, [])
    # Swapped (4B model with the old one-form question)
    w, h, notes = pick(_label("50 mm", 50, "overall_width"), _label("80 mm", 80, "overall_height"))
    assert (w, h) == (80.0, 50.0) and "swapped" in notes[0]
    assert pick(w80) == (80.0, None, [])


# ---- Shapes -------------------------------------------------------------------------------------------


def _ink(h=700, w=1000):
    return np.zeros((h, w), dtype=np.uint8)


def test_outline_with_pen_gaps_and_without_any():
    ink = _ink()
    cv2.rectangle(ink, (150, 100), (850, 540), 255, 5)
    ink[95:105, 400:414] = 0
    ink[530:550, 600:612] = 0
    (outline,) = find_outlines(ink)
    assert outline.is_rectangular
    assert outline.box == pytest.approx((152, 102, 696, 436), abs=12)
    assert find_outlines(_ink()) == []


def test_slab_side_is_not_a_view_but_a_second_view_is():
    ink = _ink()
    cv2.rectangle(ink, (100, 60), (700, 360), 255, 5)
    cv2.line(ink, (100, 420), (700, 420), 255, 5)  # drawn 3D edge under the plate
    cv2.line(ink, (100, 360), (100, 420), 255, 5)
    cv2.line(ink, (700, 360), (700, 420), 255, 5)
    assert len(find_outlines(ink)) == 1
    cv2.rectangle(ink, (100, 520), (700, 660), 255, 5)
    assert len(find_outlines(ink)) == 2


def test_missed_and_repeated_holes_are_repaired_and_digits_ignored():
    ink = _ink()
    cv2.rectangle(ink, (100, 100), (900, 600), 255, 5)
    holes = [(180, 180), (820, 180), (180, 520), (820, 520)]
    for c in holes:
        cv2.circle(ink, c, 24, 255, 5)
    cv2.putText(ink, "10 mm DIA", (330, 330), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 5)
    (outline,) = find_outlines(ink)
    loops = find_loops(ink, outline.box, outline)
    assert len(loops) > 4  # the zero and the D are loops too

    # The model: two right ones a little off, one reported twice, one not at all
    said = [(150, 150, 50, 50), (800, 165, 50, 50), (792, 170, 50, 50), (780, 490, 60, 60)]
    placed = match_holes(said, loops, outline.box)
    centers = sorted((round(b[0] + b[2] / 2), round(b[1] + b[3] / 2)) for b, _, _ in placed)
    assert len(centers) == 4 and all(exact for _, exact, _ in placed)
    for got, true in zip(centers, sorted(holes)):
        assert got == pytest.approx(true, abs=4)


def test_two_hole_sizes_are_asked_for_and_kept_apart():
    ink = _ink()
    cv2.rectangle(ink, (100, 100), (900, 600), 255, 5)
    cv2.circle(ink, (300, 350), 25, 255, 5)
    cv2.circle(ink, (640, 350), 40, 255, 5)
    client = _Replay(
        [
            {"labels": [
                _label("100 mm", 100, "overall_width"), _label("62 mm", 62, "overall_height"),
                _label("6 mm DIA", 6, "hole_diameter"), _label("10 mm DIA", 10, "hole_diameter"),
                _label("33 mm", 33, "other"),
            ]},
            {"objects": [
                {"bbox_2d": [270, 460, 330, 540], "label": "hole", "size": "6 mm DIA"},
                {"bbox_2d": [600, 440, 680, 560], "label": "hole", "size": "10 mm DIA"},
            ]},
        ]
    )
    bgr = cv2.cvtColor(255 - ink, cv2.COLOR_GRAY2BGR)
    view, thickness, notes = read_view(bgr, ink, client)
    assert "size" in client.asked[1][0]
    assert [f["diameter"]["value"] for f in view["features"]] == [6.0, 10.0]
    assert thickness["value"] is None
    assert any("33 mm" in n for n in notes)  # read, but nowhere to put it: the user is told


def test_l_shape_keeps_its_step():
    ink = _ink()
    cv2.polylines(ink, [np.array([(150, 100), (450, 100), (450, 350), (850, 350), (850, 600), (150, 600)])], True, 255, 5)
    client = _Replay([{"labels": [_label("70 mm", 70, "overall_width"), _label("50 mm", 50, "overall_height")]}, {"objects": []}])
    view, _, notes = read_view(cv2.cvtColor(255 - ink, cv2.COLOR_GRAY2BGR), ink, client)
    assert view["profile_shape"] == "l_shape" and len(view["outline_points_norm"]) == 6
    assert any("step sizes" in n for n in notes)


def test_small_drawing_on_a_big_sheet_is_cut_out_at_full_detail():
    prep = prepare_harness_image(ROOT / "IMG_5992.jpg")
    h, w = prep.oriented_bgr.shape[:2]
    (outline,) = find_outlines(prep.binary_ink)
    assert w == 1600 and outline.box[2] > 0.5 * w  # it was a quarter of the sheet's area
    whole = prepare_harness_image(ROOT / "IMG_5992.jpg", auto_crop=False)
    assert whole.oriented_bgr.shape[0] > whole.oriented_bgr.shape[1]


def test_label_beside_the_part_is_not_cut_off():
    img = np.full((1200, 1600, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (400, 300), (1000, 660), (20, 20, 20), 5)
    cv2.putText(img, "80 mm", (600, 750), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 4)
    cv2.putText(img, "50 mm", (1060, 490), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 4)
    prep = prepare_harness_image(img, auto_orient=False)
    h, w = prep.oriented_bgr.shape[:2]
    assert w * h < 0.8 * 1600 * 1200  # still cut out of the empty sheet
    ink = cv2.countNonZero(prep.binary_ink)
    assert ink >= 0.97 * cv2.countNonZero(prepare_harness_image(img, auto_orient=False, auto_crop=False).binary_ink)


def test_recorded_two_view_sheet_with_two_hole_sizes(tmp_path):
    """Qwen3-VL 4B called the front view's 25 mm height a width, and saw a hole on that view's edge."""
    sheet = np.full((1100, 1500, 3), 255, dtype=np.uint8)
    cv2.rectangle(sheet, (150, 130), (850, 550), (20, 20, 20), 5)
    cv2.circle(sheet, (290, 340), 28, (20, 20, 20), 5)
    cv2.circle(sheet, (690, 340), 42, (20, 20, 20), 5)
    cv2.rectangle(sheet, (150, 760), (850, 935), (20, 20, 20), 5)
    for text, at in (("100 mm", (420, 620)), ("60 mm", (880, 350)), ("25 mm", (880, 860))):
        cv2.putText(sheet, text, at, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 4)
    path = tmp_path / "sheet.png"
    cv2.imwrite(str(path), sheet)

    bp = DrawingIngestHarness(vlm_client=_Replay(RECORDED["two_view_sheet"])).ingest(path)
    top, front = bp.views
    assert (top.role, front.role) == ("top", "front")
    assert (top.profile.width_mm, top.profile.height_mm) == (100.0, 60.0)
    assert [f.diameter_mm for f in top.features] == [8.0, 12.0]
    assert (front.profile.width_mm, front.profile.height_mm) == (100.0, 25.0)
    assert not front.features
    assert bp.part_thickness_mm == 25.0
    assert not [c for c in bp.conflicts if c.code == "cross_view_mismatch"]
