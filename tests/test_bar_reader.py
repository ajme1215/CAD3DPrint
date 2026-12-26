"""Long thin parts (rails, boards): cross lines from the ink, sizes that must add up, notches, several parts a sheet.

The sheet is drawn here in the style of a real pencil sketch; the answers of the model are the ones the real
Qwen3-VL 4B gave for that sketch (text and label places only).
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from cad_core.modeling.features import OperationType
from cad_core.units import Unit
from sketch_ingest import DrawingBlueprint, DrawingIngestHarness, generate_drawing_variants, recheck_blueprint_after_edit
from sketch_ingest.bar_reader import (
    Bar,
    BarLabel,
    _quiet_column,
    ask_labels,
    clean_label_text,
    find_bars,
    is_doubtful,
    read_bar_notes,
    solve_chain,
)
from sketch_ingest.blueprint import blueprint_view_to_ingest_result, set_section_size, set_view_overall_size
from sketch_ingest.pipeline import add_notches, ingest_to_part_document
from sketch_ingest.preprocess import extract_sheet_ink
from sketch_ingest.studio_render import render_blueprint_sheet_svg
from sketch_ingest.solid_reader import WHAT_IS_IT_PROMPT

IN = 25.4
TOP_NOTCHES = [(0.0, 3.0), (25.875, 28.875), (53.25, 54.75)]
BOTTOM_NOTCHES = [(0.0, 3.0), (16.25, 19.25), (53.25, 54.75)]
LENGTH = 54.75


def _label(text: str, x0: int, y0: int, x1: int, y1: int) -> dict[str, object]:
    return {"bbox_2d": [x0, y0, x1, y1], "handwriting": text}


TOP_ANSWER = [
    _label('3"', 97, 270, 118, 330),
    _label('3"', 440, 270, 470, 330),
    _label("1½\"", 770, 270, 790, 330),
    _label("x4", 870, 330, 940, 460),
    _label("54 3/4", 400, 500, 480, 570),
    _label("Half", 430, 600, 480, 700),
]
BOTTOM_ANSWER = [
    _label('9 1/4"', 178, 238, 263, 357),  # the 1 of 19 1/4 touches the dimension line
    _label('13 1/4"', 178, 460, 263, 550),
    _label('34"', 470, 450, 528, 510),
    _label("H", 780, 280, 817, 450),
    _label("x2", 878, 520, 950, 630),
    _label('54 3/4"', 388, 700, 478, 800),
]


class _Recorded:
    def __init__(self, *answers) -> None:
        self.answers = list(answers)

    def chat_json(self, _system, prompt, **_kwargs):
        if prompt == WHAT_IS_IT_PROMPT:
            return {}  # these tests are about flat parts: no answer to what the object is
        return {"labels": self.answers.pop(0)}


def _draw_bar(img: np.ndarray, x: int, y: int, length: int, height: int, notches, rng) -> None:
    pencil = (95, 95, 95)

    def px(inch: float) -> int:
        return x + round(length * inch / LENGTH)

    cv2.line(img, (x - 4, y), (x + length + 3, y - 4), pencil, 2, cv2.LINE_AA)
    cv2.line(img, (x, y + height), (x + length, y + height - 4), pencil, 2, cv2.LINE_AA)
    for a, b in notches:
        for inch in (a, b):
            cv2.line(img, (px(inch), y - 2), (px(inch), y + height - 2), pencil, 2, cv2.LINE_AA)
        left, right = px(a) + 5, px(b) - 5
        zigzag = [(left + (right - left) * i // 6, y + (9 if i % 2 else height - 12)) for i in range(7)]
        cv2.polylines(img, [np.array(zigzag, np.int32)], False, pencil, 1, cv2.LINE_AA)


@pytest.fixture(scope="module")
def rails_photo(tmp_path_factory):
    """Two notched rails in pencil on plain paper, photographed on a dark table."""
    rng = np.random.default_rng(3)
    img = np.full((1500, 2000, 3), 38, np.uint8)
    paper = np.array([[230, 200], [1920, 170], [1960, 1500], [220, 1500]], np.int32)
    cv2.fillPoly(img, [paper], (196, 198, 198))
    for y, notches in ((560, TOP_NOTCHES), (1200, BOTTOM_NOTCHES)):
        _draw_bar(img, 480, y, 860, 44, notches, rng)
        cv2.line(img, (480, y + 95), (850, y + 95), (90, 90, 90), 2, cv2.LINE_AA)
        cv2.line(img, (960, y + 95), (1340, y + 93), (90, 90, 90), 2, cv2.LINE_AA)
        cv2.putText(img, "54 3/4", (862, y + 105), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (90, 90, 90), 2, cv2.LINE_AA)
        cv2.putText(img, "x4" if y < 800 else "x2", (1430, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (90, 90, 90), 2, cv2.LINE_AA)
    img = np.clip(img.astype(np.int16) + rng.integers(-5, 6, img.shape), 0, 255).astype(np.uint8)
    path = tmp_path_factory.mktemp("rails") / "rails.png"
    cv2.imwrite(str(path), img)
    return path


@pytest.fixture()
def rails(rails_photo) -> DrawingBlueprint:
    return DrawingIngestHarness(vlm_client=_Recorded(TOP_ANSWER, BOTTOM_ANSWER)).ingest(rails_photo, name="Rails")


def _inches(part: DrawingBlueprint) -> list[float]:
    return [round(s.size_mm / IN, 3) for s in part.views[0].sections]


def test_pencil_lines_on_plain_paper_are_not_taken_for_notebook_lines(rails_photo):
    _gray, ink, lined = extract_sheet_ink(cv2.imread(str(rails_photo)))
    assert not lined
    bars = find_bars(ink)
    assert len(bars) == 2
    for bar, notches in zip(sorted(bars, key=lambda b: b.box[1]), (TOP_NOTCHES, BOTTOM_NOTCHES)):
        wanted = sorted({inch for notch in notches for inch in notch})
        assert [t * LENGTH for t in bar.ticks] == pytest.approx(wanted, abs=0.35)
    assert not ink[:, :180].any(), "the dark table is not ink"


def test_two_rails_on_one_sheet_become_two_parts_with_their_counts(rails):
    top, (bottom,) = rails, rails.other_parts
    assert (top.quantity, bottom.quantity) == (4, 2)
    assert (top.name, bottom.name) == ("Rails part 1", "Rails part 2")
    assert top.default_unit == bottom.default_unit == Unit.INCH
    assert _inches(top) == [3.0, 22.875, 3.0, 24.375, 1.5]  # "Half": the middle notch is centered
    assert _inches(bottom) == [3.0, 13.25, 3.0, 34.0, 1.5]
    for part in (top, bottom):
        view = part.views[0]
        assert view.profile.width_mm == pytest.approx(LENGTH * IN)
        assert [s.notched for s in view.sections] == [True, False, True, False, True]
        assert not part.conflicts
        assert any("Notch depth" in m for m in part.missing_dimensions)
        assert any("height" in m for m in part.missing_dimensions)
    assert any("19 1/4" in w for w in bottom.warnings), "the corrected label is mentioned"
    again = DrawingBlueprint.from_json(rails.to_json())
    assert again.to_dict() == rails.to_dict()
    assert again.other_parts[0].views[0].sections == bottom.views[0].sections


def test_labels_become_sizes_counts_and_center_notes():
    sizes, count, middles = read_bar_notes(TOP_ANSWER, Unit.MM)
    assert [(v, u) for _t, v, u, _c in sizes] == [(3.0, Unit.INCH), (3.0, Unit.INCH), (1.5, Unit.INCH), (54.75, Unit.INCH)]
    assert count == 4 and middles == [455.0]
    assert read_bar_notes([_label("120", 0, 0, 10, 10), _label("40 mm", 0, 0, 10, 10)], Unit.MM)[0][0][2] == Unit.MM
    assert read_bar_notes([_label("3x", 0, 0, 10, 10), _label("", 0, 0, 1, 1), {"bad": 1}], Unit.MM) == ([], 3, [])
    assert read_bar_notes(None, Unit.MM) == ([], 1, [])


def test_sizes_that_do_not_add_up_are_reported_not_hidden():
    ticks = (0.0, 0.25, 0.5, 1.0)
    labels = [BarLabel("100", 100.0, 0.5, 100.0), BarLabel("25", 25.0, 0.12, 25.0), BarLabel("25", 25.0, 0.37, 25.0), BarLabel("60", 60.0, 0.75, 60.0)]
    chain = solve_chain(ticks, labels)
    assert not chain.adds_up
    assert any("do not add up" in n for n in chain.notes)
    labels[-1] = BarLabel("50", 50.0, 0.75, 50.0)
    chain = solve_chain(ticks, labels)
    assert chain.adds_up and chain.sections_mm == pytest.approx([25.0, 25.0, 50.0]) and not chain.notes


def test_unwritten_sections_are_marked_as_estimated():
    chain = solve_chain((0.0, 0.3, 1.0), [BarLabel("100", 100.0, 0.5, 100.0)])
    assert chain.sections_mm == pytest.approx([30.0, 70.0])
    assert chain.provenance == ["inferred", "inferred"]
    empty = solve_chain((0.0, 0.3, 1.0), [])
    assert empty.length is None and not empty.sections_mm


def test_changing_a_section_keeps_the_overall_length(rails):
    view = rails.views[0]
    assert set_section_size(view, 0, 4.0 * IN)
    assert _inches(rails) == [4.0, 22.875, 3.0, 23.375, 1.5]
    assert not set_section_size(view, 0, 60.0 * IN)
    assert _inches(rails) == [4.0, 22.875, 3.0, 23.375, 1.5]
    set_view_overall_size(view, "x", 60.0 * IN)
    assert sum(_inches(rails)) == pytest.approx(60.0)
    assert _inches(rails)[:3] == [4.0, 22.875, 3.0], "the written notches keep their size"
    dims = [d.value for d in view.dimensions if d.kind == "section"]
    assert dims == pytest.approx(_inches(rails))


def test_notches_are_cut_only_once_their_depth_is_known(rails):
    height = next(d for d in rails.views[0].dimensions if d.kind == "height")
    height.value, height.provenance = 3.0, "user_edited"
    set_view_overall_size(rails.views[0], "y", 3.0 * IN)

    def volume() -> float:
        view = rails.views[0]
        doc = ingest_to_part_document(blueprint_view_to_ingest_result(view, part_thickness_mm=1.5 * IN), mode="drive")
        add_notches(doc, view, 1.5 * IN)
        result = doc.rebuild()
        assert sum(1 for f in doc.features if getattr(f, "operation", None) == OperationType.CUT) == (3 if view.notch_depth_mm else 0)
        return result.metrics.volume_mm3 / IN**3

    assert volume() == pytest.approx(LENGTH * 3.0 * 1.5, rel=1e-3)
    rails.views[0].notch_depth_mm = 0.75 * IN
    assert volume() == pytest.approx(LENGTH * 3.0 * 1.5 - 7.5 * 3.0 * 0.75, rel=1e-3)
    rails.views[0].notch_depth_mm = 1.5 * IN
    with pytest.raises(ValueError, match="less than the part thickness"):
        volume()
    rails.part_thickness_mm = 1.5 * IN
    checked = recheck_blueprint_after_edit(rails)
    assert [c.code for c in checked.conflicts] == ["notch_too_deep"]
    assert not any("Notch depth" in m for m in checked.missing_dimensions)


def test_versions_and_drawing_keep_the_notches(rails):
    bundle = generate_drawing_variants(rails)
    assert bundle.recommended_variant_id == "v1_literal"
    for variant in bundle.variants:
        assert _inches(variant.blueprint) == _inches(rails), variant.id
    svg = render_blueprint_sheet_svg(rails)
    assert svg.count('data-notch="1"') == 3
    for text in ("54 3/4&quot;", "22 7/8&quot;", "Make 4", "Notch depth: Unset"):
        assert text in svg, text


def test_a_plate_is_still_read_as_a_plate():
    img = np.zeros((600, 900), np.uint8)
    cv2.rectangle(img, (150, 100), (750, 480), 255, 3)
    for x, y in ((210, 160), (690, 160), (210, 420), (690, 420)):
        cv2.circle(img, (x, y), 25, 255, 3)
    assert find_bars(img) == []


def test_the_bigger_model_places_labels_less_exactly_and_still_reads_right(rails_photo):
    # Real Qwen3-VL 8B answers: the middle labels are up to a tenth of the picture too far left
    top = [
        _label('3"', 87, 230, 120, 340),
        _label('3"', 330, 230, 365, 340),
        _label('1 1/2"', 700, 170, 760, 340),
        _label("5 4 3/4", 300, 470, 450, 550),
        _label("Half", 340, 600, 420, 700),
        _label("x 4", 850, 280, 960, 450),
    ]
    bottom = [
        _label('19 1/4"', 157, 270, 270, 350),
        _label('13 1/4"', 157, 430, 270, 510),
        _label('34"', 320, 430, 480, 510),
        _label('54 3/4"', 270, 600, 480, 700),
        _label("x2", 870, 480, 950, 600),
        _label("H", 750, 270, 800, 430),
    ]
    sheet = DrawingIngestHarness(vlm_client=_Recorded(top, bottom)).ingest(rails_photo)
    assert _inches(sheet) == [3.0, 22.875, 3.0, 24.375, 1.5]
    assert _inches(sheet.other_parts[0]) == [3.0, 13.25, 3.0, 34.0, 1.5]
    assert (sheet.quantity, sheet.other_parts[0].quantity) == (4, 2)


def test_a_length_that_is_not_written_is_added_up():
    ticks = [t / 69.25 for t in (0.0, 3.1, 23.4, 26.6, 49.8, 53.1, 66.2, 69.25)]
    sizes = [(3.0, 0.02), (20.5, 0.2), (3.0, 0.36), (50.0, 0.36), (23.5, 0.17), (3.0, 0.74), (3.0, 0.97), (19.25, 0.86)]
    labels = [BarLabel(f"{v:g}", v * IN, at, v, "in") for v, at in sizes]
    chain = solve_chain(ticks, labels)
    assert chain.length is None and chain.length_known and chain.adds_up
    assert [s / IN for s in chain.sections_mm] == pytest.approx([3.0, 20.5, 3.0, 23.5, 3.0, 13.25, 3.0])
    unknown = solve_chain((0.0, 0.3, 1.0), [BarLabel("30", 30.0, 0.15, 30.0)])
    assert unknown.sections_mm == pytest.approx([30.0, 70.0], rel=0.01)
    assert not unknown.length_known


def test_a_gap_and_a_bend_in_a_pencil_line_do_not_hide_the_board():
    img = np.zeros((700, 1200), np.uint8)
    cv2.polylines(img, [np.array([[100, 300], [430, 300]], np.int32), np.array([[465, 300], [1100, 322]], np.int32)], False, 255, 3)
    cv2.polylines(img, [np.array([[100, 335], [600, 338], [1100, 357]], np.int32)], False, 255, 3)
    for x, y0, y1 in ((100, 300, 335), (150, 300, 335), (1100, 322, 357)):
        cv2.line(img, (x, y0), (x, y1), 255, 3)
    (bar,) = find_bars(img)
    assert bar.ticks == pytest.approx((0.0, 0.05, 1.0), abs=0.004)
    assert bar.scribbled == (False, False)


def test_an_empty_box_beside_scribbled_ones_is_a_notch_with_a_note(rails_photo):
    photo = cv2.imread(str(rails_photo))
    # Wipe the scribble out of the last box of the lower rail
    photo[1205:1234, 1320:1337] = (196, 198, 198)
    path = rails_photo.with_name("empty.png")
    cv2.imwrite(str(path), photo)
    part = DrawingIngestHarness(vlm_client=_Recorded(TOP_ANSWER, BOTTOM_ANSWER)).ingest(path).other_parts[0]
    assert [s.notched for s in part.views[0].sections] == [True, False, True, False, True]
    assert any("Box 5 from the left is empty" in w for w in part.warnings)


@pytest.mark.parametrize(
    ("written", "clean"),
    [("1½\"", '1 1/2"'), ("5 4 3/4", "54 3/4"), ("54 3/4", "54 3/4"), ("69 1/4 -11", '69 1/4"'), ('.19 1/4"', '19 1/4"'), ("34''", '34"')],
)
def test_label_text_is_cleaned(written, clean):
    assert clean_label_text(written) == clean


def test_a_length_that_is_not_written_is_checked_against_the_other_parts_on_the_sheet():
    """Real labels of the 8B model: does the 50 start at the end of the rail or after the first box?"""
    ticks = (0.0, 0.036, 0.352, 0.39, 0.753, 0.779, 0.972, 1.0)
    read = [
        ("20 1/2", 20.5, 0.171), ('3"', 3.0, 0.363), ("2", 2.0, 0.014), ("7", 7.0, 0.363), ('50"', 50.0, 0.373),
        ("23 1/2", 23.5, 0.171), ('3"', 3.0, 0.284), ('3"', 3.0, 0.793), ('5"', 5.0, 1.048), ("19 1/4", 19.25, 0.919),
    ]  # fmt: skip
    labels = [BarLabel(text, value * IN, at, value, "in", doubtful=text.isdigit()) for text, value, at in read]
    chain = solve_chain(ticks, labels, lengths_nearby=[69.25 * IN])
    assert [round(s / IN, 3) for s in chain.sections_mm] == [3.0, 20.5, 3.0, 23.5, 3.0, 13.25, 3.0]
    assert chain.length is None and chain.length_known
    assert any("as long as another part" in note for note in chain.notes)
    assert any("'5\"', which was not used" in note for note in chain.notes)


def test_another_part_never_overrules_the_written_sizes():
    labels = [BarLabel("100", 100.0, 0.5, 100.0), BarLabel("30", 30.0, 0.15, 30.0)]
    chain = solve_chain((0.0, 0.3, 1.0), labels, lengths_nearby=[120.0])
    assert chain.sections_mm == pytest.approx([30.0, 70.0]) and not chain.notes


def test_nothing_on_a_part_is_longer_than_the_part():
    """9 1/4 and 13 1/4 fit a part of 37 inches better, but 54 3/4 is written on it."""
    read = [('9 1/4"', 9.25, 0.173), ('13 1/4"', 13.25, 0.173), ('34"', 34.0, 0.554), ('54 3/4"', 54.75, 0.463)]
    labels = [BarLabel(text, value * IN, at, value, "in") for text, value, at in read]
    chain = solve_chain((0.0, 0.055, 0.296, 0.352, 0.972, 1.0), labels)
    assert [round(s / IN, 3) for s in chain.sections_mm] == [3.0, 13.25, 3.0, 34.0, 1.5]


def test_a_rail_whose_label_places_are_made_up_is_read_again_in_two_halves(rails_photo):
    """On a crowded rail the real model put its labels on a round grid and repeated some of them."""
    made_up = [
        _label('3"', 100, 100, 150, 200), _label("22 7/8", 150, 100, 200, 200), _label('3"', 200, 100, 250, 200),
        _label('8"', 250, 100, 300, 200), _label("x4", 300, 100, 350, 200), _label("54 3/4", 100, 300, 200, 400),
    ]  # fmt: skip
    left = [_label('3"', 197, 270, 243, 330), _label("22 7/8", 470, 270, 610, 330), _label('3"', 890, 270, 930, 330)]
    right = [_label("24 3/8", 270, 270, 390, 330), _label('1 1/2"', 560, 270, 610, 330), _label("x4", 740, 330, 880, 460)]
    client = _Recorded(made_up, left, right, BOTTOM_ANSWER)
    top = DrawingIngestHarness(vlm_client=client).ingest(rails_photo, name="Rails")
    assert not client.answers
    assert _inches(top) == [3.0, 22.875, 3.0, 24.375, 1.5] and top.quantity == 4
    assert top.views[0].profile.width_mm == pytest.approx(LENGTH * IN), "the sum, because the length is not written"


def test_boxes_without_a_size_are_taken_as_wide_as_the_similar_ones_and_marked():
    labels = [BarLabel(text, value * IN, at, value, "in") for text, value, at in (('3"', 3.0, 0.03), ('54"', 54.0, 0.5))]
    chain = solve_chain((0.0, 0.055, 0.47, 0.53, 0.945, 1.0), labels)
    assert [round(s / IN, 2) for s in chain.sections_mm][::2] == [3.0, 3.0, 3.0]
    assert chain.provenance[::2] == ["written", "assumed", "assumed"]
    assert any("as wide as the similar ones" in note for note in chain.notes)


def test_a_size_with_a_repaired_leading_one_has_to_be_checked():
    labels = [BarLabel("100", 100.0, 0.5, 100.0), BarLabel("5", 5.0, 0.07, 5.0)]
    chain = solve_chain((0.0, 0.15, 1.0), labels)
    assert chain.sections_mm == pytest.approx([15.0, 85.0])
    assert chain.provenance[0] == "assumed"
    assert any("Read '5' as 15" in note for note in chain.notes)


def _inch_labels(*read) -> list[BarLabel]:
    return [BarLabel(text, value * IN, at, value, "in") for text, value, at in read]


def test_a_lost_one_in_front_of_a_fraction_is_put_back():
    """Real 8B labels: 1 1/2 in a box that is too narrow for it is read as 1/2."""
    labels = _inch_labels(('3"', 3.0, 0.02), ('3"', 3.0, 0.44), ('1/2"', 0.5, 0.99), ("54 3/4", 54.75, 0.48))
    chain = solve_chain((0.0, 0.043, 0.444, 0.493, 0.973, 1.0), labels, middles=[0.47])
    assert [round(s / IN, 3) for s in chain.sections_mm] == [3.0, 22.875, 3.0, 24.375, 1.5]
    assert any("Read '1/2\"' as 1 1/2\"" in note for note in chain.notes)


def test_a_lost_one_is_only_looked_for_when_the_labels_leave_a_doubt():
    """Real 8B labels: 5" is a misread 3". Turning it into 15" would fit too, but nothing asks for it."""
    ticks = (0.0, 0.036, 0.352, 0.39, 0.753, 0.779, 0.972, 1.0)
    read = [("20 1/2", 20.5, 0.179), ('3"', 3.0, 0.374), ('3"', 3.0, 0.765), ('5"', 5.0, 0.987), ("23 1/2", 23.5, 0.162),
            ('50"', 50.0, 0.378), ("19 1/4", 19.25, 0.871), ('3"', 3.0, 0.29)]  # fmt: skip
    chain = solve_chain(ticks, _inch_labels(*read), lengths_nearby=[69.25 * IN])
    assert [round(s / IN, 3) for s in chain.sections_mm] == [3.0, 20.5, 3.0, 23.5, 3.0, 13.25, 3.0]
    assert any("'5\"', which was not used" in note for note in chain.notes)


def test_a_stray_mark_does_not_squeeze_the_boxes():
    """Real 8B labels: a mark beside the end is read as 1 1/4, which would leave boxes of 6 and 1/4 inches."""
    ticks = (0.0, 0.04, 0.297, 0.345, 0.974, 1.0)
    read = [('19 1/4"', 19.25, 0.14), ('13 1/4"', 13.25, 0.12), ('34"', 34.0, 0.45), ("54 3/4", 54.75, 0.45), ('1 1/4"', 1.25, 0.98)]
    chain = solve_chain(ticks, _inch_labels(*read))
    assert min(chain.sections_mm) > 1.0 * IN
    assert not chain.adds_up and is_doubtful(chain), "the sizes contradict each other, so the model is asked again"
    assert any("do not add up" in note for note in chain.notes)


def test_sizes_that_add_up_but_do_not_suit_the_drawing_are_doubtful():
    """Real misreads: 19 1/2 for 19 1/4, and a scribble taken for 3 1/2. Everything adds up all the same."""
    ticks = (0.0, 0.036, 0.257, 0.285, 0.8, 0.829, 0.972, 1.0)
    chain = solve_chain(ticks, _inch_labels(('19 1/2"', 19.5, 0.14), ('34"', 34.0, 0.54), ('10"', 10.0, 0.9), ('69 1/4"', 69.25, 0.45)))
    assert chain.adds_up and chain.odd_size and is_doubtful(chain)
    assert any("2.875 inches, finer than any size" in note for note in chain.notes)

    ticks = (0.0, 0.036, 0.352, 0.39, 0.753, 0.779, 0.972, 1.0)
    read = [('3 1/2"', 3.5, 0.02), ("20 1/2", 20.5, 0.18), ('3"', 3.0, 0.37), ('50"', 50.0, 0.38), ("23 1/2", 23.5, 0.16),
            ('3"', 3.0, 0.28), ('3"', 3.0, 0.77), ('3"', 3.0, 0.98), ("19 1/4", 19.25, 0.87)]  # fmt: skip
    chain = solve_chain(ticks, _inch_labels(*read))
    assert chain.adds_up and chain.sections_mm[0] == pytest.approx(3.5 * IN) and is_doubtful(chain)
    assert any("3.5 inches, but it is drawn like the ones of 3 inches" in note for note in chain.notes)


class _Watched(_Recorded):
    def __init__(self, *answers) -> None:
        super().__init__(*answers)
        self.sizes: list[tuple[int, int]] = []

    def chat_json(self, *args, images, **kwargs):
        if WHAT_IS_IT_PROMPT not in args:
            self.sizes.append(images[0].shape[:2])
        return super().chat_json(*args, **kwargs)


def test_the_model_gets_enough_pixels_and_a_larger_picture_for_the_second_look(rails_photo):
    """Below 1024 picture tokens of 32 x 32 pixels the model makes the places up; a flat strip had only 270."""
    doubtful = [_label('54 3/4"', 388, 700, 478, 800)]
    client = _Watched(TOP_ANSWER, doubtful, [], [], BOTTOM_ANSWER)
    sheet = DrawingIngestHarness(vlm_client=client).ingest(rails_photo)
    assert not client.answers
    pixels = [h * w for h, w in client.sizes]
    assert min(pixels) > 1024 * 32 * 32
    assert pixels[4] > 1.5 * pixels[1]
    assert _inches(sheet.other_parts[0]) == [3.0, 13.25, 3.0, 34.0, 1.5]


def test_a_strip_is_not_halved_through_a_written_size():
    paper = np.full((300, 1000, 3), 200, np.uint8)
    bar = Bar(((50.0, 100.0), (950.0, 100.0), (950.0, 130.0), (50.0, 130.0)), (0.0, 1.0), (False,))
    assert _quiet_column(paper, bar) == pytest.approx(500, abs=3)
    cut = _quiet_column(paper, bar, [_label('54 3/4"', 440, 600, 560, 700)])
    assert not 440 <= cut <= 560


def test_a_label_listed_again_and_again_counts_once():
    stuck = [_label('3"', 100, 100, 130, 150)] + [_label('2"', 390 + k % 2, 100, 420, 150) for k in range(20)]
    read = ask_labels(np.full((300, 1000, 3), 200, np.uint8), 0, 1000, _Recorded(stuck))
    assert [raw["handwriting"] for raw in read] == ['3"', '2"']
