"""Frames, front views and boards side by side: lines and openings from the ink, sizes only where two looks agree.

All sheets are made up and drawn here in the style of a pencil sketch. The answers carry the mistakes the real Qwen3-VL 8B
made on such sheets: sizes on a sheet without any, the same label again and again, places that are a little off.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from cad_core.units import Unit
from sketch_ingest import recheck_blueprint_after_edit
from sketch_ingest.blueprint import blueprint_view_to_ingest_result, set_view_overall_size
from sketch_ingest.panel_reader import PANEL_LABELS_PROMPT, find_panels, is_drawn_at_an_angle
from sketch_ingest.pipeline import ingest_to_part_document
from sketch_ingest.preprocess import extract_sheet_ink
from sketch_ingest.sketch_reader import parse_labels
from sketch_ingest.vlm_harness import assemble_blueprint_from_vlm, extract_raw_with_vlm, prepare_harness_image

IN = 25.4
PENCIL, PAPER = (92, 92, 92), 192
S = 12  # pixels an inch

# A leg of three boards (4, 9 and 4 wide), and a table from the front: 28 high, posts of 3, bays of 24 and 12, rails of 5
LEG = (900, 100)
FRONT = (300, 700)
FRONT_LINES = [
    (0, 0, 57, 0), (0, 0, 0, 28), (57, 0, 57, 28),  # outside
    (3, 5, 15, 5), (3, 23, 15, 23), (3, 5, 3, 23), (15, 5, 15, 23), (18, 0, 18, 28),  # left bay
    (18, 5, 42, 5), (42, 0, 42, 28),  # the middle one is open at the bottom
    (45, 5, 54, 5), (45, 23, 54, 23), (45, 5, 45, 23), (54, 5, 54, 23),  # right bay
    (0, 28, 18, 28), (42, 28, 57, 28),
]  # fmt: skip
LABELS = [
    ('4"', *LEG, 2, 14), ('9"', *LEG, 8.5, 14), ('4"', *LEG, 15, 14),
    ('24"', *FRONT, 30, 16), ('28"', *FRONT, 62, 14), ('9"', *FRONT, 49.5, 14), ('1"=12"', 100, 60, 0, 0),
]  # fmt: skip


def _paper():
    return np.full((1200, 1600, 3), PAPER, np.uint8), np.random.default_rng(7)


def _line(img, rng, x0, y0, x1, y1) -> None:
    t = np.linspace(0.0, 1.0, 13)
    points = np.stack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t], axis=1) + rng.uniform(-1.2, 1.2, (13, 2))
    cv2.polylines(img, [points.astype(np.int32)], False, PENCIL, 2, cv2.LINE_AA)


def _write(img, labels) -> None:
    for text, ox, oy, x, y in labels:
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        at = (round(ox + S * x - w / 2), round(oy + S * y + h / 2))
        cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, PENCIL, 2, cv2.LINE_AA)


def _table(labels=LABELS) -> np.ndarray:
    img, rng = _paper()
    for x in (0, 4, 13, 17):
        _line(img, rng, LEG[0] + S * x, LEG[1], LEG[0] + S * x, LEG[1] + S * 28)
    for y in (0, 28):
        _line(img, rng, LEG[0], LEG[1] + S * y, LEG[0] + S * 17, LEG[1] + S * y)
    for x0, y0, x1, y1 in FRONT_LINES:
        _line(img, rng, FRONT[0] + S * x0, FRONT[1] + S * y0, FRONT[0] + S * x1, FRONT[1] + S * y1)
    _write(img, labels)
    return img


def _frame(left_side=True) -> np.ndarray:
    """A frame with four openings and no size at all."""
    img, rng = _paper()
    for y in (150, 200, 560, 610, 1000, 1050):
        _line(img, rng, 500, y, 1100, y)
    for x in (560, 780, 830, 1040, 1100, *((500,) if left_side else ())):
        _line(img, rng, x, 150, x, 1050)
    return img


def _box() -> np.ndarray:
    """A box in 3D, seen from a corner."""
    img, rng = _paper()
    near, left, right = np.array((800, 500)), np.array((-450, -200)), np.array((450, -200))
    for start in (near, near + (0, 400)):
        for a, b in ((start, start + left), (start, start + right)):
            _line(img, rng, *a, *b)
    for a, b in ((near + left, near + left + right), (near + right, near + left + right)):
        _line(img, rng, *a, *b)
    for i in range(1, 5):
        _line(img, rng, *(near + (0, 80 * i)), *(near + left + (0, 80 * i)))
        _line(img, rng, *(near + (0, 80 * i)), *(near + right + (0, 80 * i)))
    _write(img, [('20"', 1100, 720, 0, 0), ('16"', 500, 720, 0, 0)])
    return img


def _said(labels, shift=(0, 0)) -> list[dict[str, object]]:
    out = []
    for text, ox, oy, x, y in labels:
        cx, cy = (ox + S * x + shift[0]) / 1.6, (oy + S * y + shift[1]) / 1.2
        half = 5 * len(text)
        out.append({"bbox_2d": [round(cx - half), round(cy - 11), round(cx + half), round(cy + 11)], "handwriting": text})
    return out


class _Client:
    """Gives the first list for the first look, the second for the second one."""

    def __init__(self, *looks) -> None:
        self.looks = list(looks)
        self.prompts: list[str] = []

    def chat_json(self, _system: str, prompt: str, **_how: object) -> dict[str, object]:
        self.prompts.append(prompt)
        return {"labels": self.looks[min(len(self.prompts), len(self.looks)) - 1]}


def _read(img, *looks):
    client = _Client(*looks)
    prepared = prepare_harness_image(img, auto_orient=False, auto_crop=False)  # the label places are those of ``img``
    bp = assemble_blueprint_from_vlm([(extract_raw_with_vlm(prepared, client), prepared)])
    assert set(client.prompts) == {PANEL_LABELS_PROMPT}
    return [bp, *bp.other_parts]


def _written(bp) -> dict[str, float]:
    dims = [d for v in bp.views for d in v.dimensions if d.provenance == "written"]
    return {f"{d.kind} {', '.join(d.target_ids)}": round(d.value, 3) for d in dims}


def _ink(img) -> np.ndarray:
    return extract_sheet_ink(img)[1]


# -- Lines and openings ------------------------------------------------------------------------------------------------


def test_leg_and_front_view_are_told_apart():
    leg, front = find_panels(_ink(_table()))
    assert leg.is_boards and leg.boards_across and [round(a[2] / S) for a in leg.areas] == [4, 9, 4]
    assert [tuple(round(v / S) for v in front.areas[i][2:]) for i in front.openings] == [(12, 18), (24, 23), (9, 18)]
    assert not is_drawn_at_an_angle(_ink(_table()))


@pytest.mark.parametrize("tilt, scale", [(-1.6, 1.0), (1.6, 0.85), (0.8, 0.85)])
def test_a_slightly_tilted_photo_reads_the_same(tilt, scale):
    turn = cv2.getRotationMatrix2D((800, 600), tilt, scale)
    leg, front = find_panels(_ink(cv2.warpAffine(_table(), turn, (1600, 1200), borderValue=(PAPER,) * 3)))
    assert leg.is_boards and len(leg.areas) == 3 and len(front.openings) == 3


def test_a_side_without_a_line_is_where_the_other_lines_end():
    (closed,), (open_,) = find_panels(_ink(_frame())), find_panels(_ink(_frame(left_side=False)))
    assert closed.undrawn == () and open_.undrawn == ("left",)
    assert len(closed.openings) == len(open_.openings) == 4
    assert open_.box == pytest.approx(closed.box, abs=8)


def test_other_sheets_are_left_to_the_other_readers():
    img, rng = _paper()
    for x0, y0, x1, y1 in ((400, 300, 1200, 300), (1200, 300, 1200, 900), (1200, 900, 400, 900), (400, 900, 400, 300)):
        _line(img, rng, x0, y0, x1, y1)
    _line(img, rng, 400, 980, 1200, 980)  # a dimension line with its extension lines
    _line(img, rng, 400, 900, 400, 1000)
    _line(img, rng, 1200, 900, 1200, 1000)
    for x in (500, 1100):
        cv2.circle(img, (x, 600), 40, PENCIL, 2, cv2.LINE_AA)
    assert find_panels(_ink(img)) == [] and not is_drawn_at_an_angle(_ink(img))
    assert find_panels(_ink(_box())) == [] and is_drawn_at_an_angle(_ink(_box()))


# -- Sizes -------------------------------------------------------------------------------------------------------------


def test_leg_and_front_view_sizes():
    parts = _read(_table(), _said(LABELS), _said(LABELS, shift=(6, 9)))
    assert [p.quantity for p in parts] == [2, 1, 1]  # two boards of 4", one of 9", the table
    assert [_written(p) for p in parts[:2]] == [{"height profile": 4.0}, {"height profile": 9.0}]
    for board in parts[:2]:  # how long they are is written nowhere
        (length,) = [d for d in board.views[0].dimensions if d.kind == "width"]
        assert length.needs_review and length.provenance == "inferred" and length.value == pytest.approx(28.0, rel=0.06)
        assert any("overall width" in m for m in board.missing_dimensions)
    front = parts[2]
    assert _written(front) == {"height profile": 28.0, "length opening 2, width": 24.0, "length opening 3, width": 9.0}
    assert front.default_unit in (Unit.MM, Unit.INCH) and all(d.unit == Unit.INCH for d in front.views[0].dimensions)
    (width,) = [d for d in front.views[0].dimensions if d.kind == "width"]
    assert width.needs_review and width.value == pytest.approx(57.0, rel=0.04)
    assert any("overall width." in m for m in front.missing_dimensions)


def test_written_sizes_are_exact_in_the_shape_and_it_builds():
    front = _read(_table(), _said(LABELS))[2]
    view = front.views[0]
    xs = sorted({round(x, 3) for x, _y in view.profile.vertices_mm})
    assert len(view.profile.vertices_mm) == 8 and xs[2] - xs[1] == pytest.approx(24.0 * IN, abs=0.01)
    assert max(y for _x, y in view.profile.vertices_mm) == pytest.approx(28.0 * IN)
    right = view.features[-1]
    assert right.kind == "rect_cutout" and right.width_mm == pytest.approx(9.0 * IN)
    assert not [c for c in front.conflicts if c.severity != "info"]
    doc = ingest_to_part_document(blueprint_view_to_ingest_result(view, part_thickness_mm=20.0))
    metrics = doc.rebuild().metrics
    outline = np.array(view.profile.vertices_mm)
    area = 0.5 * abs(np.dot(outline[:, 0], np.roll(outline[:, 1], 1)) - np.dot(outline[:, 1], np.roll(outline[:, 0], 1)))
    area -= sum(f.width_mm * f.height_mm for f in view.features)
    assert metrics.is_valid and metrics.volume_mm3 == pytest.approx(20.0 * area, rel=1e-3)


def test_no_size_on_the_sheet_means_no_size_in_the_result():
    invented = [{"bbox_2d": [330, y, 680, y + 22], "handwriting": "12 1/2"} for y in (120, 460, 830)]
    invented += [{"bbox_2d": [400, 250, 440, 280], "handwriting": '7"'}]  # on empty paper
    (frame,) = _read(_frame(), invented, invented)
    dims = frame.views[0].dimensions
    assert _written(frame) == {} and all(d.needs_review for d in dims) and len(dims) == 2 + 2 * 4
    assert any("overall width and height" in m for m in frame.missing_dimensions)
    assert any("until you type its real width and height" in w for w in frame.warnings)


def test_a_size_seen_in_one_look_only_is_mentioned_but_not_used():
    parts = _read(_table(), _said(LABELS), _said([lb for lb in LABELS if lb[0] != '24"']))
    assert "length opening 2, width" not in _written(parts[2])
    assert any("Perhaps '24\"'" in w for w in parts[2].warnings)


def test_a_stuck_answer_does_not_count():
    """The model repeats one label down the page, right over a place where that size would fit."""
    img = _table()
    stuck = [{"bbox_2d": [560, 600 + 25 * i, 580, 620 + 25 * i], "handwriting": '3"'} for i in range(10)]
    parts = _read(img, _said(LABELS) + stuck)
    assert 3.0 not in _written(parts[2]).values()


def test_a_size_that_does_not_fit_the_drawing_is_not_used():
    labels = [*LABELS, ('80"', *FRONT, 9, 14)]
    parts = _read(_table(labels), _said(labels))
    assert any("Also read '80\"'" in w for w in parts[2].warnings) and 80.0 not in _written(parts[2]).values()


def test_typing_the_overall_width_takes_the_openings_along_and_asks_to_check_written_ones():
    front = _read(_table(), _said(LABELS))[2]
    view = front.views[0]
    (width,) = [d for d in view.dimensions if d.kind == "width"]
    old, bay = view.profile.width_mm, view.features[-1].width_mm
    width.value, width.provenance, width.needs_review = 2.0 * width.value, "user_edited", False
    set_view_overall_size(view, "x", 2.0 * old)
    assert view.features[-1].width_mm == pytest.approx(2.0 * bay)
    (changed,) = [d for d in view.dimensions if d.target_ids == ["opening 3, width"]]
    assert changed.value == pytest.approx(18.0) and changed.check_value and changed.provenance == "inferred"
    assert not any("overall width" in m for m in recheck_blueprint_after_edit(front).missing_dimensions)


def test_a_drawing_in_3d_lists_its_sizes_and_uses_none():
    labels = [('20"', 1100, 720, 0, 0), ('16"', 500, 720, 0, 0)]
    (part,) = _read(_box(), _said(labels))
    assert _written(part) == {} and all(d.needs_review for d in part.views[0].dimensions)
    assert any("seen at an angle" in w for w in part.warnings) and any('20", 16"' in w for w in part.warnings)


def test_the_words_of_the_question_are_not_handwriting():
    said = [{"handwriting": "overall_width = 35 mm", "value": 35, "unit": "mm", "measures": "overall_width"}]
    assert parse_labels(said, Unit.MM) == []
    said = [{"handwriting": "35 mm", "value": 35, "unit": "mm", "measures": "overall_width"}]
    assert [lb.value for lb in parse_labels(said, Unit.MM)] == [35.0]
