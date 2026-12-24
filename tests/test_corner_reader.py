"""Desk tops that wrap a corner: board edges from the ink, sizes that must add up, a cut list of mitered boards.

The sheet is a made-up desk drawn here in the style of a pencil sketch. The answers use its real label places, with the
mistakes the real Qwen3-VL 4B and 8B made on such a sheet: a lost digit, a misread 5, the same label again and again.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from cad_core.units import Unit
from sketch_ingest import DrawingBlueprint, DrawingIngestHarness, generate_drawing_variants, recheck_blueprint_after_edit
from sketch_ingest.blueprint import blueprint_view_to_ingest_result, set_view_overall_size
from sketch_ingest.corner_reader import CORNER_LABELS_PROMPT, find_corner_top
from sketch_ingest.pipeline import ingest_to_part_document
from sketch_ingest.preprocess import extract_sheet_ink
from sketch_ingest.sketch_reader import LABELS_PROMPT
from sketch_ingest.studio_render import render_blueprint_sheet_svg
from sketch_ingest.solid_reader import WHAT_IS_IT_PROMPT

IN = 25.4
SCALE, LEFT, TOP = 12, 330, 230  # pixels an inch, and where the outer corner is
WIDTHS, ARM = (4, 8, 4), 64
PENCIL, PAPER = (92, 92, 92), 192

# What is written on the sheet, and where: (text, x, y) in inches from the outer corner
ARM_ACROSS = [('64"', 32, -5), ('60"', 34, 2), ('52"', 38, 8), ('48"', 40, 21)]
ARM_DOWN = [('64"', -6, 32), ('60"', 2, 34), ('52"', 8, 38), ('48"', 21, 40)]
PLANKS = [('4"', 67, 2), ('8"', 67, 8), ('4"', 67, 14), ('16"', 72, 8)]


def _desk(labels, *, widths=WIDTHS, arms=(ARM, ARM), miter=True, flip=(False, False)) -> np.ndarray:
    rng = np.random.default_rng(5)
    img = np.full((1200, 1600, 3), PAPER, np.uint8)
    edges = [0, *np.cumsum(widths)]

    def line(x0, y0, x1, y1) -> None:
        t = np.linspace(0.0, 1.0, 13)
        points = np.stack([LEFT + SCALE * (x0 + (x1 - x0) * t), TOP + SCALE * (y0 + (y1 - y0) * t)], axis=1)
        points += rng.uniform(-1.2, 1.2, points.shape)  # drawn by hand
        cv2.polylines(img, [points.astype(np.int32)], False, PENCIL, 2, cv2.LINE_AA)

    for edge in edges:
        line(edge, edge, arms[0], edge)
        line(edge, edge, edge, arms[1])
    line(arms[0], 0, arms[0], edges[-1])
    line(0, arms[1], edges[-1], arms[1])
    if miter:
        line(0, 0, edges[-1], edges[-1])
    line(0, -5, 0.4 * arms[0], -5)  # dimension lines outside
    line(0.6 * arms[0], -5, arms[0], -5)
    line(-4, 0, -4, arms[1])
    img = img[:: -1 if flip[1] else 1, :: -1 if flip[0] else 1].copy()
    for text, x, y in labels:
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cx, cy = _pixel(x, y, flip)
        cv2.rectangle(img, (cx - w // 2 - 2, cy - h // 2 - 3), (cx + w // 2 + 2, cy + h // 2 + 3), (PAPER,) * 3, -1)
        cv2.putText(img, text, (cx - w // 2, cy + h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, PENCIL, 2, cv2.LINE_AA)
    return np.clip(img.astype(np.int16) + rng.integers(-5, 6, img.shape), 0, 255).astype(np.uint8)


def _pixel(x: float, y: float, flip=(False, False)) -> tuple[int, int]:
    px, py = round(LEFT + SCALE * x), round(TOP + SCALE * y)
    return (1599 - px if flip[0] else px, 1199 - py if flip[1] else py)


def _answer(labels, *, flip=(False, False)) -> list[dict[str, object]]:
    said = []
    for text, x, y in labels:
        cx, cy = _pixel(x, y, flip)
        cx, cy = round(cx / 1.6), round(cy / 1.2)
        said.append({"bbox_2d": [cx - 14, cy - 10, cx + 14, cy + 10], "handwriting": text})
    return said


class _Recorded:
    def __init__(self, *answers) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []
        self.pixels: list[int] = []

    def chat_json(self, _system, prompt, *, images, **_kwargs):
        if prompt == WHAT_IS_IT_PROMPT:
            return {}  # these tests are about flat parts: no answer to what the object is
        self.prompts.append(prompt)
        self.pixels.append(images[0].shape[0] * images[0].shape[1])
        return {"labels": self.answers.pop(0)}


def _read(tmp_path, monkeypatch, photo: np.ndarray, *answers) -> tuple[DrawingBlueprint, _Recorded]:
    """Reads ``photo`` uncropped, so that the places in the answers hold."""
    import sketch_ingest.vlm_harness as harness

    prepare = harness.prepare_harness_image
    monkeypatch.setattr(harness, "prepare_harness_image", lambda path, **kw: prepare(path, **{**kw, "auto_crop": False}))
    path = tmp_path / "desk.png"
    cv2.imwrite(str(path), photo)
    client = _Recorded(*answers)
    return DrawingIngestHarness(vlm_client=client).ingest(path, name="Desk"), client


def _cut_list(sheet: DrawingBlueprint) -> list[tuple[int, float, float, float]]:
    """``(how many, width, long edge, short edge)`` in inches."""
    boards = []
    for part in (sheet, *sheet.other_parts):
        (view,) = part.views
        short = next(d for d in view.dimensions if d.kind == "length")
        boards.append((part.quantity, *(round(v / IN, 3) for v in (view.profile.height_mm, view.profile.width_mm, short.value_mm))))
    return boards


CUT_LIST = [(2, 4.0, 64.0, 60.0), (2, 8.0, 60.0, 52.0), (2, 4.0, 52.0, 48.0)]
ALL_LABELS = [*ARM_ACROSS, *ARM_DOWN, *PLANKS]


@pytest.mark.parametrize("flip", [(False, False), (True, False), (False, True), (True, True)])
def test_board_edges_are_found_in_every_direction_without_the_dimension_lines(flip):
    top = find_corner_top(extract_sheet_ink(_desk([], flip=flip))[1])
    assert top is not None and top.boards == 3 and top.mitered
    assert top.mirrored == flip
    for axis in (0, 1):
        assert [t * ARM for t in top.ticks(axis)] == pytest.approx([0, 4, 12, 16, 64], abs=0.5)
    x, y, w, h = top.box
    corners = [_pixel(0, 0, flip), _pixel(ARM, ARM, flip)]
    assert (x, y) == pytest.approx((min(c[0] for c in corners), min(c[1] for c in corners)), abs=8)
    assert (w, h) == pytest.approx((ARM * SCALE, ARM * SCALE), abs=12)


def test_other_drawings_are_not_taken_for_a_corner_top():
    ink = np.zeros((900, 900), np.uint8)
    assert find_corner_top(ink) is None
    for inset in (0, 40, 80):  # a picture frame: the lines turn at both ends
        cv2.rectangle(ink, (150 + inset, 150 + inset), (750 - inset, 750 - inset), 255, 3)
    assert find_corner_top(ink) is None
    assert find_corner_top(extract_sheet_ink(_desk([], widths=(16,)))[1]) is None, "the outline of a plain bracket"


def test_the_sheet_becomes_a_cut_list(tmp_path, monkeypatch):
    scale_note = ("1in = 10in", 76, -7)
    sheet, client = _read(tmp_path, monkeypatch, _desk([*ALL_LABELS, scale_note]), _answer([*ALL_LABELS, scale_note]))
    assert client.prompts == [CORNER_LABELS_PROMPT], "one question is enough"
    assert client.pixels[0] > 1024 * 32 * 32, "with fewer picture tokens the model makes the places up"
    assert _cut_list(sheet) == CUT_LIST
    assert [part.name for part in (sheet, *sheet.other_parts)] == ["Desk part 1", "Desk part 2", "Desk part 3"]
    for part in (sheet, *sheet.other_parts):
        assert part.default_unit == Unit.INCH and not part.conflicts
        assert all(d.provenance == "written" and not d.needs_review and not d.check_value for d in part.views[0].dimensions)
        assert any("thickness" in m for m in part.missing_dimensions)
        assert [w for w in part.warnings if "turned over" in w] == part.warnings
    again = DrawingBlueprint.from_json(sheet.to_json())
    assert again.to_dict() == sheet.to_dict()


@pytest.mark.parametrize("flip", [(True, False), (True, True)])
def test_a_mirrored_sheet_gives_the_same_boards(tmp_path, monkeypatch, flip):
    sheet, _ = _read(tmp_path, monkeypatch, _desk(ALL_LABELS, flip=flip), _answer(ALL_LABELS, flip=flip))
    assert _cut_list(sheet) == CUT_LIST


def test_a_misread_size_is_asked_again_in_a_larger_picture(tmp_path, monkeypatch):
    wrong = [("5.2\"" if (text, x) == ('52"', 8) else text, x, y) for text, x, y in ALL_LABELS]
    sheet, client = _read(tmp_path, monkeypatch, _desk(ALL_LABELS), _answer(wrong), _answer(ALL_LABELS))
    assert not client.answers and client.pixels[1] > 1.5 * client.pixels[0]
    assert _cut_list(sheet) == CUT_LIST and not any("add up" in w for w in sheet.warnings)


def test_a_size_that_stays_misread_is_reported_and_marked(tmp_path, monkeypatch):
    wrong = [("50\"" if (text, x) == ('52"', 8) else text, x, y) for text, x, y in ALL_LABELS]
    sheet, _ = _read(tmp_path, monkeypatch, _desk(ALL_LABELS), _answer(wrong), _answer(wrong))
    assert _cut_list(sheet) == CUT_LIST, "the other sizes confirm each other"
    assert any("do not add up" in w and "50" in w for w in sheet.warnings)
    assert all(d.check_value for d in sheet.views[0].dimensions)


def test_labels_on_empty_paper_are_left_out(tmp_path, monkeypatch):
    stuck = [('4"', 40, 30 + 3 * k) for k in range(12)]  # nothing is written there
    sheet, client = _read(tmp_path, monkeypatch, _desk(ALL_LABELS), _answer([*ALL_LABELS, *stuck]))
    assert _cut_list(sheet) == CUT_LIST and len(client.prompts) == 1
    assert not any("not used" in w for w in sheet.warnings)


def test_sizes_that_are_not_written_are_worked_out(tmp_path, monkeypatch):
    few = [('64"', 32, -5), ('4"', 67, 2), ('8"', 67, 8), ('4"', 67, 14)]
    sheet, _ = _read(tmp_path, monkeypatch, _desk(few), _answer(few))
    assert _cut_list(sheet) == CUT_LIST
    by_kind = {d.kind: d for d in sheet.other_parts[0].views[0].dimensions}
    assert by_kind["height"].provenance == "written"
    assert by_kind["width"].provenance == by_kind["length"].provenance == "inferred"
    assert "sizes" in by_kind["width"].note


def test_arms_of_different_length_give_boards_for_each_arm(tmp_path, monkeypatch):
    down = [('48"', -6, 24), ('44"', 2, 26), ('36"', 8, 30), ('32"', 21, 32)]
    labels = [*ARM_ACROSS, *down, *PLANKS]
    sheet, _ = _read(tmp_path, monkeypatch, _desk(labels, arms=(64, 48)), _answer(labels))
    assert _cut_list(sheet) == [
        (1, 4.0, 64.0, 60.0), (1, 4.0, 48.0, 44.0),
        (1, 8.0, 60.0, 52.0), (1, 8.0, 44.0, 36.0),
        (1, 4.0, 52.0, 48.0), (1, 4.0, 36.0, 32.0),
    ]  # fmt: skip


def test_a_corner_without_a_joint_line_is_mentioned(tmp_path, monkeypatch):
    sheet, _ = _read(tmp_path, monkeypatch, _desk(ALL_LABELS, miter=False), _answer(ALL_LABELS))
    assert _cut_list(sheet) == CUT_LIST
    assert any("No slanted joint" in w for w in sheet.warnings)


def test_without_any_size_the_sheet_goes_to_the_plain_reader(tmp_path, monkeypatch):
    _sheet, client = _read(tmp_path, monkeypatch, _desk([]), *[[]] * 6)
    assert client.prompts[:3] == [CORNER_LABELS_PROMPT, CORNER_LABELS_PROMPT, LABELS_PROMPT]


@pytest.fixture()
def desk(tmp_path, monkeypatch) -> DrawingBlueprint:
    return _read(tmp_path, monkeypatch, _desk(ALL_LABELS), _answer(ALL_LABELS))[0]


def test_the_miter_stays_at_45_degrees_when_a_size_is_changed(desk):
    view = desk.views[0]
    set_view_overall_size(view, "x", 70.0 * IN)
    assert _cut_list(desk)[0] == (2, 4.0, 70.0, 66.0)
    set_view_overall_size(view, "y", 6.0 * IN)
    assert _cut_list(desk)[0] == (2, 6.0, 70.0, 64.0)
    (x1, _), (x2, y2) = view.profile.vertices_mm[1:3]
    assert x1 - x2 == pytest.approx(y2)
    assert next(d for d in view.dimensions if d.kind == "length").provenance == "inferred"
    assert not recheck_blueprint_after_edit(desk).conflicts
    set_view_overall_size(view, "x", 5.0 * IN)
    assert [c.code for c in recheck_blueprint_after_edit(desk).conflicts] == ["board_too_short"]


def test_the_board_is_built_in_3d_with_its_slanted_end(desk):
    for part, (_count, width, long_edge, short_edge) in zip((desk, *desk.other_parts), CUT_LIST):
        doc = ingest_to_part_document(blueprint_view_to_ingest_result(part.views[0], part_thickness_mm=IN), mode="drive")
        volume = doc.rebuild().metrics.volume_mm3 / IN**3
        assert volume == pytest.approx(0.5 * (long_edge + short_edge) * width, rel=1e-3)


def test_versions_and_drawing_keep_the_board(desk):
    bundle = generate_drawing_variants(desk)
    assert bundle.recommended_variant_id == "v1_literal"
    for variant in bundle.variants:
        assert len(variant.blueprint.views[0].profile.vertices_mm) == 4
        assert _cut_list(variant.blueprint)[0] == CUT_LIST[0]
    svg = render_blueprint_sheet_svg(desk)
    assert svg.count("data-short-edge") == 1
    for text in ("64&quot;", "60&quot;", "4&quot;", "Make 2", "BOARD, ONE END CUT AT 45°"):
        assert text in svg, text
