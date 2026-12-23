"""Paper-sketch label reading: parser, glyph-shape digit check, placement binding, sanity check, review dialog
and golden photos (IMG_5988 / IMG_5991 / IMG_5992). Zero AI / ML: OpenCV + Tesseract only."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from cad_core import Unit
from sketch_ingest import (
    DimensionBinding,
    DimensionCallout,
    IngestResult,
    SketchIngestPipeline,
    SketchToCadBinder,
    VectorCircle,
    VectorLine,
    bind_labels,
    get_tesseract_status,
    sanity_check_callouts,
    split_label_text,
)
from sketch_ingest.label_ocr import (
    GlyphShape,
    fix_digit_shapes,
    glyph_shapes,
    join_split_reads,
    parse_tsv_pages,
)
from sketch_ingest.ocr_dimensions import consolidate_reads, parse_dimension_text

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
IMG_5992 = FIXTURES / "IMG_5992.jpg"
IMG_5991 = FIXTURES / "sample_hand_sketch.jpg"  # the same photo as IMG_5991.jpg in the repo root
IMG_5988 = ROOT / "IMG_5988.jpeg"


# ---------------------------------------------------------------------------------------------------------------
# Parsing: number / unit / prefix split, confusions only inside the number, merged digit gaps
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value", "unit", "prefix", "has_unit"),
    [
        ("50mm", 50.0, Unit.MM, "", True),
        ("50 mm", 50.0, Unit.MM, "", True),
        ("80 MM", 80.0, Unit.MM, "", True),
        ("10mm DIA", 10.0, Unit.MM, "diameter", True),
        ("10MMDIA", 10.0, Unit.MM, "diameter", True),
        ("Ø10", 10.0, Unit.MM, "diameter", False),
        ("DIA 10", 10.0, Unit.MM, "diameter", False),
        ("R5", 5.0, Unit.MM, "radius", False),
        ("2.5 cm", 25.0, Unit.MM, "", True),
        ('3/4"', 0.75, Unit.INCH, "", True),
    ],
)
def test_split_label_text_number_unit_and_prefix(text, value, unit, prefix, has_unit):
    parts = split_label_text(text)
    assert parts is not None
    assert parts.value == pytest.approx(value)
    assert parts.unit == unit
    assert parts.prefix == prefix
    assert parts.has_unit == has_unit


def test_split_label_text_fixes_confusions_only_in_the_number():
    # O / Q -> 0, S -> 5, l / I -> 1, B -> 8 inside the number, each counted as a fix (=> ambiguous)
    for text, value, fixes in (("SO mm", 50.0, 2), ("lO mm", 10.0, 2), ("B0 mm", 80.0, 1), ("8O mm", 80.0, 1)):
        parts = split_label_text(text)
        assert parts is not None and parts.value == pytest.approx(value) and parts.fixes == fixes, text
        parsed = parse_dimension_text(text)
        assert parsed is not None and parsed.ambiguous
    # the unit is never turned into digits: "80 mrn" is 80 mm (a misread unit), not 80 + digits
    parts = split_label_text("80 mrn")
    assert parts is not None and parts.value == pytest.approx(80.0) and parts.unit == Unit.MM and parts.unit_misread
    # and the DIA suffix stays a word: "1OMM pi" (OCR of "10MM DIA") is a 10 mm diameter
    parts = split_label_text("1OMM pi")
    assert parts is not None and parts.value == pytest.approx(10.0) and parts.prefix == "diameter"


def test_split_label_text_merges_digits_split_by_a_space():
    parts = split_label_text("5 0 mm")
    assert parts is not None and parts.value == pytest.approx(50.0) and parts.fixes == 1
    # the old failure: "GS 5 0 QO" is not a number (it used to become 5.0, or 655000)
    assert split_label_text("GS 5 0 QO") is None


def test_split_label_text_fragments_and_multiplicity():
    dia = split_label_text("DIA")
    assert dia is not None and dia.value is None and dia.prefix == "diameter"
    unit = split_label_text("mm")
    assert unit is not None and unit.value is None and unit.has_unit
    four = split_label_text("4x Ø8.5")
    assert four is not None and four.multiplicity == 4 and four.value == pytest.approx(8.5)


def test_consolidate_reads_prefers_clean_reads_with_a_unit():
    lr = consolidate_reads([("GS 5 0 QO", 0.30), ("50 mm", 0.60), ("5O mm", 0.50), ("7", 0.20)])
    assert lr is not None and lr.value == pytest.approx(50.0) and lr.has_unit
    assert lr.candidates[0] == pytest.approx(50.0)


def test_parse_tsv_pages_joins_words_per_page():
    head = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
    rows = [
        "5\t1\t1\t1\t1\t1\t0\t0\t10\t10\t90.0\t80",
        "5\t1\t1\t1\t1\t2\t0\t0\t10\t10\t60.0\tmm",
        "4\t2\t1\t1\t1\t0\t0\t0\t10\t10\t-1\t",
        "5\t2\t1\t1\t1\t1\t0\t0\t10\t10\t50.0\tDIA",
    ]
    pages = parse_tsv_pages("\n".join([head, *rows]))
    assert pages[1][0] == "80 mm" and pages[1][1] == pytest.approx(0.75)
    assert pages[2] == ("DIA", pytest.approx(0.5))


# ---------------------------------------------------------------------------------------------------------------
# Glyph-shape digit check (OpenCV): two stacked loops = 8, a thin loop-less glyph = 1
# ---------------------------------------------------------------------------------------------------------------


def _glyph_ink(ch: str, *, rotate90: bool = False) -> np.ndarray:
    img = np.zeros((90, 70), np.uint8)
    cv2.putText(img, ch, (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 5, cv2.LINE_8)
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE) if rotate90 else img


def test_glyph_shapes_tell_an_eight_from_a_slashed_zero():
    eight = glyph_shapes(_glyph_ink("8"), 5.0)
    assert len(eight) == 1 and eight[0].loops == 2 and eight[0].stacked
    assert glyph_shapes(_glyph_ink("8", rotate90=True), 5.0)[0].stacked  # rotation independent
    zero = glyph_shapes(_glyph_ink("0"), 5.0)  # the Hershey zero is slashed: two loops side by side
    assert len(zero) == 1 and zero[0].loops == 2 and not zero[0].stacked
    hand_one = np.zeros((90, 70), np.uint8)
    cv2.line(hand_one, (30, 12), (38, 78), 255, 6)  # a hand-written 1: a slightly slanted bar
    one = glyph_shapes(hand_one, 5.0)
    assert one[0].loops == 0 and one[0].thinness <= 0.4


def test_fix_digit_shapes_only_touches_the_leading_number():
    eight = GlyphShape(2, 0.7, True)
    slashed_zero = GlyphShape(2, 0.7, False)
    zero = GlyphShape(1, 0.7, False)
    bar = GlyphShape(0, 0.2, False)
    m = GlyphShape(0, 0.8, False)
    assert fix_digit_shapes("60 MM", [eight, zero, m, m]) == "80 MM"
    assert fix_digit_shapes("50 mm", [GlyphShape(0, 0.7, False), slashed_zero, m, m]) == "50 mm"
    assert fix_digit_shapes("40MM", [bar, zero, m, m]) == "10MM"
    assert fix_digit_shapes("7 x", [bar]) == "7 x"  # a lone stroke is not promoted to a "1"
    assert fix_digit_shapes("DIA 10", [zero, bar, m, bar, zero]) == "DIA 10"  # never the prefix
    assert fix_digit_shapes("1234", [bar]) == "1234"  # more characters than glyphs: unchanged


# ---------------------------------------------------------------------------------------------------------------
# Placement drives binding; similar holes; sanity check
# ---------------------------------------------------------------------------------------------------------------

# An 80 x 50 rectangle (mm, Y up) on a 100 px tall "image" at 1 mm / px: px y = 100 - y_mm.
RECT = [
    VectorLine("bottom", (0.0, 0.0), (80.0, 0.0)),
    VectorLine("right", (80.0, 0.0), (80.0, 50.0)),
    VectorLine("top", (80.0, 50.0), (0.0, 50.0)),
    VectorLine("left", (0.0, 50.0), (0.0, 0.0)),
]


def _callout(cid: str, value: float, bbox: tuple[int, int, int, int], **kw) -> DimensionCallout:
    return DimensionCallout(cid, kw.pop("raw", f"{value:g} mm"), value, Unit.MM, bbox, **kw)


def test_placement_binds_text_under_an_edge_horizontal_and_beside_an_edge_vertical():
    callouts = [
        _callout("w", 80.0, (30, 103, 20, 6)),  # under the bottom edge
        _callout("h", 50.0, (84, 72, 12, 6)),  # right of the right edge
        _callout("depth", 20.0, (200, 10, 14, 6)),  # beside nothing: a depth note
    ]
    _, bindings = bind_labels(callouts, RECT, [], [], mm_per_px=1.0, image_height_px=100.0)
    by_c = {b.callout_id: b for b in bindings}
    assert (by_c["w"].target_primitive_id, by_c["w"].kind) == ("bottom", "horizontal_distance")
    assert (by_c["h"].target_primitive_id, by_c["h"].kind) == ("right", "vertical_distance")
    assert "depth" not in by_c


def test_one_dia_label_applies_to_all_similar_holes():
    circles = [VectorCircle(f"c{i}", (x, y), 5.0) for i, (x, y) in enumerate([(10, 10), (70, 10), (10, 40), (70, 40)])]
    callouts = [_callout("d", 10.0, (14, 52, 14, 5), prefix="diameter", raw="10mm DIA")]
    out, bindings = bind_labels(callouts, RECT, circles, [], mm_per_px=1.0, image_height_px=100.0)
    dia = [b for b in bindings if b.kind == "diameter"]
    assert sorted(b.target_primitive_id for b in dia) == ["c0", "c1", "c2", "c3"]
    copies = [c for c in out if c.id != "d"]
    assert len(copies) == 3 and all(c.value == 10.0 and "Not labeled" in c.note for c in copies)


def test_sanity_check_flags_a_read_that_does_not_fit_the_drawing_and_suggests_the_closest_read():
    # the IMG_5992 failure: 80 read fine, 50 read as 5 (other reads: 50) on a 1.6 : 1 rectangle
    callouts = [
        _callout("w", 80.0, (30, 103, 20, 6), confidence=0.8, candidates=(80.0,)),
        _callout("h", 5.0, (84, 72, 12, 6), confidence=0.9, candidates=(5.0, 50.0)),
    ]
    bindings = [
        DimensionBinding("w", "bottom", "horizontal_distance", name="w"),
        DimensionBinding("h", "right", "vertical_distance", name="h"),
    ]
    out = {c.id: c for c in sanity_check_callouts(callouts, bindings, RECT)}
    assert not out["w"].check_value
    assert out["h"].check_value and out["h"].needs_review
    assert out["h"].suggested_value == pytest.approx(50.0)
    assert out["h"].note.startswith("Check value")


def test_sanity_check_flags_both_labels_when_no_other_read_decides():
    callouts = [
        _callout("w", 60.0, (30, 103, 20, 6), confidence=0.93, candidates=(60.0,)),
        _callout("h", 5.0, (84, 72, 12, 6), confidence=0.78, candidates=(5.0,)),
    ]
    bindings = [
        DimensionBinding("w", "bottom", "horizontal_distance", name="w"),
        DimensionBinding("h", "right", "vertical_distance", name="h"),
    ]
    out = sanity_check_callouts(callouts, bindings, RECT)
    assert all(c.check_value and c.suggested_value is None for c in out)
    # reads that fit the drawing are left alone
    ok = [dataclass_replace(callouts[0], value=80.0), dataclass_replace(callouts[1], value=50.0)]
    assert not any(c.check_value for c in sanity_check_callouts(ok, bindings, RECT))


def test_sanity_check_flags_a_hole_read_that_disagrees_with_its_similar_holes():
    circles = [VectorCircle(f"c{i}", (x, 10.0), 5.0) for i, x in enumerate([10.0, 30.0, 50.0, 70.0])]
    callouts = [
        _callout(f"d{i}", v, (int(10 + 20 * i), 80, 10, 5), prefix="diameter", confidence=0.5)
        for i, v in enumerate([10.0, 10.0, 10.0, 40.0])
    ]
    bindings = [DimensionBinding(f"d{i}", f"c{i}", "diameter", name=f"d{i}") for i in range(4)]
    out = {c.id: c for c in sanity_check_callouts(callouts, bindings, RECT, circles=circles)}
    assert [out[f"d{i}"].check_value for i in range(4)] == [False, False, False, True]
    assert out["d3"].suggested_value == pytest.approx(10.0)


def dataclass_replace(c: DimensionCallout, **kw) -> DimensionCallout:
    import dataclasses

    return dataclasses.replace(c, **kw)


def test_binder_skips_check_value_callouts():
    ingest = IngestResult(
        lines=list(RECT),
        callouts=[
            DimensionCallout("w", "80 mm", 80.0, Unit.MM, (0, 0, 0, 0)),
            DimensionCallout("h", "5 mm", 5.0, Unit.MM, (0, 0, 0, 0), check_value=True, suggested_value=50.0),
        ],
        bindings=[
            DimensionBinding("w", "bottom", "horizontal_distance", name="w"),
            DimensionBinding("h", "right", "vertical_distance", name="h"),
        ],
    )
    sk = SketchToCadBinder().bind(ingest)
    names = {getattr(c, "name", None) for c in sk.constraints}
    assert "w" in names and "h" not in names


# ---------------------------------------------------------------------------------------------------------------
# Review dialog: red "Check value", Use Suggested Value, unbound labels keep an empty target
# ---------------------------------------------------------------------------------------------------------------


def test_review_dialog_shows_check_value_and_applies_the_suggestion():
    from ui_desktop.app import create_application
    from ui_desktop.sketch_import_dialog import SketchImportDialog

    create_application([])
    res = IngestResult(
        lines=list(RECT),
        callouts=[
            DimensionCallout("w", "80mm", 80.0, Unit.MM, (30, 103, 20, 6), confidence=0.8),
            DimensionCallout(
                "h", "5 mm", 5.0, Unit.MM, (84, 72, 12, 6), confidence=0.9, needs_review=True, check_value=True,
                suggested_value=50.0, candidates=(5.0, 50.0), note="Check value: read 5 mm, but the drawing suggests about 50 mm.",
            ),
            DimensionCallout("depth", "20MM", 20.0, Unit.MM, (200, 10, 14, 6), confidence=0.6),
        ],
        bindings=[
            DimensionBinding("w", "bottom", "horizontal_distance", name="w"),
            DimensionBinding("h", "right", "vertical_distance", name="h"),
        ],
        mm_per_px=1.0,
        image_width_px=240,
        image_height_px=100,
    )
    dlg = SketchImportDialog()
    dlg.ingest_result = res
    dlg._populate_dimension_table()
    dlg._redraw_preview()
    dlg._reset_history()
    tbl = dlg._dim_table
    rows = {tbl.item(r, 0).text(): r for r in range(tbl.rowCount())}

    assert tbl.cellWidget(rows["depth"], 5).currentText() == ""  # unbound stays unbound
    assert tbl.cellWidget(rows["w"], 5).currentText() == "bottom"
    st = tbl.item(rows["h"], 6)
    assert st.text().startswith("Check value") and "50" in st.text()
    assert "drawing suggests" in st.toolTip()
    assert st.foreground().color().red() > 200 and st.foreground().color().green() < 160

    tbl.selectRow(rows["h"])
    assert dlg._btn_use_suggested.isEnabled()
    assert dlg.use_suggested_value()
    assert tbl.item(rows["h"], 2).text() == "50.000"
    assert not tbl.item(rows["h"], 6).text().startswith("Check value")
    assert not dlg._btn_use_suggested.isEnabled()

    dlg.undo()  # the flag is part of the undo snapshot
    rows = {tbl.item(r, 0).text(): r for r in range(tbl.rowCount())}
    assert tbl.item(rows["h"], 6).text().startswith("Check value")
    assert tbl.item(rows["h"], 2).text() == "5.000"
    dlg.close()


# ---------------------------------------------------------------------------------------------------------------
# Golden photos. Expected labels (what is written on the paper):
#   IMG_5992: 80 mm under the bottom edge, 50 mm beside the right edge.
#   IMG_5991: 80 mm bottom, 50 mm right, "10mm DIA" on the four holes, 20 mm depth (no edge).
#   IMG_5988: 80 mm bottom, 50 mm right, "10mm DIA" on a hole, 20 mm depth (no edge).
# Each label scores: correct (right value and binding), flagged (red "Check value": the user must confirm),
# wrong (a wrong value / binding that would silently drive geometry) or missed. Tesseract on handwriting is the
# limit, so not every label is read; the hard requirement is that nothing wrong drives the geometry unflagged.
# ---------------------------------------------------------------------------------------------------------------


def _edge(lines: list[VectorLine], which: str) -> VectorLine:
    def mid(ln: VectorLine) -> tuple[float, float]:
        return (0.5 * (ln.start_mm[0] + ln.end_mm[0]), 0.5 * (ln.start_mm[1] + ln.end_mm[1]))

    horiz = [ln for ln in lines if abs(ln.end_mm[0] - ln.start_mm[0]) > abs(ln.end_mm[1] - ln.start_mm[1])]
    vert = [ln for ln in lines if ln not in horiz]
    if which == "bottom":
        return min(horiz, key=lambda ln: mid(ln)[1])
    return max(vert, key=lambda ln: mid(ln)[0])


def _score(callouts, bindings, lines, circles, expected) -> dict[str, list[str]]:
    """expected: list of (name, value, kind, where) with where in bottom / right / holes / unbound."""
    by_id = {c.id: c for c in callouts}
    score: dict[str, list[str]] = {"correct": [], "flagged": [], "wrong": [], "missed": []}
    used: set[str] = set()
    for name, value, kind, where in expected:
        if where in ("bottom", "right"):
            target = _edge(lines, where).id if lines else None
            hits = [b for b in bindings if b.target_primitive_id == target and b.kind == kind]
            if not hits:
                score["missed"].append(name)
                continue
            for b in hits:
                c = by_id[b.callout_id]
                used.add(b.callout_id)
                ok = c.value == pytest.approx(value)
                score["flagged" if c.check_value else "correct" if ok else "wrong"].append(f"{name}={c.value:g}")
        elif where == "holes":
            for cr in circles:
                hit = next((b for b in bindings if b.target_primitive_id == cr.id and b.kind == "diameter"), None)
                if hit is None:
                    score["missed"].append(f"{name}@{cr.id}")
                    continue
                c = by_id[hit.callout_id]
                used.add(hit.callout_id)
                ok = c.value == pytest.approx(value)
                fixed = c.suggested_value is not None and c.suggested_value == pytest.approx(value)
                key = "correct" if ok and not c.check_value else "flagged" if c.check_value and (ok or fixed) else "wrong"
                score[key].append(f"{name}@{cr.id}={c.value:g}")
        else:  # unbound depth note
            hits = [c for c in callouts if c.value == pytest.approx(value) and c.prefix == ""]
            bound = {b.callout_id for b in bindings}
            if not hits:
                score["missed"].append(name)
            elif any(c.id not in bound for c in hits):
                score["correct"].append(name)
                used.update(c.id for c in hits)
            else:
                score["wrong"].append(name)
    # any other unflagged binding drives geometry with a value nobody wrote there
    for b in bindings:
        c = by_id[b.callout_id]
        if b.callout_id not in used and not c.check_value:
            score["wrong"].append(f"stray {c.value:g}->{b.target_primitive_id}")
    print(" | ".join(f"{k}: {len(v)} {v}" for k, v in score.items()))
    return score


requires_tesseract = pytest.mark.skipif(not get_tesseract_status().available, reason="Tesseract OCR not installed")


@pytest.fixture(scope="module")
def photo_results() -> dict[str, IngestResult]:
    pipe = SketchIngestPipeline()
    return {name: pipe.run(path) for name, path in (("5992", IMG_5992), ("5991", IMG_5991), ("5988", IMG_5988))}


@requires_tesseract
def test_golden_img_5992_reads_and_binds_both_dimensions(photo_results):
    res = photo_results["5992"]
    score = _score(
        res.callouts, res.bindings, res.lines, res.circles,
        [("80", 80.0, "horizontal_distance", "bottom"), ("50", 50.0, "vertical_distance", "right")],
    )
    assert score["wrong"] == [] and score["flagged"] == []
    assert sorted(score["correct"]) == ["50=50", "80=80"]


@requires_tesseract
def test_golden_img_5991_holes_bottom_edge_and_depth_note(photo_results):
    res = photo_results["5991"]
    assert len(res.circles) == 4
    score = _score(
        res.callouts, res.bindings, res.lines, res.circles,
        [
            ("80", 80.0, "horizontal_distance", "bottom"),
            ("50", 50.0, "vertical_distance", "right"),
            ("10DIA", 10.0, "diameter", "holes"),
            ("20", 20.0, "", "unbound"),
        ],
    )
    assert score["wrong"] == []
    assert "80=80" in score["correct"] and "20" in score["correct"]
    # every hole is bound; each one reads 10 or is flagged red with 10 as the suggestion
    assert not any(m.startswith("10DIA") for m in score["missed"])
    assert sum(s.startswith("10DIA") for s in score["correct"]) >= 2
    assert len(score["correct"]) >= 4


@requires_tesseract
def test_golden_img_5988_reads_with_a_hand_measured_outline(photo_results):
    """IMG_5988's outline has pen gaps and is not vectorized, so the binding is checked against the outline
    measured by hand on the preprocessed image (corners in px)."""
    res = photo_results["5988"]
    values = sorted(c.value for c in res.callouts)
    assert 50.0 in values  # "50 mm" beside the right edge is read
    h, k = float(res.image_height_px), float(res.mm_per_px)
    corners_px = [(255, 350), (875, 342), (930, 683), (265, 725)]  # TL, TR, BR, BL
    pts = [(x * k, (h - y) * k) for x, y in corners_px]
    outline = [
        VectorLine("top", pts[0], pts[1]),
        VectorLine("right", pts[1], pts[2]),
        VectorLine("bottom", pts[2], pts[3]),
        VectorLine("left", pts[3], pts[0]),
    ]
    callouts, bindings = bind_labels(
        [dataclass_replace(c, check_value=False, suggested_value=None, note="") for c in res.callouts],
        outline, [], [], mm_per_px=k, image_height_px=h,
    )
    callouts = sanity_check_callouts(callouts, bindings, outline)
    score = _score(
        callouts, bindings, outline, [],
        [
            ("80", 80.0, "horizontal_distance", "bottom"),
            ("50", 50.0, "vertical_distance", "right"),
            ("20", 20.0, "", "unbound"),
        ],
    )
    assert score["wrong"] == []
    by_c = {b.callout_id: b for b in bindings}
    fifty = next(c for c in callouts if c.value == 50.0)
    assert (by_c[fifty.id].target_primitive_id, by_c[fifty.id].kind) == ("right", "vertical_distance")
    assert any(b.target_primitive_id == "bottom" and b.kind == "horizontal_distance" for b in bindings)


def test_review_dialog_keeps_check_value_through_generate():
    """Code review: _sync_table_into_result rebuilt every callout without its red "Check value" flag, so an
    untouched doubtful read drove the geometry when the model was generated from the dialog."""
    from ui_desktop.app import create_application
    from ui_desktop.sketch_import_dialog import SketchImportDialog

    create_application([])
    res = IngestResult(
        lines=list(RECT),
        callouts=[
            DimensionCallout("w", "80mm", 80.0, Unit.MM, (30, 103, 20, 6), confidence=0.8),
            DimensionCallout(
                "h", "5 mm", 5.0, Unit.MM, (84, 72, 12, 6), confidence=0.9, needs_review=True, check_value=True,
                suggested_value=50.0, candidates=(5.0, 50.0), note="Check value: read 5 mm.",
            ),
        ],
        bindings=[
            DimensionBinding("w", "bottom", "horizontal_distance", name="w"),
            DimensionBinding("h", "right", "vertical_distance", name="h"),
        ],
        mm_per_px=1.0,
        image_width_px=240,
        image_height_px=100,
    )
    dlg = SketchImportDialog()
    dlg.ingest_result = res
    dlg._populate_dimension_table()
    dlg._sync_table_into_result()
    out = {c.id: c for c in dlg.ingest_result.callouts}
    assert out["h"].check_value and out["h"].suggested_value == pytest.approx(50.0)
    assert not out["w"].check_value
    # once the user applies a value, the flag is gone and the value counts
    tbl = dlg._dim_table
    rows = {tbl.item(r, 0).text(): r for r in range(tbl.rowCount())}
    assert dlg.use_suggested_value(rows["h"])
    dlg._sync_table_into_result()
    out = {c.id: c for c in dlg.ingest_result.callouts}
    assert not out["h"].check_value and out["h"].value == pytest.approx(50.0)
    dlg.close()


def test_consolidate_reads_converts_the_value_when_it_borrows_a_unit():
    """Code review: a unitless best read took another read's unit but kept its own number (25.4 -> 25.4 in)."""
    from cad_core.units import Length

    lb = consolidate_reads([("25.4", 0.9), ('1"', 0.5)], Unit.MM)
    assert lb is not None and lb.value is not None
    assert Length.from_value(lb.value, lb.unit).mm == pytest.approx(25.4)


# ---------------------------------------------------------------------------------------------------------------
# The number read apart from its unit, and the loop check that tells a 0 from a 6 / 9
# ---------------------------------------------------------------------------------------------------------------


def _hand_digit(ch: str) -> np.ndarray:
    """A pen-drawn 0 (one loop filling it) or 6 (a loop in its lower half, a tail above)."""
    img = np.zeros((130, 90), np.uint8)
    if ch == "0":
        cv2.ellipse(img, (45, 65), (24, 42), 0, 0, 360, 255, 6)
    else:
        cv2.ellipse(img, (45, 82), (24, 25), 0, 0, 360, 255, 6)
        cv2.ellipse(img, (62, 82), (42, 68), 0, 180, 250, 255, 6)
    return img


def test_a_loop_that_fills_the_glyph_is_a_zero_and_a_low_loop_is_not():
    for turn in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        zero, six = _hand_digit("0"), _hand_digit("6")
        if turn is not None:
            zero, six = cv2.rotate(zero, turn), cv2.rotate(six, turn)
        (z,), (s,) = glyph_shapes(zero, 6.0), glyph_shapes(six, 6.0)
        assert z.loops == 1 and z.loop_fills
        assert s.loops == 1 and not s.loop_fills


def test_fix_digit_shapes_reads_a_filled_loop_as_zero_and_two_stacked_loops_as_eight():
    five = GlyphShape(0, 0.7, False)
    zero = GlyphShape(1, 0.7, False, True)
    six = GlyphShape(1, 0.7, False, False)
    eight = GlyphShape(2, 0.7, True)
    assert fix_digit_shapes("56 mm", [five, zero]) == "50 mm"
    assert fix_digit_shapes("59", [five, zero]) == "50"
    assert fix_digit_shapes("56 mm", [five, six]) == "56 mm"  # a real 6 stays a 6
    assert fix_digit_shapes("30", [eight, zero]) == "80"
    assert fix_digit_shapes("30", [five, zero]) == "30"  # a real 3 stays a 3


def test_a_number_read_apart_from_its_unit_needs_a_clean_unit_and_one_glyph_per_digit():
    five, zero, m = GlyphShape(0, 0.7, False), GlyphShape(1, 0.7, False, True), GlyphShape(0, 0.8, False)
    shapes = [five, zero, m, m]
    # the number ends where the rest is a clean unit: not inside the number ("0mm" read as "DMM"), not in the "mm"
    reads = {
        1: ([("5", 0.95)], [("DMM", 0.5), ("mm", 0.0)]),
        2: ([("56", 0.96), ("50", 0.7)], [("mm", 0.6), ("m", 0.9)]),
        3: ([("507", 0.6)], [("m", 0.9)]),
    }
    assert join_split_reads(reads, shapes) == [("50 mm", pytest.approx(0.6)), ("50 mm", pytest.approx(0.6))]
    # the fullest unit wins: "DIA" alone would leave "mm" in the number
    reads = {2: ([("50", 0.9)], [("MM DA", 0.3)]), 4: ([("5091", 0.9)], [("DA", 0.8)])}
    assert join_split_reads(reads, shapes) == [("50 mm DIA", pytest.approx(0.3))]
    # digits are never made up: two digits in one glyph, a scribble with three loops, no digits at all
    assert join_split_reads({1: ([("49", 0.5), ("10", 0.4), ("4", 0.4)], [("MM", 0.95)])}, shapes) == []
    assert join_split_reads({1: ([("3", 0.5)], [("MM", 0.95)])}, [GlyphShape(3, 0.8, False), m]) == []
    assert join_split_reads({1: ([("", 0.0)], [("MM", 0.95)])}, shapes) == []


def test_each_tesseract_launch_uses_one_thread(monkeypatch):
    """Several launches run side by side; with threads of their own they made each other wait for seconds."""
    import subprocess

    from sketch_ingest.label_ocr import TESSERACT_CONFIGS, TesseractBatchRunner

    envs = []

    class _Proc:
        def communicate(self, timeout=None):
            return b"", b""

        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: envs.append(kw["env"]) or _Proc())
    TesseractBatchRunner("tesseract").run([np.full((20, 20), 255, np.uint8)])
    assert len(envs) == len(TESSERACT_CONFIGS) and all(e["OMP_THREAD_LIMIT"] == "1" for e in envs)
