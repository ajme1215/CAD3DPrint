"""What the review of the review fixes found (2026-12-25): shapes drawn with the Line tool, a second hole, sizes that were dropped."""

from __future__ import annotations

import math
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from assistant.order import EVENLY, check
from cad_core import Length, PartDocument
from cad_core.modeling.features import ExtrudeFeature, OperationType, SketchFeature
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.constraints import CoincidentConstraint
from cad_core.sketch.editor import dimension_value
from cad_core.sketch.solver import Sketch
from tests.test_helper_order import form, keys
from tests.test_layout_review import win  # noqa: F401

M, C, R, T = "middle", "each_corner", "row", dict(depth="through")
ASKED = {"words", "number", "confirm", "screw", "recess"}


def volume(s):
    doc = PartDocument("F")
    doc.add_feature(SketchFeature("s", "S", SketchPlane.XY(), s))
    doc.add_feature(ExtrudeFeature("e", "E", "s", Length.from_mm(1), operation=OperationType.NEW_BODY))
    return doc.rebuild().metrics.volume_mm3


def by_lines(s, *corners):
    """As the Line tool draws: every line has two points of its own, held together by Coincident."""
    lines = [s.add_line(s.add_point(*a), s.add_point(*b)) for a, b in zip(corners, corners[1:] + corners[:1])]
    for a, b in zip(lines, lines[1:] + lines[:1]):
        s.add_constraint(CoincidentConstraint(f"c{len(s.constraints)}", b.start_id, a.end_id))


@pytest.mark.parametrize("a, b, area", [
    ([(9, 7), (19, 7), (19, 11), (9, 11)], [(9, 11), (10, 11), (10, 21), (9, 21)], 50),  # side by side
    ([(0, 0), (10, 0), (10, 10), (0, 10)], [(10, 10), (20, 10), (20, 20), (10, 20)], 200),  # only a corner
    ([(8, 0), (11, 0), (11, 3), (10, 3), (10, 5), (8, 5)], [(11, 3), (26, 3), (26, 18), (11, 18)], 238),
])
def test_1_touching_shapes_drawn_with_the_line_tool(a, b, area):
    s = Sketch()
    by_lines(s, *a)
    by_lines(s, *b)
    assert volume(s) == pytest.approx(area)


@pytest.mark.parametrize("text", [
    "5 mm hole in the middle, through, hole 10 mm from the left edge",
    "hole in the middle 5 mm through, hole 20 mm from the front edge",
    "big hole in the middle, small hole 10 mm from the left edge, 5 mm, through",
])
def test_2_a_second_hole_without_an_article(text):
    assert ASKED & set(keys(check(text, form(size="5 mm", place=M, **T))))


@pytest.mark.parametrize("text", ["three equally sized 5 mm holes in a row, through", "three equally big 5 mm holes in a line, through"])
def test_3_equally_big_is_not_spread_evenly(text):
    assert check(text, form(size="5 mm", place=R, **T)).spacing != EVENLY


@pytest.mark.parametrize("typed", ["0", "-5"])
def test_4_finish_says_why_a_size_is_refused(win, typed):
    win.edit_sketch("sk_1")
    size = next(c for c in win.sketch_session.sketch.constraints if dimension_value(c))
    win.edit_dimension_inline(size.id)
    QTest.keyClick(win.inline_editor, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClicks(win.inline_editor, typed)
    win.finish_sketch()
    assert win.sketch_state == "editing", win._status_label.text()


def test_5_a_hole_that_touches_the_rim_with_an_arc_first():
    s = Sketch()
    s.add_circle(s.add_point(10, 0), 4)
    a, b = s.add_point(12, 0), s.add_point(14, 0)
    s.add_arc(s.add_point(13, 0), b, a)
    s.add_line(a, b)
    assert volume(s) == pytest.approx(16 * math.pi - math.pi / 2)


def test_6_evenly_spaced_at_20_mm():
    q = next(q for q in check("three 5 mm holes evenly spaced at 20 mm from left to right, through", form(size="5 mm", place=R, **T)).questions() if q.key == "number")
    assert "distance from middle to middle" in q.choices


def test_7_the_typed_depth_of_the_counterbore_can_be_used():
    q = next(q for q in check("M4 hole in the middle, 10 mm deep, counterbore 4 mm deep", form(size="M4", depth="10 mm", place=M)).questions() if q.key == "number")
    assert "depth for the screw head" in q.choices


@pytest.mark.parametrize("noun", ["countersink", "counterbore"])
def test_8_the_screw_after_the_head(noun):
    assert check(f"hole with a {noun} M4 in the middle, through", form(size="M4", place=M, **T)).ready


@pytest.mark.parametrize("text, size", [
    ("add a new countersunk M4 hole in the middle, through", "M4"), ("drill another counterbored M4 hole in the middle, through", "M4"),
    ("one countersunk M4 hole in the middle, through", "M4"),
])
def test_9_no_needless_question(text, size):
    assert check(text, form(size=size, place=M, **T)).ready


def test_9b_a_9_mm_wide_countersink():
    assert check("4 mm hole in the middle with a 9 mm wide countersink, through", form(size="4 mm", place=M, **T)).ready


def test_whose_depth_is_asked_when_nothing_parts_the_two():
    order = check("M6 hole in the middle 11 mm deep counterbore 12 mm", form(size="M6", depth="11 mm", place=M))
    assert order.rim_depth is None and "confirm" in keys(order)
    assert check("M6 hole in the middle with a 4 mm deep counterbore, through", form(size="M6", place=M, **T)).rim_depth == 4


def test_10_a_hole_drawn_twice():
    s = Sketch()
    s.add_rectangle(0, 0, 20, 20)
    s.add_circle(s.add_point(10, 10), 5)
    s.add_circle(s.add_point(10, 10), 5)
    assert volume(s) == pytest.approx(400 - 25 * math.pi)


def test_12_one_touching_hole_of_400_is_not_slow():
    from cad_core.sketch.wire_builder import sketch_to_faces
    s = Sketch()
    s.add_rectangle(0, 0, 202, 202)
    for i in range(400):
        s.add_circle(s.add_point(*((6 + 10 * (i % 20), 6 + 10 * (i // 20)) if i else (5, 5))), 4 if i else 5)
    start = time.perf_counter()
    sketch_to_faces(s, SketchPlane.XY())
    assert time.perf_counter() - start < 1.0
