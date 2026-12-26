"""What the review of 2026-12-25 found in the reading of sentences: ordinary wishes that gave a wrong hole without a question."""

from __future__ import annotations

import pytest

from assistant.order import EVENLY, check
from tests.test_helper_order import form, keys

M, C, H, R = "middle", "each_corner", "here", "row"
T = dict(depth="through")
ASKED = {"words", "number", "confirm", "screw", "recess"}


@pytest.mark.parametrize("text, answers", [
    # 1 two holes become one
    ("a 5 mm hole in the middle, through, another 10 mm from the left edge", dict(size="5 mm", place=M, **T)),
    ("a 5 mm hole in the middle, a hole 10 mm from the left edge, through", dict(size="5 mm", place=M, **T)),
    ("a 5 mm hole 10 mm from the left edge, another 20 mm from the front edge, through", dict(size="5 mm", edge="10 mm", place="from_one_edge", **T)),
    # 2 what is said of one hole goes for all
    ("4 M4 holes in the corners, 8 mm from the edges, through, some countersunk", dict(size="M4", edge="8 mm", place=C, **T)),
    ("two M4 holes 30 mm apart, one counterbored, through", dict(size="M4", place=R, **T)),
    ("5 mm holes in the corners, 8 mm from the edges, one 3 mm deep", dict(size="5 mm", edge="8 mm", place=C)),
    # 3 a hole that is there is taken for a side, or dropped
    ("a 5 mm hole in the middle of the left hole, through", dict(size="5 mm", place=M, side="left", **T)),
    ("a 5 mm hole in the middle of the top hole, through", dict(size="5 mm", place=M, side="top", **T)),
    ("2 holes in a line with the big hole, 20 mm apart, 5 mm, through", dict(size="5 mm", place=R, **T)),
    # 4 the depth of the recess becomes the depth of the hole
    ("M5 hole in the middle, counterbore the hole 8 mm deep", dict(size="M5", depth="8 mm", place=M)),
    # 5 "not through X" puts the hole at X
    ("5 mm hole in the middle, 4 mm deep, that doesn't go through the back", dict(size="5 mm", depth="4 mm", place=M, side="back")),
    ("5 mm hole 10 mm from the left edge, not through the middle, 4 mm deep", dict(size="5 mm", depth="4 mm", edge="10 mm")),
    # 6 the length of the screw becomes the count
    ("M4 x 12 screw holes in a row, 20 mm apart, through", dict(size="M4", place=R, **T)),
    # 7 "wider" is read as "wide" (the 4B model)
    ("drill the hole in the middle 2 mm wider, through", dict(size="2 mm", place=M, **T)),
    # 8 asked for "3 mm", not for 1/4"
    ("a screw hole in the middle, 1/4 inch, through", dict(size="1/4 inch", place=M, **T)),
])
def test_it_asks(text, answers):
    order = check(text, form(**answers))
    assert ASKED & set(keys(order)), "ready without a question"


def test_no_hole_starts_on_the_side_it_must_not_go_through():
    order = check("a 5 mm hole in the middle, don't go through the bottom", form(size="5 mm", place=M, side="bottom"))
    assert order.side != "bottom" or ASKED & set(keys(order))


def test_evenly_spaced_5_mm_holes_are_5_mm_wide():
    order = check("three evenly spaced 5 mm holes, through", form(size="5 mm", place=R, **T))
    assert (order.size, order.spacing) != (None, 5)


def test_a_us_flat_head_has_82_degrees_also_with_a_typed_width():
    order = check("#8 hole in the middle with a 10 mm countersink, through", form(size="#8", place=M, **T))
    assert order.rim_angle == 82


def test_a_1_4_20_screw_gets_the_hole_of_a_1_4_screw():
    order = check("hole for a 1/4-20 screw in the middle, through", form(size="1/4-20", place=M, **T), "in")
    while order.questions():
        order = order.choose(order.questions()[0], 0)
    assert order.size > 6.35


def test_a_role_that_is_offered_can_be_chosen():
    order = check("5 mm hole in the middle with a counterbore, through, 4 mm", form(size="5 mm", place=M, **T))
    question = next(q for q in order.questions() if q.key == "number")
    for k in range(len(question.choices)):
        order.choose(question, k)


@pytest.mark.parametrize("text, screw, deep", [("M5 hole in the middle with a 10 mm deep counterbore", "M5", 10), ("M4 hole in the middle with a 6 mm deep recess for the screw head", "M4", 6)])
def test_the_depth_of_a_recess_is_not_that_of_the_hole(text, screw, deep):
    order = check(text, form(size=screw, depth=f"{deep} mm", place=M))
    assert (order.depth, order.rim_depth) == (None, deep) and keys(order) == ["depth", "rim_width"]
    usual = order.choose(order.questions()[1], 0)
    assert usual.rim_depth == deep and usual.rim_width > 7 and not usual.notes[-1].startswith("Recess")  # (it is not the usual one)


@pytest.mark.parametrize("text, answers", [
    ("5 mm holes through, one in each corner, 8 mm from the edges", dict(size="5 mm", edge="8 mm", place=C, **T)),
    ("also drill a new 5 mm hole in the middle, through", dict(size="5 mm", place=M, **T)),
    ("put one more 5 mm hole in the middle, through", dict(size="5 mm", place=M, **T)),
    ("add some 5 mm holes in the corners, 8 mm from the edges, all the way through", dict(size="5 mm", edge="8 mm", place=C, **T)),
    ("one big hole in the middle, 20 mm wide, through", dict(size="20 mm", place=M, **T)),
])
def test_ordinary_words_are_no_second_hole(text, answers):
    order = check(text, form(**answers))
    assert not ASKED & set(keys(order)) and not order.refused, keys(order)


@pytest.mark.parametrize("text", ["with a counterbore of 9 mm", "with a counterbore 9 mm wide", "with a 9 mm counterbore"])
def test_the_width_of_a_recess_wins_over_the_usual_one(text):
    order = check(f"M4 hole in the middle {text}, through", form(size="M4", place=M, **T))
    assert (order.rim_width, order.rim_depth) == (9, None) and keys(order) == ["rim_depth"]
    done = order.typed("rim_depth", "4").typed("rim_width", "10")
    assert (done.rim_width, done.rim_depth, done.ready) == (10, 4, True) and not any("Recess" in n for n in done.notes)


def test_a_typed_head_stays_when_the_screw_comes_later():
    order = check("a counterbored hole in the middle, through", form(place=M, **T)).typed("rim_width", "9").typed("rim_depth", "4").typed("size", "M3")
    assert (order.rim_width, order.rim_depth) == (9, 4) and not any("6.5" in n for n in order.notes)
    usual = check("a counterbored M5 hole in the middle, through", form(size="M5", place=M, **T))
    assert usual.typed("size", "M3").rim_width == 6.5 and usual.typed("size", "4").rim_width is None  # that of the screw goes with it


def test_evenly_spaced_is_the_button():
    order = check("three evenly spaced 5 mm holes in a row, through", form(size="5 mm", place=R, **T))
    assert (order.size, order.spacing, order.count) == (5, EVENLY, 3) and order.ready


def test_a_reading_that_does_not_fit_is_asked_again():
    order = check("5 mm hole in the middle with a 1/4 countersink, through", form(size="5 mm", place=M, **T))
    question = next(q for q in order.questions() if q.key == "number")
    for k in range(len(question.choices)):
        assert order.choose(question, k).rim_width in (None, 6.35)
