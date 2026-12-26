"""From an order to places on the part (docs/AI_HELPER_PLAN.md, step 3): what is not clear is asked, what does not fit is not placed."""

from __future__ import annotations

import numpy as np
import pytest

from assistant.order import THROUGH, Order, Place
from assistant.places import Click, Found, find
from cad_core.modeling.face_outline import faces_looking
from cad_core.modeling.placement import Placement
from tests.test_face_outline import FOUR, PLATE, TOP, box, cut, join, prism, rod, softened

L = [(0, 0), (50, 0), (50, 15), (15, 15), (15, 50), (0, 50)]


def corners(size=5.0, depth=THROUGH, edge=5.0, **more) -> Order:
    return Order(size=size, depth=depth, edge=edge, place=Place.EACH_CORNER, **more)


def middle(size=5.0, depth=THROUGH, **more) -> Order:
    return Order(size=size, depth=depth, place=Place.MIDDLE, **more)


def here(size=5.0, depth=THROUGH, **more) -> Order:
    return Order(size=size, depth=depth, place=Place.HERE, **more)


def look(order, shape, click=None, **more) -> Found:
    return find(order, shape, click, lambda mm: f"{mm:g} mm", **more)


def at(found: Found) -> list:
    return sorted(tuple(round(v, 6) + 0.0 for v in p) for p in found.centers)


def asks(found: Found) -> str:
    assert found.centers == ()
    return found.question.key if found.question else ""


def test_the_four_corners_of_a_plate():
    found = look(corners(), prism(PLATE))
    assert at(found) == FOUR and found.question is None and len(found.lit) == 4
    assert found.side == "the top side" and "no side" in found.notes[0]
    assert look(corners(side="top"), prism(PLATE)).notes == ()
    assert at(look(corners(side="bottom"), prism(PLATE))) == [(x, y, 0) for x, y, _z in FOUR]
    assert at(look(corners(size=3, edge=2, side="front"), prism(PLATE))) == [(2, 0, 2), (2, 0, 8), (58, 0, 2), (58, 0, 8)]


def test_nothing_is_placed_before_everything_is_known():
    for order in (corners(size=None), corners(edge=None), corners(depth=None)):
        found = look(order, prism(PLATE))
        assert found.centers == () and len(found.lit) == 4 and found.question is None
    assert look(Order(size=5, depth=5), prism(PLATE)) == Found()
    assert look(Order(refused="no"), prism(PLATE)) == Found()


def test_another_number_of_corners_is_asked():
    shape = prism(L)
    found = look(corners(edge=3, size=3), shape)
    assert asks(found) == "corners" and "5 corners" in found.question.text and len(found.lit) == 5
    assert len(look(corners(edge=3, size=3).with_corners(5), shape).centers) == 5
    found = look(corners(count=3), prism(PLATE))
    assert asks(found) == "corners" and "3 holes" in found.question.text
    assert len(look(corners(count=3).with_corners(4), prism(PLATE)).centers) == 4
    assert len(look(corners(count=4), prism(PLATE)).centers) == 4
    assert asks(look(corners(), rod(0, 0, 0, 20, 5))) == "face"
    half = cut(rod(0, 0, 0, 30, 5), box(-40, -40, -1, 80, 40, 20))
    assert asks(look(corners(), half)) == "face"


def test_an_answer_for_one_side_does_not_count_for_another():
    """Five corners were agreed on; then another side is clicked."""
    order = corners(edge=3, size=3).with_corners(5)
    shape = prism(L)
    (front,) = faces_looking(shape, (0, -1, 0))
    assert asks(look(order, shape, Click(front, (1, 0, 1)))) == "corners"


@pytest.mark.parametrize("name, shape", [
    ("block on a plate", join(prism(PLATE), box(20, 10, 10, 10, 10, 10))),
    ("open box", cut(prism(PLATE), box(5, 5, 3, 50, 30, 20))),
    ("angle bracket", join(prism(PLATE), box(0, 0, 0, 5, 40, 40))),
])  # fmt: skip
def test_several_sides_that_look_up_are_asked(name, shape):
    for order in (corners(), corners(side="top"), middle()):
        assert asks(look(order, shape)) == "face"
    low, *_rest = sorted(faces_looking(shape, TOP), key=lambda f: look(middle(depth=1, middle_ok=True), shape, Click(f, (1, 1, 1))).lit[0][2])
    found = look(corners(size=3, edge=4, depth=1), shape, Click(low, (50, 30, 10)))
    assert found.face == low


def test_a_click_that_does_not_agree_with_the_words_is_asked():
    shape = prism(PLATE)
    (front,), (top,) = faces_looking(shape, (0, -1, 0)), faces_looking(shape, TOP)
    assert asks(look(corners(side="top"), shape, Click(front, (5, 0, 5)))) == "face"
    assert asks(look(here(side="top"), shape, Click(front, (5, 0, 5)))) == "click"
    assert at(look(corners(side="top"), shape, Click(top, (9, 9, 10)))) == FOUR
    found = look(corners(size=2, edge=3), shape, Click(front, (5, 0, 5)))
    assert found.side == "the front side, which you clicked" and {p[1] for p in found.centers} == {0}


def test_a_clicked_place_is_not_said_twice():
    shape = prism(PLATE)
    (top,) = faces_looking(shape, (0, 0, 1))
    assert look(here(size=2), shape, Click(top, (9, 9, 10))).side == "the top side"


def test_the_middle():
    assert at(look(middle(), prism(PLATE))) == [(30, 20, 10)]
    assert at(look(middle(), rod(3, 4, 0, 20, 5))) == [(3, 4, 5)]
    assert at(look(middle(), softened(prism(PLATE), 6))) == [(30, 20, 10)]
    found = look(middle(), prism([(0, 0), (60, 0), (60, 40), (0, 20)]))
    assert asks(found) == "middle" and len(found.lit) == 1
    assert len(look(middle(middle_ok=True), prism([(0, 0), (60, 0), (60, 40), (0, 20)])).centers) == 1
    assert asks(look(middle(middle_ok=True), prism([(0, 0), (50, 0), (50, 5), (5, 5), (5, 50), (0, 50)]))) == "click"  # its middle is in the air


def test_here():
    shape = prism(PLATE)
    (top,) = faces_looking(shape, TOP)
    assert asks(look(here(), shape)) == "click" and asks(look(here(), shape, Click(top))) == "click"
    assert at(look(here(), shape, Click(top, (12, 13, 10)))) == [(12, 13, 10)]
    round_side = next(f for f in range(6) if not faces_looking(rod(0, 0, 0, 9, 9), TOP) == [f] and f not in faces_looking(rod(0, 0, 0, 9, 9), (0, 0, -1)))
    assert asks(look(here(), rod(0, 0, 0, 9, 9), Click(round_side, (9, 0, 3)))) == "click"


def test_what_does_not_fit_is_not_placed():
    shape = prism(PLATE)
    found = look(corners(size=10, edge=4), shape)
    assert asks(found) == "edge" and "10 mm" in found.question.text
    assert asks(look(corners(size=5, edge=2.5), shape)) == "edge"  # it just touches
    assert asks(look(corners(size=5, edge=25), shape)) == "edge"  # past the middle: the other edge would be nearer
    assert asks(look(corners(size=16, edge=17), shape)) == "edge"  # they run into each other
    assert asks(look(middle(size=45), shape)) == "size"
    drilled = cut(shape, rod(30, 20, -1, 3, 30))
    assert asks(look(middle(size=3), drilled)) == "click"
    assert asks(look(corners(size=3), cut(shape, rod(5, 5, -1, 3, 30)))) == "edge"
    (top,) = faces_looking(shape, TOP)
    assert asks(look(here(), shape, Click(top, (1, 13, 10)))) == "size"


def test_what_the_card_says_about_the_place():
    shape = prism(PLATE)
    notes = look(corners(size=5, edge=3), shape, thinnest_mm=0.8).notes
    assert any("0.5 mm of wall" in n for n in notes)
    assert not any("wall" in n for n in look(corners(size=5, edge=5), shape, thinnest_mm=0.8).notes)
    tunnel = cut(shape, box(10, -5, 3, 40, 50, 4))
    assert any("2 walls" in n for n in look(middle(), tunnel).notes)
    assert any("thick" in n for n in look(middle(depth=12.0), shape).notes) and not any("thick" in n for n in look(middle(depth=9.0), shape).notes)


def test_top_is_the_top_of_what_is_seen():
    """The part stands on its left side for printing, and is shown so."""
    shape = prism(PLATE)
    turned = Placement.of(np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float), np.zeros(3))  # +X looks down, so the left side is on top
    found = look(corners(size=2, edge=3), shape, shown=turned)
    assert {p[0] for p in found.centers} == {0} and len(found.centers) == 4
    (left,) = faces_looking(shape, (-1, 0, 0))
    assert look(corners(size=2, edge=3), shape, Click(left, (0, 1, 1)), shown=turned).side == "the top side, which you clicked"


def test_a_blind_hole_that_reaches_a_second_wall_says_so():
    tunnel = cut(box(0, 0, 0, 20, 20, 20), box(3, -1, 3, 14, 22, 14))
    found = look(middle(size=4, depth=18.0), tunnel)
    assert found.centers and any("2 walls" in n for n in found.notes)
