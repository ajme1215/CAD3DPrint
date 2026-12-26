"""The AI helper: holes in a row, holes measured from named edges, US screws, and room for a screw head (docs/AI_HELPER_PLAN.md, "Second version").

No model and no window: a filled-in form goes in, an order and its questions or the places on the part come out."""

from __future__ import annotations

import pytest

from assistant.order import THROUGH, Order, Place, check
from assistant.places import Click, find
from cad_core.modeling.face_outline import faces_looking
from cad_core.modeling.hole_standards import hole_preset
from cad_core.modeling.placement import Placement
from tests.test_face_outline import PLATE, TOP, box, cut, join, prism, rod
from tests.test_helper_order import INCH, form, keys, left_over
from tests.test_helper_places import asks, at, look

L_SHAPE = [(0, 0), (60, 0), (60, 20), (30, 20), (30, 40), (0, 40)]


def question(order: Order, key: str):
    return next(q for q in order.questions() if q.key == key)


# ---- In a row ---------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "3 holes in a row, 5 mm wide, 20 mm apart, through", "drill three 5 mm holes in a line, spaced 20 mm, all the way through",
    "a row of 3 holes, 5 mm, through, 20 mm apart", "a row of 3 holes of 5 mm with a spacing of 20 mm, through",
    "3 holes in a row through the middle of the top, 5 mm wide, 20 mm apart, through",
])  # fmt: skip
@pytest.mark.parametrize("place", ["row", "middle", "not_said"])
def test_a_row_is_read(text, place):
    order = check(text, form(size="5 mm", depth="through", place=place, side="top" if "top" in text else "not_said"))
    assert (order.place, order.count, order.spacing, order.size, order.depth) == (Place.ROW, 3, 20, 5, THROUGH), left_over(order)
    assert order.ready, [q.text for q in order.questions()]


def test_a_row_asks_for_what_is_missing():
    order = check("holes in a row", form(place="row"))
    assert keys(order) == ["size", "depth", "how_many", "spacing"]
    order = order.typed("size", "5 mm").typed("depth", "4").typed("how_many", "5").choose(question(order, "spacing"), 0)
    assert order.ready and (order.count, order.spacing) == (5, "evenly")
    for wrong in ("1", "0", "2.5", "5 mm", "many", "-3", "1000"):
        with pytest.raises(ValueError, match="how many"):
            order.typed("how_many", wrong)
    assert keys(check("one hole in a row, 5 mm, through, 20 mm apart", form(size="5 mm", depth="through", place="row"))) == ["how_many"]


def test_apart_alone_is_a_row_but_not_with_corners():
    assert check("two holes 30 mm apart, 4 mm wide", form(size="4 mm", place="row")).place is Place.ROW
    order = check("4 mm holes in the corners, 30 mm apart", form(size="4 mm", place="each_corner"))
    assert not order.ready and "number" in keys(order)


def test_which_way_a_row_runs():
    for text, way in [("from left to right", "left"), ("from right to left", "left"), ("from front to back", "front"), ("from bottom to top", "bottom")]:
        order = check(f"3 holes in a row {text}, 5 mm wide, 20 mm apart, through", form(size="5 mm", depth="through", place="row"))
        assert order.ready and order.along == way and order.side == "", text
    order = check("3 holes in a row, 5 mm wide, 20 mm apart, through", form(size="5 mm", depth="through", place="row"))
    found = look(order, prism(PLATE))
    assert asks(found) == "along" and found.question.choices == ("From left to right", "From front to back")
    assert at(look(order.choose(found.question, 0), prism(PLATE))) == [(10, 20, 10), (30, 20, 10), (50, 20, 10)]
    turned = look(order.choose(found.question, 1), prism(PLATE))
    assert asks(turned) == "spacing"  # 40 mm deep: 3 holes 20 mm apart would end on the edges


def test_more_than_one_row_is_refused():
    for text in ("a grid of 5 mm holes", "two rows of 3 holes, 5 mm"):
        order = check(text, form(size="5 mm", place="row"))
        assert "Linear Pattern" in order.refused, text


def test_the_model_alone_cannot_make_a_row():
    assert check("three 5 mm holes, through", form(size="5 mm", depth="through", place="row")).place is None


def row(**more) -> Order:
    return Order(**{"size": 5.0, "depth": THROUGH, "place": Place.ROW, "count": 3, "spacing": 20.0, "along": "left"} | more)


def test_a_row_is_spread_evenly():
    found = look(row(spacing="evenly"), prism(PLATE))
    assert at(found) == [(15, 20, 10), (30, 20, 10), (45, 20, 10)] and any("15 mm from middle to middle" in n for n in found.notes)
    assert at(look(row(count=2, side="front", along="bottom", spacing=4.0, size=2.0), prism(PLATE))) == [(30, 0, 3), (30, 0, 7)]


def test_a_row_from_an_edge():
    assert at(look(row(edge=8.0, edge_of="front"), prism(PLATE))) == [(10, 8, 10), (30, 8, 10), (50, 8, 10)]
    found = look(row(edge=8.0, edge_of="left"), prism(PLATE))
    assert at(found) == [(8, 20, 10), (28, 20, 10), (48, 20, 10)] and any("first hole" in n for n in found.notes)
    assert at(look(row(edge=8.0, edge_of="right", edge2=6.0, edge2_of="back"), prism(PLATE))) == [(12, 34, 10), (32, 34, 10), (52, 34, 10)]
    assert at(look(row(edge=10.0, edge_of="left", spacing="evenly"), prism(PLATE))) == [(10, 20, 10), (30, 20, 10), (50, 20, 10)]
    assert asks(look(row(edge=8.0), prism(PLATE))) == "which_edge"


def test_a_row_that_does_not_fit():
    assert asks(look(row(spacing=4.0), prism(PLATE))) == "spacing"  # they run into each other
    assert asks(look(row(spacing=29.0), prism(PLATE))) == "spacing"  # the last ones cut the edges
    assert asks(look(row(spacing=300.0), prism(PLATE))) == "spacing"  # beside the part
    assert asks(look(row(), prism([(0, 0), (60, 0), (60, 40), (0, 20)]))) == "middle"


# ---- From an edge -------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, want", [
    ("a 5 mm hole 20 mm from the left edge and 10 mm from the front edge, through", (20, "left", 10, "front")),
    ("5 mm hole, through, 10 mm from the left and 20 mm from the front edge", (10, "left", 20, "front")),
    ("5 mm hole through, 12 mm in from the back side and 8 mm away from the right side", (12, "back", 8, "right")),
    ("a 5 mm hole through, 9 mm from the left and front edges", (9, "left", 9, "front")),
    ("a 5 mm hole in the middle, 10 mm from the right edge, through", (10, "right", None, "middle")),
])  # fmt: skip
@pytest.mark.parametrize("answers", [{"place": "from_one_edge"}, {"place": "middle", "edge": "10 mm", "side": "left"}, {"place": "each_corner", "edge": "20 mm"}])
def test_named_edges_are_read(text, want, answers):
    order = check(text, form(size="5 mm", depth="through", **answers))
    assert order.place is Place.FROM_ONE_EDGE and (order.edge, order.edge_of, order.edge2, order.edge2_of) == want and order.size == 5
    assert order.side == "" and order.ready, [q.text for q in order.questions()]


def test_one_edge_needs_a_second_place():
    order = check("a 5 mm hole 10 mm from the left edge, through", form(size="5 mm", depth="through", edge="10 mm", place="from_one_edge"))
    found = look(order, prism(PLATE))
    assert asks(found) == "other_edge" and found.question.choices == ("In the middle", "From the front edge", "From the back edge")
    assert at(look(order.choose(found.question, 0), prism(PLATE))) == [(10, 20, 10)]
    order = order.choose(found.question, 2)
    assert keys(order) == ["edge2"] and "back edge" in order.questions()[0].text
    assert at(look(order.typed("edge2", "6"), prism(PLATE))) == [(10, 34, 10)]


def test_the_places_on_other_sides():
    order = Order(size=2.0, depth=3.0, place=Place.FROM_ONE_EDGE, edge=4.0, edge_of="right", edge2=3.0, edge2_of="top", side="front")
    assert at(look(order, prism(PLATE))) == [(56, 0, 7)]
    order = Order(size=2.0, depth=3.0, place=Place.FROM_ONE_EDGE, edge=4.0, edge_of="back", edge2=3.0, edge2_of="bottom", side="right")
    assert at(look(order, prism(PLATE))) == [(60, 36, 3)]


def test_from_the_edge_without_a_name_is_asked():
    order = check("a 5 mm hole 10 mm from the edge, through", form(size="5 mm", depth="through", edge="10 mm", place="from_one_edge"))
    found = look(order, prism(PLATE))
    assert asks(found) == "which_edge" and found.question.choices == ("Left", "Right", "Front", "Back")
    order = order.choose(found.question, 2)
    assert order.edge_of == "front" and asks(look(order, prism(PLATE))) == "other_edge"


def test_an_edge_the_side_does_not_have_is_asked():
    top_edge = Order(size=5.0, depth=THROUGH, place=Place.FROM_ONE_EDGE, edge=10.0, edge_of="top", edge2_of="middle")
    found = look(top_edge, prism(PLATE))
    assert asks(found) == "which_edge" and "no top edge" in found.question.text
    slanted = prism([(0, 0), (60, 0), (50, 40), (10, 40)])
    found = look(Order(size=5.0, depth=THROUGH, place=Place.FROM_ONE_EDGE, edge=10.0, edge_of="left", edge2_of="middle"), slanted)
    assert asks(found) == "which_edge" and found.question.choices == ("Front", "Back")
    found = look(Order(size=5.0, depth=THROUGH, place=Place.FROM_ONE_EDGE, edge=10.0, edge_of="right", edge2=5.0, edge2_of="front"), prism(L_SHAPE))
    assert asks(found) == "which_edge" and "several" in found.question.text and found.question.choices == ("Left", "Front")  # two edges look to the right, and two to the back
    assert asks(look(Order(size=5.0, depth=THROUGH, place=Place.FROM_ONE_EDGE, edge=3.0, edge_of="left", edge2_of="middle"), rod(0, 0, 0, 20, 5))) == "face"


def test_two_edges_that_lie_opposite_each_other():
    order = check("a 5 mm hole 10 mm from the left edge and 50 mm from the right edge, through", form(size="5 mm", depth="through"))
    found = look(order, prism(PLATE))
    assert asks(found) == "other_edge" and "opposite" in found.question.text


def test_a_place_beside_the_part_is_asked():
    order = Order(size=5.0, depth=THROUGH, place=Place.FROM_ONE_EDGE, edge=70.0, edge_of="left", edge2=10.0, edge2_of="front")
    found = look(order, prism(PLATE))
    assert asks(found) == "edge" and "left edge" in found.question.text
    order = Order(size=5.0, depth=THROUGH, place=Place.FROM_ONE_EDGE, edge=10.0, edge_of="left", edge2=70.0, edge2_of="front")
    assert asks(look(order, prism(PLATE))) == "edge2"
    order = Order(size=5.0, depth=THROUGH, place=Place.FROM_ONE_EDGE, edge=2.0, edge_of="left", edge2=10.0, edge2_of="front")
    assert asks(look(order, prism(PLATE))) == "edge"  # it cuts the edge


def test_the_edges_are_those_that_are_seen():
    """The part stands on its left side: what is at the left on the screen is another side of the part."""
    import numpy as np

    turned = Placement.of(np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float), np.zeros(3))  # +Z of the part looks to the right
    order = Order(size=2.0, depth=THROUGH, place=Place.FROM_ONE_EDGE, edge=3.0, edge_of="right", edge2=5.0, edge2_of="front")
    assert at(look(order, prism(PLATE), shown=turned)) == [(0, 5, 7)]


@pytest.mark.parametrize("text, left", [
    ("a 5 mm hole 10 mm from the top left corner", "top left corner"), ("a 5 mm hole here, 10 mm from the left edge", "here"),
    ("a 5 mm hole 10 mm from the left edge, 5 mm from the front edge and 3 mm from the back edge", None),
    ("a 5 mm hole in the middle, 2 mm from the bottom", None), ("a 5 mm hole 10 mm from the left edge of the big hole", "big hole"),
    ("a 5 mm hole 10 mm to the left", "left"),
])  # fmt: skip
def test_what_is_not_clear_about_edges_stops_it(text, left):
    for place in ("from_one_edge", "middle", "here", "not_said"):
        order = check(text, form(size="5 mm", edge="10 mm", place=place, side="left"))
        assert {"words", "number", "confirm"} & set(keys(order)), (text, place)
        assert left is None or left.split()[-1] in " ".join(left_over(order)), left_over(order)


def test_two_holes_from_an_edge_are_asked():
    assert "count" in keys(check("two 5 mm holes 10 mm from the left edge and 10 mm from the front edge", form(size="5 mm")))


# ---- Screws -------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, copied, screw", [
    ("a hole for a #8 screw in the middle, through", "#8", "#8"), ("#8 hole in the middle, through", "#8", "#8"), ("a hole for a #6-32 screw in the middle, through", "#6-32", "#6"),
    ('a hole for a 1/4" bolt in the middle, through', '1/4"', '1/4"'), ("a # 4 screw hole in the middle, through", "4", "#4"), ("holes for #12 screws in the corners, 9 mm from the edges, through", "#12", "#12"),
])  # fmt: skip
def test_us_screws(text, copied, screw):
    order = check(text, form(size=copied, depth="through", place="middle" if "middle" in text else "each_corner", edge="9 mm"))
    assert order.ready and order.screw == screw and order.size == hole_preset(screw, "normal").diameter_mm, [q.text for q in order.questions()]
    assert order.notes[0].startswith(screw)


def test_us_screws_that_are_not_known():
    order = check("a hole for a #7 screw in the middle", form(size="#7", place="middle"))
    assert "#7" in order.refused and "#2 to 1/4\"" in order.refused and "M2 to M8" in order.refused
    order = check("a 5 mm hole in the middle, like hole #2", form(size="#2", place="middle"))
    assert order.size == 5 and not order.ready  # the second hole, not a #2 screw
    order = check('a 1/4" hole for a screw in the middle, through', form(size='1/4"', depth="through", place="middle"))
    assert order.size == INCH / 4 and not order.screw  # the hole is 1/4", whatever goes through it


def test_a_us_screw_is_typed_on_the_card():
    order = check("a hole in the middle, through", form(depth="through", place="middle"))
    assert order.typed("size", "#10").screw == "#10" and order.typed("size", '1/4" screw').screw == '1/4"'
    with pytest.raises(ValueError, match="M2 to M8"):
        order.typed("size", "#11")
    with pytest.raises(ValueError):
        order.typed("depth", "#10")


@pytest.mark.parametrize("text", ["holes x4 for M4 screws in the corners", "holes for M4 screws x4 in the corners", "x4 holes in the corners for M4 screws", "M4 screw holes x 4, in the corners"])
def test_how_many_with_an_x(text):
    order = check(text, form(size="M4", place="each_corner"))
    assert order.count == 4 and order.screw == "M4" and keys(order) == ["depth", "edge"], [q.text for q in order.questions()]


def test_an_x_that_is_no_count():
    assert check("a hole 10 x 4 in the middle", form(size="10", place="middle")).count is None
    order = check("a hole for an M4 x 12 screw in the middle", form(size="M4", place="middle"))
    assert order.count is None and "number" in keys(order)


# ---- Room for the head ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["countersunk M4 holes in the corners, 9 mm from the edges, through", "holes in the corners for M4 screws, with a countersink, 9 mm from the edges, through"])
def test_a_countersink_for_a_screw(text):
    order = check(text, form(size="M4", depth="through", edge="9 mm", place="each_corner"))
    preset = hole_preset("M4", "normal")
    assert order.ready and (order.rim, order.rim_width, order.rim_angle) == ("countersink", preset.csk_diameter_mm, 90), [q.text for q in order.questions()]
    assert any("flat head" in n for n in order.notes)


@pytest.mark.parametrize("text", [
    "counterbored #10 hole in the middle, through", "a #10 hole in the middle, through, with a counterbore", "a hole for a #10 bolt in the middle with a recess for the bolt head, through",
    "a #10 hole in the middle, through, recessed for the head",
])  # fmt: skip
def test_a_recess_for_the_head(text):
    order = check(text, form(size="#10", depth="through", place="middle"))
    preset = hole_preset("#10", "normal")
    assert order.ready and (order.rim, order.rim_width, order.rim_depth) == ("counterbore", preset.cbore_diameter_mm, preset.cbore_depth_mm), left_over(order)
    assert any("socket head" in n for n in order.notes)


def test_a_head_of_unknown_size_is_asked():
    order = check("a 5 mm hole in the middle with a counterbore, through", form(size="5 mm", depth="through", place="middle"))
    assert keys(order) == ["rim_width", "rim_depth"] and not order.ready
    assert order.typed("rim_width", "9 mm").typed("rim_depth", "3").ready
    with pytest.raises(ValueError, match="wider"):
        order.typed("rim_width", "4 mm")
    order = check("a 5 mm countersunk hole in the middle, through", form(size="5 mm", depth="through", place="middle"))
    assert keys(order) == ["rim_width"] and order.typed("rim_width", "10").ready
    order = check("a counterbored hole for a #12 screw in the middle, through", form(size="#12", depth="through", place="middle"))
    assert order.size is not None and keys(order) == ["rim_width", "rim_depth"]  # there is no standard recess for a #12


def test_a_screw_on_the_card_brings_its_head():
    order = check("a counterbored hole in the middle, through", form(depth="through", place="middle"))
    assert keys(order) == ["size", "rim_width", "rim_depth"]
    order = order.typed("size", "M5")
    assert order.ready and (order.rim_width, order.rim_depth) == (9.5, 5.4)
    order = order.typed("size", "5 mm")
    assert order.rim_width is None and not order.ready  # the head of the screw before does not stay


def test_a_slanted_rim_offers_the_head_as_a_button():
    order = check("a hole for an M5 bolt in the middle with a chamfered edge, through", form(size="M5", depth="through", place="middle"))
    q = question(order, "rim_width")
    assert order.rim == "countersink" and order.rim_width is None and "flat head" in q.choices[0].lower()
    assert order.choose(q, 0).ready and order.choose(q, 0).rim_width == hole_preset("M5", "normal").csk_diameter_mm
    order = check("a 5 mm hole in the middle with a slanted rim, through", form(size="5 mm", depth="through", place="middle"))
    assert question(order, "rim_width").choices == ()


def test_a_size_beside_the_rim_is_the_rim():
    order = check("a 5 mm hole in the middle with a 10 mm countersink, through", form(size="5 mm", depth="through", place="middle"))
    assert order.ready and (order.size, order.rim_width) == (5, 10)
    order = check("a 5 mm hole in the middle with a 10 mm counterbore 3 mm deep, through", form(size="5 mm", depth="3 mm", place="middle"))
    assert not order.ready  # 3 mm: the hole or the recess?


def test_whose_depth_it_is():
    asked = check("a 5 mm hole in the middle with a 10 mm countersink, 8 mm deep", form(size="5 mm", depth="8 mm", place="middle"))
    clear = check("a countersunk 5 mm hole in the middle, 8 mm deep", form(size="5 mm", depth="8 mm", place="middle"))
    assert keys(asked) == ["confirm"] and "whole hole" in asked.questions()[0].text and keys(clear) == ["rim_width"] and clear.depth == 8


def test_a_recess_can_be_two_things():
    order = check("a recess for an M6 bolt, a hole in the middle", form(size="M6", place="middle"))
    q = question(order, "recess")
    assert not order.rim and len(q.choices) == 2
    wide = order.choose(q, 0)
    assert wide.rim == "counterbore" and wide.rim_width == 11.0 and "recess" not in keys(wide)
    plain = order.choose(q, 1)
    assert not plain.rim and plain.blind and "recess" not in keys(plain)


@pytest.mark.parametrize("text", ["a 5 mm hole in the middle that doesn't go through", "a 5 mm hole in the middle that does not go all the way through", "a 5 mm hole in the middle, not through"])
def test_not_through_is_understood(text):
    order = check(text, form(size="5 mm", depth="through", place="middle"))
    assert order.blind and keys(order) == ["depth"] and question(order, "depth").choices == (), left_over(order)
    with pytest.raises(ValueError, match="not go through"):
        order.typed("depth", "through")
    order = order.typed("depth", "12")
    assert asks(look(order, prism(PLATE))) == "depth"  # the plate is 10 mm thick
    assert len(look(order.typed("depth", "6"), prism(PLATE)).centers) == 1


@pytest.mark.parametrize("text", [
    "a 5 mm hole in the middle and a chamfered edge on the plate", "a 5 mm hole near the chamfered edge", "a 5 mm hole 5 mm from the beveled edge", "a 5 mm hole in the middle, not countersunk",
    "a 5 mm hole in the middle of the recess", "a 5 mm hole in the middle with a rounded edge", "a 5 mm hole at an angle in the middle", "a hex head recess in the middle, 5 mm hole",
])  # fmt: skip
def test_what_is_not_clear_about_rims_stops_it(text):
    order = check(text, form(size="5 mm", depth="through", place="middle"))
    assert {"words", "recess", "confirm", "number"} & set(keys(order)), left_over(order)


def test_the_recess_needs_room():
    rim = {"rim": "counterbore", "rim_width": 9.0, "rim_depth": 5.0}
    mid = {"place": Place.MIDDLE, "size": 5.0, "depth": THROUGH}
    assert look(Order(**mid, **rim), prism(PLATE)).centers
    assert asks(look(Order(**mid | {"depth": 4.0}, **rim), prism(PLATE))) == "depth"  # the recess alone is deeper
    assert asks(look(Order(**mid, **rim | {"rim_depth": 10.0}), prism(PLATE))) == "rim_depth"  # nothing is left to hold the head
    assert asks(look(Order(**mid, rim="countersink", rim_width=26.0), prism(PLATE))) == "rim_width"  # 10.5 mm deep
    assert asks(look(Order(**mid | {"place": Place.EACH_CORNER}, edge=4.0, **rim), prism(PLATE))) == "edge"  # the recess touches the edge, the hole does not
    assert asks(look(row(spacing=8.0, **rim), prism(PLATE))) == "spacing"  # the recesses run into each other


def test_the_new_things_go_together():
    text = "4 countersunk holes for #8 screws in a row from left to right, 12 mm apart, 10 mm from the front edge, through"
    order = check(text, form(size="#8", depth="through", place="row"))
    assert order.ready, [q.text for q in order.questions()]
    found = look(order, prism(PLATE))
    assert at(found) == [(12, 10, 10), (24, 10, 10), (36, 10, 10), (48, 10, 10)] and order.screw == "#8" and order.rim == "countersink"


def test_every_new_answer_can_be_given_after_another_place():
    """The way out of a wrong guess: another place on the card drops what belonged to the place before, and says so."""
    order = check("a 5 mm hole 10 mm from the left edge, through", form(size="5 mm", depth="through"))
    moved = order.with_place(Place.HERE)
    assert moved.edge is None and not moved.edge_of and any("not used" in n for n in moved.notes)


def test_a_covered_or_notched_side_still_works():
    shape = cut(join(prism(PLATE), box(0, 0, 0, 5, 40, 40)), box(25, 15, -1, 10, 10, 20))
    (low,) = [f for f in faces_looking(shape, TOP) if look(Order(place=Place.HERE), shape, Click(f, (30, 5, 10))).lit[0][2] == 10 and _z(shape, f) == 10]
    order = Order(size=5.0, depth=THROUGH, place=Place.FROM_ONE_EDGE, edge=10.0, edge_of="right", edge2=10.0, edge2_of="front")
    assert at(find(order, shape, Click(low, (30, 5, 10)), str)) == [(50, 10, 10)]
    order = Order(size=5.0, depth=THROUGH, place=Place.FROM_ONE_EDGE, edge=30.0, edge_of="right", edge2=20.0, edge2_of="front")
    assert find(order, shape, Click(low, (30, 5, 10)), str).question is not None  # over the window


def _z(shape, face) -> float:
    from cad_core.modeling.planes import SketchPlane

    return round(SketchPlane.from_shape_face(shape, face).origin_mm[2], 6)
