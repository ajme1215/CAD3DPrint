"""The AI helper rounds and slants edges: what it reads out of a sentence, and which edges of the part are meant. No model, no window.

The rules are those of the holes: a size only from the sentence, no word dropped in silence, and what is not clear is asked.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from assistant.edges import EdgeOrder, Which, find_edges, read
from assistant.order import Order
from cad_core import Length, PartDocument
from cad_core.modeling.edge_sides import sharp_edges
from cad_core.modeling.feature_edit import SolidFeatureSession
from cad_core.modeling.features import EdgeSelector, ExtrudeFeature, FilletFeature, OperationType, SketchFeature
from cad_core.modeling.operations import inspect_edge
from cad_core.modeling.placement import Placement
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.solver import Sketch
from tests.test_helper_order import form
from tests.test_tools_core import edge_at, face_at, plate, rim_at

IN = 25.4
ALL, SIDE, UPRIGHT, HERE = Which.ALL, Which.SIDE, Which.UPRIGHT, Which.HERE


def said(text: str, unit: str = "mm", action: str = "") -> EdgeOrder:
    action = action or ("bevel_edges" if any(w in text for w in ("chamfer", "bevel", "slant", "angle")) else "round_edges")
    order = read(text, form(action), unit)
    assert isinstance(order, EdgeOrder), text
    return order


def keys(order) -> list[str]:
    return [q.key for q in order.questions()]


def left_over(order) -> str:
    return " ".join(order.sentence[a:b] for a, b in order.unused)


# ---- The sentence -----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, kind, size, which, sides", [
    ("round all edges 2 mm", "fillet", 2, ALL, ()),
    ("round every edge with a radius of 1.5 mm", "fillet", 1.5, ALL, ()),
    ("fillet the top edges, 3 mm radius", "fillet", 3, SIDE, ("top",)),
    ("2 mm chamfer on the bottom edge", "chamfer", 2, SIDE, ("bottom",)),
    ("chamfer the edges around the top by 1 mm", "chamfer", 1, SIDE, ("top",)),
    ("bevel the edges of the front face 0.5 mm", "chamfer", 0.5, SIDE, ("front",)),
    ("round the top and bottom edges 2 mm", "fillet", 2, SIDE, ("top", "bottom")),
    ("round the vertical edges 4 mm", "fillet", 4, UPRIGHT, ()),
    ("round the 4 upright edges 4 mm", "fillet", 4, UPRIGHT, ()),
    ("add a 2 mm fillet here", "fillet", 2, HERE, ()),
    ("chamfer this edge 1/8 inch", "chamfer", IN / 8, HERE, ()),
    ("put a 45 degree chamfer of 1 mm on all edges", "chamfer", 1, ALL, ()),
    ("cut all the edges at an angle, 1 mm", "chamfer", 1, ALL, ()),
    ("give all outer edges R2", "fillet", 2, ALL, ()),
    ("ronud all egdes 2mm please", "fillet", 2, ALL, ()),
])  # fmt: skip
def test_a_clear_sentence_needs_no_question(text, kind, size, which, sides):
    order = said(text, action="round_edges" if kind == "fillet" else "bevel_edges")
    assert order.questions() == [], (left_over(order), keys(order))
    assert (order.kind, order.which, order.sides) == (kind, which, sides) and order.size == pytest.approx(size)


def test_what_is_missing_is_asked_and_never_made_up():
    order = said("round the edges")
    assert order.size is None and order.which is None and keys(order) == ["size", "which"]
    order = order.typed("size", "2 mm")
    question = order.questions()[0]
    assert order.choose(question, [i for i, c in enumerate(question.choices) if "top" in c][0]).sides == ("top",)
    done = order.choose(question, 0)
    assert done.which is ALL and done.questions() == []


@pytest.mark.parametrize("text, words", [
    ("round some of the edges 2 mm", "some"), ("round all edges except the top 2 mm", "except"), ("round the edges 2 mm and hollow it out", "hollow"),
    ("round all edges a little", "little"), ("drill a 5 mm hole and round all edges", "drill"), ("remove the fillet on all edges 2 mm", "remove"),
    ("round all edges 2 mm but not the bottom", "but not"), ("round the long edges 2 mm", "long"), ("round the inside edges 2 mm", "inside"),
    ("round the top corners 2 mm", "top"), ("don't round the top edges 2 mm", "don't"), ("round the edges of the holes 1 mm", "holes"),
    ("round the edges near the top 2 mm", "near"), ("make the fillet on all edges bigger, 3 mm", "bigger"),
])  # fmt: skip
def test_no_word_is_dropped_in_silence(text, words):
    order = said(text)
    assert all(w in left_over(order) for w in words.split()), left_over(order)
    assert not order.ready and keys(order)[0] == "words"


@pytest.mark.parametrize("text", ["round all edges except the bottom ones 2 mm", "round all edges but not the top 2 mm", "don't round the top edges 2 mm", "round every edge without the vertical edges 2 mm"])
def test_going_on_after_except_never_takes_the_edges_that_were_left_out(text):
    order = said(text)
    order = order.choose(order.questions()[0], 0)
    assert order.which is None and order.sides == () and "which" in keys(order)


@pytest.mark.parametrize("text", [
    "round the edges of the 40 mm plate", "round all edges, 5 mm from the left", "round all edges with a diameter of 6 mm", "round all edges 2 mm, 3 mm",
    "round all edges of the 5 mm thick plate", "round all edges M3", "round all edges 0 mm", "round all edges 30 degrees", "round all edges -2 mm",
])  # fmt: skip
def test_a_number_that_may_be_something_else_is_no_size(text):
    order = said(text)
    assert order.size is None and "size" in keys(order) and "number" in keys(order)


def test_45_alone_is_more_likely_an_angle():
    order = said("chamfer all edges 45")
    assert order.size is None and {"number", "size"} <= set(keys(order))
    assert said("chamfer all edges 45 mm").size == 45 and said("round all edges 45").size == 45


@pytest.mark.parametrize("text", ["round all edges right now 2 mm", "put it back and round all edges 2 mm", "round all edges 2 mm right away"])
def test_right_and_back_are_not_always_a_side(text):
    order = said(text)
    order = order.choose(order.questions()[0], 0)
    assert order.sides == () and order.which is None


def test_a_spare_number_can_be_the_size_or_be_left_out():
    order = said("round all edges 2 mm, 3 mm")
    first = next(q for q in order.questions() if q.key == "number")
    assert len(first.choices) == 2
    chosen = order.choose(first, 0)
    assert chosen.size == 2 and keys(chosen) == ["number"]
    assert next(q for q in chosen.questions()).choices == ("leave it out",)
    assert chosen.choose(chosen.questions()[0], 0).ready


def test_a_number_in_two_readings_is_asked():
    order = said("round all edges 2 in or so")  # 2 mm "in ..." or inches?
    assert order.size is None and not order.ready
    order = said("round all edges 1/4")
    assert order.size is None and "size" in keys(order) and "two ways" in next(q.text for q in order.questions() if q.key == "size")


def test_a_number_without_a_unit_says_so():
    assert said("round all edges 2").notes == ('"2" has no unit: it is 2 mm.',)
    assert said("round all edges 0.1", "in").size == pytest.approx(2.54)


@pytest.mark.parametrize("text, count, which", [("round the 4 top edges 2 mm", 4, SIDE), ("round the four vertical edges 2 mm", 4, UPRIGHT), ("round all 12 edges 2 mm", 12, ALL)])
def test_how_many_edges_were_typed(text, count, which):
    order = said(text)
    assert (order.count, order.size, order.which) == (count, 2, which)


@pytest.mark.parametrize("text", ["round the corners 3 mm", "fillet the four corners with 3 mm"])
def test_corners_may_be_the_upright_edges_or_others(text):
    order = said(text)
    assert order.size == 3 and order.which is None and keys(order) == ["which"] and "upright" in order.questions()[0].choices[0]
    assert order.choose(order.questions()[0], 0).which is UPRIGHT


def test_softer_edges_and_both_words_are_asked():
    for text in ("make all edges softer, 1 mm", "round and chamfer all edges 1 mm"):
        order = said(text, action="round_edges")
        assert "kind" in keys(order) and order.kind == ""
        question = next(q for q in order.questions() if q.key == "kind")
        assert [order.choose(question, i).kind for i in (0, 1)] == ["fillet", "chamfer"]


def test_the_words_decide_not_the_form():
    assert said("chamfer all edges 1 mm", action="round_edges").kind == "chamfer"
    assert isinstance(read("chamfer all edges 1 mm", form("hole")), EdgeOrder)  # the form missed it, the words are clear
    for text, action in [("how long is it?", "round_edges"), ("round the edges", "delete_step"), ("round the edges", "undo")]:
        order = read(text, form(action))
        assert order.refused, text


def test_holes_stay_holes():
    for text in ("a 5 mm hole in each corner and round the top edges 2 mm", "a hole in the middle with a rounded edge", "a round 5 mm hole here"):
        order = read(text, form(size="5 mm"))
        assert isinstance(order, Order) and not order.ready and not order.refused


@pytest.mark.parametrize("text", ["a hole at an angle here, 5 mm", "holes with a 4 mm radius in the corners", "drill round holes in each corner"])
def test_a_hole_is_no_edge_whatever_the_form_says(text):
    for action in ("round_edges", "bevel_edges"):
        order = read(text, form(action))
        assert isinstance(order, Order) and not order.ready and not order.refused, text


@pytest.mark.parametrize("text, problem", [("", "one size"), ("M3", "size"), ("0", "one size"), ("2 mm 3 mm", "one size"), ("big", "one size"), ("-1 mm", "one size"), ("2 mm wide hole", "one size")])
def test_a_bad_answer_says_what_is_wrong(text, problem):
    with pytest.raises(ValueError, match=problem):
        said("round all edges").typed("size", text)


# ---- Which edges ------------------------------------------------------------------------------------------------------------------------


def extruded(*steps) -> PartDocument:
    """Each step: (z, height, operation, shape drawer)."""
    doc = PartDocument("Edges")
    for n, (z, height, op, draw) in enumerate(steps):
        s = Sketch()
        draw(s)
        doc.add_feature(SketchFeature(f"s{n}", f"S{n}", SketchPlane.XY(z), s))
        doc.add_feature(ExtrudeFeature(f"e{n}", f"E{n}", f"s{n}", Length.from_mm(height), operation=op))
    assert doc.rebuild().success
    return doc


def box(x, y, w, h):
    return lambda s: s.add_rectangle(x, y, w, h)


def disc(x, y, r):
    return lambda s: s.add_circle(s.add_point(x, y), r)


NEW, ADD, CUT = OperationType.NEW_BODY, OperationType.ADD, OperationType.CUT


def shape_of(doc):
    return doc.rebuild().shape


def test_edges_that_stick_out_and_edges_that_do_not():
    shape = shape_of(plate())  # 40 x 20 x 10 with two holes through it
    edges = sharp_edges(shape)
    assert sum(e.outer for e in edges.values()) == 12 and len(edges) == 16  # two rims at each hole
    shape = shape_of(extruded((0, 10, NEW, box(0, 0, 40, 20)), (10, 10, ADD, box(10, 5, 10, 10))))
    edges = sharp_edges(shape)
    foot = [e for i, e in edges.items() if abs(e.middle[2] - 10) < 1e-6 and 9 < e.middle[0] < 21 and 4 < e.middle[1] < 16]
    assert len(foot) == 4 and not any(e.outer for e in foot)  # where the block stands on the plate
    assert sum(e.outer for e in edges.values()) == 20


def test_an_edge_that_is_round_already_is_not_sharp():
    doc = plate(holes=())
    doc.add_feature(FilletFeature("f", "F", Length.from_mm(2), edge_selector=EdgeSelector.TOP_EDGES))
    heights = sorted(round(e.middle[2], 1) for e in sharp_edges(shape_of(doc)).values())
    assert heights == [0] * 4 + [4] * 4 + [9.4] * 4  # the last ones: where two rounded edges meet at a corner


def test_a_rod_and_a_ball_of_round_faces():
    edges = sharp_edges(shape_of(extruded((0, 10, NEW, disc(0, 0, 5)))))
    assert len(edges) == 2 and all(e.outer for e in edges.values())  # the seam is none


def middles(shape, found):
    return [tuple(round(c, 3) for c in inspect_middle(shape, i)) for i in found.edges]


def inspect_middle(shape, i):
    e = inspect_edge(shape, i)
    return [(a + b) / 2 for a, b in zip(e.start_mm, e.end_mm)]


@pytest.mark.parametrize("text, n, test", [
    ("round all edges 2 mm", 12, lambda m: True), ("round the top edges 2 mm", 4, lambda m: m[2] == 10), ("round the bottom edges 2 mm", 4, lambda m: m[2] == 0),
    ("round the left edges 2 mm", 4, lambda m: m[0] == 0), ("round the back edges 2 mm", 4, lambda m: m[1] == 20), ("round the vertical edges 2 mm", 4, lambda m: m[2] == 5),
    ("round the top and bottom edges 2 mm", 8, lambda m: m[2] != 5), ("round the top left edge 2 mm", 1, lambda m: m[0] == 0 and m[2] == 10),
])  # fmt: skip
def test_the_edges_of_a_plate(text, n, test):
    shape = shape_of(plate(holes=()))
    order = said(text)
    assert order.ready, (keys(order), left_over(order))
    found = find_edges(order, shape)
    assert found.question is None and len(found.edges) == len(set(found.edges)) == len(found.lit_edges) == n and all(test(m) for m in middles(shape, found))


def test_edges_of_holes_are_never_taken_along_in_silence():
    shape = shape_of(plate())
    for text, few, many in (("round all edges 1 mm", 12, 16), ("round the top edges 1 mm", 4, 6)):
        order = said(text)
        found = find_edges(order, shape)
        assert found.question.key == "inner" and not found.edges and len(found.question.choices) == 2
        assert [len(find_edges(order.choose(found.question, i), shape).edges) for i in (0, 1)] == [few, many]
    assert len(find_edges(said("round all outer edges 1 mm"), shape).edges) == 12


def test_another_number_of_edges_than_typed_is_asked():
    shape = shape_of(plate(holes=()))
    order = said("round the 3 top edges 1 mm")
    found = find_edges(order, shape)
    assert found.question.key == "count" and "4" in found.question.text and not found.edges
    assert len(find_edges(order.choose(found.question, 0), shape).edges) == 4
    assert find_edges(said("round the 4 top edges 1 mm"), shape).question is None


def test_the_side_and_the_edge_that_are_clicked():
    shape = shape_of(plate(holes=()))
    here = said("round this edge 1 mm")
    assert find_edges(here, shape).question.key == "edge"
    e = edge_at(shape, 20, 0, 10)
    assert find_edges(here, shape, edge=e).edges == (e,)
    side = said("round the edges of this side 1 mm")
    assert side.ready and find_edges(side, shape).question.key == "face"
    assert len(find_edges(side, shape, face=face_at(shape, x=40)).edges) == 4
    other = find_edges(said("round the top edges 1 mm"), shape, face=face_at(shape, x=40))  # another side is lit
    assert other.question.key == "face" and not other.edges
    shape = shape_of(plate())
    assert find_edges(here, shape, edge=rim_at(shape, 10, 10, 10)).edges == (rim_at(shape, 10, 10, 10),)  # a hole, when it is clicked


def test_an_edge_between_smooth_faces_cannot_be_used():
    doc = plate(holes=())
    doc.add_feature(FilletFeature("f", "F", Length.from_mm(2), edge_selector=EdgeSelector.TOP_EDGES))
    shape = shape_of(doc)
    smooth = next(i for i in range(60) if i not in sharp_edges(shape))
    found = find_edges(said("round this edge 1 mm"), shape, edge=smooth)
    assert found.question.key == "edge" and "sharp" in found.question.text
    found = find_edges(said("round the top edges 1 mm"), shape)
    assert found.question.key == "edge" and not found.edges


def test_several_sides_that_look_up_are_asked():
    shape = shape_of(extruded((0, 10, NEW, box(0, 0, 40, 20)), (10, 10, ADD, box(10, 5, 10, 10))))
    found = find_edges(said("round the top edges 1 mm"), shape)
    assert found.question.key == "face" and not found.edges
    found = find_edges(said("round the top edges 1 mm"), shape, face=face_at(shape, z=20))
    assert len(found.edges) == 4 and found.question is None
    found = find_edges(said("round the top and bottom edges 1 mm"), shape)
    assert found.question.key == "edge" and not found.edges


def test_upright_is_as_the_part_is_seen():
    shape = shape_of(plate(holes=()))
    lying = Placement.of(np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), np.zeros(3))  # turned on its side: what ran to the back stands up now
    found = find_edges(said("round the upright edges 1 mm"), shape, shown=lying)
    assert len(found.edges) == 4 and all(m[1] == 10 for m in middles(shape, found))
    found = find_edges(said("round the top edges 1 mm"), shape, shown=lying)
    assert len(found.edges) == 4 and all(m[1] == 20 for m in middles(shape, found))


def test_a_rod_has_no_upright_edge():
    found = find_edges(said("round the vertical edges 1 mm"), shape_of(extruded((0, 10, NEW, disc(0, 0, 5)))))
    assert found.question.key == "edge" and not found.edges


def test_a_pocket_and_its_floor():
    shape = shape_of(extruded((0, 10, NEW, box(0, 0, 40, 40)), (5, 5, CUT, box(10, 10, 20, 20))))
    order = said("round the vertical edges 1 mm")
    found = find_edges(order, shape)
    assert found.question.key == "inner"
    outer = find_edges(order.choose(found.question, 0), shape)
    assert len(outer.edges) == 4 and all(m[0] in (0, 40) for m in middles(shape, outer))


def test_the_chosen_edges_really_get_rounded():
    doc = plate(holes=())
    before = doc.rebuild().metrics.volume_mm3
    found = find_edges(said("round the vertical edges 2 mm"), shape_of(doc))
    session = SolidFeatureSession(doc, "fillet")
    session.add_edges(found.edges)
    session.set_fields(radius=2.0)
    assert session.edge_count() == 4 and session.update().ok
    session.commit(doc)
    assert before - doc.rebuild().metrics.volume_mm3 == pytest.approx(4 * (4 - math.pi) * 10, rel=1e-3)
