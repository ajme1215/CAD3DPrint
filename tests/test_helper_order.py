"""The AI helper's order form (docs/AI_HELPER_PLAN.md, step 1): sizes only from the sentence, and no word dropped in silence. No model, no window."""

from __future__ import annotations

import ast
import itertools
import random
from pathlib import Path

import pytest

from assistant.order import ACTIONS, KNOWN, LITTLE, SIDES, THROUGH, Order, Place, Question, check
from assistant.words import Number, Word, split

INCH = 25.4


def form(action="hole", size="not said", depth="not said", edge="not said", place="not_said", side="not_said"):
    return {"action": action, "size": size, "depth": depth, "edge_distance": edge, "place": place, "side": side}


def keys(order: Order) -> list[str]:
    return [q.key for q in order.questions()]


def left_over(order: Order) -> list[str]:
    return [order.sentence[a:b] for a, b in order.unused]


def numbers(text: str, unit: str = "mm") -> list[Number]:
    return [t for t in split(text, unit, KNOWN) if isinstance(t, Number)]


# ---- Sizes ------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, unit, mm",
    [
        ("5 mm", "in", 5), ("5mm", "mm", 5), ("5,5 mm", "mm", 5.5), (".5 cm", "mm", 5), ("5 millimeters", "in", 5), ("5 milimeter", "in", 5),
        ("2 centimeters", "mm", 20), ('1/4"', "mm", INCH / 4), ("1 1/2 in", "mm", 1.5 * INCH), ("1-1/2 inches", "mm", 1.5 * INCH), ("½ inch", "mm", INCH / 2),
        ('1½"', "mm", 1.5 * INCH), ("half an inch", "mm", INCH / 2), ("half inch", "mm", INCH / 2), ("a quarter inch", "mm", INCH / 4),
        ("three quarters of an inch", "mm", 0.75 * INCH), ("one and a half inches", "mm", 1.5 * INCH), ("an inch", "mm", INCH), ("two inches", "mm", 2 * INCH),
        ("5", "mm", 5), ("5", "in", 5 * INCH), ("1/4", "in", INCH / 4),
    ],
)  # fmt: skip
def test_a_size_is_read_with_its_unit(text, unit, mm):
    (number,) = numbers(text, unit)
    assert number.mm == pytest.approx(mm) and not number.choices and (number.start, number.end) == (0, len(text))


@pytest.mark.parametrize("text", ["0 mm", "1,000 mm", "90 degrees", "5 m", "5 feet", "-5 mm", "#8", "9" * 400])
def test_a_number_that_is_no_size(text):
    assert not any(n.is_size for n in numbers(text))


@pytest.mark.parametrize(
    "text, mm", [("5 in the corners", 5), ("5 in each corner", 5), ("5 in from the edge", 5 * INCH), ("5 in deep", 5 * INCH), ("5 in in the middle", 5 * INCH)]
)
def test_in_is_a_place_or_inches(text, mm):
    assert numbers(text)[0].mm == pytest.approx(mm)


@pytest.mark.parametrize("text", ["4 holes", "four holes", "4 small holes", "4x 5 mm holes", "4 M3 holes", "four 5mm holes", "all 4 corners"])
def test_how_many(text):
    assert [n.count for n in numbers(text)][0] == 4
    assert all(n.is_size for n in numbers(text)[1:])


def test_a_screw_needs_more_room_than_its_own_width():
    """A 5 mm hole for a 5 mm screw is too tight, and nobody would see it on the card."""
    order = check("a hole for a 5 mm screw in the middle, all the way through", form(size="5 mm", depth="through", place="middle"))
    assert order.ready and (order.screw, order.size, order.depth) == ("M5", 5.5, THROUGH) and "5.5 mm" in order.notes[0]
    assert check("M3 hole", form(size="M3")).size == 3.4 and check("m2.5 hole", form(size="M2.5")).screw == "M2.5"
    order = check("a hole for an M10 bolt", form(size="M10"))
    assert "M2 to M8" in order.refused and not order.ready and order.questions() == []
    for text, size in [('hole for a 1/4" bolt', '1/4"'), ("hole for a #8 screw", "8"), ("hole for a 7 mm screw", "7 mm")]:
        order = check(text, form(size=size))
        assert order.size is None and {"number", "size"} <= set(keys(order)), text


# ---- Rule 1: a size counts only if it stands in the sentence -------------------------------------------------------------------------------


@pytest.mark.parametrize("size", ["5 mm", "4 mm", "15 cm", "1", "", "15 mm 5 mm", "as wide as the other one"])
def test_a_size_that_is_not_in_the_sentence_is_never_taken(size):
    order = check("a hole of about 15 mm in the middle", form(size=size, place="middle"))
    assert order.size is None and "size" in keys(order)
    assert [n.text for n in order.spare] == ["15 mm"]  # and the one that is there is asked about


def test_the_words_next_to_a_number_win_over_the_form():
    order = check("8 mm holes in the corners, 5 mm from the edges, 12 deep", form(size="5 mm", depth="8 mm", edge="12", place="each_corner"))
    assert (order.size, order.edge, order.depth) == (8, 5, 12) and order.ready


def test_a_unit_the_form_left_out_or_added_is_no_other_size():
    assert check("hole, 5 cm", form(size="5")).size == 50
    assert check("hole, 5", form(size="5 mm"), "in").size == pytest.approx(5 * INCH)
    assert check("hole, 5 cm", form(size="5 mm")).size is None


def test_a_number_without_a_unit_is_said():
    assert check("hole of 5", form(size="5"), "in").notes == ('"5" has no unit: it is 5 inches.',)
    assert check("hole of 5 mm", form(size="5 mm"), "in").notes == ()


def test_two_ways_to_read_it_are_asked():
    order = check("make 4 1/4 inch holes in the corners", form(size="1/4 inch", place="each_corner"))
    (question,) = [q for q in order.questions() if q.key == "number"]
    assert question.choices == ('4 1/4"', '4 holes, 1/4"') and order.size is None
    number = order.unclear[0][1]
    many, one = order.with_reading(number, 1), order.with_reading(number, 0)
    assert (many.count, many.size) == (4, pytest.approx(INCH / 4)) and (one.count, one.size) == (None, pytest.approx(4.25 * INCH))
    order = check("1/4 hole", form(size="1/4"))  # a part in mm
    assert [q.choices for q in order.questions() if q.key == "number"] == [('1/4"', "0.25 mm")]
    assert not check("1/4 hole", form(size="1/4"), "in").unclear


# ---- Rule 2: no word is dropped in silence -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, left",
    [
        ("a 5 mm hole in each corner except the front left", ["except the front left"]),
        ("5 mm countersunk holes in each corner", ["countersunk"]),
        ("a 5 mm hole in each corner and round the top edges", ["and round the top edges"]),
        ("a 5 mm hole in each corner, not the back ones", ["not the back ones"]),
        ("only a 5 mm hole in each corner", ["only"]),
        ("a 5 mm hole in each corner of the lid", ["lid"]),
        ("5 mm threaded holes in each corner", ["threaded"]),
        ("a 5 mm hole in each corner and one in the middle", ["and", "middle"]),
        ("a 5 mm hole in each corner halfway through", ["halfway through"]),
        ("a 5 mm hole in each corner, twice as deep as the other", ["twice", "as deep as the other"]),
    ],
)
def test_words_that_were_not_used_stop_it(text, left):
    order = check(text, form(size="5 mm", depth="through", edge="not said", place="each_corner"))
    assert "words" in keys(order) and not order.ready
    for words in left:
        assert any(set(words.split()) <= set(found.split()) for found in left_over(order)) or words in " ".join(left_over(order)), left_over(order)


@pytest.mark.parametrize(
    "text, filled",
    [
        ("hole dead center 9mm thru", form(size="9mm", depth="through", place="middle")),
        ("4mm hloes in al corners 6 mm frm edges, thru", form(size="4mm", depth="through", edge="6 mm", place="each_corner")),
        ("a 3 mm hole at each corner 5mm in from the edges and all the way through", form(size="3 mm", depth="through", edge="5mm", place="each_corner")),
        ("a 3 mm hole in the middle and through", form(size="3 mm", depth="through", place="middle")),
        ("holes at the corners, diameter 5, distance from edges 10, through", form(size="5", depth="through", edge="10", place="each_corner")),
        ("makea hole in the midle 5mm thru", form(size="5mm", depth="through", place="middle")),
        ("I would like to have holes of 4 mm in each of the corners, 5 mm from the edges, 3 deep", form(size="4 mm", depth="3", edge="5 mm", place="each_corner")),
        ("a small hole at this point, 2 mm, 1 mm deep", form(size="2 mm", depth="1 mm", place="here")),
        ("plese put a tiny 5 mm hole here and make it 4 mm deep", form(size="5 mm", depth="4 mm", place="here")),
        ("only one 5 mm hole in the middle, through", form(size="5 mm", depth="through", place="middle")),
        ("one 5 mm hole in each corner, 6 mm from the edges, through", form(size="5 mm", depth="through", edge="6 mm", place="each_corner")),
    ],
)  # fmt: skip
def test_no_needless_question(text, filled):
    order = check(text, filled)
    assert order.ready and order.count in (None, 1), order.questions()


@pytest.mark.parametrize(
    "text",
    [
        "a 5 mm hole in the middle and through the back",
        "a 5 mm hole in the middle and all the way through a pin",
        "a 5 mm hole in the middle and one here, through",
        "only a 5 mm hole in the middle, through",
        "only the top 5 mm hole in the middle, through",
        "a smaller 5 mm hole in the middle, through",
        "one 5 mm hole in the corners, through",
        "one 5 mm hole and one 3 mm hole in the middle, through",
        "a 5 mm hole in the middle, through, and make it 3 mm wide",
        "a 5 mm hole in the middle, through, and make the part 3 mm deep",
        "a little bigger 5 mm hole in the middle, through",
    ],
)
def test_words_like_those_still_ask(text):
    corner = "corners" in text
    order = check(text, form(size="5 mm", depth="through", place="each_corner" if corner else "middle"))
    assert not order.ready and ("words" in keys(order) or "number" in keys(order) or order.count == 1), order


def test_a_place_and_a_side_need_their_words():
    assert check("a 5 mm hole", form(size="5 mm", place="each_corner", side="top")).place is None
    assert check("a 5 mm hole", form(size="5 mm", place="each_corner", side="top")).side == ""
    for text in ["a 5 mm hole in the corner", "a 5 mm hole in the top left corner", "a 5 mm hole in the top corner"]:
        order = check(text, form(size="5 mm", place="each_corner", side="top"))
        assert order.place is None and order.side == "" and {"words", "place"} <= set(keys(order)), text
    order = check("a 5 mm hole in the middle of the left side", form(size="5 mm", place="middle", side="left"))
    assert (order.place, order.side) == (Place.MIDDLE, "left") and keys(order) == ["depth"]
    assert check("5 mm hole right in the middle", form(size="5 mm", place="middle", side="right")).side == ""


def test_not_through_is_no_through():
    order = check("holes in each corner, 5 mm, not through", form(size="5 mm", depth="through", place="each_corner"))
    assert order.depth is None and {"words", "depth"} <= set(keys(order))
    order = check("holes in each corner, 5 mm, not through, 8 mm deep", form(size="5 mm", depth="8 mm", place="each_corner"))
    assert order.depth == 8 and keys(order) == ["edge"]
    assert check("a 5 mm hole in the middle", form(size="5 mm", depth="through", place="middle")).depth is None


@pytest.mark.parametrize("text, place", [("5 mm holes in all four corners", "each_corner"), ("corner holes 5 mm", "each_corner"), ("5 mm hole where i clicked", "here")])
def test_other_words_for_a_place(text, place):
    order = check(text, form(size="5 mm", place=place))
    assert order.place == place and not order.unused


def test_a_count_that_does_not_go_with_the_place_is_asked():
    order = check("two 5 mm holes in the middle, through", form(size="5 mm", depth="through", place="middle"))
    assert keys(order) == ["count"] and order.with_one_hole().ready
    assert keys(check("5 mm holes in the middle, through", form(size="5 mm", depth="through", place="middle"))) == ["count"]
    assert check("three 5 mm holes in the corners", form(size="5 mm", place="each_corner")).count == 3  # compared with the corners later


# ---- Ordinary sentences --------------------------------------------------------------------------------------------------------------------


def test_the_owner_s_example():
    order = check("add a 5 mm hole in each corner", form(size="5 mm", place="each_corner"))
    assert keys(order) == ["depth", "edge"] and not order.ready
    order = order.with_size("depth", THROUGH).with_size("edge", 8)
    assert order.ready and (order.size, order.depth, order.edge, order.place) == (5, THROUGH, 8, Place.EACH_CORNER)
    said = {order.sentence[m.start : m.end]: m.meaning for m in order.marks}
    assert said == {"5 mm": "width of the hole", "each": "in each corner", "corner": "in each corner"}


@pytest.mark.parametrize(
    "text, filled, unit, want",
    [
        ("ad 5mm hoels in teh cornres, 8 from teh edges, all the way thru", form(size="5mm", edge="8", depth="through", place="each_corner"), "mm", (5, THROUGH, 8, "")),
        ("i need holes in all corners 4.5mm thru, 10 mm in from the sides", form(size="4.5mm", edge="10 mm", depth="through", place="each_corner"), "mm", (4.5, THROUGH, 10, "")),
        ("hole in the center of the front, 8 wide and 12 deep", form(size="8", depth="12", place="middle", side="front"), "mm", (8, 12, None, "front")),
        ("drill a 1/4\" hole here, 1/2 in deep", form(size='1/4"', depth="1/2 in", place="here"), "mm", (INCH / 4, INCH / 2, None, "")),
        ("put 4 holes for M3 screws in the corners, 6mm from the edges, right through", form(size="M3", edge="6mm", depth="through", place="each_corner"), "mm", (3.4, THROUGH, 6, "")),
        ("1/4 holes in the corners 1/2 from the edges through", form(size="1/4", edge="1/2", depth="through", place="each_corner"), "in", (INCH / 4, THROUGH, INCH / 2, "")),
    ],
)  # fmt: skip
def test_a_complete_sentence_needs_no_question(text, filled, unit, want):
    order = check(text, filled, unit)
    assert order.questions() == [] and order.ready
    assert (order.size, order.depth, order.edge, order.side) == (pytest.approx(want[0]), *want[1:])


@pytest.mark.parametrize("action", [a for a in ACTIONS if a != "hole"] + ["", "format the disk", "hole "])
def test_what_it_cannot_do_it_says(action):
    order = check("round the edges 2 mm", form(action))
    assert order.refused and not order.ready and order.questions() == [] and order.marks == ()


def test_a_row_and_a_place_from_one_edge_are_refused_with_the_way_by_hand():
    assert "in a row" in check("3 holes in a row, 20 mm apart", form(place="row")).refused
    assert "from one edge" in check("a hole 1 inch from the left edge", form(edge="1 inch", place="from_one_edge")).refused
    assert "Pattern" in check("3 holes in a row, 20 mm apart", form(place="row")).refused
    assert "Sketch on Face" in check("a hole 1 inch from the left edge", form(edge="1 inch", place="from_one_edge")).refused
    # also when the form calls it "each corner"
    for text in ["3 5 mm holes in a row", "a 5 mm hole 1 inch from the left edge", "hole 10 mm in from the front and 20 mm from the right side", "holes 20 mm apart", "a grid of 5 mm holes"]:
        assert any(w in check(text, form(size="5 mm", edge="1 inch", depth="through", place="each_corner")).refused for w in ("in a row", "from one edge")), text
    for text in ["a 5 mm hole in the middle of the front, 8 mm deep", "5 mm holes on the left side in each corner, 3 mm from the edges", "a 5 mm hole in line with the rest"]:
        assert not check(text, form(size="5 mm")).refused, text


# -- found by the review of 2026-12-24: each of these made a wrong hole without a question. The forms are what the real models answered --

M, C, H = "middle", "each_corner", "here"


@pytest.mark.parametrize("sentence, answers, field, key", [
    ("a hole 3 in diameter in the middle, through", dict(size="3", place=M), "size", "number"),
    ("a hole 6 in diameter in the middle, through", dict(size="6 in", place=M), "size", "number"),
    ("a 4 mm hole in the middle, 5 in depth", dict(size="4 mm", depth="5", place=M), "depth", "number"),
    ("a hole of 5 in teh middle, through", dict(size="5", place=M), "size", "number"),
    ("a hole 5 in here, through", dict(size="5", place=H), "size", "number"),
    ("holes of 5 in four corners, 10 from the edges, through", dict(size="5", edge="10", place=C), "size", "number"),
    ("holes of 5 in evry corner, 10 from the edges, through", dict(size="5", edge="10", place=C), "size", "number"),
    ("a hole of 5 in front in the middle, through", dict(size="5", place=M, side="front"), "size", "number"),
    ("3 mm holes in the corners 5 in from the edges, through", dict(size="3 mm", edge="5", place=C), "edge", "number"),
    ("a 5 mm hole in one of the corners, 5 mm from the edges, through", dict(size="5 mm", edge="5 mm", place=C), "place", "place"),
    ("5 mm holes in some of the corners, 5 mm from the edges, through", dict(size="5 mm", edge="5 mm", place=C), "place", "place"),
    ("5 mm holes in some corners, 5 mm from the edges, through", dict(size="5 mm", edge="5 mm", place=C), "place", "place"),
    ("5 mm holes in two of the corners, 5 mm from the edges, through", dict(size="5 mm", edge="5 mm", place=C), "place", "place"),
    ("5 mm holes in most corners, 5 mm from the edges, through", dict(size="5 mm", edge="5 mm", place=C), "place", "place"),
    ("a 5 mm hole in any corner, 5 mm from the edges, through", dict(size="5 mm", edge="5 mm", place=C), "place", "place"),
    ("5 mm holes in the right corners through, 5 mm from the edges", dict(size="5 mm", edge="5 mm", place=C), "", "words"),
    ("5 mm holes in the right corners through, 5 mm from the edges", dict(size="5 mm", edge="5 mm", place=C, side="right"), "", "words"),
    ("a 5 mm hole in the middle on the right, through", dict(size="5 mm", place=M), "", "words"),
    ("add a hole in the middle of the 40 mm wide plate, through", dict(place=M), "size", "number"),
    ("a hole in the middle of the 20 mm plate, 5 mm deep", dict(size="20 mm", depth="5 mm", place=M), "size", "number"),
    ("the plate is 10 mm deep, drill a 5 mm hole in the middle", dict(size="5 mm", place=M), "depth", "number"),
    ("the plate is 10 mm deep, drill a 5 mm hole in the middle", dict(size="5 mm", depth="10 mm", place=M), "depth", "number"),
    ("5 mm holes in the corners, 3 mm deep, 5 mm from the edges on both sides", dict(size="5 mm", depth="3 mm", edge="5 mm", place=C), "", "words"),
    ("5 mm holes in each corner, 10 mm from the edges to the edge of the hole, through", dict(size="5 mm", edge="10 mm", place=C), "", "words"),
    ("a 5 mm hole in the middle of the big hole, through", dict(size="5 mm", place=M), "", "words"),
    ("a hole for a screw of 3 mm in the middle, through", dict(size="3 mm", place=M), "", "screw"),
    ("a screw hole in the middle, 3 mm, through", dict(size="3 mm", place=M), "", "screw"),
    ("make the hole in the middle 5 mm wide, through", dict(size="5 mm", place=M), "", "confirm"),
    ("a hole in the middle, 5 mm, 10 mm", dict(size="5 mm", depth="10 mm", place=M), "", "confirm"),
    ("a hole in the middle, 5 mm, 10 mm", dict(size="10 mm", depth="5 mm", place=M), "", "confirm"),
    ("holes in the corners, 5 mm, 10 mm, through", dict(size="10 mm", edge="5 mm", place=C), "", "confirm"),
    ("5 mm holes in each corner, 8 mm", dict(size="5 mm", edge="8 mm", place=C), "", "confirm"),
])  # fmt: skip
def test_what_is_not_clear_is_asked(sentence, answers, field, key):
    order = check(sentence, form(**{"depth": "through" if "through" in sentence else "not said", **answers}))
    assert key in keys(order)
    assert not field or getattr(order, field) is None


def test_from_one_edge_is_refused():
    order = check("5 mm holes in the corners, 10 mm from one edge, through", form(size="5 mm", depth="through", edge="10 mm", place=C))
    assert "from one edge" in order.refused


@pytest.mark.parametrize("sentence, unit, answers, want", [
    ("a 1 in hole in the middle, through", "mm", dict(size="1 in", place=M), dict(size=INCH, depth=THROUGH, side="")),
    ("a hole 1 in wide in the middle, 2 in deep", "mm", dict(size="1 in", depth="2 in", place=M), dict(size=INCH, depth=2 * INCH)),
    ("a hole 1in diameter in the middle, through", "mm", dict(size="1in", place=M), dict(size=INCH)),
    ("a hole 3 in diameter in the middle, through", "in", dict(size="3", place=M), dict(size=3 * INCH)),
    ("holes of 5 in the corners, 10 from the edges, through", "mm", dict(size="5", edge="10", place=C), dict(size=5, edge=10)),
    ("a 5 mm hole on the right in the middle, 3 mm deep", "mm", dict(size="5 mm", depth="3 mm", place=M, side="right"), dict(depth=3, side="right")),
    ("a 5 mm hole right in the middle, right through", "mm", dict(size="5 mm", place=M), dict(depth=THROUGH, side="")),
    ("put a 5 mm hole here right through the whole part", "mm", dict(size="5 mm", place=H), dict(depth=THROUGH, side="")),
    ("a 3 mm hole for a screw in the middle, through", "mm", dict(size="3 mm", place=M), dict(size=3)),
    ("5 mm holes in all four of the corners, 8 mm, through", "mm", dict(size="5 mm", edge="8 mm", place=C), dict(edge=8)),
    ("5 mm hole in the middle of the plate, 8 mm deep", "mm", dict(size="5 mm", depth="8 mm", place=M), dict(size=5, depth=8)),
])  # fmt: skip
def test_what_is_clear_is_not_asked(sentence, unit, answers, want):
    order = check(sentence, form(**{"depth": "through" if "through" in sentence else "not said", **answers}), unit)
    assert order.ready, order.questions()
    for field, value in want.items():
        assert getattr(order, field) == (value if isinstance(value, str) else pytest.approx(value)), field


def test_a_number_that_gets_its_use_on_the_card():
    order = check("a 5 mm hole in the middle, 8 mm from the edges, through", form(size="5 mm", depth="through", place=M)).without_unused()
    (question,) = order.questions()
    assert question.choices == ("leave it out",)  # the distance from the edges is only for corners: it is not offered, and not dropped later
    with pytest.raises(ValueError):
        order.with_role(question.number, "edge")
    order = check("a 5 mm hole in the middle, 1/4", form(size="5 mm", place=M))
    order = order.choose(order.questions()[0], 0)
    (question,) = order.questions()
    assert question.choices == ('1/4"', "0.25 mm") and order.choose(question, 0).depth == pytest.approx(INCH / 4)
    order = check("a hole in the middle 5, through", form(depth="through", place=M), "in")
    order = order.choose(order.questions()[0], 0)
    assert order.size == 5 * INCH and "5 inches" in order.notes[-1]


def test_the_screw_or_the_hole():
    order = check("a screw hole in the middle, 3 mm, through", form(size="3 mm", depth="through", place=M))
    screw, hole = (order.choose(order.questions()[0], k) for k in (0, 1))
    assert (screw.size, screw.screw, screw.ready) == (3.4, "M3", True) and (hole.size, hole.screw, hole.ready) == (3, "", True)


@pytest.mark.parametrize("field, text, words", [
    ("size", "5 mm deep", "width of the hole.*depth"), ("depth", "8 mm wide", "depth.*width"), ("size", "5 mm from the edge", "width"), ("edge", "5 deep", "distance"),
    ("size", "3 in diameter", "two ways"), ("depth", "5 in depth", "two ways"), ("size", "screw 3 mm", "M3"),
])  # fmt: skip
def test_an_answer_in_the_wrong_box(field, text, words):
    with pytest.raises(ValueError, match=words):
        Order().typed(field, text)


def test_the_choices_on_the_card():
    order = check("a 1/4 hole and 9 mm except here", form(size="1/4"))
    while order.questions():
        q = order.questions()[0]
        before = order.questions()
        order = order.choose(q, 0) if q.choices else order.typed(q.key, "5")
        assert order.questions() != before, q
    assert (order.size, order.depth, order.place) == (pytest.approx(INCH / 4), 9, Place.EACH_CORNER)
    assert keys(check("holes here 5 mm deep 3 mm wide", form(size="3 mm", depth="5 mm", place="here"))) == ["count"]
    with pytest.raises(ValueError):
        Order().choose(Question("size", "?"), 0)


def test_a_distance_from_the_edges_is_not_dropped_in_silence():
    order = check("a 5 mm hole 8 mm from the edges, through", form(size="5 mm", depth="through", edge="8 mm"))
    assert keys(order) == ["place"] and order.edge == 8
    middle = order.choose(order.questions()[0], 1)
    assert middle.edge is None and "8 mm from the edges is not used" in middle.notes[-1] and "distance from the edges" not in [m.meaning for m in middle.marks]
    assert order.with_place(Place.EACH_CORNER).edge == 8


@pytest.mark.parametrize("field, text, unit, want", [
    ("size", "5", "mm", 5), ("size", " 5 mm ", "in", 5), ("size", "5", "in", 5 * INCH), ("size", '1/4"', "mm", INCH / 4), ("edge", "half an inch", "mm", INCH / 2),
    ("size", "M4", "mm", 4.5), ("depth", "all the way through", "mm", THROUGH), ("depth", "thru", "mm", THROUGH), ("depth", "8 mm deep", "mm", 8), ("edge", "8 from the edges", "mm", 8),
])  # fmt: skip
def test_typed_answers(field, text, unit, want):
    order = Order(unit=unit).typed(field, text)
    assert getattr(order, field) == (want if isinstance(want, str) else pytest.approx(want))


@pytest.mark.parametrize("field, text", [
    ("size", ""), ("size", "wide"), ("size", "5 6"), ("size", "-5"), ("size", "0"), ("size", "1/4"), ("size", "M12"), ("edge", "M3"), ("depth", "not through"),
    ("size", "5 or 6 mm"), ("size", "twice 5 mm"), ("size", "5 degrees"), ("edge", "through"),
])  # fmt: skip
def test_answers_that_are_no_size(field, text):
    with pytest.raises(ValueError, match="[a-z]"):
        Order().typed(field, text)


def test_answers():
    order = check("a hole of 5 mm and 9 mm in the middle", form(place="middle"))
    five, nine = order.spare
    assert "width of the hole" in next(q for q in order.questions() if q.key == "number").choices
    order = order.with_role(five, "size").with_role(nine, None).without_unused().with_size("depth", 3)
    assert order.ready and (order.size, order.depth) == (5, 3)
    for bad in (0, -1, float("nan"), float("inf"), "5"):
        with pytest.raises(ValueError):
            order.with_size("size", bad)
    with pytest.raises(ValueError):
        order.with_size("edge", THROUGH)
    with pytest.raises(ValueError):
        order.with_size("place", 5)


# ---- Whatever the AI answers ---------------------------------------------------------------------------------------------------------------

SENTENCES = {
    "add a 5 mm hole in each corner, 8 mm from the edges, 12 mm deep": (5, 12, 8, "each_corner", ""),
    "8 mm holes in the corners, 5 mm from the edges": (8, None, 5, "each_corner", ""),
    "15 mm hole in the middle of the top, 5 mm deep": (15, 5, None, "middle", "top"),
    "a hole in the middle of the left side, all the way through": (None, THROUGH, None, "middle", "left"),
    "M3 hole here, 20 deep": (3.4, 20, None, "here", ""),
    "a hole for an M4 screw in every corner except one": (4.5, None, None, "each_corner", ""),
}


@pytest.mark.parametrize("text", SENTENCES)
def test_no_answer_of_the_ai_can_make_a_wrong_hole(text):
    """Every mix of sizes, places and sides, right or wrong: an order without questions is always the one that was typed."""
    size, depth, edge, place, side = SENTENCES[text]
    sizes = ["not said", "5 mm", "8 mm", "15 mm", "12 mm", "4 mm", "M3", "M4", "20", "through"]
    ready = 0
    for s, d, e, p in itertools.product(sizes, sizes, sizes, ["not_said", *Place]):
        for where in ("not_said", *SIDES):
            order = check(text, form(size=s, depth=d, edge=e, place=p, side=where))
            for got, right in ((order.size, size), (order.depth, depth), (order.edge, edge)):
                assert got is None or got == right, (s, d, e, p, where, order)
            assert order.place in (None, place) and order.side in ("", side)
            if order.ready:
                ready += 1
                assert (order.size, order.depth, order.place, order.side) == (size, depth, place, side)
    assert ready or None in (size, depth) or "except" in text


def test_nonsense_never_breaks_it():
    rng = random.Random(3)
    bits = ["5", "mm", "1/4", '"', "M3", "m", "hole", "holes", "in", "each", "corner", "½", "and", "half", "an", "inch", "x", "#", "-", ",", "not", "through", "ø", "5,5", "teh", "", "🙂", "\n"]
    for _ in range(4000):
        text = rng.choice([" ", ""]).join(rng.choices(bits, k=rng.randrange(0, 9)))
        order = check(text, {k: rng.choice([*bits, None, [], 5, "each_corner", "hole"]) for k in form()}, rng.choice(["mm", "in", ""]))
        order.questions()
        tokens = split(text, "mm", KNOWN)
        assert all(0 <= t.start < t.end <= len(text) for t in tokens) and all(a.end <= b.start for a, b in itertools.pairwise(tokens))
    for bad in (None, {}, {"action": None}, {"action": ["hole"]}):
        assert check("a hole", bad).refused  # type: ignore[arg-type]


def test_typing_mistakes():
    def read(text):
        return [t.name for t in split(text, "mm", KNOWN, LITTLE) if isinstance(t, Word)]

    assert read("teh hoels thru form edgse conrer middel deap Center") == "the holes through from edges corner middle deep middle".split()
    for word in ["slot", "wide", "side", "lid", "expect", "bottle", "shaft", "and", "nut", "wall", "same", "thin", "plane"]:  # real words stay, and are asked about
        assert read(word) == [word]
    order = check("a 5 mm hole in the middle of the wall, through", form(size="5 mm", depth="through", place="middle"))
    assert left_over(order) == ["wall"]  # it was read as "will", and nobody was told


def test_the_kernel_does_not_know_the_helper_and_the_helper_no_window():
    root = Path(__file__).resolve().parent.parent
    for folder, banned in {"cad_core": {"assistant"}, "print_export": {"assistant"}, "assistant": {"ui_desktop", "PySide6", "vtk", "vtkmodules"}}.items():
        for file in (root / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                assert not {n.split(".")[0] for n in names} & banned, file
