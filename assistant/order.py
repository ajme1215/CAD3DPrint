"""The order form the local AI fills in, and the checks it goes through. Ordinary code: the AI only proposes.

``check`` takes the sentence and the filled-in form. A size counts only if it stands in the sentence, the program reads the number itself, and every
word and number has to be used for something. What is missing or left over becomes a question. The order is ready when no question is left.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from assistant.phrases import (
    COUNTERBORE,
    COUNTERSINK,
    PHRASE_WORDS,
    RIM_NOUNS,
    RIM_WORDS,
    ROW_WAYS,
    SIDE_WORDS,
    evenly,
    find_rim,
    more_rows,
    named_edges,
    not_meant_place,
    not_through,
    one_edge,
    other_wishes,
    row_way,
    row_words,
)
from assistant.words import NUMBER_WORDS, SCREW_WORDS, SCREWS, Number, Word, as_screw, name_at, said_size, split
from cad_core.modeling.hole_standards import CSK_ANGLE_DEG, SIZES, US_SIZES, HolePreset, hole_preset
from sketch_ingest.size_text import UNIT_MM

THROUGH = "through"
NOT_SAID = "not said"
EVENLY = "evenly"
MIDDLE = "middle"
#: On the back of the part left is right, so it is asked (``seen_from``: "back" or "front")
SEEN_FROM = ("From the back", "From the front")
#: More holes than this in a row are a typing mistake
MOST_IN_A_ROW = 50


class Place(StrEnum):
    EACH_CORNER = "each_corner"
    MIDDLE = "middle"
    HERE = "here"
    ROW = "row"
    FROM_ONE_EDGE = "from_one_edge"


SIDES = ("top", "bottom", "left", "right", "front", "back")

#: What the form can ask for -> how it is done by hand ("" for holes)
ACTIONS = {
    "hole": "",
    # (what is really about edges is read by ``assistant/edges.py``)
    "round_edges": "If edges should be rounded, type for example: round the top edges 2 mm. Or use Fillet.",
    "bevel_edges": "If edges should be slanted, type for example: chamfer the top edges 1 mm. Or use Chamfer.",
    "hollow": "I can't hollow a part out yet. Use Shell for that.",
    "change_size": "I can't change a size yet. Use Sizes for that.",
    "delete_step": "I can't delete a step yet. Do it in the Feature History.",
    "undo": "I can't take a step back. Use Undo (Ctrl+Z) for that.",
    "something_else": "I can only make holes, and round or slant edges.",
}
_MORE_ROWS = "I can only make one row of holes. Make it, then use Linear Pattern for the others."
_CORNERS_FROM_ONE_EDGE = "I can't measure corner holes from one edge. Type one distance for both edges, for example 10 mm from the edges."

# ---- The words the program knows. Everything else in a sentence is reported as not understood ----------------------------------------

_FILLER = frozenset(
    """a an the add make making put drill bore cut create give place get do want need would like i i'd i'll we me my please can could you some new another
    more also of in on at to into with for it it's its is are be that which should will go goes going hole holes part plate piece body model object
    just exactly about roughly size sized big small large tiny huge little have one ok okay so x at""".split()
)
_WORDS = {
    "size": frozenset("wide diameter across width drill fit fits".split()) | SCREW_WORDS,
    "depth": frozenset("deep depth down".split()),
    THROUGH: frozenset("through all way whole entire completely right clean straight".split()),
    "edge": frozenset("distance from edge edges side sides rim border away inside each all every both outside".split()),
    Place.EACH_CORNER: frozenset("corner corners each every all four".split()),
    Place.MIDDLE: frozenset("middle right dead".split()),
    Place.HERE: frozenset("here there this spot point clicked selected where".split()),
    Place.ROW: frozenset("row rows line lined apart grid".split()),
    "spacing": frozenset("apart spaced spacing every".split()),
    "rim_width": RIM_WORDS | {"wide", "across"},
    "rim_depth": RIM_WORDS | {"deep"},
}
_FACE_WORDS = frozenset({"side", "face", "surface"})
#: Known, so that a typing mistake is not taken for another word, but the helper does nothing with them: they always stop it
_STOPPERS = frozenset(
    """and or but not no except without only then half halfway partway partly part-way two slot slots notch pocket square hex oval round rounded pin
    boss block text thread threaded tapped tap insert inserts countersunk countersink counterbore counterbored blind angled tilted between around
    twice double bigger smaller larger deeper wider widen narrower narrow enlarge shallower belt belts radius slide wire hope hose home pole mole tip tops shell cone face faces""".split()
)
LITTLE = _FILLER - {"hole", "holes", "drill"}
_PART_WORDS = frozenset("plate part piece body model object".split())
KNOWN = _FILLER | _FACE_WORDS | _STOPPERS | PHRASE_WORDS | frozenset().union(*_WORDS.values(), *SIDE_WORDS.values()) | {"halves"}
KNOWN -= {"dead"}  # only as it is: "deap" is a slip of "deep"

_FIELDS = ("size", "depth", "edge", "spacing", "rim_width", "rim_depth")
#: Questions that are answered by typing
TYPED = (*_FIELDS, "edge2", "how_many")
ALL_THROUGH, LEAVE_OUT = "All the way through", "leave it out"
PLACE_WORDS = {Place.EACH_CORNER: "In each corner", Place.MIDDLE: "In the middle", Place.HERE: "Where I click", Place.ROW: "In a row", Place.FROM_ONE_EDGE: "Measured from the edges"}


@dataclass(frozen=True, slots=True)
class Mark:
    """What a piece of the sentence was taken for."""

    start: int
    end: int
    meaning: str


@dataclass(frozen=True, slots=True)
class Question:
    """``key``: a field of the order (``TYPED``), "number" (what is it for, or which of two readings), "words" (leave them out?), "confirm" (is it
    meant like this?) or "screw" (the size of the screw or of the hole?). ``number``: the one that is asked about; ``found``: how many corners there are."""

    key: str
    text: str
    choices: tuple[str, ...] = ()
    number: Number | None = None
    found: int = 0


@dataclass(frozen=True, slots=True)
class Order:
    """Holes to make. Sizes are in mm; None: not known yet. ``depth`` may be ``THROUGH``."""

    sentence: str = ""
    unit: str = "mm"
    refused: str = ""  # why nothing is done, and what does it by hand
    size: float | None = None
    screw: str = ""
    depth: float | str | None = None
    edge: float | None = None
    place: Place | None = None
    side: str = ""
    count: int | None = None
    many: bool = False  # "holes", without saying how many
    spare: tuple[Number, ...] = ()  # numbers nobody knows the use of
    unclear: tuple[tuple[str, Number], ...] = ()  # (field, number that can be read in two ways)
    unused: tuple[tuple[int, int], ...] = ()  # words that were not understood
    marks: tuple[Mark, ...] = ()
    notes: tuple[str, ...] = ()
    confirm: tuple[str, ...] = ()  # what was read out of the sentence without it being said clearly
    screw_or_hole: str = ""  # "M3": the 3 mm may be the screw or the hole
    corners: int = 0  # so many were found and are all meant (an answer, never from the sentence)
    middle_ok: bool = False  # of a side that has no clear middle (an answer too)
    # Measured from named edges, and in a row. ``edge`` is the distance from ``edge_of``, a side as it is seen ("left"); "" in the corners
    edge_of: str = ""
    edge2: float | None = None
    edge2_of: str = ""  # a side, or ``MIDDLE``: in the middle the other way
    seen_from: str = ""  # on the back of the part: from where left is left
    spacing: float | str | None = None  # from middle to middle, or ``EVENLY``
    along: str = ""  # a key of ``ROW_WAYS``
    # Room for the head of the screw
    rim: str = ""  # ``COUNTERBORE`` or ``COUNTERSINK``
    rim_width: float | None = None
    rim_depth: float | None = None
    rim_angle: float = CSK_ANGLE_DEG
    rim_exact: bool = True  # False: "a slanted rim" is no word for the size of a screw head, so that size is only offered
    recess: bool = False  # "a recess": for the head, or a hole that does not go through?
    blind: bool = False  # it must not go through

    @property
    def ready(self) -> bool:
        return not self.refused and not self.questions()

    def questions(self) -> list[Question]:
        if self.refused:
            return []
        out: list[Question] = []
        if self.unused:
            left = ", ".join(f'"{self.sentence[a:b]}"' for a, b in self.unused)
            out.append(Question("words", f"I did not understand {left}. Go on without it?", ("Go on without it",)))
        for number in dict.fromkeys(n for _field, n in self.unclear):
            out.append(Question("number", f'What does "{number.text}" mean?', tuple(self._reading(c) for c in number.choices), number))
        for text in self.confirm:
            out.append(Question("confirm", text, ("Yes",)))
        if self.screw_or_hole and self.size is not None and abs(self.size - _nominal(self.screw_or_hole)) < 1e-6:
            unit = "in" if self.screw_or_hole in US_SIZES else "mm"
            through = hole_preset(self.screw_or_hole, "normal").diameter_mm
            words = (f"The screw: make the hole {_short(through, unit)}, so that it goes through", f"The hole: {said_size(self.size, unit)}")
            out.append(Question("screw", f"Is {said_size(self.size, unit)} the screw or the hole?", words))
        for number in self.spare:
            roles = [name for f, name in ROLES.items() if self._can_be(f) and self._fits_as(f, number.mm)] if number.mm is not None else []
            out.append(Question("number", f'What is "{number.text}" for?', (*roles, LEAVE_OUT), number))
        if self.recess:
            words = ("A wider step for the screw head, and the hole goes on below it", "Only a hole that does not go all the way through")
            out.append(Question("recess", "What is the recess?", words))
        if self.size is None and not self._is_unclear("size"):
            out.append(Question("size", "How wide is the hole?"))
        if self.depth is None and not self._is_unclear("depth"):
            out.append(Question("depth", "How deep? (You typed that it must not go through.)") if self.blind else Question("depth", "How deep?", (ALL_THROUGH,)))
        out += self._rim_questions()
        if self.place is None:
            out.append(Question("place", "Where?", tuple(PLACE_WORDS.values())))
        elif self.place is Place.EACH_CORNER:
            if self.edge is None and not self._is_unclear("edge"):
                out.append(Question("edge", "How far from the edges to the middle of the hole?"))
        elif self.place is Place.ROW:
            if (self.count or 0) < 2:
                out.append(Question("how_many", "How many holes are in the row?"))
            if self.spacing is None and not self._is_unclear("spacing"):
                out.append(Question("spacing", "How far apart, from the middle of one hole to the next?", ("Spread them evenly",)))
        elif self.many or (self.count or 1) > 1:
            out.append(Question("count", "Here I can only make one hole. Make one?", ("Yes, one hole",)))
        if (self.place is Place.FROM_ONE_EDGE or self.place is Place.ROW and self.edge_of) and self.edge is None and not self._is_unclear("edge"):
            out.append(Question("edge", f"How far from the {self.edge_of or 'first'} edge to the middle of the hole?"))
        if self.edge2 is None and self.edge2_of not in ("", MIDDLE) and not self._is_unclear("edge2"):
            out.append(Question("edge2", f"How far from the {self.edge2_of} edge to the middle of the hole?"))
        return out

    def _rim_questions(self) -> list[Question]:
        if not self.rim:
            return []
        out = []
        too_narrow = self.rim_width is not None and self.size is not None and self.rim_width <= self.size
        if (self.rim_width is None or too_narrow) and not self._is_unclear("rim_width"):
            what = "recess" if self.rim == COUNTERBORE else "slanted rim"
            text = f"How wide is the {what} for the screw head?" + (f" It has to be wider than the hole, {said_size(self.size, self.unit)}." if too_narrow else "")  # type: ignore[arg-type]
            usual, kind = self._usual_head()[0], "socket" if self.rim == COUNTERBORE else "flat"
            offer = (f"As usual for the {kind} head of {self.screw}, {_short(usual, self.unit)}",) if usual is not None else ()
            out.append(Question("rim_width", text, offer))
        if self.rim == COUNTERBORE and self.rim_depth is None and not self._is_unclear("rim_depth"):
            out.append(Question("rim_depth", "How deep is the recess for the screw head?"))
        return out

    def _head(self) -> HolePreset | None:
        return hole_preset(self.screw, "normal") if self.screw else None

    def _can_be(self, field: str) -> bool:
        """Is this size still open? The distance from the edges does not count in the middle or where it was clicked."""
        if field == "edge" and self.place in (Place.MIDDLE, Place.HERE) or field == "spacing" and self.place is not Place.ROW:
            return False
        if field == "rim_width" and not self.rim or field == "rim_depth" and self.rim != COUNTERBORE:
            return False
        return getattr(self, field) is None and not self._is_unclear(field)

    def _fits_as(self, field: str, mm: float) -> bool:
        try:
            self.with_size(field, mm)
        except ValueError:
            return False
        return True

    def _is_unclear(self, field: str) -> bool:
        return any(f == field for f, _n in self.unclear)

    def _reading(self, choice: tuple[int | None, float]) -> str:
        count, mm = choice
        inches = abs(mm / 25.4 * 64 - round(mm / 25.4 * 64)) < 1e-6
        size = said_size(mm, "in" if inches else "mm")
        return f"{count} holes, {size}" if count else size

    # -- answers ------------------------------------------------------------------------------------------------------------------------

    def with_size(self, field: str, mm: float | str) -> Order:
        """The answer to a missing "size", "depth" (also ``THROUGH``), "spacing" (also ``EVENLY``) or another length."""
        if field not in (*_FIELDS, "edge2"):
            raise ValueError(f"Not a size of the order: {field!r}")
        if field == "depth" and mm == THROUGH and self.blind:
            raise ValueError("You typed that it must not go through. Type how deep.")
        if (field, mm) not in (("depth", THROUGH), ("spacing", EVENLY)):
            if not isinstance(mm, (int, float)) or not math.isfinite(mm) or mm <= 0:
                raise ValueError("A size has to be larger than zero.")
            if field == "rim_width" and self.size is not None and mm <= self.size:
                raise ValueError(f"It has to be wider than the hole, {said_size(self.size, self.unit)}.")
        order = replace(self, **{field: mm})
        if field in ("rim_width", "rim_depth"):
            return order._with_head_note()
        if field == "size":
            order = replace(order, screw="", rim_angle=CSK_ANGLE_DEG)
            if self._has_usual_head():  # the head of the screw before does not stay; one that was typed does
                order = replace(order, rim_width=None, rim_depth=None)
            order = order._with_head_note()
        return order

    def _usual_head(self) -> tuple[float | None, float | None]:
        """(width, depth) of the usual room for the head of this screw; None where there is none."""
        head = self._head()
        if head is None or not self.rim:
            return None, None
        return (head.csk_diameter_mm, None) if self.rim == COUNTERSINK else (head.cbore_diameter_mm, head.cbore_depth_mm)

    def _has_usual_head(self) -> bool:
        return self.rim_width is not None and (self.rim_width, self.rim_depth) == self._usual_head()

    def _with_head_note(self) -> Order:
        """The note about the usual room for the head stands there only while that is what is made."""
        notes = tuple(n for n in self.notes if not n.startswith(_HEAD_NOTES))
        if self._has_usual_head():
            wide = _short(self.rim_width, self.unit)  # type: ignore[arg-type]
            if self.rim == COUNTERSINK:
                notes += (f"{_HEAD_NOTES[1]} {wide} wide at {self.rim_angle:g} degrees, for the flat head of {self.screw}.",)
            else:
                notes += (f"{_HEAD_NOTES[0]} {wide} wide and {_short(self.rim_depth, self.unit)} deep, for a socket head {self.screw}.",)  # type: ignore[arg-type]
        return replace(self, notes=notes)

    def with_screw(self, screw: str) -> Order:
        """The hole such a screw goes through, with room for its head if that was asked for."""
        return replace(self.with_size("size", hole_preset(screw, "normal").diameter_mm), screw=screw).with_head()

    def with_head(self, offered: bool = False) -> Order:
        """The usual room for the head of the screw, unless a size of it was typed. ``offered``: the user clicked it; without that, only if the
        sentence says it clearly."""
        head = self._head()
        if head is None or not self.rim:
            return self
        order = replace(self, rim_angle=head.csk_angle_deg) if self.rim == COUNTERSINK else self
        wide, deep = self._usual_head()
        sizes_left = any(n.is_size for n in self.spare)  # one of them may be a size of the head
        if offered or (self.rim_exact and not sizes_left and self.rim_width is None and self.rim_depth is None and wide is not None):  # (a #12 has no usual recess)
            order = replace(order, rim_width=wide, rim_depth=self.rim_depth or deep)
        return order._with_head_note()

    def with_place(self, place: Place) -> Order:
        order = replace(self, place=place, corners=0, middle_ok=False, seen_from="")
        if place in (Place.MIDDLE, Place.HERE) and (self.edge is not None or self.spacing is not None):  # not dropped in silence
            said = ((self.edge, self._from(self.edge_of)), (self.edge2, self._from(self.edge2_of)), (self.spacing, "apart"))
            words = [f"{said_size(mm, self.unit)} {what}" for mm, what in said if isinstance(mm, (int, float))]
            left = tuple(m for m in self.marks if not m.meaning.startswith("distance"))
            note = (f"{' and '.join(words)} {'is' if len(words) == 1 else 'are'} not used: that does not go with this place.",) if words else ()
            order = replace(order, edge=None, edge_of="", edge2=None, edge2_of="", spacing=None, along="", marks=left, notes=(*self.notes, *note))
        return order

    @staticmethod
    def _from(side: str) -> str:
        return f"from the {side} edge" if side else "from the edges"

    def choose(self, question: Question, choice: int) -> Order:
        """The order after one of the ``choices`` of a question was clicked."""
        key, number = question.key, question.number
        if key == "words":
            return self.without_unused()
        if key == "number" and number is not None:
            if any(n == number for _f, n in self.unclear):
                return self.with_reading(number, choice)
            word = question.choices[choice]
            return self.with_role(number, next((f for f, name in ROLES.items() if name == word), None))
        if key == "depth":
            return self.with_size("depth", THROUGH)
        if key == "place":
            return self.with_place(list(PLACE_WORDS)[choice])
        if key == "count":
            return self.with_one_hole()
        if key == "corners":
            return self.with_corners(question.found)
        if key == "confirm":
            return replace(self, confirm=tuple(t for t in self.confirm if t != question.text))
        if key == "screw":
            order = replace(self, screw_or_hole="")
            return order.with_screw(self.screw_or_hole) if choice == 0 else order
        if key == "spacing":
            return self.with_size("spacing", EVENLY)
        if key == "rim_width":
            return self.with_head(offered=True)
        if key == "recess":
            if choice == 0:
                return replace(self, recess=False, rim=COUNTERBORE).with_head()
            return replace(self, recess=False, blind=True, depth=None if self.depth == THROUGH else self.depth)
        if key == "along":
            return replace(self, along=next(way for way, words in ROW_WAYS.items() if words == question.choices[choice]))
        if key == "seen_from":
            return replace(self, seen_from=("back", "front")[choice])
        if key == "which_edge":
            return replace(self, edge_of=question.choices[choice].lower())
        if key == "other_edge":
            return self._with_other_edge(question.choices[choice])
        if key == "middle":
            return self.with_middle_ok() if choice == 0 else self.with_place(Place.HERE)
        raise ValueError(f"Nothing to choose for {key!r}")

    def _with_other_edge(self, words: str) -> Order:
        """ "In the middle" or "From the back edge"."""
        side = next((s for s in SIDES if f"the {s} edge" in words), MIDDLE)
        return replace(self, edge2_of=side, edge2=None)

    def _with_how_many(self, text: str) -> Order:
        word = text.strip().lower().removesuffix("holes").strip()
        count = NUMBER_WORDS.get(word) or (int(word) if word.isascii() and word.isdigit() and len(word) < 4 else 0)
        if not 2 <= count <= MOST_IN_A_ROW:
            raise ValueError(f"Type how many holes, from 2 to {MOST_IN_A_ROW}.")
        return replace(self, count=count, many=False)

    def typed(self, field: str, text: str) -> Order:
        """The answer that was typed. ``ValueError`` says in plain words what is wrong with it."""
        if field == "how_many":
            return self._with_how_many(text)
        tokens = split(text, self.unit, KNOWN, LITTLE)
        numbers = [t for t in tokens if isinstance(t, Number)]
        if field == "depth" and not numbers and _is_through(tokens):
            return self.with_size("depth", THROUGH)
        if len(numbers) != 1 or not numbers[0].is_size or any(isinstance(t, Word) and t.name not in _ANSWER_WORDS for t in tokens):
            raise ValueError("Type one size, for example 5 mm or 1/4\".")
        number = numbers[0]
        cue = _cue(tokens, tokens.index(number))
        if cue not in ("", field) and not (cue == "edge" and field == "edge2") and not (cue in ("size", "depth") and field in ("rim_width", "rim_depth")):
            raise ValueError(f"This box is for the {ROLES['edge' if field == 'edge2' else field]}." + (f" That sounds like the {ROLES[cue]}." if cue in ROLES else ""))
        if not number.screw and any(isinstance(t, Word) and t.name in SCREW_WORDS for t in tokens):
            raise ValueError("For a screw type M and its size, for example M3. For a hole type only its width.")
        if number.screw:
            if field != "size" or number.screw not in SCREWS:
                raise ValueError(f"I know the holes for screws {_SCREWS_KNOWN}." if field == "size" else "Type a size, for example 5 mm.")
            return self.with_screw(number.screw)
        if number.choices or number.mm is None:
            raise ValueError("That can be read in two ways. Add mm or \" to it.")
        return self.with_size(field, number.mm)

    def with_corners(self, found: int) -> Order:
        """All the corners that were found, however many were typed."""
        return replace(self, corners=found, count=found, many=False)

    def with_middle_ok(self) -> Order:
        return replace(self, middle_ok=True)

    def with_one_hole(self) -> Order:
        return replace(self, count=1, many=False)

    def without_unused(self) -> Order:
        return replace(self, unused=())

    def with_reading(self, number: Number, choice: int) -> Order:
        """Which of the two readings of an unclear number is meant."""
        fields = [f for f, n in self.unclear if n == number]
        count, mm = number.choices[choice]
        order = replace(self, unclear=tuple(u for u in self.unclear if u[1] != number))
        if count is not None:
            order = replace(order, count=count, many=False)
        for field in fields:
            if order._fits_as(field, mm):  # else it is asked for again
                order = order.with_size(field, mm)
        return order

    def with_role(self, number: Number, field: str | None) -> Order:
        """What a spare number is for; None: leave it out."""
        order = replace(self, spare=tuple(n for n in self.spare if n != number))
        if field is None:
            return order
        if not order._can_be(field):
            raise ValueError(f"The {ROLES[field]} is known, or not needed.")
        order = replace(order, marks=(*order.marks, Mark(number.start, number.end, ROLES[field])))
        if number.choices:
            return replace(order, unclear=(*order.unclear, (field, number)))
        if not number.unit:
            order = replace(order, notes=(*order.notes, _no_unit(number, self.unit)))
        return order.with_size(field, number.mm)  # type: ignore[arg-type]


_ANSWER_WORDS = frozenset("a an the deep depth wide across diameter from edge edges in is it about hole holes , size".split()) | SCREW_WORDS
ROLES = {
    "size": "width of the hole", "depth": "depth", "edge": "distance from the edges", "spacing": "distance from middle to middle", "rim_width": "width for the screw head",
    "rim_depth": "depth for the screw head",
}  # fmt: skip
_HEAD_NOTES = ("Recess for the head:", "Slanted rim:")
_SCREWS_KNOWN = f"from {SIZES[0]} to {SIZES[-1]} and from {US_SIZES[0]} to {US_SIZES[-1]}"


def _short(mm: float, unit: str) -> str:
    return said_size(mm if unit == "in" else round(mm, 2), unit)


def _nominal(screw: str) -> float:
    """How thick the screw itself is, for those that are named by it: M3, 1/4"."""
    return 6.35 if screw == '1/4"' else float(screw.removeprefix("M")) if screw.startswith("M") else 0.0


def _no_unit(number: Number, unit: str) -> str:
    return f'"{number.text}" has no unit: it is {number.text} {"inches" if unit == "in" else "mm"}.'


# ---- Checking the form ----------------------------------------------------------------------------------------------------------------


def check(sentence: str, form: Mapping[str, Any], unit: str = "mm") -> Order:
    """What the program makes of ``sentence`` and the AI's ``form``: "action", "size", "depth", "edge_distance", "place" and "side", all
    text. ``unit``: "mm" or "in", for numbers without one. Never raises for a badly filled-in form."""
    unit = "in" if unit == "in" else "mm"
    said = {k: str(v).strip() if isinstance(v, (str, int, float)) else "" for k, v in dict(form or {}).items()}
    tokens = split(sentence, unit, KNOWN, LITTLE)
    names = {t.name for t in tokens if isinstance(t, Word)}
    order = Order(sentence, unit)
    action = said.get("action", "")
    if action != "hole" or not names & {"hole", "holes", "drill", "bore"}:
        return replace(order, refused=ACTIONS.get(action) or ACTIONS["something_else"])
    edges = named_edges(tokens)
    if more_rows(tokens):
        return replace(order, refused=_MORE_ROWS)
    if names & {"corner", "corners"} and (edges or one_edge(tokens) is not None):
        return replace(order, refused=_CORNERS_FROM_ONE_EDGE)

    used: dict[int, str] = {}  # token -> what it was taken for
    nowhere, others = not_meant_place(tokens), other_wishes(tokens)
    used |= dict.fromkeys(nowhere | others, "")  # no side and no place; they are reported at the end
    numbers = _find_numbers(tokens, said, unit, {e.number for e in edges})
    place = _find_place_kind(tokens, next((p for p in Place if p == said.get("place")), None), bool(edges), numbers)
    where = _measured(tokens, place, edges, used, "spacing" in numbers)
    numbers |= where.pop("numbers")
    if place not in (Place.ROW, Place.FROM_ONE_EDGE):
        place = _find_place(tokens, place, used)
    if place in (Place.MIDDLE, Place.HERE):
        numbers.pop("edge", None)  # "5 mm from the edges" and "in the middle": asked about
    if place is not Place.ROW:
        numbers.pop("spacing", None)
    side = _find_side(tokens, said.get("side", ""), used)
    blind = not_through(tokens)
    used |= dict.fromkeys(blind, "not all the way through")
    rim = find_rim(tokens)
    if rim.kind != COUNTERBORE:
        numbers.pop("rim_depth", None)
    used |= dict.fromkeys(rim.used, "a recess" if rim.unclear else ROOM[rim.kind] if rim.kind else "")
    if not rim.kind:
        numbers.pop("rim_width", None)

    values: dict[str, Any] = {}
    unclear, notes = [], []
    for field, i in numbers.items():
        number: Number = tokens[i]  # type: ignore[assignment]
        used.setdefault(i, ROLES.get(field, ""))
        if number.choices:
            unclear.append((field, number))
        elif number.screw:
            if number.screw not in SCREWS:
                return replace(order, refused=f"I know the holes for screws {_SCREWS_KNOWN}, not for {number.screw}. Type how wide the hole should be.")
            values |= {"size": hole_preset(number.screw, "normal").diameter_mm, "screw": number.screw}
            wide = said_size(values["size"], "mm") if number.screw in SIZES else _short(values["size"], unit)
            notes.append(f"{number.screw}: a hole of {wide}, so that the screw goes through it.")
        else:
            values[field] = number.mm
            if not number.unit and _no_unit(number, unit) not in notes:
                notes.append(_no_unit(number, unit))
    if "depth" not in numbers and not blind and _means_through(said.get("depth", "")) and _is_through(tokens):
        values["depth"] = THROUGH
    _claim_words(tokens, set(numbers) | ({THROUGH} if values.get("depth") == THROUGH else set()), used)

    counts = [i for i, t in enumerate(tokens) if isinstance(t, Number) and t.count is not None]
    count = tokens[counts[0]].count if len({tokens[i].count for i in counts}) == 1 else None  # type: ignore[union-attr]
    if count is not None:
        used |= dict.fromkeys(counts, "how many")
        used |= {i - 1: "how many" for i in counts if name_at(tokens, i - 1) == "only"}  # "only one hole"
    if count == 1 and place is Place.EACH_CORNER and names & {"each", "every"}:
        count = None  # one in each of them
    others |= nowhere | _other_holes(tokens)
    order = replace(
        order,
        **values,
        **where,
        rim=rim.kind,
        rim_exact=rim.exact,
        recess=rim.unclear,
        blind=bool(blind),
        confirm=_not_clearly_said(tokens, {f: i for f, i in numbers.items() if i not in {e.number for e in edges}}, values, place) + _maybe_not_meant(tokens, edges, rim.used, numbers),
        screw_or_hole=_screw_or_hole(tokens, numbers),
        place=place,
        side=side,
        count=count,
        many=count is None and "holes" in names,
        unclear=tuple(unclear),
        spare=tuple(t for i, t in enumerate(tokens) if isinstance(t, Number) and i not in used),
        unused=_unused(tokens, {i: m for i, m in used.items() if i not in others}, others),
        marks=tuple(Mark(tokens[i].start, tokens[i].end, m) for i, m in sorted(used.items()) if m),
        notes=tuple(notes),
    )
    if order.spacing == EVENLY and any(n.is_size for n in order.spare):  # "evenly spaced at 20 mm": the number may be the distance
        order = replace(order, spacing=None)
    return order.with_head()


#: What the words for a screw head are called on the card
ROOM = {COUNTERBORE: "a recess for the screw head", COUNTERSINK: "a slanted rim"}


def _find_place_kind(tokens: list, place: Place | None, edges: bool, numbers: Mapping[str, int]) -> Place | None:
    """Rows and named edges are known by their words, whatever the form says. ``place``: what the form says."""
    if any(name_at(tokens, i) in ("corner", "corners") for i in range(len(tokens))):
        return None if place in (Place.ROW, Place.FROM_ONE_EDGE) else place
    if row_words(tokens)[0]:
        return Place.ROW
    if edges or (place is Place.FROM_ONE_EDGE and "edge" in numbers and _cue(tokens, numbers["edge"]) == "edge"):
        return Place.FROM_ONE_EDGE
    return None if place in (Place.ROW, Place.FROM_ONE_EDGE) else place


def _measured(tokens: list, place: Place | None, edges: list, used: dict[int, str], spaced: bool) -> dict[str, Any]:
    """The fields of the order for a row and for named edges, and under "numbers" which number is which distance."""
    out: dict[str, Any] = {"numbers": {}}
    if place not in (Place.ROW, Place.FROM_ONE_EDGE):
        return out
    if place is Place.ROW:
        used |= dict.fromkeys(row_words(tokens)[1], "in a row")
        out["along"], words = row_way(tokens)
        if out["along"]:
            used |= dict.fromkeys(words, ROW_WAYS[out["along"]].lower())
        if (words := evenly(tokens)) and not spaced:
            out["spacing"] = EVENLY
            used |= dict.fromkeys(words, "spread evenly")
    for edge, (field, of) in zip(edges, (("edge", "edge_of"), ("edge2", "edge2_of"))):  # a third one stays, and is asked about
        out["numbers"][field], out[of] = edge.number, edge.side
        for i in (edge.number, *edge.used):
            used[i] = f"distance from the {edge.side} edge" if name_at(tokens, i) != "and" else ""
    if (one := one_edge(tokens)) is not None:
        used[one] = ROLES["edge"]
    if len(edges) < 2 and _find_place(tokens, Place.MIDDLE, used) and place is Place.FROM_ONE_EDGE:
        out["edge2_of"] = MIDDLE
    return out


def _maybe_not_meant(tokens: list, edges: list, rim: tuple[int, ...], numbers: Mapping[str, int]) -> tuple[str, ...]:
    out = [f'Is "{tokens[e.number].text} from the {e.side}" the distance from the {e.side} edge of that side?' for e in edges if not e.sure]
    if rim and "depth" in numbers and _maybe_of_the_rim(tokens, rim, numbers["depth"]):
        out.append(f"Is {tokens[numbers['depth']].text} the depth of the whole hole, measured from the surface?")
    return tuple(out)


def _maybe_of_the_rim(tokens: list, rim: tuple[int, ...], depth: int) -> bool:
    """ "With a counterbore, 3 mm deep", "an 8 mm deep 10 mm wide recess". Not "a counterbored 5 mm hole, 8 mm deep"."""
    if depth < rim[0]:
        return all(isinstance(tokens[k], Number) or tokens[k].name in ("deep", "wide", "across", "x", "and", "by") for k in range(depth, rim[0]))
    k = rim[0] + 1
    while k < len(tokens) and (isinstance(tokens[k], Number) or tokens[k].name in SCREW_WORDS):
        k += 1
    return name_at(tokens, k) not in ("hole", "holes")


def _find_numbers(tokens: list, said: Mapping[str, str], unit: str, taken: set[int]) -> dict[str, int]:
    """Field -> the number of the sentence that the form names for it. One that is not in the sentence, or whose neighbours say that it is
    something else, does not count. One whose neighbours say what it is counts also when the form missed it."""
    found: dict[str, int] = {}
    for field, key in (("size", "size"), ("depth", "depth"), ("edge", "edge_distance")):
        wanted = [t for t in split(said.get(key, ""), unit) if isinstance(t, Number)]
        if len(wanted) != 1:
            continue
        fits = [
            i
            for i, t in enumerate(tokens)
            if isinstance(t, Number) and t.is_size and i not in taken and i not in found.values() and _same(wanted[0], t, unit)
            and (field == "size" or not t.screw) and _cue(tokens, i) in ("", field)
        ]
        if fits:
            found[field] = next((i for i in fits if _cue(tokens, i) == field), fits[0])
    for field in _FIELDS:  # "15 mm hole" says it by itself, whatever the form says
        clear = [i for i, t in enumerate(tokens) if isinstance(t, Number) and t.is_size and i not in taken and (field == "size" or not t.screw) and _cue(tokens, i) == field and name_at(tokens, i - 1) not in _PART_WORDS]
        if field not in found and len(clear) == 1 and clear[0] not in found.values():
            found[field] = clear[0]
    return found


def _same(a: Number, b: Number, unit: str) -> bool:
    """Whether the form (``a``) copied this number of the sentence (``b``). A unit that was left out or added is no other number."""
    if a.screw or b.screw:
        return b.screw in (a.screw, as_screw(a)) or (not a.screw and a.mm is not None and not a.unit and f"#{a.mm / UNIT_MM[unit]:g}" == b.screw)
    if a.mm is None:
        return False
    sizes = [b.mm] if b.mm is not None else []
    sizes += [mm for _count, mm in b.choices]
    if any(abs(a.mm - mm) < 1e-6 for mm in sizes):
        return True
    if bool(a.unit) == bool(b.unit) or b.mm is None:
        return False
    plain = {"mm": 1.0, "cm": 10.0, "in": 25.4}
    return abs(a.mm / plain[a.unit or unit] - b.mm / plain[b.unit or unit]) < 1e-9


def _cue(tokens: list, i: int) -> str:
    """What the words next to a number say that it is: a field, "other" for something the helper does not know, "" if they do not say."""
    if _of_the_part(tokens, i):
        return "other"
    one, two = name_at(tokens, i + 1), name_at(tokens, i + 2)
    before, further = name_at(tokens, i - 1), name_at(tokens, i - 2)
    own = before in ("a", "an", "the", "with", "and") or i > 0 and isinstance(tokens[i - 1], Number)  # else "a hole 9 mm deep, counterbored"
    if own and one == "deep" and (two in RIM_NOUNS or two == "countersink") and name_at(tokens, i + 3) not in ("hole", "holes"):
        return "rim_depth"  # "a 6 mm deep recess"
    if one in ("deep", "depth") or (one == "in" and two == "depth") or (one == "down" and two != "from") or "depth" in (before, further if before in ("of", "is") else ""):
        return "depth"
    k = i + 1
    while name_at(tokens, k) in ("in", "away", "inside", "down"):
        k += 1
    if name_at(tokens, k) == "from":
        rest = [name_at(tokens, j) for j in range(k + 1, k + 4)]
        return "edge" if any(w in ("edge", "edges", "side", "sides", "rim", "border", "outside") for w in rest) else "other"
    if one in ("hole", "holes") and before == "spaced":
        return "size"  # "evenly spaced 5 mm holes"
    if one in ("apart", "spacing") or before in ("spaced", "spacing", "every") or (further in ("spaced", "spacing") and before in ("of", "is", "by", "at")):
        return "spacing"
    if one in RIM_WORDS and two not in ("hole", "holes"):
        return "rim_width"
    if one == "wide" and (two in RIM_NOUNS or two == "countersink") and name_at(tokens, i + 3) not in ("hole", "holes"):
        return "rim_width"  # "a 9 mm wide countersink"
    if not tokens[i].screw and (before in RIM_NOUNS | {"countersink"} or before == "of" and further in RIM_NOUNS | {"countersink"}) and one not in ("hole", "holes"):
        return "rim_width"  # "a counterbore of 9 mm", "with a counterbore 9 mm wide"
    if one in ("between", "radius", "thick", "high", "long") or before == "radius" or (further == "radius" and before in ("of", "is")):
        return "other"
    if one in ("hole", "holes", "wide", "across", "diameter", "drill") or two in ("hole", "holes"):
        return "size"
    if "diameter" in (before, further if before in ("of", "is") else "") or before == "width":
        return "size"
    return ""


def _of_the_part(tokens: list, i: int) -> bool:
    """Is it a size of the part: "the 40 mm wide plate", "the plate is 10 mm deep"?"""
    k = i + 1
    while name_at(tokens, k) in ("wide", "deep", "thick", "long", "high", "across", "big", "large", "small", "x") or (k > i + 1 and name_at(tokens, k - 1) == "x" and k < len(tokens)):
        k += 1
    if name_at(tokens, k) in _PART_WORDS:
        return True
    k = i - 1
    if name_at(tokens, k) not in ("is", "are", "of", "with", "has"):
        return False
    while name_at(tokens, k) in ("is", "are", "of", "with", "has", "a", "about", "exactly"):
        k -= 1
    return name_at(tokens, k) in _PART_WORDS


def _other_holes(tokens: list) -> set[int]:
    """Holes that are there already, such as "in the middle of the big hole" and "to the edge of the hole": the helper cannot go by those."""
    names, out = [name_at(tokens, i) for i in range(len(tokens))], set()
    for i, n in enumerate(names):
        if n not in ("hole", "holes") or not {"hole", "holes", "drill", "bore"} & set(names[:i]):
            continue
        k = i - 1
        while k > 0 and (isinstance(tokens[k], Number) or names[k] in ("big", "small", "large", "little", "tiny", "huge", "other", "first", "wide", "deep")):
            k -= 1
        if k > 0 and names[k] in ("the", "this", "that", "my", "each", "every") and names[k - 1] in ("of", "from", "in", "inside", "to", "by", "at", "on", "into"):
            if names[k - 2 : k - 1] not in (["depth"], ["diameter"], ["width"], ["size"]):
                out |= {k, i}
    return out


def _not_clearly_said(tokens: list, numbers: Mapping[str, int], values: Mapping[str, Any], place: Place | None) -> tuple[str, ...]:
    """What only the model says, or what may be meant in another way."""
    out = []
    names = [name_at(tokens, i) for i in range(len(tokens))]
    guessed = [f for f, i in numbers.items() if not tokens[i].screw and _cue(tokens, i) != f]
    needed = {"size", "depth"} | ({"edge"} if place in (None, Place.EACH_CORNER) else set())
    known = {f for f in needed if (f in numbers or f in values) and f not in guessed}
    if guessed and (len(guessed) > 1 or guessed != ["size"]) and not (len(guessed) == 1 and needed - known == set(guessed)):
        out.append("Is it meant like this: " + ", ".join(f"{tokens[numbers[f]].text} = {ROLES[f]}" for f in guessed) + "?")
    if any(names[i : i + 3] in (["make", "the", "hole"], ["make", "the", "holes"], ["make", "this", "hole"], ["make", "that", "hole"]) for i in range(len(names))):
        out.append("I can only make new holes, not change one that is there. Make a new one?")
    return tuple(out)


def _screw_or_hole(tokens: list, numbers: Mapping[str, int]) -> str:
    """ "a screw hole, 3 mm": an M3 screw needs more room than 3 mm. Not in "a 3 mm hole for a screw"."""
    i = numbers.get("size")
    if i is None or tokens[i].screw or name_at(tokens, i + 1) in ("hole", "holes", "wide", "diameter"):
        return ""
    screw = as_screw(replace(tokens[i], unit=tokens[i].unit or "mm"))
    return screw if screw in SCREWS and any(isinstance(t, Word) and t.name in SCREW_WORDS for t in tokens) else ""


def _find_place(tokens: list, place: Place | None, used: dict[int, str]) -> Place | None:
    """``place`` if the sentence really says so."""
    if place is None:
        return None
    names = [name_at(tokens, i) for i in range(len(tokens))]
    said = {Place.EACH_CORNER: {"corner", "corners"}, Place.MIDDLE: {"middle"}, Place.HERE: {"here", "there", "spot", "point", "clicked"}}[place]
    at = [i for i, n in enumerate(names) if n in said and used.get(i) != ""]  # "": "not through the middle"
    if len(at) != 1:
        return None
    k = at[0]
    if place is Place.EACH_CORNER and names[k] == "corner" and name_at(tokens, k + 1) != "holes" and not {"each", "every", "all"} & set(names[max(k - 3, 0) : k]):
        return None  # "in the corner": which one?
    if place is Place.EACH_CORNER:  # "in one of the corners", "in some corners": not all of them
        for j in range(k - 1, -1, -1):
            if names[j] in ("in", "at", "on", "to", "into", "hole", "holes", ",") or (isinstance(tokens[j], Number) and tokens[j].count is None):
                break
            if names[j] in _FILLER | {"one", "two", "three", "most"} and names[j] not in ("the", "of", "its", "my", "plate", "part", "so", "big", "small"):
                return None
    meaning = {Place.EACH_CORNER: "in each corner", Place.MIDDLE: "in the middle", Place.HERE: "where you clicked"}[place]
    used[k] = meaning
    for j in range(k - 1, max(k - 5, -1), -1):
        if names[j] == "right" and not _just_a_word(names, j):
            break  # "on the right in the middle" is a side
        if names[j] in _WORDS[place]:
            used[j] = meaning
        elif names[j] not in _FILLER and getattr(tokens[j], "count", None) is None:  # "all four corners"
            break
    return place


def _just_a_word(names: list[str], i: int) -> bool:
    """ "right" as in "right in the middle" and "right through", not "on the right"."""
    return (names[i - 1] if i else "") not in ("the", "on", "to", "at", "top", "bottom") and (names[i + 1] if i + 1 < len(names) else "") in ("in", "at", "through", "here", "there", "down", "to", "on", "middle")


def _find_side(tokens: list, side: str, used: dict[int, str]) -> str:
    """``side`` if the sentence names it as a side of the part: not in "top left corner" or "the top edge"."""
    at = [i for i in range(len(tokens)) if name_at(tokens, i) in SIDE_WORDS.get(side, ())]
    at = [i for i in at if i not in used and not {name_at(tokens, i + 1), name_at(tokens, i + 2)} & {"corner", "corners", "edge", "edges"}]
    # "10 mm to the left" is no side
    at = [i for i in at if not (name_at(tokens, i - 1) == "the" and name_at(tokens, i - 2) == "to" and i > 2 and isinstance(tokens[i - 3], Number))]
    # "right through", "right in the middle"
    at = [i for i in at if side != "right" or name_at(tokens, i + 1) in _FACE_WORDS or name_at(tokens, i - 1) in ("the", "on")]
    at = [i for i in at if name_at(tokens, i - 1) != "middle"]  # "in the middle left"
    if len(at) != 1:
        return ""
    used[at[0]] = f"{side} side"
    if name_at(tokens, at[0] + 1) in _FACE_WORDS:
        used[at[0] + 1] = f"{side} side"
    return side


def _means_through(text: str) -> bool:
    return any(isinstance(t, Word) and t.name == "through" for t in split(text, "mm", KNOWN)) or "all the way" in text.lower()


def _is_through(tokens: list) -> bool:
    names = [name_at(tokens, i) for i in range(len(tokens))]
    for i, n in enumerate(names):
        before = set(names[max(i - 4, 0) : i])
        if (n == "through" or names[i : i + 3] == ["all", "the", "way"]) and not before & {"not", "no", "half", "halfway", "partway", "part", "without"}:
            return True
    return False


def _claim_words(tokens: list, fields: set[str], used: dict[int, str]) -> None:
    """The words around what was found: "from the edges", "deep", "all the way through"."""
    names = [name_at(tokens, i) for i in range(len(tokens))]
    for i, t in enumerate(tokens):
        if not isinstance(t, Number) or used.get(i) not in ROLES.values():
            continue
        field = next(f for f, m in ROLES.items() if m == used[i])
        reach = range(i + 1, min(i + 8, len(tokens)))
        for j in reach:
            if j in used and used[j] != used[i] or not names[j] or names[j] == ",":
                break
            if names[j] in _WORDS[field]:
                used[j] = used[i]
                if field == "edge" and names[j] in ("edge", "edges", "side", "sides", "rim", "border"):
                    break  # "from the edges on both sides" says something more
            elif names[j] not in _FILLER:
                break
        for j in range(i - 1, max(i - 4, -1), -1):
            if names[j] in _WORDS[field] and j not in used:
                used[j] = used[i]
            elif names[j] not in _FILLER:
                break
        # "and 10 mm deep", "and make it 10 mm deep" go on with the same hole; every other "and" may be a second wish
        j = i - 1
        while j > 0 and names[j] in ("make", "it", "be", "should", "goes", "go"):
            j -= 1
        if j >= 0 and names[j] == "and" and _cue(tokens, i) == field:
            used[j] = ""
    if THROUGH in fields:
        for i, n in enumerate(names):
            if n == "through" or names[i : i + 3] == ["all", "the", "way"]:
                ahead = range(i, min(i + 5, len(tokens)))
                for way in (range(i - 1, max(i - 6, -1), -1), ahead):
                    for j in way:  # only the words right beside it: not "right" in "in the right corners through"
                        if names[j] in _WORDS[THROUGH] and (names[j] != "right" or _just_a_word(names, j)):
                            used.setdefault(j, "all the way through")
                        elif names[j] not in _FILLER:
                            break
        # "and all the way through" at the end goes on with the same hole; "and through the back" may be a second wish
        for i, n in enumerate(names):
            rest = names[i + 1 :]
            stop = next((k for k, r in enumerate(rest) if r == "," or not (r in _WORDS[THROUGH] or r == "the")), len(rest))
            if n == "and" and stop and rest[stop : stop + 1] in ([], [","]) and ("through" in rest[:stop] or rest[:3] == ["all", "the", "way"]):
                used[i] = ""
    for i, n in enumerate(names):
        if n in SCREW_WORDS and i not in used:
            used[i] = "for a screw"
        if n in ("x", "×") and isinstance(tokens[i - 1] if i else None, Number) and tokens[i - 1].count is not None:
            used[i] = ""


def _unused(tokens: list, used: Mapping[int, str], others: set[int] = frozenset()) -> tuple[tuple[int, int], ...]:
    """The words that nothing was made of, and ``others``. Little words between two of them are shown with them."""
    spans: list[tuple[int, int, int]] = []
    for i, t in enumerate(tokens):
        if not isinstance(t, Word) or i in used or ((t.name in _FILLER or t.name == ",") and i not in others):
            continue
        if spans and all(name_at(tokens, j) in _FILLER and j not in used for j in range(spans[-1][2] + 1, i)):
            spans[-1] = (spans[-1][0], t.end, i)
        else:
            spans.append((t.start, t.end, i))
    return tuple((a, b) for a, b, _i in spans)
