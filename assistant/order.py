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

from assistant.words import SCREW_WORDS, Number, Word, name_at, said_size, split
from cad_core.modeling.hole_standards import SIZES, hole_preset

THROUGH = "through"
NOT_SAID = "not said"


class Place(StrEnum):
    EACH_CORNER = "each_corner"
    MIDDLE = "middle"
    HERE = "here"
    ROW = "row"
    FROM_ONE_EDGE = "from_one_edge"


SIDES = ("top", "bottom", "left", "right", "front", "back")

#: What the form can ask for -> how it is done by hand ("" for the one thing the helper does)
ACTIONS = {
    "hole": "",
    "round_edges": "I can't round edges yet. Use Fillet for that.",
    "bevel_edges": "I can't bevel edges yet. Use Chamfer for that.",
    "hollow": "I can't hollow a part out yet. Use Shell for that.",
    "change_size": "I can't change a size yet. Use Sizes for that.",
    "delete_step": "I can't delete a step yet. Do it in the Feature History.",
    "undo": "I can't take a step back. Use Undo (Ctrl+Z) for that.",
    "something_else": "I can only make holes so far.",
}
_NOT_YET = {
    Place.ROW: "I can't make holes in a row yet. Make one hole, then use Linear Pattern.",
    Place.FROM_ONE_EDGE: "I can't measure a hole from one edge yet. Use Sketch on Face, put a circle at that place, then use Hole.",
}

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
}
_SIDE_WORDS = {
    "top": frozenset({"top", "upper"}),
    "bottom": frozenset({"bottom", "underside", "lower", "under"}),
    "left": frozenset({"left"}),
    "right": frozenset({"right"}),
    "front": frozenset({"front"}),
    "back": frozenset({"back", "rear"}),
}
_FACE_WORDS = frozenset({"side", "face", "surface"})
#: Known, so that a typing mistake is not taken for another word, but the helper does nothing with them: they always stop it
_STOPPERS = frozenset(
    """and or but not no except without only then half halfway partway partly part-way two slot slots notch pocket square hex oval round rounded pin
    boss block text thread threaded tapped tap insert inserts countersunk countersink counterbore counterbored blind angled tilted between around
    twice double bigger smaller larger deeper radius slide wire hope hose home pole mole tip tops shell cone face faces""".split()
)
LITTLE = _FILLER - {"hole", "holes", "drill"}
KNOWN = _FILLER | _FACE_WORDS | _STOPPERS | frozenset().union(*_WORDS.values(), *_SIDE_WORDS.values()) | {"halves"}
KNOWN -= {"dead"}  # only as it is: "deap" is a slip of "deep"

_FIELDS = ("size", "depth", "edge")
ALL_THROUGH, LEAVE_OUT = "All the way through", "leave it out"
PLACE_WORDS = {Place.EACH_CORNER: "In each corner", Place.MIDDLE: "In the middle", Place.HERE: "Where I click"}


@dataclass(frozen=True, slots=True)
class Mark:
    """What a piece of the sentence was taken for."""

    start: int
    end: int
    meaning: str


@dataclass(frozen=True, slots=True)
class Question:
    """``key``: a field of the order, "number" (what is it for, or which of two readings) or "words" (leave them out?). ``number``: the one
    that is asked about; ``found``: how many corners there are."""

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
    corners: int = 0  # so many were found and are all meant (an answer, never from the sentence)
    middle_ok: bool = False  # of a side that has no clear middle (an answer too)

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
        for _field, number in self.unclear:
            out.append(Question("number", f'What does "{number.text}" mean?', tuple(self._reading(c) for c in number.choices), number))
        for number in self.spare:
            roles = [name for f, name in _ROLES.items() if getattr(self, f) is None and not self._is_unclear(f)] if number.mm is not None else []
            out.append(Question("number", f'What is "{number.text}" for?', (*roles, LEAVE_OUT), number))
        if self.size is None and not self._is_unclear("size"):
            out.append(Question("size", "How wide is the hole?"))
        if self.depth is None and not self._is_unclear("depth"):
            out.append(Question("depth", "How deep?", (ALL_THROUGH,)))
        if self.place is None:
            out.append(Question("place", "Where?", tuple(PLACE_WORDS.values())))
        elif self.place is Place.EACH_CORNER:
            if self.edge is None and not self._is_unclear("edge"):
                out.append(Question("edge", "How far from the edges to the middle of the hole?"))
        elif self.many or (self.count or 1) > 1:
            out.append(Question("count", "Here I can only make one hole. Make one?", ("Yes, one hole",)))
        return out

    def _is_unclear(self, field: str) -> bool:
        return any(f == field for f, _n in self.unclear)

    def _reading(self, choice: tuple[int | None, float]) -> str:
        count, mm = choice
        inches = abs(mm / 25.4 * 64 - round(mm / 25.4 * 64)) < 1e-6
        size = said_size(mm, "in" if inches else "mm")
        return f"{count} holes, {size}" if count else size

    # -- answers ------------------------------------------------------------------------------------------------------------------------

    def with_size(self, field: str, mm: float | str) -> Order:
        """The answer to a missing "size", "depth" (also ``THROUGH``) or "edge"."""
        if field not in _FIELDS:
            raise ValueError(f"Not a size of the order: {field!r}")
        if mm != THROUGH or field != "depth":
            if not isinstance(mm, (int, float)) or not math.isfinite(mm) or mm <= 0:
                raise ValueError("A size has to be larger than zero.")
        return replace(self, **{field: mm}, **({"screw": ""} if field == "size" else {}))

    def with_place(self, place: Place) -> Order:
        order = replace(self, place=place, corners=0, middle_ok=False)
        if place is not Place.EACH_CORNER and self.edge is not None:  # not dropped in silence
            left = tuple(m for m in self.marks if m.meaning != _ROLES["edge"])
            order = replace(order, edge=None, marks=left, notes=(*self.notes, f"{said_size(self.edge, self.unit)} from the edges is not used: that is only for corners."))
        return order

    def choose(self, question: Question, choice: int) -> Order:
        """The order after one of the ``choices`` of a question was clicked."""
        key, number = question.key, question.number
        if key == "words":
            return self.without_unused()
        if key == "number" and number is not None:
            if any(n == number for _f, n in self.unclear):
                return self.with_reading(number, choice)
            word = question.choices[choice]
            return self.with_role(number, next((f for f, name in _ROLES.items() if name == word), None))
        if key == "depth":
            return self.with_size("depth", THROUGH)
        if key == "place":
            return self.with_place(list(PLACE_WORDS)[choice])
        if key == "count":
            return self.with_one_hole()
        if key == "corners":
            return self.with_corners(question.found)
        if key == "middle":
            return self.with_middle_ok() if choice == 0 else self.with_place(Place.HERE)
        raise ValueError(f"Nothing to choose for {key!r}")

    def typed(self, field: str, text: str) -> Order:
        """The answer that was typed for a size. ``ValueError`` says in plain words what is wrong with it."""
        tokens = split(text, self.unit, KNOWN, LITTLE)
        numbers = [t for t in tokens if isinstance(t, Number)]
        if field == "depth" and not numbers and _is_through(tokens):
            return self.with_size("depth", THROUGH)
        if len(numbers) != 1 or not numbers[0].is_size or any(isinstance(t, Word) and t.name not in _ANSWER_WORDS for t in tokens):
            raise ValueError("Type one size, for example 5 mm or 1/4\".")
        number = numbers[0]
        if number.screw:
            if field != "size" or number.screw not in SIZES:
                raise ValueError(f"I know the holes for screws from {SIZES[0]} to {SIZES[-1]}." if field == "size" else "Type a size, for example 5 mm.")
            order = self.with_size("size", hole_preset(number.screw, "normal").diameter_mm)
            return replace(order, screw=number.screw)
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
        field = next(f for f, n in self.unclear if n == number)
        count, mm = number.choices[choice]
        order = replace(self, unclear=tuple(u for u in self.unclear if u[1] != number))
        if count is not None:
            order = replace(order, count=count, many=False)
        return order.with_size(field, mm)

    def with_role(self, number: Number, field: str | None) -> Order:
        """What a spare number is for; None: leave it out."""
        order = replace(self, spare=tuple(n for n in self.spare if n != number))
        return order if field is None else order.with_size(field, number.mm)  # type: ignore[arg-type]


_ANSWER_WORDS = frozenset("a an the deep depth wide across diameter from edge edges in is it about hole holes , size".split()) | SCREW_WORDS
_ROLES = {"size": "width of the hole", "depth": "depth", "edge": "distance from the edges"}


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
    place = next((p for p in Place if p == said.get("place")), None)
    said_place = _not_yet(tokens) or (place if place in _NOT_YET and names & (_WORDS[Place.ROW] | _WORDS["edge"]) else None)
    if said_place is not None:
        return replace(order, refused=_NOT_YET[said_place])

    used: dict[int, str] = {}  # token -> what it was taken for
    numbers = _find_numbers(tokens, said, unit)
    place = _find_place(tokens, place, used)
    if place in (Place.MIDDLE, Place.HERE):
        numbers.pop("edge", None)  # "5 mm from the edges" and "in the middle": asked about
    side = _find_side(tokens, said.get("side", ""), used)

    values: dict[str, Any] = {}
    unclear, notes = [], []
    for field, i in numbers.items():
        number: Number = tokens[i]  # type: ignore[assignment]
        used[i] = _ROLES[field]
        if number.choices:
            unclear.append((field, number))
        elif number.screw:
            if number.screw not in SIZES:
                return replace(order, refused=f"I know the holes for screws from {SIZES[0]} to {SIZES[-1]}, not for {number.screw}. Type how wide the hole should be.")
            values |= {"size": hole_preset(number.screw, "normal").diameter_mm, "screw": number.screw}
            notes.append(f"{number.screw}: a hole of {said_size(values['size'], 'mm')}, so that the screw goes through it.")
        else:
            values[field] = number.mm
            if not number.unit:
                notes.append(f'"{number.text}" has no unit: it is {number.text} {"inches" if unit == "in" else "mm"}.')
    if "depth" not in numbers and _means_through(said.get("depth", "")) and _is_through(tokens):
        values["depth"] = THROUGH
    _claim_words(tokens, set(numbers) | ({THROUGH} if values.get("depth") == THROUGH else set()), used)

    counts = [i for i, t in enumerate(tokens) if isinstance(t, Number) and t.count is not None]
    count = tokens[counts[0]].count if len({tokens[i].count for i in counts}) == 1 else None  # type: ignore[union-attr]
    if count is not None:
        used |= dict.fromkeys(counts, "how many")
        used |= {i - 1: "how many" for i in counts if name_at(tokens, i - 1) == "only"}  # "only one hole"
    if count == 1 and place is Place.EACH_CORNER and names & {"each", "every"}:
        count = None  # one in each of them
    order = replace(
        order,
        **values,
        place=place,
        side=side,
        count=count,
        many=count is None and "holes" in names,
        unclear=tuple(unclear),
        spare=tuple(t for i, t in enumerate(tokens) if isinstance(t, Number) and i not in used),
        unused=_unused(tokens, used),
        marks=tuple(Mark(tokens[i].start, tokens[i].end, m) for i, m in sorted(used.items()) if m),
        notes=tuple(notes),
    )
    return order


def _find_numbers(tokens: list, said: Mapping[str, str], unit: str) -> dict[str, int]:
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
            if isinstance(t, Number) and t.is_size and i not in found.values() and _same(wanted[0], t, unit)
            and (field == "size" or not t.screw) and _cue(tokens, i) in ("", field)
        ]
        if fits:
            found[field] = next((i for i in fits if _cue(tokens, i) == field), fits[0])
    for field in _FIELDS:  # "15 mm hole" says it by itself, whatever the form says
        clear = [i for i, t in enumerate(tokens) if isinstance(t, Number) and t.is_size and _cue(tokens, i) == field]
        if field not in found and len(clear) == 1 and clear[0] not in found.values():
            found[field] = clear[0]
    return found


def _same(a: Number, b: Number, unit: str) -> bool:
    """Whether the form (``a``) copied this number of the sentence (``b``). A unit that was left out or added is no other number."""
    if a.screw or b.screw:
        return a.screw == b.screw or (not a.screw and a.mm is not None and f"M{a.mm:g}" == b.screw and a.unit == "mm")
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
    one, two = name_at(tokens, i + 1), name_at(tokens, i + 2)
    before, further = name_at(tokens, i - 1), name_at(tokens, i - 2)
    if one == "deep" or (one == "in" and two == "depth") or (one == "down" and two != "from") or "depth" in (before, further if before in ("of", "is") else ""):
        return "depth"
    k = i + 1
    while name_at(tokens, k) in ("in", "away", "inside", "down"):
        k += 1
    if name_at(tokens, k) == "from":
        rest = [name_at(tokens, j) for j in range(k + 1, k + 4)]
        return "edge" if any(w in ("edge", "edges", "side", "sides", "rim", "border", "outside") for w in rest) else "other"
    if one in ("apart", "between", "radius", "thick", "high", "long") or before == "radius" or (further == "radius" and before in ("of", "is")):
        return "other"
    if one in ("hole", "holes", "wide", "across", "diameter", "drill") or two in ("hole", "holes"):
        return "size"
    if "diameter" in (before, further if before in ("of", "is") else "") or before == "width":
        return "size"
    return ""


def _not_yet(tokens: list) -> Place | None:
    """Holes "in a row" and "20 mm from the left edge" are known by their words, whatever the form says."""
    names = [name_at(tokens, i) for i in range(len(tokens))]
    for i, n in enumerate(names):
        if n in ("apart", "grid") or (n in ("row", "line") and names[max(i - 2, 0) : i] == ["in", "a"]):
            return Place.ROW
        if n == "from" and _cue(tokens, i - 1 - (names[i - 1] in ("in", "away"))) in ("edge", "other"):
            to = names[i + 2] if names[i + 1 : i + 2] == ["the"] else name_at(tokens, i + 1)
            if any(to in words for words in _SIDE_WORDS.values()):
                return Place.FROM_ONE_EDGE
    return None


def _find_place(tokens: list, place: Place | None, used: dict[int, str]) -> Place | None:
    """``place`` if the sentence really says so."""
    if place is None or place in _NOT_YET:
        return None
    names = [name_at(tokens, i) for i in range(len(tokens))]
    said = {Place.EACH_CORNER: {"corner", "corners"}, Place.MIDDLE: {"middle"}, Place.HERE: {"here", "there", "spot", "point", "clicked"}}[place]
    at = [i for i, n in enumerate(names) if n in said]
    if len(at) != 1:
        return None
    k = at[0]
    if place is Place.EACH_CORNER and names[k] == "corner" and name_at(tokens, k + 1) != "holes" and not {"each", "every", "all"} & set(names[max(k - 3, 0) : k]):
        return None  # "in the corner": which one?
    meaning = {Place.EACH_CORNER: "in each corner", Place.MIDDLE: "in the middle", Place.HERE: "where you clicked"}[place]
    used[k] = meaning
    for j in range(k - 1, max(k - 4, -1), -1):
        if names[j] in _WORDS[place]:
            used[j] = meaning
        elif names[j] not in _FILLER and getattr(tokens[j], "count", None) is None:  # "all four corners"
            break
    return place


def _find_side(tokens: list, side: str, used: dict[int, str]) -> str:
    """``side`` if the sentence names it as a side of the part: not in "top left corner" or "the top edge"."""
    at = [i for i in range(len(tokens)) if name_at(tokens, i) in _SIDE_WORDS.get(side, ())]
    at = [i for i in at if i not in used and not {name_at(tokens, i + 1), name_at(tokens, i + 2)} & {"corner", "corners", "edge", "edges"}]
    # "right through", "right in the middle"
    at = [i for i in at if side != "right" or name_at(tokens, i + 1) in _FACE_WORDS or name_at(tokens, i - 1) in ("the", "on")]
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
        if (n == "through" or names[i : i + 3] == ["all", "the", "way"]) and not before & {"not", "no", "half", "halfway", "partway", "part"}:
            return True
    return False


def _claim_words(tokens: list, fields: set[str], used: dict[int, str]) -> None:
    """The words around what was found: "from the edges", "deep", "all the way through"."""
    names = [name_at(tokens, i) for i in range(len(tokens))]
    for i, t in enumerate(tokens):
        if not isinstance(t, Number) or used.get(i) not in _ROLES.values():
            continue
        field = next(f for f, m in _ROLES.items() if m == used[i])
        reach = range(i + 1, min(i + 8, len(tokens)))
        for j in reach:
            if j in used and used[j] != used[i] or not names[j] or names[j] == ",":
                break
            if names[j] in _WORDS[field]:
                used[j] = used[i]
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
        # "8 mm deep, not through"
        if field == "depth":
            for j, n in enumerate(names):
                if n == "not" and "through" in names[j + 1 : j + 6]:
                    for k in range(j, names.index("through", j) + 1):
                        if names[k] in _WORDS[THROUGH] | {"not"} and k not in used:
                            used[k] = _ROLES["depth"]
    if THROUGH in fields:
        for i, n in enumerate(names):
            if n == "through" or names[i : i + 3] == ["all", "the", "way"]:
                for j in range(max(i - 4, 0), min(i + 3, len(tokens))):
                    if names[j] in _WORDS[THROUGH] and j not in used:
                        used[j] = "all the way through"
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


def _unused(tokens: list, used: Mapping[int, str]) -> tuple[tuple[int, int], ...]:
    """The words that nothing was made of. Little words between two of them are shown with them."""
    spans: list[tuple[int, int, int]] = []
    for i, t in enumerate(tokens):
        if not isinstance(t, Word) or i in used or t.name in _FILLER or t.name == ",":
            continue
        if spans and all(name_at(tokens, j) in _FILLER and j not in used for j in range(spans[-1][2] + 1, i)):
            spans[-1] = (spans[-1][0], t.end, i)
        else:
            spans.append((t.start, t.end, i))
    return tuple((a, b) for a, b, _i in spans)
