"""Rounds and slants edges: what a sentence says about it, and which edges of the part are meant. Ordinary code: the AI only says that it is
about edges.

The rules are those of the holes (``assistant/order.py``): a size counts only if it stands in the sentence, every word and number has to be used
for something, and what is missing or not clear becomes a question.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from OCP.TopoDS import TopoDS_Shape

from assistant.order import KNOWN, LEAVE_OUT, SIDES, Mark, Order, Question, _no_unit, _of_the_part, check
from assistant.phrases import SIDE_WORDS, side_of
from assistant.places import WAYS, Click, Found, _side
from assistant.words import NUMBER_WORDS, Number, Word, name_at, split
from cad_core.modeling.edge_sides import SharpEdge, sharp_edges
from cad_core.modeling.placement import Placement

FILLET, CHAMFER = "fillet", "chamfer"


class Which(StrEnum):
    ALL = "all"
    SIDE = "side"  # around one or more sides, or where two of them meet
    UPRIGHT = "upright"
    HERE = "here"  # the one that is clicked


#: What the size is, for the card
ROLE = {FILLET: "radius of the rounding", CHAMFER: "size of the slant, on both sides", "": "size"}
_KINDS = {FILLET: "Round them", CHAMFER: "Cut them at a slant"}
_WHICH = {
    "All edges": (Which.ALL, ()), "The edges around the top": (Which.SIDE, ("top",)), "The upright edges": (Which.UPRIGHT, ()), "The edges around the side I click": (Which.SIDE, ()),
    "Only the edge I click": (Which.HERE, ()),
}  # fmt: skip
_CORNERS_FIRST = ("The upright edges", *(w for w in _WHICH if w != "The upright edges"))

_ROUND = frozenset("round rounded rounding fillet filleted fillets radius r".split())
_SLANT = frozenset("chamfer chamfered chamfers chamfering bevel beveled bevelled bevels slant slanted sloped angle angled".split())
_SOFT = frozenset("soft soften softer smooth smoother break".split())
_EDGE = frozenset({"edge", "edges"})
_CORNER = frozenset({"corner", "corners"})
_UPRIGHT = frozenset({"vertical", "upright"})
_POINTING = frozenset("this that these those selected clicked".split())
#: Words that say nothing here. "some", "more", "a little" and the like are not among them: they say something that the helper cannot do
_FILLER = frozenset(
    """a an the add make making put cut create give place get do want need would like i i'd i'll we me my please can could you of in on at to into
    with for it it's its is are be that which should will just only exactly about size ok okay so by them they along around plate part piece body
    model object sharp ,""".split()
)
#: After these come the edges that are not meant: with them the whole question which edges is asked
_LEFT_OUT = frozenset("except but not without don't dont doesn't doesnt no isn't isnt never unless".split())
_KNOWN = frozenset().union(KNOWN, _FILLER, _ROUND, _SLANT, _SOFT, _UPRIGHT, _POINTING, _LEFT_OUT, {"outer", "outside", "remove"}) - {"r"}
_FACE = frozenset({"side", "face", "surface"})
_NOT_THE_SIZE_AFTER = frozenset("from thick long high tall wide deep apart diameter above below".split())
_RIGHT_ANGLE_CUT = re.compile(r"45\s*(?:°|º|deg\w*)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class EdgeOrder:
    """Edges to round or to slant. Used like ``Order``. ``size`` in mm; None or "": not known yet."""

    sentence: str = ""
    unit: str = "mm"
    kind: str = ""  # ``FILLET`` or ``CHAMFER``
    size: float | None = None
    which: Which | None = None
    sides: tuple[str, ...] = ()  # with ``Which.SIDE``; empty: the side that is clicked
    meet: bool = False  # only where the two sides meet: "the top left edge"
    count: int | None = None
    inner: bool | None = None  # also the rims of holes and the inner corners
    corners: bool = False  # "corners" was typed
    spare: tuple[Number, ...] = ()
    two_ways: str = ""  # a size that can be read in two ways
    unused: tuple[tuple[int, int], ...] = ()
    marks: tuple[Mark, ...] = ()
    notes: tuple[str, ...] = ()
    refused: str = ""

    @property
    def ready(self) -> bool:
        return not self.questions()

    def questions(self) -> list[Question]:
        out: list[Question] = []
        if self.unused:
            left = ", ".join(f'"{self.sentence[a:b]}"' for a, b in self.unused)
            out.append(Question("words", f"I did not understand {left}. Go on without it?", ("Go on without it",)))
        if not self.kind:
            out.append(Question("kind", "Round the edges, or cut them at a slant?", tuple(_KINDS.values())))
        for number in self.spare:
            roles = (ROLE[self.kind],) if self.size is None and number.mm is not None and not number.choices else ()
            out.append(Question("number", f'What is "{number.text}" for?', (*roles, LEAVE_OUT), number))
        if self.size is None:
            hint = f'"{self.two_ways}" can be read in two ways. ' if self.two_ways else ""
            what = {FILLET: "What radius should the rounding have?", CHAMFER: "How much is cut off, on both sides of the edge?"}.get(self.kind, "How large?")
            out.append(Question("size", hint + what))
        if self.which is None:
            if self.corners:
                out.append(Question("which", "Which edges are the corners?", _CORNERS_FIRST))
            else:
                out.append(Question("which", "Which edges?", tuple(_WHICH)))
        return out

    def choose(self, question: Question, choice: int) -> EdgeOrder:
        """The order after one of the ``choices`` of a question was clicked."""
        key = question.key
        if key == "words":
            return replace(self, unused=())
        if key == "kind":
            return replace(self, kind=(FILLET, CHAMFER)[choice])
        if key == "which":
            which, sides = _WHICH[question.choices[choice]]
            return replace(self, which=which, sides=sides, meet=False)
        if key == "inner":
            return replace(self, inner=choice == 1)
        if key == "count":
            return replace(self, count=None)
        if key == "number" and question.number is not None:
            order = replace(self, spare=tuple(n for n in self.spare if n != question.number))
            if question.choices[choice] == LEAVE_OUT:
                return order
            mark = Mark(question.number.start, question.number.end, ROLE[self.kind])
            note = () if question.number.unit else (_no_unit(question.number, self.unit),)
            return replace(order, size=question.number.mm, marks=(*self.marks, mark), notes=(*self.notes, *note))
        raise ValueError(f"Nothing to choose for {key!r}")

    def typed(self, field: str, text: str) -> EdgeOrder:
        """The size that was typed. ``ValueError`` says in plain words what is wrong with it."""
        tokens = split(text, self.unit, _KNOWN)
        numbers = [t for t in tokens if isinstance(t, Number)]
        if field != "size" or len(numbers) != 1 or not numbers[0].is_size or any(isinstance(t, Word) and t.name not in _ROUND | {"a", "of", "size"} for t in tokens):
            raise ValueError("Type one size, for example 2 mm or 1/8\".")
        if numbers[0].screw:
            raise ValueError("Type a size, for example 2 mm.")
        if numbers[0].choices or numbers[0].mm is None:
            raise ValueError("That can be read in two ways. Add mm or \" to it.")
        return replace(self, size=numbers[0].mm, two_ways="")


# ---- Reading the sentence -------------------------------------------------------------------------------------------------------------


def read(sentence: str, form: Mapping[str, Any], unit: str = "mm") -> Order | EdgeOrder:
    """What the program makes of ``sentence`` and the AI's ``form``: holes, or edges to round or slant."""
    names = {t.name for t in split(sentence, unit, _KNOWN) if isinstance(t, Word)}
    action = dict(form or {}).get("action")
    about_edges = bool(names & (_ROUND | _SLANT | _SOFT))
    missed = action == "hole" and names & (_ROUND | _SLANT) and names & (_EDGE | _CORNER) and not names & {"hole", "holes", "drill", "bore"}
    if action in ("round_edges", "bevel_edges") and names & {"hole", "holes", "drill", "bore"} and not names & (_EDGE | {"rim"}):
        return check(sentence, {**form, "action": "hole"}, unit)  # "holes with a 4 mm radius"
    if about_edges and (action in ("round_edges", "bevel_edges") or missed):
        return _check(sentence, "in" if unit == "in" else "mm")
    return check(sentence, form, unit)


def _check(sentence: str, unit: str) -> EdgeOrder:
    tokens = split(sentence, unit, _KNOWN)
    names = [name_at(tokens, i) for i in range(len(tokens))]
    used: dict[int, str] = {}
    kinds = [k for k, words in ((FILLET, _ROUND), (CHAMFER, _SLANT)) if set(names) & words]
    kind = kinds[0] if len(kinds) == 1 else ""
    for i, n in enumerate(names):
        if n in _ROUND | _SLANT | _SOFT:
            used[i] = {FILLET: "rounded edges", CHAMFER: "slanted edges", "": ""}[kind]
    count = _count(tokens, names, used)
    which, sides, meet, inner = _which(names, used)
    size, spare, two_ways, notes = None, [], "", []
    left = [i for i, t in enumerate(tokens) if isinstance(t, Number) and i not in used]
    cut = [i for i in left if kind == CHAMFER and _RIGHT_ANGLE_CUT.fullmatch(tokens[i].text)]
    if cut:  # that is how it is made
        used[cut[0]] = "at 45 degrees"
        left.remove(cut[0])
    angle = kind == CHAMFER and len(left) == 1 and tokens[left[0]].text == "45"  # with nothing behind it: rather degrees than mm
    if len(left) == 1 and not angle and _may_be_the_size(tokens, names, left[0]):
        number: Number = tokens[left[0]]  # type: ignore[assignment]
        used[left[0]] = ROLE[kind]
        if number.choices:
            two_ways, used[left[0]] = number.text, ""
        else:
            size = number.mm
            if not number.unit:
                notes.append(_no_unit(number, unit))
    else:
        spare = [tokens[i] for i in left]
    return EdgeOrder(
        sentence, unit, kind, size, which, sides, meet, count, inner,
        corners=bool(set(names) & _CORNER),
        spare=tuple(spare),  # type: ignore[arg-type]
        two_ways=two_ways,
        unused=_unused(tokens, names, used),
        marks=tuple(Mark(tokens[i].start, tokens[i].end, m) for i, m in sorted(used.items()) if m),
        notes=tuple(notes),
    )  # fmt: skip


def _may_be_the_size(tokens: list, names: list[str], i: int) -> bool:
    """Not "the 40 mm plate", "5 mm from the left", "a diameter of 6 mm" or a screw."""
    before = names[max(i - 2, 0) : i]
    return tokens[i].is_size and not tokens[i].screw and name_at(tokens, i + 1) not in _NOT_THE_SIZE_AFTER and "diameter" not in before and not _of_the_part(tokens, i)


def _count(tokens: list, names: list[str], used: dict[int, str]) -> int | None:
    """ "the 4 top edges", "all four corners"."""
    for i, t in enumerate(tokens):
        if isinstance(t, Word) and t.name in NUMBER_WORDS:
            n = NUMBER_WORDS[t.name]
        elif isinstance(t, Number) and t.count is not None:
            n = t.count
        elif isinstance(t, Number) and not t.unit and t.text.isdecimal() and len(t.text) < 4:
            n = int(t.text)
        else:
            continue
        k = i + 1
        while name_at(tokens, k) in _UPRIGHT | {"outer", "outside", "sharp"} or side_of(name_at(tokens, k)):
            k += 1
        if name_at(tokens, k) in _EDGE | _CORNER:
            used[i] = "how many"
            return n
    return None


def _which(names: list[str], used: dict[int, str]) -> tuple[Which | None, tuple[str, ...], bool, bool | None]:
    """(which edges, around which sides, only where two of them meet, also the inner ones), as far as the sentence says it."""
    edges = [i for i, n in enumerate(names) if n in _EDGE]
    corners = [i for i, n in enumerate(names) if n in _CORNER]
    for i in edges + corners:
        used[i] = ""
    every = [i for i, n in enumerate(names) if n in ("all", "every", "each")]
    used |= dict.fromkeys(every, "")
    if corners or set(names) & _LEFT_OUT:
        return None, (), False, None
    outer = [i for i, n in enumerate(names) if n in ("outer", "outside")]
    upright = [i for i, n in enumerate(names) if n in _UPRIGHT]
    here = [i for i, n in enumerate(names) if n == "here" or n in _POINTING and (_next(names, i) in _EDGE or n in ("selected", "clicked"))]
    side_here = [i for i, n in enumerate(names) if n in _POINTING and _next(names, i) in _FACE]
    sides = [i for i, n in enumerate(names) if side_of(n)]
    found = [bool(upright), bool(here), bool(side_here), bool(sides)]
    if sum(found) > 1:
        return None, (), False, None  # the words are left over, and it is asked
    inner = False if outer else None
    used |= dict.fromkeys(outer, "outer edges")
    if upright:
        used |= dict.fromkeys(upright, "upright edges")
        return Which.UPRIGHT, (), False, inner
    if here:
        used |= dict.fromkeys(here, "the edge you clicked")
        return Which.HERE, (), False, inner
    if side_here:
        for i in side_here:
            used[i] = used[i + 1] = "the side you clicked"
        return Which.SIDE, (), False, inner
    if sides:
        return _around(names, sides, used, inner)
    return (Which.ALL if (every or outer) and edges else None), (), False, inner


def _next(names: list[str], i: int) -> str:
    return names[i + 1] if i + 1 < len(names) else ""


def _is_a_side(names: list[str], i: int) -> bool:
    """ "the right", "back edges", "left and right edges". Not "right now" or "put it back"."""
    if names[i] not in ("right", "back"):
        return True
    joined = _next(names, i) in ("and", ",") and bool(side_of(_next(names, i + 1)))
    return _next(names, i) in _EDGE | _FACE or joined or i > 0 and names[i - 1] in ("the", "on", "around")


def _around(names: list[str], sides: list[int], used: dict[int, str], inner: bool | None) -> tuple[Which | None, tuple[str, ...], bool, bool | None]:
    """ "the top edges", "the top and bottom edges" and "the top left edge", where the two meet."""
    names_of = tuple(dict.fromkeys(side_of(names[i]) for i in sides))
    joined = True
    for a, b in zip(sides, sides[1:]):
        between = [n for n in names[a + 1 : b] if n not in _FILLER | _EDGE | _FACE]
        joined &= between == ["and"]
    meet = len(sides) == 2 and sides[1] == sides[0] + 1 and names[sides[1] + 1 : sides[1] + 2] == ["edge"] and len(names_of) == 2
    if len(sides) > 1 and not joined and not meet or not all(meet or _is_a_side(names, i) for i in sides):
        return None, (), False, None
    for a, b in zip(sides, sides[1:]):
        used |= {i: "" for i in range(a, b) if names[i] == "and"}
    for i in sides:
        used[i] = f"where the {names_of[0]} and the {names_of[1]} meet" if meet else f"around the {side_of(names[i])}"
        if _next(names, i) in _FACE:
            used[i + 1] = used[i]
    return Which.SIDE, names_of, meet, inner


def _unused(tokens: list, names: list[str], used: Mapping[int, str]) -> tuple[tuple[int, int], ...]:
    """The words that nothing was made of. Little words between two of them are shown with them."""
    spans: list[tuple[int, int, int]] = []
    for i, t in enumerate(tokens):
        if not isinstance(t, Word) or i in used or names[i] in _FILLER:
            continue
        if spans and all(names[j] in _FILLER and j not in used for j in range(spans[-1][2] + 1, i)):
            spans[-1] = (spans[-1][0], t.end, i)
        else:
            spans.append((t.start, t.end, i))
    return tuple((a, b) for a, b, _i in spans)


# ---- Finding the edges on the part ----------------------------------------------------------------------------------------------------


def find_edges(order: EdgeOrder, shape: TopoDS_Shape, *, face: int | None = None, edge: int | None = None, shown: Placement = Placement()) -> Found:
    """``face`` or ``edge``: what is selected in the view. ``shown``: how the part stands there, so that "top" is what the user sees."""
    if order.which is None:
        return Found()
    edges = sharp_edges(shape)
    if order.which is Which.HERE:
        if edge is None:
            return Found(question=Question("edge", "Click the edge you mean."))
        if edge not in edges:
            return Found(question=Question("edge", "That edge is not sharp: the sides run smoothly into each other there. Click another edge."))
        return Found(side="the edge you clicked", edges=(edge,), lit=(edges[edge].middle,), notes=("More edges? Click them while the panel is open.",))
    if order.which is Which.SIDE:
        where, found = _around_sides(order, shape, edges, face, shown)
        if where.question is not None:
            return where
    else:
        found = dict(edges)
        where = Found(side="the part")
        if order.which is Which.UPRIGHT:
            up = shown.inverse().direction(WAYS["top"])
            found = {i: e for i, e in edges.items() if e.way is not None and abs(sum(a * b for a, b in zip(e.way, up, strict=True))) > 1.0 - 1e-6}
    return _which_of(order, where, found)


def _around_sides(order: EdgeOrder, shape: TopoDS_Shape, edges: dict[int, SharpEdge], face: int | None, shown: Placement) -> tuple[Found, dict[int, SharpEdge]]:
    if len(order.sides) < 2:
        side = order.sides[0] if order.sides else ""
        if not side and face is None:
            return Found(question=Question("face", "Which side? Click it.")), {}
        where = _side(Order(side=side), shape, Click(face) if face is not None else None, shown)
        return where, {i: e for i, e in edges.items() if where.face in e.faces}
    groups = []
    for side in order.sides:
        where = _side(Order(side=side), shape, None, shown)
        if where.face is None:
            return Found(question=Question("edge", f"It is not clear which side is the {side}. Click the edge you mean.")), {}
        groups.append({i for i, e in edges.items() if where.face in e.faces})
    wanted = set.intersection(*groups) if order.meet else set.union(*groups)
    return Found(side=" and ".join(f"the {s}" for s in order.sides)), {i: edges[i] for i in sorted(wanted)}


def _which_of(order: EdgeOrder, where: Found, found: dict[int, SharpEdge]) -> Found:
    outer = {i: e for i, e in found.items() if e.outer}
    if order.inner is False or not found:
        found = outer
    if not found:
        return replace(where, face=None, question=Question("edge", "There is no sharp edge like that on the part. Click the edge you mean."))
    where = replace(where, lit=tuple(e.middle for e in found.values()))
    if order.inner is None and len(outer) != len(found):
        more = len(found) - len(outer)
        if outer:
            words = f"{more} of these edges {'is' if more == 1 else 'are'} at holes or inner corners. Also those?"
            return replace(where, question=Question("inner", words, (f"Only the {len(outer)} outer edges" if len(outer) > 1 else "Only the outer edge", f"All {len(found)} edges")))
        return replace(where, question=Question("edge", "All edges there are at holes or inner corners. Click the edge you mean."))
    if order.count is not None and order.count != len(found):
        n = len(found)
        return replace(where, question=Question("count", f"You typed {order.count}, but I found {n}, they are lit. Take {'it' if n == 1 else 'them all'}?", ("Yes" if n == 1 else f"Yes, all {n}",)))
    return replace(where, edges=tuple(found))
