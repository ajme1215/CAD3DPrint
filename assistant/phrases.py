"""Finds the phrases for rows, named edges and screw heads in a sentence that was split into words and numbers. Ordinary code, no AI.

Each function gives the places of the words it used, so that every other word is still reported as not understood.
"""

from __future__ import annotations

from dataclasses import dataclass

from assistant.words import SCREW_WORDS, Number, Token, Word, name_at

SIDE_WORDS = {
    "top": frozenset({"top", "upper"}),
    "bottom": frozenset({"bottom", "underside", "lower", "under"}),
    "left": frozenset({"left"}),
    "right": frozenset({"right"}),
    "front": frozenset({"front"}),
    "back": frozenset({"back", "rear"}),
}
OPPOSITE = {"top": "bottom", "bottom": "top", "left": "right", "right": "left", "front": "back", "back": "front"}
#: The three ways a row can run, by the side it starts at
ROW_WAYS = {"left": "From left to right", "front": "From front to back", "bottom": "From bottom to top"}

COUNTERBORE, COUNTERSINK = "counterbore", "countersink"
_COUNTERBORE_WORDS = frozenset({"counterbore", "counterbored"})
_COUNTERSINK_WORDS = frozenset({"countersink", "countersunk"})
_RECESS_WORDS = frozenset({"recess", "recessed"})
_SLANTED = frozenset({"chamfered", "beveled", "bevelled", "slanted", "sloped"})
RIM_NOUNS = frozenset({"counterbore", "recess"})
RIM_WORDS = _COUNTERBORE_WORDS | _COUNTERSINK_WORDS | _RECESS_WORDS
#: Words that are known because of the phrases in here
PHRASE_WORDS = RIM_WORDS | _SLANTED | frozenset("head heads spaced spacing rows doesn't doesnt does going evenly equally spread".split())
_EDGE_WORDS = frozenset("edge edges side sides border rim face".split())
_NOT = frozenset("not doesn't doesnt don't dont isn't isnt without".split())


def _names(tokens: list[Token]) -> list[str]:
    return [name_at(tokens, i) for i in range(len(tokens))]


def side_of(name: str) -> str:
    return next((side for side, words in SIDE_WORDS.items() if name in words), "")


@dataclass(frozen=True, slots=True)
class NamedEdge:
    """ "20 mm from the left edge": ``number`` is the place of the number, ``used`` the places of the other words. ``sure``: "from the
    bottom" without "edge" can also mean what is left under a hole."""

    number: int
    side: str
    used: tuple[int, ...]
    sure: bool


def named_edges(tokens: list[Token]) -> list[NamedEdge]:
    names, out = _names(tokens), []
    for i, t in enumerate(tokens):
        if not isinstance(t, Number) or not t.is_size or t.screw:
            continue
        k = i + 1
        while name_at(tokens, k) in ("in", "away", "inside"):
            k += 1
        if name_at(tokens, k) != "from":
            continue
        used = [*range(i + 1, k + 1)]
        k += 1
        while name_at(tokens, k) in ("the", "its"):
            k += 1
        side, after = side_of(name_at(tokens, k)), name_at(tokens, k + 1)
        if not side or side_of(after) or after in ("corner", "corners", "hole", "holes", "to"):
            continue  # "from the top left corner", "from the left hole", "from left to right"
        before = [i - 1] if out and name_at(tokens, i - 1) == "and" else []
        if after in _EDGE_WORDS:
            out.append(NamedEdge(i, side, (*before, *used, k, k + 1), True))
            continue
        m = k + 2 + (names[k + 2 : k + 3] == ["the"])
        other = side_of(name_at(tokens, m)) if after == "and" else ""
        if other and name_at(tokens, m + 1) in _EDGE_WORDS:  # "from the left and front edges"
            out.append(NamedEdge(i, side, (*before, *used, k, k + 1), True))
            out.append(NamedEdge(i, other, (m, m + 1), True))
        else:
            out.append(NamedEdge(i, side, (*before, *used, k), side not in ("top", "bottom")))
    return out


def one_edge(tokens: list[Token]) -> int | None:
    """The place of "one" in "from one edge"."""
    names = _names(tokens)
    return next((i for i in range(1, len(names)) if names[i - 1 : i + 2] in (["from", "one", "edge"], ["from", "one", "side"])), None)


def row_words(tokens: list[Token]) -> tuple[bool, set[int]]:
    """(is it a row, the places of "in a row" / "in a line"). "20 mm apart" is a row too, but the number has to use that word."""
    names = _names(tokens)
    at = {i for i, n in enumerate(names) if n in ("row", "line") and i and names[i - 1] == "a"}
    return bool(at) or bool({"apart", "spaced", "spacing"} & set(names)), at


def more_rows(tokens: list[Token]) -> bool:
    return bool({"grid", "rows", "lines"} & set(_names(tokens)))


def row_way(tokens: list[Token]) -> tuple[str, set[int]]:
    """Which way "from left to right" runs, and the places of its words."""
    names, found = _names(tokens), []
    for i, n in enumerate(names):
        side = side_of(n)
        if side and names[i + 1 : i + 2] == ["to"] and side_of(name_at(tokens, i + 2)) == OPPOSITE[side]:
            found.append((side if side in ROW_WAYS else OPPOSITE[side], {i, i + 1, i + 2} | ({i - 1} if name_at(tokens, i - 1) == "from" else set())))
    return found[0] if len(found) == 1 else ("", set())


def evenly(tokens: list[Token]) -> set[int]:
    """The places of "evenly spaced", "spread evenly"."""
    names = _names(tokens)
    at = {i for i, n in enumerate(names) if n == "evenly" and name_at(tokens, i + 1) not in _LOOKS | {"sized"}}
    at |= {i for i, n in enumerate(names) if n == "equally" and {name_at(tokens, i - 1), name_at(tokens, i + 1)} & {"spaced", "spread", "apart"}}  # not "equally big"
    return at | {k for i in at for k in (i - 1, i + 1) if name_at(tokens, k) in ("spaced", "spread", "apart")}


_HOLES = frozenset({"hole", "holes"})
_LOOKS = frozenset("big bigger small smaller large larger little tiny huge other first second last wide deep screw bolt drill drilled round existing old same mm x".split()) | RIM_WORDS
_PLACES = frozenset("from middle here there spot corner corners".split())


def other_wishes(tokens: list[Token]) -> set[int]:
    """Words that show that more than one kind of hole is meant, or a hole that is there already: "another 10 mm from the left", "some
    countersunk", "a hole here, a hole there", "the left hole", "in line with the big hole". The helper makes one kind of hole at a time
    and cannot go by other holes, so these are never passed over in silence."""
    names, out = _names(tokens), set()

    def before(i: int) -> int:
        """The first word before ``i`` that is no size and does not only say how the hole looks."""
        k = i - 1
        while k >= 0 and (isinstance(tokens[k], Number) and tokens[k].count is None or names[k] in _LOOKS or side_of(names[k])):  # type: ignore[union-attr]
            k -= 1
        return k

    first = next((i for i, n in enumerate(names) if n in _HOLES), len(names))
    for i, n in enumerate(names):
        if side_of(n):  # "the left hole", "the left one"
            k = i + 1
            while name_at(tokens, k) in _LOOKS:
                k += 1
            if name_at(tokens, k) in _HOLES | {"one", "ones"}:
                out |= {i, k}
        elif n in ("another", "one", "some", "more", "new", "also"):
            if n == "one" and (names[i + 1 : i + 2] in (["in"], ["at"]) and {"each", "every"} & set(names[i + 2 : i + 3]) or names[i - 1 : i + 2] in (["from", "one", "edge"], ["from", "one", "side"])):
                continue  # "one in each corner"
            k = i + 1
            while k < len(tokens) and (isinstance(tokens[k], Number) or names[k] in _LOOKS or names[k] in ("a", "more", "new")):
                k += 1
            if i > first or n != "also" and name_at(tokens, k) not in _HOLES | {"drill"}:
                out.add(i)
        elif n in _HOLES and i > first:
            if _PLACES & set(names[:i]) and _PLACES & set(names[i + 1 :]):  # "a hole in the middle, hole 10 mm from the left": two places
                out.add(i)
            k = before(i)
            if k >= 0 and (names[k] in ("a", "an", "another", "or") or isinstance(tokens[k], Number)):  # a second one
                out |= {k, i} if isinstance(tokens[k], Word) else {i}
            elif k >= 0 and names[k] in ("the", "this", "that", "my", "each", "every") and k < i - 1 and any(isinstance(tokens[j], Word) for j in range(k + 1, i)):
                out |= {k, i}  # "the big hole", "the other hole"
    return out


def not_meant_place(tokens: list[Token]) -> set[int]:
    """Where a hole must not come out or go: the "back" of "doesn't go through the back", the "middle" of "not through the middle"."""
    used = not_through(tokens)
    if not used:
        return set()
    k = max(used) + 1
    while name_at(tokens, k) in ("the", "its", "to"):
        k += 1
    if not side_of(name_at(tokens, k)) and name_at(tokens, k) not in ("middle", "corner", "corners", "other"):
        return set()
    return {k, k + 1} if name_at(tokens, k + 1) in _EDGE_WORDS else {k}


def not_through(tokens: list[Token]) -> set[int]:
    """The places of "not through", "doesn't go all the way through"."""
    names = _names(tokens)
    for i, n in enumerate(names):
        if n not in _NOT:
            continue
        k = i + 1
        while name_at(tokens, k) in ("go", "goes", "going", "all", "the", "way", "right"):
            k += 1
        if name_at(tokens, k) == "through" or names[i + 1 : k][-3:] == ["all", "the", "way"]:
            return {*range(i, k + (name_at(tokens, k) == "through"))} | ({i - 1} if name_at(tokens, i - 1) == "does" else set())
    return set()


@dataclass(frozen=True, slots=True)
class Rim:
    """Room for a screw head. ``kind``: "" (none), ``COUNTERBORE`` or ``COUNTERSINK``. ``exact``: named so that the size of the screw head is
    meant. ``unclear``: "a recess", which can also be a hole that does not go through."""

    kind: str = ""
    used: tuple[int, ...] = ()
    exact: bool = True
    unclear: bool = False


def find_rim(tokens: list[Token]) -> Rim:
    names, found = _names(tokens), []
    for i, n in enumerate(names):
        k = i - 1
        while name_at(tokens, k) in ("a", "an") or isinstance(tokens[k] if k >= 0 else None, Number):
            k -= 1
        if name_at(tokens, k) in ("not", "no", "without", "the", "that", "this", "and"):
            continue  # "not countersunk", "the middle of the recess"
        if n in _COUNTERBORE_WORDS:
            found.append(Rim(COUNTERBORE, (i,)))
        elif n in _COUNTERSINK_WORDS:
            found.append(Rim(COUNTERSINK, (i,)))
        elif n in _RECESS_WORDS:
            head = next((j for j in range(i + 1, min(i + 6, len(names))) if names[j] in ("head", "heads")), None)
            if head is not None and all(names[j] in ("for", "the", "a") or names[j] in SCREW_WORDS for j in range(i + 1, head)):
                found.append(Rim(COUNTERBORE, (i, head)))
            else:
                found.append(Rim("", (i,), unclear=True))
        elif n in _SLANTED and name_at(tokens, i + 1) in ("edge", "edges", "rim", "rims") and name_at(tokens, k) == "with":
            found.append(Rim(COUNTERSINK, (i, i + 1), exact=False))
    return found[0] if len(found) == 1 else Rim()
