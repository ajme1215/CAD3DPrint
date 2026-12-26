"""Formulas for lengths: ``wall * 2``, ``width / 2 - 3 mm`` (``docs/NAMED_SIZES_PLAN.md``).

A formula has numbers, fractions (``1 1/2``), units (mm, cm, in), names, ``+ - * /`` and brackets, and nothing else. It is read by
the small parser below and worked out step by step: no text is ever run as Python.

The result has to be a length. A number without a unit is a length where one is needed (``wall + 2``) and a plain number elsewhere
(``wall * 2``). ``parse_formula`` writes the unit of the part into the first kind, so ``wall + 2`` typed in a part in inches is
kept as ``wall + 2 in`` and means the same after the part is switched to mm.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

UNIT_MM = {"mm": 1.0, "cm": 10.0, "in": 25.4}
_UNIT_WORDS = {
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "cm": "cm", "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "in": "in", "inch": "in", "inches": "in", '"': "in", "”": "in", "″": "in", "''": "in",
}
#: Units that are not understood: refused as units and as names, never taken for something else
_OTHER_UNITS = frozenset("m meter meters metre metres ft foot feet yd yard yards deg degree degrees rad".split())
MAX_CHARS = 200
MAX_DEPTH = 30
#: A formula that was understood gets longer when it is kept: units and brackets are written out, and names can become longer.
#: These limits only keep a damaged file from hanging the program
STORED_CHARS, STORED_TOKENS, STORED_DEPTH = 20_000, 800, 120

_PLAIN = {
    "½": " 1/2", "¼": " 1/4", "¾": " 3/4", "⅛": " 1/8", "⅜": " 3/8", "⅝": " 5/8", "⅞": " 7/8",
    "×": "*", "·": "*", "÷": "/", "−": "-", "–": "-",
}
_UNIT = r"(?:(?:" + "|".join(sorted((w for w in _UNIT_WORDS if w.isalpha()), key=len, reverse=True)) + r")\b|\"|”|″|'')"
_TOKEN = re.compile(
    r"\s*(?:"
    rf"(?P<number>\d+\s+\d+\s*/\s*\d+(?![\d.,])|\d+\s*/\s*\d+(?![\d.,])(?=\s*{_UNIT})|\d+(?:[.,]\d*)?|[.,]\d+)(?:\s*(?P<unit>{_UNIT}))?"
    r"|(?P<name>[^\W\d]\w*)"
    r"|(?P<op>[-+*/()])"
    r")",
    re.IGNORECASE,
)
_DASHED = re.compile(r"(?<![\d.,/])\d+-\d+/\d+")
_THOUSANDS = re.compile(r"(?<![\d.,])[1-9]\d{0,2}(?:,\d{3})+(?![\d,])")
_NAME = re.compile(r"[^\W\d]\w*")


class FormulaError(ValueError):
    """Why a formula or a name cannot be used, in plain words."""


@dataclass(frozen=True, slots=True)
class _Num:
    text: str
    value: float
    unit: str = ""


@dataclass(frozen=True, slots=True)
class _Name:
    name: str


@dataclass(frozen=True, slots=True)
class _Minus:
    inner: _Node


@dataclass(frozen=True, slots=True)
class _Two:
    op: str
    a: _Node
    b: _Node


_Node = _Num | _Name | _Minus | _Two


@dataclass(frozen=True, slots=True)
class Formula:
    """A formula that was understood and gives a length. ``text`` reads the same in a part of any unit."""

    _root: _Node

    @classmethod
    def of_mm(cls, mm: float) -> Formula:
        """The plain length ``mm``."""
        number = f"{abs(mm):.12f}".rstrip("0").rstrip(".")
        size = _Num(number, float(number), "mm")
        return cls(_Minus(size) if mm < 0 else size)

    @property
    def text(self) -> str:
        return _write(self._root)

    @property
    def names(self) -> frozenset[str]:
        return frozenset(_names_in(self._root))

    def renamed(self, old: str, new: str) -> Formula:
        return Formula(_rename(self._root, old, new))

    def value_mm(self, sizes: Mapping[str, float]) -> float:
        """The length in mm, with the lengths of the names in ``sizes``."""
        value = _work_out(self._root, sizes)[0]
        if not math.isfinite(value):
            raise FormulaError("the result is too large")
        return value


# ---- Names --------------------------------------------------------------------------------------------------


def check_name(name: str, others: Iterable[str] = ()) -> str:
    """``name`` without spaces around it; ``FormulaError`` if it cannot be the name of a size."""
    name = name.strip()
    if not name:
        raise FormulaError("type a name, such as wall")
    if not _NAME.fullmatch(name) or not name.isidentifier() or len(name) > 40:  # a½ and a² have letters by some rules
        raise FormulaError(f"'{name}' cannot be a name: use letters, digits and _, and start with a letter")
    if name.lower() in _UNIT_WORDS or name.lower() in _OTHER_UNITS:
        raise FormulaError(f"'{name}' is a unit, so it cannot be a name")
    if re.fullmatch(r"d\d+", name, re.IGNORECASE):
        raise FormulaError(f"'{name}' cannot be a name: the dimensions of sketches are called d1, d2, ...")
    for other in others:
        if other.lower() == name.lower():
            raise FormulaError(f"there is already a size with the name {other}")
    return name


def work_out(formulas: Mapping[str, Formula]) -> dict[str, float]:
    """The length in mm of every name. ``FormulaError`` for a name that is missing or leads back to itself."""
    done: dict[str, float] = {}
    for start in formulas:
        path = [start]  # each uses the next
        while path:
            name = path[-1]
            missing = sorted(formulas[name].names - done.keys())
            if not missing:
                try:
                    done[name] = formulas[name].value_mm(done)
                except FormulaError as exc:
                    raise FormulaError(f"{name}: {exc}") from None
                path.pop()
            elif missing[0] in path:
                raise FormulaError(_loop_text([*path[path.index(missing[0]):], missing[0]]))
            elif missing[0] not in formulas:
                raise FormulaError(f"{name}: there is no size with the name {missing[0]}")
            else:
                path.append(missing[0])
    return done


def work_out_each(formulas: Mapping[str, Formula]) -> tuple[dict[str, float], dict[str, str]]:
    """Like ``work_out``, for a file that may be damaged: the lengths that can be worked out, and why the other names have none."""
    done: dict[str, float] = {}
    bad: dict[str, str] = {}
    for start in formulas:
        path = [start] if start not in done and start not in bad else []
        while path:
            name = path[-1]
            missing = sorted(formulas[name].names - done.keys())
            spoiled = next((n for n in missing if n in bad or n not in formulas), None)
            if spoiled is not None:
                bad[name] = f"it uses {spoiled}, which was left out" if spoiled in bad else f"there is no size with the name {spoiled}"
                path.pop()
            elif not missing:
                try:
                    done[name] = formulas[name].value_mm(done)
                except FormulaError as exc:
                    bad[name] = str(exc)
                path.pop()
            elif missing[0] in path:
                loop = path[path.index(missing[0]):]
                bad.update(dict.fromkeys(loop, _loop_text([*loop, missing[0]])))
                del path[-len(loop):]
            else:
                path.append(missing[0])
    return done, bad


def _loop_text(loop: list[str]) -> str:
    if len(loop) == 2:
        return f"{loop[0]} cannot use itself"
    steps = ", ".join(f"{a} uses {b}" for a, b in zip(loop, loop[1:]))
    return f"the names lead back to themselves, so none of them has a size: {steps}"


# ---- Reading ------------------------------------------------------------------------------------------------


def parse_formula(text: str, unit: str, known: Iterable[str] | None = None) -> Formula:
    """Read ``text``; ``unit`` ("mm" or "in") is what a length without a unit is in. With ``known``, any other name is refused."""
    if len(text) > MAX_CHARS:
        raise FormulaError(f"the formula is too long (at most {MAX_CHARS} characters)")
    for sign, plain in _PLAIN.items():
        text = text.replace(sign, plain)
    if not text.strip():
        raise FormulaError("type a size or a formula")
    dashed = _DASHED.search(text)
    if dashed:
        whole, share = dashed.group().split("-")
        raise FormulaError(f"{dashed.group()} can mean two things: write {whole} {share} or {whole} - {share}")
    if _THOUSANDS.search(text):
        raise FormulaError(f"{_THOUSANDS.search(text).group()}: write the number without a comma")  # type: ignore[union-attr]
    root = _read(_tokens(text), MAX_DEPTH)
    if known is not None:
        names = set(known)
        for name in _names_in(root):
            if name not in names:
                close = next((n for n in names if n.lower() == name.lower()), None)
                raise FormulaError(f"there is no size with the name {name}" + (f"; did you mean {close}?" if close else ""))
    root, kind = _with_units(root, _UNIT_WORDS[unit])
    if kind == "bare":
        root = _as_length(root, _UNIT_WORDS[unit])
    elif kind == "number":
        raise FormulaError("the result is a number and not a length")
    formula = Formula(root)
    if read_formula(formula.text) != formula:  # what is kept must never mean something else later
        raise FormulaError(f"this cannot be kept as a formula: put brackets around its parts, or write it in another way ({formula.text})")
    return formula


def read_formula(text: str) -> Formula:
    """Read back the ``text`` of a ``Formula``, as it is kept in a file. Its lengths all have their unit."""
    if len(text) > STORED_CHARS:
        raise FormulaError("the formula is too long")
    tokens = _tokens(text)
    if len(tokens) > STORED_TOKENS:
        raise FormulaError("the formula is too long")
    if not tokens:
        raise FormulaError("the formula is empty")
    root, kind = _with_units(_read(tokens, STORED_DEPTH), "mm")
    if kind != "length":
        raise FormulaError("the result is not a length")
    return Formula(root)


def _read(tokens: list[_Node | str], max_depth: int) -> _Node:
    parser = _Parser(tokens, max_depth)
    root = parser.sum(0)
    if parser.rest:
        what = parser.rest[0]
        raise FormulaError("a bracket is closed that was never opened" if what == ")" else f"a sign such as + or * is missing before {_shown(what)}")
    return root


def _shown(token: _Node | str) -> str:
    return token if isinstance(token, str) else _write(token)


def _tokens(text: str) -> list[_Node | str]:
    found: list[_Node | str] = []
    at = 0
    text = text.rstrip()
    while at < len(text):
        m = _TOKEN.match(text, at)
        if m is None:
            raise FormulaError(f"'{text[at:].strip()[:1]}' is not understood: use numbers, names, + - * / and brackets")
        at = m.end()
        if m.group("number"):
            number = re.sub(r"\s*/\s*", "/", " ".join(m.group("number").split())).replace(",", ".")
            unit = _UNIT_WORDS.get(m.group("unit").lower()) if m.group("unit") else ""
            if unit is None:  # a Turkish i counts as one in a pattern
                raise FormulaError(f"'{m.group('unit')}' is not a unit used here: use mm, cm or in")
            found.append(_Num(number, _number(number), unit))
        elif m.group("name"):
            if m.group("name").lower() in _OTHER_UNITS or m.group("name").lower() in _UNIT_WORDS:
                known_unit = m.group("name").lower() in _UNIT_WORDS
                raise FormulaError(f"'{m.group('name')}' " + ("needs a number before it" if known_unit else "is not a unit used here: use mm, cm or in"))
            found.append(_Name(m.group("name")))
        else:
            found.append(m.group("op"))
    return found


def _number(text: str) -> float:
    whole, _, share = text.rpartition(" ")
    value = float(whole) if whole else 0.0
    if "/" not in share:
        return value + float(share)
    top, bottom = (float(t) for t in share.split("/"))
    if bottom == 0.0:
        raise FormulaError("a number cannot be divided by 0")
    return value + top / bottom


class _Parser:
    def __init__(self, tokens: list[_Node | str], max_depth: int) -> None:
        self.rest = tokens
        self.max_depth = max_depth

    def _next_is(self, *ops: str) -> bool:
        return bool(self.rest) and isinstance(self.rest[0], str) and self.rest[0] in ops

    def sum(self, depth: int) -> _Node:
        node = self._product(depth)
        while self._next_is("+", "-"):
            node = _Two(str(self.rest.pop(0)), node, self._product(depth))
        return node

    def _product(self, depth: int) -> _Node:
        node = self._one(depth)
        while self._next_is("*", "/"):
            node = _Two(str(self.rest.pop(0)), node, self._one(depth))
        return node

    def _one(self, depth: int) -> _Node:
        if depth > self.max_depth:
            raise FormulaError("there are too many brackets or signs inside each other")
        if not self.rest:
            raise FormulaError("the formula ends too early")
        token = self.rest.pop(0)
        if not isinstance(token, str):
            return token
        if token == "-":
            return _Minus(self._one(depth + 1))
        if token == "+":
            return self._one(depth + 1)
        if token != "(":
            raise FormulaError(f"a number or a name is missing before {token}")
        node = self.sum(depth + 1)
        if not self._next_is(")"):
            raise FormulaError(f"a sign such as + or * is missing before {_shown(self.rest[0])}" if self.rest else "a bracket is not closed")
        self.rest.pop(0)
        return node


# ---- Lengths and numbers ------------------------------------------------------------------------------------


def _with_units(node: _Node, unit: str) -> tuple[_Node, str]:
    """``node`` with units where a length is needed, and what it is: a "length", a "number" or "bare" (only numbers as typed)."""
    if isinstance(node, _Num):
        return node, "length" if node.unit else "bare"
    if isinstance(node, _Name):
        return node, "length"
    if isinstance(node, _Minus):
        inner, kind = _with_units(node.inner, unit)
        return _Minus(inner), kind
    (a, ka), (b, kb) = _with_units(node.a, unit), _with_units(node.b, unit)
    if node.op in "+-":
        if ka == kb:
            return _Two(node.op, a, b), ka
        if "length" in (ka, kb):
            if "number" in (ka, kb):
                raise FormulaError(f"{_write(a)} {node.op} {_write(b)}: a length and a plain number cannot be added")
            return _Two(node.op, _as_length(a, unit) if ka == "bare" else a, _as_length(b, unit) if kb == "bare" else b), "length"
        return _Two(node.op, a, b), "number"
    if kb == "length":
        if node.op == "*" and ka == "length":
            raise FormulaError(f"{_write(a)} * {_write(b)} is an area and not a length")
        if node.op == "/" and ka != "length":
            raise FormulaError(f"{_write(a)} / {_write(b)}: a number cannot be divided by a length")
        return _Two(node.op, a, b), "length" if node.op == "*" else "number"
    return _Two(node.op, a, b), ka if "length" in (ka, kb) else "number" if "number" in (ka, kb) else "bare"


def _as_length(node: _Node, unit: str) -> _Node:
    """Numbers as typed, taken for a length in ``unit``: the unit goes to the first number of each product."""
    if isinstance(node, _Num):
        return replace(node, unit=unit)
    if isinstance(node, _Minus):
        return _Minus(_as_length(node.inner, unit))
    assert isinstance(node, _Two)
    a, b = node.a, node.b
    if node.op in "+-":
        return _Two(node.op, _as_length(a, unit), _as_length(b, unit))
    if node.op == "/" and isinstance(a, _Num) and isinstance(b, _Num) and a.text.isdigit() and b.text.isdigit() and b.value:
        return _Num(f"{a.text}/{b.text}", a.value / b.value, unit)  # 3/4 becomes 3/4 in
    return _Two(node.op, _as_length(a, unit), b)


def _work_out(node: _Node, sizes: Mapping[str, float]) -> tuple[float, bool]:
    if isinstance(node, _Num):
        return node.value * UNIT_MM.get(node.unit, 1.0), bool(node.unit)
    if isinstance(node, _Name):
        if node.name not in sizes:
            raise FormulaError(f"there is no size with the name {node.name}")
        return float(sizes[node.name]), True
    if isinstance(node, _Minus):
        value, length = _work_out(node.inner, sizes)
        return -value, length
    (a, la), (b, lb) = _work_out(node.a, sizes), _work_out(node.b, sizes)
    if node.op == "/":
        if b == 0.0:
            raise FormulaError(f"{_write(node.b)} is 0, and nothing can be divided by 0")
        return a / b, la and not lb
    return {"+": a + b, "-": a - b, "*": a * b}[node.op], la or lb


# ---- Writing ------------------------------------------------------------------------------------------------


def _names_in(node: _Node) -> list[str]:
    if isinstance(node, _Name):
        return [node.name]
    if isinstance(node, _Minus):
        return _names_in(node.inner)
    return [*_names_in(node.a), *_names_in(node.b)] if isinstance(node, _Two) else []


def _rename(node: _Node, old: str, new: str) -> _Node:
    if isinstance(node, _Name):
        return _Name(new) if node.name == old else node
    if isinstance(node, _Minus):
        return _Minus(_rename(node.inner, old, new))
    return _Two(node.op, _rename(node.a, old, new), _rename(node.b, old, new)) if isinstance(node, _Two) else node


def _write(node: _Node) -> str:
    if isinstance(node, _Num):
        return f"{node.text} {node.unit}" if node.unit else node.text
    if isinstance(node, _Name):
        return node.name
    if isinstance(node, _Minus):
        return "-" + (f"({_write(node.inner)})" if isinstance(node.inner, (_Two, _Minus)) else _write(node.inner))
    product = node.op in "*/"
    a, b = _write(node.a), _write(node.b)
    if product and isinstance(node.a, _Two) and node.a.op in "+-":
        a = f"({a})"
    # 9 / (4 mm): without the brackets that would be the length 9/4 mm
    size_below = node.op == "/" and isinstance(node.b, _Num) and bool(node.b.unit)
    if size_below or isinstance(node.b, _Minus) or isinstance(node.b, _Two) and (product or node.b.op in "+-"):
        b = f"({b})"
    return f"{a} {node.op} {b}"
