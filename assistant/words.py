"""Splits a typed sentence into words, sizes, screws and counts. Ordinary code, no AI: what a number means is never left to the model.

Words keep their place in the sentence, so the card can show what each part was taken for. Small typing mistakes are read as the word that was
meant ("hoels", "teh"); a word that is not known stays as it is, and is reported later.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

from cad_core.modeling.hole_standards import SIZES, US_SIZES
from sketch_ingest.size_text import UNIT_MM, size_text

NUMBER_WORDS = {w: i for i, w in enumerate("one two three four five six seven eight nine ten eleven twelve".split(), 1)}
SCREWS = SIZES + US_SIZES
SCREW_WORDS = frozenset({"screw", "screws", "bolt", "bolts"})
_ALIASES = {"thru": "through", "frm": "from", "hol": "hole", "ad": "add", "u": "you", "pls": "please", "plz": "please", "plese": "please", "pleas": "please", "center": "middle", "centre": "middle",
            "centered": "middle", "centred": "middle", "centers": "middle", "centres": "middle", "dia": "diameter", "ø": "diameter", "⌀": "diameter",
            "al": "all", "makea": "make", "adda": "add", "puta": "put", "drilla": "drill", "ahole": "hole"}

_UNIT = r"(?:mm|mill?im\w*|cm|centim\w*|inch(?:es)?|in|\"|”|“|″|'')(?![A-Za-z])"
_OTHER_UNIT = r"(?:'|’|′|°|º|%|(?:ft|feet|foot|yds?|yards?|deg|degrees?|m(?!\s?\d)|met(?:er|re)s?|percent)(?![A-Za-z]))"
_PARTS = {"half": 2, "quarter": 4, "quarters": 4, "eighth": 8, "eighths": 8, "sixteenth": 16, "sixteenths": 16}
_VULGAR = {"½": 1 / 2, "¼": 1 / 4, "¾": 3 / 4, "⅛": 1 / 8, "⅜": 3 / 8, "⅝": 5 / 8, "⅞": 7 / 8}
_NUM = "|".join(NUMBER_WORDS)
_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])m\s?(?P<screw>\d+(?:[.,]\d+)?)(?![\d/]|[.,]\d|[a-wyz])"
    r"|(?<![\d./])(?P<us4>1/4)[\"”″]?-(?:20|28)(?![\d/-]|[.,]\d)"
    r"|#\s?(?P<us>\d{1,2})(?:-\d\d)?(?![\d/-]|[.,]\d)"
    rf"|(?<![A-Za-z0-9])(?:(?P<whole_w>{_NUM}|\d+)\s+and\s+)?(?:(?P<top_w>an?|one|three|five|seven|[1357])\s+)?(?P<part>{'|'.join(_PARTS)})[\s-]+"
    rf"(?:of\s+)?(?:an?\s+)?(?P<part_unit>{_UNIT})"
    rf"|(?<![A-Za-z0-9])(?P<word>{_NUM}|an?)[\s-]+(?P<word_unit>{_UNIT})"
    r"|(?P<thousands>[1-9]\d{0,2}(?:,\d{3})+(?![\d.,]))"
    r"|(?P<whole>\d+)(?P<gap>\s*-\s*|\s+)(?P<top>\d+)\s*/\s*(?P<bottom>[1-9]\d*)"
    r"|(?P<top2>\d+)\s*/\s*(?P<bottom2>[1-9]\d*)"
    r"|(?P<whole_v>\d+)?\s?(?P<vulgar>[½¼¾⅛⅜⅝⅞])"
    r"|(?P<plain>\d+(?:[.,]\d+)?|[.,]\d+)"
    r"|(?P<letters>[^\W\d_]+(?:['’][^\W\d_]+)?)"
    r"|(?P<sign>\S)",
    re.IGNORECASE,
)
_UNIT_AFTER_RE = re.compile(rf"\s*[-.]?\s*(?:(?P<u>{_UNIT})|(?P<other>{_OTHER_UNIT}))", re.IGNORECASE)
# "holes of 5 in the corners": no inches
_IN_A_PLACE_RE = re.compile(r"\s+(?:the|each|every|my|both|middle|cent(?:er|re)|corners?|this|that|a\s+(?:row|line))\b", re.IGNORECASE)
# "5 in deep", "1 in through", "2 in.": inches for sure. In a part in mm every other "5 in ..." can be 5 mm "in ..." or a slip, so it is asked about
_SURE_INCHES_RE = re.compile(r"\s*(?:$|[,.;:!?)]|(?:deep|wide|across|thick|holes?|screws?|bolts?|drill|bit|away|through|thru)\b)", re.IGNORECASE)
_PLAIN_SIGNS = frozenset(",.;:!?-–—()")


@dataclass(frozen=True, slots=True)
class Word:
    """A word or a sign. ``name`` is the known word it was read as, in small letters."""

    start: int
    end: int
    name: str


@dataclass(frozen=True, slots=True)
class Number:
    """A number with what it is. Exactly one of these is set: ``mm`` (a size), ``screw`` ("M3"), ``count``, ``choices`` (it can be read in two
    ways) or none of them (a number the helper cannot use, such as 90 degrees)."""

    start: int
    end: int
    text: str
    mm: float | None = None
    unit: str = ""  # as typed; "" if there was none
    screw: str = ""
    count: int | None = None
    choices: tuple[tuple[int | None, float], ...] = ()  # (how many holes, size in mm)

    @property
    def is_size(self) -> bool:
        return self.mm is not None or bool(self.screw) or bool(self.choices)


Token = Word | Number


def _unit_name(token: str) -> str:
    token = token.lower()
    return "mm" if token.startswith(("mm", "mil")) else "cm" if token.startswith("c") else "in"


def _amount(text: str) -> int:
    text = text.lower()
    return 1 if text in ("a", "an") else NUMBER_WORDS[text] if text in NUMBER_WORDS else int(text)


def _decimal(text: str) -> float:
    return float(text.replace(",", "."))


def split(text: str, unit: str, known: Iterable[str] = (), little: Iterable[str] = ()) -> list[Token]:
    """The words and numbers of ``text``. A number without a unit is in ``unit`` ("mm" or "in"). ``known``: words to read typing mistakes as.
    ``little``: those of them that say nothing. A word becomes one of these only by swapped letters: "wall" is not "will"."""
    known, little = frozenset(known), frozenset(little)
    tokens: list[Token] = []
    at = 0
    while (m := _TOKEN_RE.search(text, at)) is not None:
        at = m.end()
        if m["letters"]:
            tokens.append(Word(m.start(), at, _read_as(m["letters"].lower().replace("’", "'"), known, little)))
            continue
        if m["sign"]:
            if m["sign"] not in _PLAIN_SIGNS or (m["sign"] in "-–" and _is_minus(text, m.start())):
                tokens.append(Word(m.start(), at, _ALIASES.get(m["sign"].lower(), m["sign"])))
            elif m["sign"] not in "-–—":
                tokens.append(Word(m.start(), at, ","))
            continue
        if m["word"] and m["word_unit"].lower() == "in" and _IN_A_PLACE_RE.match(text, at):  # "one in each corner"
            at = m.end("word")
            tokens.append(Word(m.start(), at, m["word"].lower()))
            continue
        number, at = _number(text, m, unit)
        tokens.append(number)
    return _with_counts(_with_screws(tokens), unit)


def _is_minus(text: str, at: int) -> bool:
    return text[at + 1 : at + 2].isdigit() and (at == 0 or text[at - 1].isspace())


def _number(text: str, m: re.Match[str], unit: str) -> tuple[Number, int]:
    start, end = m.span()
    if m["us4"]:  # with its thread: 1/4-20
        return Number(start, end, text[start:end], screw='1/4"'), end
    if m["us"] and not re.search(r"\b(?:holes?|corners?|sides?|steps?)\s*$", text[:start], re.IGNORECASE):  # "hole #2" is the second hole
        return Number(start, end, text[start:end], screw="#" + m["us"]), end
    if m["us"]:
        return Number(start, end, text[start:end]), end
    if m["screw"]:
        return Number(start, end, text[start:end], screw="M" + m["screw"].replace(",", ".")), end
    if m["thousands"]:
        after = _UNIT_AFTER_RE.match(text, end)
        end = after.end() if after else end
        return Number(start, end, text[start:end]), end
    if m["part"]:
        own, top = _unit_name(m["part_unit"]), _amount(m["top_w"] or "1")
        share = top / _PARTS[m["part"].lower()]
        size = (_amount(m["whole_w"]) if m["whole_w"] else 0) + share
        number = Number(start, end, text[start:end], mm=size * UNIT_MM[own], unit=own)
        if top > 1 and not m["whole_w"] and not m["part"].lower().endswith("s"):  # "three quarter inch holes"
            number = replace(number, choices=((None, size * UNIT_MM[own]), (top, UNIT_MM[own] / _PARTS[m["part"].lower()])))
        return number, end
    if m["word"]:
        own = _unit_name(m["word_unit"])
        return Number(start, end, text[start:end], mm=_amount(m["word"]) * UNIT_MM[own], unit=own), end
    whole, share, own = 0.0, None, ""
    if m["whole"]:
        whole, share = float(m["whole"]), float(m["top"]) / float(m["bottom"])
    elif m["top2"]:
        share = float(m["top2"]) / float(m["bottom2"])
    elif m["vulgar"]:
        whole, share = float(m["whole_v"] or 0), _VULGAR[m["vulgar"]]
    else:
        whole = _decimal(m["plain"])
    after = _UNIT_AFTER_RE.match(text, end)
    if after is not None and after["u"] and after["u"].lower() == "in" and _IN_A_PLACE_RE.match(text, after.end()):
        after = None
    in_or_inches = (
        after is not None and after["u"] is not None and after["u"].lower() == "in" and unit == "mm" and share is None
        and text[after.start("u") - 1].isspace() and not _SURE_INCHES_RE.match(text, after.end())
    )
    value = whole + (share or 0.0)
    unusable = not math.isfinite(value) or value <= 0 or text[max(start - 1, 0) : start] in ("#", "/") or (start > 0 and text[start - 1] in "-–−" and _is_minus(text, start - 1))
    if after is not None:
        end = after.end()
        unusable |= after["u"] is None
        own = _unit_name(after["u"]) if after["u"] else ""
    if unusable:
        return Number(start, end, text[start:end]), end
    number = Number(start, end, text[start:end], mm=value * UNIT_MM[own or unit], unit=own)
    if in_or_inches:
        number = replace(number, choices=((None, value), (None, value * UNIT_MM["in"])))
    elif m["whole"] and "-" not in m["gap"]:  # "4 1/4 inch holes"
        number = replace(number, choices=((None, number.mm), (int(whole), share * UNIT_MM[own or unit])))  # type: ignore[arg-type, operator]
    elif share is not None and not own and unit == "mm":  # nobody writes 1/4 for a quarter of a millimeter
        number = replace(number, choices=((None, value * UNIT_MM["in"]), (None, value)))
    return number, end


def name_at(tokens: list[Token], i: int) -> str:
    """The word at ``i``; "" for a number or outside the sentence."""
    token = tokens[i] if 0 <= i < len(tokens) else None
    return token.name if isinstance(token, Word) else ""


def _with_screws(tokens: list[Token]) -> list[Token]:
    """A 5 mm screw is an M5 screw: it needs more room than a 5 mm hole."""
    out = list(tokens)
    for i, t in enumerate(tokens):
        if isinstance(t, Number) and not t.screw and name_at(tokens, i + 1) in SCREW_WORDS:
            screw = as_screw(t)
            out[i] = replace(t, mm=None, choices=(), screw=screw if screw in SCREWS else "")
        elif isinstance(t, Number) and t.screw and name_at(tokens, i + 1) in ("drill", "bit"):
            out[i] = replace(t, screw="")  # a number 8 drill bit is no #8 screw
    return out


def as_screw(number: Number) -> str:
    """The screw that a size stands for: "5 mm" is M5, 1/4" is a 1/4" screw; "" for others."""
    if any(count for count, _mm in number.choices):
        return ""  # "4 1/4 screws"
    if any(mm is not None and abs(mm - 6.35) < 1e-9 for mm in (number.mm, *(mm for _count, mm in number.choices))):
        return '1/4"'
    return f"M{number.mm:g}" if number.mm is not None and number.unit == "mm" and not number.choices else ""


_NOT_BEFORE_HOLES = frozenset("in on at of from for with to deep down and or , by".split())


def _with_counts(tokens: list[Token], unit: str) -> list[Token]:
    """Numbers that say how many: "4 holes", "two 5 mm holes", "4x M3 holes", "all 4 corners"."""
    out = list(tokens)
    for i, t in enumerate(tokens):
        many = _counts_holes(tokens, i)
        if isinstance(t, Word) and t.name in NUMBER_WORDS:
            if many or (t.name == "one" and _one_hole(tokens, i)):
                out[i] = Number(t.start, t.end, t.name, count=NUMBER_WORDS[t.name])
        elif isinstance(t, Number) and t.choices:
            if not many:
                sizes = tuple(c for c in t.choices if c[0] is None)
                out[i] = replace(t, choices=sizes if len(sizes) > 1 else ())
        elif isinstance(t, Number) and (many or _times(tokens, i)) and re.fullmatch(r"\d{1,3}", t.text):
            out[i] = replace(t, mm=None, count=int(t.text))
    return out


def _times(tokens: list[Token], i: int) -> bool:
    """ "holes x4", "for M4 screws x4", "x4 holes". Not "M4 x 12", which is a screw 12 mm long."""
    if name_at(tokens, i - 1) not in ("x", "×"):
        return False
    return name_at(tokens, i - 2) in {"hole", "holes"} | SCREW_WORDS or name_at(tokens, i + 1) == "holes"


def _one_hole(tokens: list[Token], i: int) -> bool:
    """ "one hole", "one 5 mm hole"."""
    after = tokens[i + 1] if i + 1 < len(tokens) else None
    return name_at(tokens, i + 1) == "hole" or (isinstance(after, Number) and bool(after.unit or after.screw) and name_at(tokens, i + 2) == "hole")


def _counts_holes(tokens: list[Token], i: int) -> bool:
    sizes = 0
    if name_at(tokens, i - 1) in ("x", "×") and i > 1 and isinstance(tokens[i - 2], Number) and tokens[i - 2].screw:  # type: ignore[union-attr]
        return False  # "M4 x 12 screw holes": the screw is 12 mm long
    for k in range(i + 1, min(i + 6, len(tokens))):
        t = tokens[k]
        if isinstance(t, Number):
            sizes += 1
            if sizes > 1 or not (t.unit or t.screw):
                return False
        elif t.name in ("holes", "corners"):
            return t.name == "holes" or sizes == 0
        elif t.name in _NOT_BEFORE_HOLES:
            return False
    return False


def _read_as(word: str, known: frozenset[str], little: frozenset[str]) -> str:
    word = _ALIASES.get(word, word)
    if word in known or word in NUMBER_WORDS or len(word) < 3:
        return word
    near = [k for k in known if _one_slip(word, k) and (k not in little or sorted(k) == sorted(word))]
    near = [k for k in near if sorted(k) == sorted(word)] or near  # swapped letters are the likeliest slip: "edgse" is edges, not edge
    return near[0] if len(near) == 1 else word  # two words could be meant: none is taken


def _one_slip(a: str, b: str) -> bool:
    """Two letters swapped; from four letters on also one letter wrong, missing or too many, but not the first one."""
    if abs(len(a) - len(b)) > 1 or a == b:
        return False
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    if len(a) == len(b) and a[k : k + 2] == b[k : k + 2][::-1] and a[k + 2 :] == b[k + 2 :]:
        return True
    if k == 0 or min(len(a), len(b)) < 4:
        return False
    return a[k + 1 :] == b[k + 1 :] if len(a) == len(b) else a[k + 1 :] == b[k:] if len(a) > len(b) else a[k:] == b[k + 1 :]


def said_size(mm: float, unit: str) -> str:
    return size_text(mm, "in" if unit == "in" else "mm")
