"""Reads the number and the unit in a clean size label: "3 mm thick", "OD 28", ``7 3/4"``.

For text from the vision model or from the keyboard. Tesseract's text needs ``ocr_dimensions`` instead, which repairs
letters that look like digits: here that would turn "ID 12" into 1012.
"""

from __future__ import annotations

import math
import re

_NUMBER_RE = re.compile(
    r"(?P<whole>\d+)\s*[- ]\s*(?P<top>\d+)\s*/\s*(?P<bottom>[1-9]\d*)"
    r"|(?P<top2>\d+)\s*/\s*(?P<bottom2>[1-9]\d*)"
    r"|(?P<plain>\d+(?:[.,]\d+)?|[.,]\d+)"
)
# "3/8-inch" and "10.mm" are written too. A sign of another unit is named, so that its number is not taken for mm or inches
_UNIT_RE = re.compile(
    r"\s*[-.]?\s*(?:(?P<u>mm|cm|inch(?:es)?|in\b|\"|”|“|″|'')"
    r"|(?P<other>'|’|′|°|º|(?:ft|feet|foot|yds?|yards?|deg|degrees?|m|met(?:er|re)s?)\b))",
    re.IGNORECASE,
)
OTHER_UNIT = "?"
_VULGAR = {"½": " 1/2", "¼": " 1/4", "¾": " 3/4", "⅛": " 1/8", "⅜": " 3/8", "⅝": " 5/8", "⅞": " 7/8"}
_TYPED_RE = re.compile(
    r"\s*(?:\d+\s*[- ]\s*\d+\s*/\s*\d+|\d+\s*/\s*\d+|\d+(?:[.,]\d*)?|[.,]\d+)(?:\s*[-.]?\s*(?P<u>(?:mm|cm|inch(?:es)?|in|\"|”|″|'')\.?))?\s*",
    re.IGNORECASE,
)
_THOUSANDS_RE = re.compile(r"(?<!\d)[1-9]\d*,\d{3}(?!\d)")
UNIT_MM = {"mm": 1.0, "cm": 10.0, "in": 25.4}


def unit_name(token: str) -> str:
    token = token.lower()
    return "mm" if token.startswith(("mm", "millim")) else "cm" if token.startswith(("cm", "centim")) else "in"


def numbers_in(text: str) -> list[tuple[float, str]]:
    """Every number written in a label, with the unit right behind it: "" if there is none, ``OTHER_UNIT`` for feet, meters, degrees."""
    for sign, plain in _VULGAR.items():
        text = text.replace(sign, plain)
    found = []
    for m in _NUMBER_RE.finditer(text):
        if m.group("whole"):
            value = float(m.group("whole")) + _share(m.group("top"), m.group("bottom"))
        elif m.group("top2"):
            value = _share(m.group("top2"), m.group("bottom2"))
        else:
            value = float(m.group("plain").replace(",", "."))
        unit = _UNIT_RE.match(text, m.end())
        found.append((value, "" if unit is None else unit_name(unit.group("u")) if unit.group("u") else OTHER_UNIT))
    return found


def _share(top: str, bottom: str) -> float:
    """``top / bottom``; infinite, so no size, for a row of digits that is no number."""
    a, b = float(top), float(bottom)
    return a / b if math.isfinite(a) and math.isfinite(b) else math.inf


def typed_size_mm(text: str, unit: str) -> float | None:
    """A size typed by the user, in mm; a bare number is in ``unit``. ``None`` if it is not exactly one size."""
    for sign, plain in _VULGAR.items():
        text = text.replace(sign, plain)
    typed = _TYPED_RE.fullmatch(text)
    numbers = numbers_in(text) if typed and not _THOUSANDS_RE.search(text) else []
    if len(numbers) != 1 or not math.isfinite(numbers[0][0]):
        return None
    value, own_unit = numbers[0]
    if bool(typed.group("u")) != bool(own_unit) or own_unit == OTHER_UNIT:  # type: ignore[union-attr]
        return None  # a unit was typed that was not understood
    return value * UNIT_MM[own_unit or unit]


def short_size(mm: float, unit: str) -> str:
    """A size to read, not to type: ``21.2 mm`` or ``3.712"``."""
    if unit != "in":
        return f"{mm:.1f}".removesuffix(".0") + " mm"
    return f"{mm / UNIT_MM['in']:.3f}".rstrip("0").rstrip(".") + '"'


def limit_text(mm: float, unit: str, *, most: bool = False) -> str:
    """A size that others have to be larger than, rounded up, so that everything above the shown size is right.
    ``most``: a size that others have to be smaller than, rounded down."""
    step = 0.001 * UNIT_MM["in"] if unit == "in" else 0.01
    steps = math.floor(mm / step + 1e-6) if most else math.ceil(mm / step - 1e-6)
    fraction = mm / UNIT_MM["in"] * 64.0
    if unit == "in" and abs(fraction - round(fraction)) < 1e-6:
        return size_text(mm, "in")  # 7 5/8" is exact, 7.625 is what it would be rounded to
    return size_text(steps * step, "in" if unit == "in" else "mm")


def size_text(mm: float, unit: str) -> str:
    """A size the way it is typed: ``21.2132 mm``, or ``7 3/4"`` where the inches are a whole number of 64ths."""
    if unit != "in":
        return f"{mm:.4f}".rstrip("0").rstrip(".") + " mm"
    if mm < 0:  # the offset of a plane may go the other way
        return "-" + size_text(-mm, unit)
    inches = mm / UNIT_MM["in"]
    parts = round(inches * 64)
    if parts % 64 and abs(inches * 64 - parts) < 1e-6:
        whole, rest = divmod(parts, 64)
        share = math.gcd(rest, 64)
        return (f"{whole} " if whole else "") + f"{rest // share}/{64 // share}\""
    return f"{inches:.4f}".rstrip("0").rstrip(".") + '"'
