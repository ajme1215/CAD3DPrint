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
_UNIT_RE = re.compile(r"\s*(?P<u>mm|cm|inch(?:es)?|in\b|\"|”|“|'')", re.IGNORECASE)
_VULGAR = {"½": " 1/2", "¼": " 1/4", "¾": " 3/4", "⅛": " 1/8", "⅜": " 3/8", "⅝": " 5/8", "⅞": " 7/8"}
_TYPED_RE = re.compile(r"\s*[\d.,][\d\s./,-]*(?:mm|cm|inch(?:es)?|in|\"|\u201d|'')?\s*", re.IGNORECASE)
_THOUSANDS_RE = re.compile(r"\d,\d{3}(?!\d)")
UNIT_MM = {"mm": 1.0, "cm": 10.0, "in": 25.4}


def unit_name(token: str) -> str:
    token = token.lower()
    return "mm" if token.startswith(("mm", "millim")) else "cm" if token.startswith(("cm", "centim")) else "in"


def numbers_in(text: str) -> list[tuple[float, str]]:
    """Every number written in a label, with the unit right behind it ("" if there is none)."""
    for sign, plain in _VULGAR.items():
        text = text.replace(sign, plain)
    found = []
    for m in _NUMBER_RE.finditer(text):
        if m.group("whole"):
            value = int(m.group("whole")) + int(m.group("top")) / int(m.group("bottom"))
        elif m.group("top2"):
            value = int(m.group("top2")) / int(m.group("bottom2"))
        else:
            value = float(m.group("plain").replace(",", "."))
        unit = _UNIT_RE.match(text, m.end())
        found.append((value, unit_name(unit.group("u")) if unit else ""))
    return found


def typed_size_mm(text: str, unit: str) -> float | None:
    """A size typed by the user, in mm; a bare number is in ``unit``. ``None`` if it is not exactly one size."""
    for sign, plain in _VULGAR.items():
        text = text.replace(sign, plain)
    numbers = numbers_in(text) if _TYPED_RE.fullmatch(text) and not _THOUSANDS_RE.search(text) else []
    if len(numbers) != 1:
        return None
    value, own_unit = numbers[0]
    return value * UNIT_MM[own_unit or unit]


def short_size(mm: float, unit: str) -> str:
    """A size to read, not to type: ``21.2 mm`` or ``3.712"``."""
    if unit != "in":
        return f"{mm:.1f}".removesuffix(".0") + " mm"
    return f"{mm / UNIT_MM['in']:.3f}".rstrip("0").rstrip(".") + '"'


def size_text(mm: float, unit: str) -> str:
    """A size the way it is typed: ``21.2132 mm``, or ``7 3/4"`` where the inches are a whole number of 64ths."""
    if unit != "in":
        return f"{mm:.4f}".rstrip("0").rstrip(".") + " mm"
    inches = mm / UNIT_MM["in"]
    parts = round(inches * 64)
    if parts % 64 and abs(inches * 64 - parts) < 1e-6:
        whole, rest = divmod(parts, 64)
        share = math.gcd(rest, 64)
        return (f"{whole} " if whole else "") + f"{rest // share}/{64 // share}\""
    return f"{inches:.4f}".rstrip("0").rstrip(".") + '"'
