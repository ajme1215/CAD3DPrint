"""The outlines of letters, read from the font that travels with the program (``cad_core/fonts``).

The file is read here and not by the kernel's own font code: that one opens it by its path, which is not safe on Windows
when a folder has letters like "ü" in its name. Only what the font needs is read: TrueType outlines (straight lines and
quadratic curves), without hinting and without kerning.
"""

from __future__ import annotations

import struct
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

FONT_FILE = Path(__file__).resolve().parent.parent / "fonts" / "OpenSans-Bold.ttf"

Point = tuple[float, float]
#: (start, end) of a straight line or (start, control point, end) of a quadratic curve
Segment = tuple[Point, ...]
#: A closed outline: every segment starts where the one before it ends
Contour = list[Segment]


@dataclass(frozen=True, slots=True)
class Glyph:
    contours: tuple[tuple[Segment, ...], ...]
    advance: float


class Font:
    """One TrueType font. All numbers are in its own units; ``cap_height`` is the height of a capital letter."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        count = self._read(">H", 4)[0]
        self._tables = {
            tag: offset for tag, _sum, offset, _length in (self._read(">4sLLL", 12 + 16 * i) for i in range(count))
        }
        self._long_offsets = self._read(">h", self._tables[b"head"] + 50)[0] == 1
        self._wide = self._read(">H", self._tables[b"hhea"] + 34)[0]
        self._map = self._characters()
        self.cap_height = max(y for contour in self._contours(self._map[ord("H")]) for seg in contour for _x, y in seg)
        self._glyphs: dict[str, Glyph] = {}

    def _read(self, layout: str, offset: int) -> tuple:
        return struct.unpack_from(layout, self._data, offset)

    def _characters(self) -> dict[int, int]:
        """Character code -> glyph number, from the Unicode table with 16 bit codes (format 4)."""
        cmap = self._tables[b"cmap"]
        tables = (self._read(">HHL", cmap + 4 + 8 * i) for i in range(self._read(">H", cmap + 2)[0]))
        at = next(cmap + offset for platform, _enc, offset in tables
                  if platform in (0, 3) and self._read(">H", cmap + offset)[0] == 4)
        n = self._read(">H", at + 6)[0] // 2
        ends, starts, deltas, ranges = (at + 14 + k * 2 * n + (2 if k else 0) for k in range(4))
        out: dict[int, int] = {}
        for i in range(n):
            end, start, delta, shift = (self._read(">H", t + 2 * i)[0] for t in (ends, starts, deltas, ranges))
            for code in range(start, end + 1):
                glyph = code
                if shift:
                    glyph = self._read(">H", ranges + 2 * i + shift + 2 * (code - start))[0]
                    if glyph == 0:
                        continue
                glyph = (glyph + delta) & 0xFFFF
                if glyph and code != 0xFFFF:
                    out[code] = glyph
        return out

    def has(self, char: str) -> bool:
        return ord(char) in self._map

    def glyph(self, char: str) -> Glyph:
        """``KeyError`` for a character the font does not have."""
        if char not in self._glyphs:
            number = self._map[ord(char)]
            contours = tuple(tuple(c) for c in self._contours(number))
            advance = self._read(">H", self._tables[b"hmtx"] + 4 * min(number, self._wide - 1))[0]
            self._glyphs[char] = Glyph(contours, float(advance))
        return self._glyphs[char]

    def _contours(self, number: int) -> list[Contour]:
        loca = self._tables[b"loca"]
        if self._long_offsets:
            start, end = self._read(">LL", loca + 4 * number)
        else:
            start, end = (2 * v for v in self._read(">HH", loca + 2 * number))
        if start == end:  # nothing to draw: a space
            return []
        at = self._tables[b"glyf"] + start
        count = self._read(">h", at)[0]
        return self._simple(at + 10, count) if count >= 0 else self._composite(at + 10)

    def _simple(self, at: int, count: int) -> list[Contour]:
        ends = self._read(f">{count}H", at)
        at += 2 * count
        at += 2 + self._read(">H", at)[0]  # the hints
        flags: list[int] = []
        while len(flags) < ends[-1] + 1:
            flag = self._data[at]
            at += 1
            flags.append(flag)
            if flag & 8:
                flags.extend([flag] * self._data[at])
                at += 1
        axes = []
        for short, same in ((2, 16), (4, 32)):
            value, values = 0, []
            for flag in flags:
                if flag & short:
                    value += self._data[at] if flag & same else -self._data[at]
                    at += 1
                elif not flag & same:
                    value += self._read(">h", at)[0]
                    at += 2
                values.append(float(value))
            axes.append(values)
        points = list(zip(*axes))
        out, first = [], 0
        for last in ends:
            contour = _segments(points[first:last + 1], [bool(f & 1) for f in flags[first:last + 1]])
            if len(contour) > 1:
                out.append(contour)
            first = last + 1
        return out

    def _composite(self, at: int) -> list[Contour]:
        """A letter put together from others, such as "é"."""
        out: list[Contour] = []
        more = True
        while more:
            flags, number = self._read(">HH", at)
            dx, dy = self._read(">hh" if flags & 1 else ">bb", at + 4)
            at += 8 if flags & 1 else 6
            if not flags & 2:
                raise ValueError("this font places its accents in a way that is not supported")
            a, b, c, d = 1.0, 0.0, 0.0, 1.0
            if flags & 8:
                a = d = self._read(">h", at)[0] / 16384.0
                at += 2
            elif flags & 0x40:
                a, d = (v / 16384.0 for v in self._read(">hh", at))
                at += 4
            elif flags & 0x80:
                a, b, c, d = (v / 16384.0 for v in self._read(">hhhh", at))
                at += 8
            for contour in self._contours(number):
                out.append([tuple((a * x + c * y + dx, b * x + d * y + dy) for x, y in seg) for seg in contour])
            more = bool(flags & 0x20)
        return out


def _segments(points: list[Point], on: list[bool]) -> Contour:
    """Lines and curves of one closed outline. Between two control points in a row lies a point that is not written."""
    full: list[tuple[Point, bool]] = []
    for i, (point, is_on) in enumerate(zip(points, on)):
        before, before_on = points[i - 1], on[i - 1]
        if not is_on and not before_on:
            full.append((((before[0] + point[0]) / 2, (before[1] + point[1]) / 2), True))
        full.append((point, is_on))
    first = next(i for i, (_p, is_on) in enumerate(full) if is_on)
    full = full[first:] + full[:first + 1]
    out: Contour = []
    i = 0
    while i < len(full) - 1:
        step = 1 if full[i + 1][1] else 2
        seg = tuple(p for p, _on in full[i:i + step + 1])
        if seg[0] != seg[-1]:
            out.append(seg)
        i += step
    return out


@lru_cache(maxsize=1)
def program_font() -> Font:
    return Font(FONT_FILE.read_bytes())


def clean_text(text: str) -> str:
    """The text as it is drawn: a letter and its separate accent become one character, any white space a plain space, and
    characters nobody can see (pasted text can have them) are left out."""
    words = " ".join(unicodedata.normalize("NFC", text).split())
    return "".join(c for c in words if unicodedata.category(c) not in ("Cc", "Cf"))


def missing_characters(text: str) -> list[str]:
    """The characters of ``text`` the font cannot write, each one once. Writing from right to left is not supported, and
    neither is an accent on a letter that has no ready-made form with it."""
    font, bad = program_font(), []
    for i, c in enumerate(text):
        if unicodedata.category(c).startswith("M"):
            bad.append(text[max(0, i - 1):i + 1])
        elif not font.has(c) or unicodedata.bidirectional(c) in ("R", "AL"):
            bad.append(c)
    return list(dict.fromkeys(bad))
