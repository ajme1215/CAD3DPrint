"""Reads long thin parts (rails, boards, bars) with notches along their length.

Such a drawing is a chain of sizes on one line: "3, 13 1/4, 3, 34, 1 1/2" under an overall "54 3/4". The local model
copies the labels and says roughly where they are. The ink gives the exact places of the cross lines, and the chain
has to add up to the whole length, which catches misreads and works out sizes that are not written.

GUI-free: OpenCV, NumPy and the standard library only. The model client is passed in.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from cad_core.units import Length, Unit
from sketch_ingest.ocr_dimensions import parse_dimension_text
from sketch_ingest.sketch_reader import READER_SYSTEM_PROMPT, Box, VisionClient, _box_gap

MIN_BAR_ASPECT = 5.0
STRIP_ROWS = 48  # height of a bar once it is straightened

# Size of the picture for a question about places, in megapixels. Below 1024 picture tokens of 32 x 32 pixels Qwen3-VL
# makes places up (llama.cpp warns about it): a flat strip 1024 pixels wide has only 200 to 400 of them.
LABEL_IMAGE_MP = 1.2
SECOND_LOOK_MP = 2.0  # another size gives another reading of a label that was misread

BAR_LABELS_PROMPT = (
    "This sketch shows one long thin part with handwritten notes around it. "
    "List every handwritten note: sizes such as 12 1/2\", words, and a count such as x3. "
    "handwriting = exactly the characters on the paper, with fractions and inch marks. "
    "Dimension lines with small end ticks are not part of the characters. "
    "Report bbox_2d coordinates in JSON format."
)

BAR_LABELS_JSON_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "maxItems": 24,
            "items": {
                "type": "object",
                "properties": {
                    "bbox_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                    "handwriting": {"type": "string"},
                },
                "required": ["bbox_2d", "handwriting"],
            },
        },
    },
    "required": ["labels"],
}

_COUNT_RE = re.compile(r"^\s*(?:[xX×]\s*(\d{1,3})|(\d{1,3})\s*[xX×])\s*$")
_MIDDLE_RE = re.compile(r"\b(half|halfway|middle|mid|center|centre|centered|centred)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class _Line:
    """A long, nearly horizontal pencil line; drawn by hand, so it follows its own points instead of a straight fit."""

    xs: np.ndarray
    ys: np.ndarray

    @property
    def x0(self) -> float:
        return float(self.xs[0])

    @property
    def x1(self) -> float:
        return float(self.xs[-1])

    @property
    def slope(self) -> float:
        return float(np.polyfit(self.xs, self.ys, 1)[0])

    def y(self, x: float | np.ndarray) -> np.ndarray:
        return np.interp(x, self.xs, self.ys)


@dataclass(frozen=True, slots=True)
class Bar:
    """A long thin rectangle in the ink; ``ticks`` are the places of its cross lines along the length, 0..1."""

    corners: tuple[tuple[float, float], ...]  # top-left, top-right, bottom-right, bottom-left
    ticks: tuple[float, ...]  # first is 0.0, last is 1.0
    scribbled: tuple[bool, ...]  # for every stretch between two ticks

    @property
    def box(self) -> Box:
        xs, ys = [c[0] for c in self.corners], [c[1] for c in self.corners]
        return (round(min(xs)), round(min(ys)), round(max(xs) - min(xs)), round(max(ys) - min(ys)))

    @property
    def length_px(self) -> float:
        a, b, c, d = self.corners
        return 0.5 * (math.dist(a, b) + math.dist(d, c))

    @property
    def height_px(self) -> float:
        a, b, c, d = self.corners
        return 0.5 * (math.dist(a, d) + math.dist(b, c))


def find_bars(binary_ink: np.ndarray, *, max_bars: int = 6) -> list[Bar]:
    """Long thin rectangles, top to bottom: two long lines side by side, joined by a cross line at both ends.

    Works on lines instead of closed areas, because one pen gap in a line of 50 inches would open the area.
    """
    ink = (np.asarray(binary_ink) > 0).astype(np.uint8) * 255
    side = max(ink.shape[:2])
    lines = _long_lines(ink, side)
    found: list[tuple[float, Bar]] = []
    for i, top in enumerate(lines):
        for bottom in lines[i + 1 :]:
            x0, x1 = max(top.x0, bottom.x0), min(top.x1, bottom.x1)
            if x1 - x0 < 0.8 * max(top.x1 - top.x0, bottom.x1 - bottom.x0):
                continue
            gap = float(np.median(bottom.y(np.linspace(x0, x1, 50)) - top.y(np.linspace(x0, x1, 50))))
            if not 0.01 * side <= gap <= (x1 - x0) / MIN_BAR_ASPECT or abs(top.slope - bottom.slope) * (x1 - x0) > 0.5 * gap:
                continue
            left = max(0, int(x0 - 0.5 * gap))
            strip = _straighten(ink, top, bottom, left, x1 + 0.5 * gap)
            walls = _cross_lines(strip, gap)
            if len(walls) < 2 or walls[-1] - walls[0] < 0.8 * (x1 - x0):
                continue
            a, b = walls[0], walls[-1]
            corners = tuple((left + x, float(line.y(left + x))) for x, line in ((a, top), (b, top), (b, bottom), (a, bottom)))
            ticks = (0.0, *((w - a) / (b - a) for w in walls[1:-1]), 1.0)
            scribbled = tuple(_is_scribbled(strip, u, v, gap) for u, v in zip(walls, walls[1:]))
            found.append((gap, Bar(corners, ticks, scribbled)))
    found.sort(key=lambda f: f[0])  # the closest pair first: a dimension line below is not the part's edge
    kept: list[Bar] = []
    for _gap, bar in found:
        if not any(_box_gap(bar.box, k.box) == 0 for k in kept):
            kept.append(bar)
    kept.sort(key=lambda b: b.length_px, reverse=True)
    return sorted(kept[:max_bars], key=lambda b: b.box[1])


def _long_lines(ink: np.ndarray, side: int) -> list[_Line]:
    """Nearly horizontal lines, top to bottom."""
    bridge, run = max(3, int(0.015 * side)), max(9, int(0.02 * side))
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, bridge), np.uint8))
    level = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, run), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(level, np.ones((3, bridge), np.uint8)))
    pieces: list[_Line] = []
    for lbl in range(1, count):
        x, y, w, h = (int(v) for v in stats[lbl, :4])
        if w < 0.05 * side:
            continue
        ys, xs = np.nonzero((labels[y : y + h, x : x + w] == lbl) & (level[y : y + h, x : x + w] > 0))
        slope, offset = np.polyfit(xs, ys, 1)
        if abs(slope) > 0.15 or np.median(np.abs(slope * xs + offset - ys)) > 0.006 * side:
            continue
        places = np.arange(xs.min(), xs.max() + 1, max(2, side // 60))
        knots = [(float(u), float(np.median(ys[np.abs(xs - u) <= side // 60]))) for u in (*places, xs.max())
                 if np.any(np.abs(xs - u) <= side // 60)]
        ux, uy = np.array(knots).T
        pieces.append(_Line(ux + x, uy + y))
    # A gap in the pencil line, or an erased spot, splits a line: put the pieces back together
    pieces.sort(key=lambda ln: ln.x0)
    lines: list[_Line] = []
    for piece in pieces:
        for k, line in enumerate(lines):
            if -0.02 * side < piece.x0 - line.x1 < 0.06 * side and abs(piece.ys[0] - line.ys[-1]) < 0.006 * side:
                keep = piece.xs > line.x1
                if keep.any():
                    lines[k] = _Line(np.append(line.xs, piece.xs[keep]), np.append(line.ys, piece.ys[keep]))
                break
        else:
            lines.append(piece)
    return sorted((ln for ln in lines if ln.x1 - ln.x0 >= 0.2 * side), key=lambda ln: float(np.mean(ln.ys)))


def _straighten(ink: np.ndarray, top: _Line, bottom: _Line, left: int, x1: float) -> np.ndarray:
    """The strip between both lines, made straight and ``STRIP_ROWS`` high; column 0 is ``left`` in the ink."""
    xs = np.arange(left, min(ink.shape[1], int(x1) + 1), dtype=np.float32)
    t = np.linspace(0.0, 1.0, STRIP_ROWS, dtype=np.float32)[:, None]
    map_y = (top.y(xs)[None, :] * (1.0 - t) + bottom.y(xs)[None, :] * t).astype(np.float32)
    strip = cv2.remap(ink, np.repeat(xs[None, :], STRIP_ROWS, axis=0), map_y, cv2.INTER_LINEAR, borderValue=0)
    return (strip > 90).astype(np.uint8) * 255


def _is_scribbled(strip: np.ndarray, a: float, b: float, gap: float) -> bool:
    """True when the stretch from column ``a`` to ``b`` is scribbled over."""
    pad, inset = min(0.2 * (b - a), 0.2 * gap), int(0.15 * STRIP_ROWS)
    cell = strip[inset:-inset, int(a + pad) : int(b - pad) + 1]
    return cell.size > 0 and float(np.count_nonzero(cell)) / cell.size > 0.03


def _cross_lines(strip: np.ndarray, gap: float) -> list[float]:
    """Places of the straight strokes that run from the top line to the bottom line (scribbles do not count)."""
    height = STRIP_ROWS
    strip = cv2.morphologyEx(strip, cv2.MORPH_CLOSE, np.ones((7, 1), np.uint8))
    straight = cv2.morphologyEx(strip, cv2.MORPH_OPEN, np.ones((2 * height // 3, 1), np.uint8))
    wide = cv2.dilate(straight, np.ones((1, max(3, int(0.12 * gap)) | 1), np.uint8))
    covered = np.count_nonzero(wide[height // 8 : -height // 8], axis=0) / float(height - 2 * (height // 8))
    walls: list[float] = []
    k = 0
    while k < len(covered):
        if covered[k] < 0.85:
            k += 1
            continue
        end = k
        while end + 1 < len(covered) and covered[end + 1] >= 0.85:
            end += 1
        walls.append(0.5 * (k + end))
        k = end + 1
    # Two strokes closer than a notch can be are one wall drawn twice, or a wall and a scribble beside it: the stroke
    # that covers more of the height, up to the lines themselves, stays.
    near = cv2.dilate(strip, np.ones((1, 5), np.uint8))

    def strength(x: float) -> float:
        around = strip[:, max(0, int(x) - 2) : int(x) + 3]
        return float(np.count_nonzero(near[:, int(x)])) + 1e-3 * float(np.count_nonzero(around))

    kept: list[float] = []
    for wall in sorted(walls, key=strength, reverse=True):
        if all(abs(wall - other) >= 0.4 * gap for other in kept):
            kept.append(wall)
    return sorted(kept)


# ---------------------------------------------------------------------------
# The chain of sizes
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BarLabel:
    """One written size; ``at`` is its place along the bar, 0..1."""

    text: str
    mm: float
    at: float
    value: float  # as written, in ``unit``
    unit: str = "mm"
    doubtful: bool = False  # a bare "7" between sizes such as 3" and 20 1/2: more likely a scribble than a size
    also_at: float | None = None  # its place along the other arm of a corner top, which has the same sizes


@dataclass(slots=True)
class Chain:
    """Solved sections of a bar, left to right."""

    length: BarLabel | None  # the written overall length
    sections_mm: list[float]
    # "written", "computed" (from the other sizes), "assumed" (as wide as a similar box, or a repaired label)
    # or "inferred" (from the drawing)
    provenance: list[str]
    notes: list[str]
    adds_up: bool
    unit: str = "mm"  # of the written sizes
    unused: int = 0  # labels that fit nowhere
    length_known: bool = True  # written, or the sum of written sizes; otherwise estimated from the drawing
    # A box comes out unlike the sketch: finer than anything written, much wider or narrower than it is drawn, or
    # different from the boxes drawn the same.
    # The sizes add up all the same, but one of them may be misread.
    odd_size: bool = False


def clean_label_text(text: str) -> str:
    """Plain characters for the size parser: 1½″ -> 1 1/2"."""
    for sign, plain in (("½", "1/2"), ("¼", "1/4"), ("¾", "3/4"), ("⅛", "1/8"), ("⅜", "3/8"), ("⅝", "5/8"), ("⅞", "7/8")):
        text = text.replace(sign, " " + plain)
    text = text.replace("⁄", "/").replace("″", '"').replace("''", '"').replace("’’", '"')
    text = re.sub(r"\s+", " ", text).strip(" .,;:-")
    text = re.sub(r"(/\d+)\s?[- ]\s?(?:11|ll|II)$", r'\1"', text)  # 1/4" with the inch mark read as 11
    return re.sub(r"(\d) (?=\d+ \d+/\d+)", r"\1", text)  # "5 4 3/4" is 54 3/4


def read_bar_notes(
    raw_labels: object, default_unit: Unit, *, bar_y: float = 500.0
) -> tuple[list[tuple[str, float, Unit, tuple[float, float]]], int, list[float]]:
    """``(sizes as (text, value, unit, center 0..1000), count, x of every "half" / "middle" note)``.

    A count of another drawing can be in the picture too: the one closest to the bar's height ``bar_y`` counts.
    """
    texts: list[tuple[str, tuple[float, float]]] = []
    for raw in raw_labels if isinstance(raw_labels, list) else []:
        if isinstance(raw, dict) and len(raw.get("bbox_2d") or []) == 4:
            x0, y0, x1, y1 = (float(v) for v in raw["bbox_2d"])
            texts.append((clean_label_text(str(raw.get("handwriting", ""))), (0.5 * (x0 + x1), 0.5 * (y0 + y1))))
    # One inch mark, or a fraction such as 3/4, means the sizes without a unit are inches too
    joined = " | ".join(t for t, _ in texts)
    if not re.search(r"\d\s*(mm|cm)\b", joined, re.IGNORECASE) and re.search(r'\d\s*("|in\b|/\s*\d)', joined):
        default_unit = Unit.INCH
    sizes, counts, middles = [], [], []
    for text, center in texts:
        times = _COUNT_RE.match(text)
        if times:
            counts.append((abs(center[1] - bar_y), max(1, int(times.group(1) or times.group(2)))))
        elif _MIDDLE_RE.search(text) and not any(ch.isdigit() for ch in text):
            middles.append(center[0])
        else:
            parsed = parse_dimension_text(text, default_unit) if any(ch.isdigit() for ch in text) else None
            if parsed is not None and parsed.value > 0.0:
                sizes.append((text, parsed.value, parsed.unit, center))
    return sizes, min(counts)[1] if counts else 1, middles


def solve_chain(
    ticks: Sequence[float],
    labels: Sequence[BarLabel],
    middles: Sequence[float] = (),
    lengths_nearby: Sequence[float] = (),
) -> Chain:
    """Give every section between two cross lines its size, so that all written sizes add up.

    ``lengths_nearby`` are the lengths in mm of the other parts on the sheet. Rails of one frame are often as long as
    each other, which tells two arrangements apart when the length of this one is not written.

    A label can have lost its leading 1. That is only considered when the labels as they are read leave a doubt.
    """
    as_read = _solve_chain(ticks, labels, middles, lengths_nearby, repair=False)
    if not is_doubtful(as_read):
        return as_read
    repaired = _solve_chain(ticks, labels, middles, lengths_nearby, repair=True)
    return repaired if certainty(repaired) > certainty(as_read) else as_read


def _solve_chain(
    ticks: Sequence[float],
    labels: Sequence[BarLabel],
    middles: Sequence[float],
    lengths_nearby: Sequence[float],
    *,
    repair: bool,
) -> Chain:
    n = len(ticks) - 1
    drawn = [b - a for a, b in zip(ticks, ticks[1:])]
    if not labels:
        return Chain(None, [], ["inferred"] * n, ["No size is written along the part."], True, length_known=False)
    notes: list[str] = []
    placed, total = _place_labels(ticks, labels, lengths_nearby, repair=repair)
    overall = next((label for label, span, _old in placed if span == (0, n)), None)
    if overall is not None:
        total = overall.mm
    contradicting: list[str] = []
    used = {id(old) for _label, _span, old in placed}
    for label, _span, old in placed:
        if label is not old:
            notes.append(f"Read '{old.text}' as {label.text}, because {old.text} does not fit where it is written.")
    for label in labels:
        if id(label) not in used:
            notes.append(f"Also read '{label.text}', which was not used. Check it against the sketch.")
            fits = (_fit(ticks, (i, j), label.mm / total, label) for i in range(n) for j in range(i + 1, n + 1))
            if not label.doubtful and min(fits) < 0.4:
                contradicting.append(label.text)

    rows = [[1.0 if i <= k < j else 0.0 for k in range(n)] for _label, (i, j), _old in placed]
    values = [label.mm for label, _span, _old in placed]
    if any(abs(at - 0.5) < 0.2 for at in middles):
        k = min(range(n), key=lambda s: abs(0.5 * (ticks[s] + ticks[s + 1]) - 0.5))
        if abs(0.5 * (ticks[k] + ticks[k + 1]) - 0.5) < 0.1:
            centered = [0.5 if s < k else -0.5 if s > k else 0.0 for s in range(n)]  # as much left of it as right
            if _consistent([*rows, centered], [*values, 0.0], total):
                rows.append(centered)
                values.append(0.0)
            else:
                contradicting.append("the middle note")
    if not rows:
        return Chain(None, [], ["inferred"] * n, [*notes, "No written size fits along the part."], True, length_known=False)

    known = {span[0] for _label, span, _old in placed if span[1] == span[0] + 1}
    repaired = {span[0] for label, span, old in placed if span[1] == span[0] + 1 and label is not old}
    adds_up = not contradicting
    # A box without a size of its own is taken as wide as the others that are drawn about as wide
    equal_rows = []
    for a in range(n):
        for b in range(a + 1, n):
            if not (a in known and b in known) and max(drawn[a], drawn[b]) < 0.15:
                if abs(math.log(drawn[a] / drawn[b])) < 0.35:
                    equal_rows.append([1.0 if s == a else -1.0 if s == b else 0.0 for s in range(n)])
    fixed_by_sizes = _determined(rows, n)
    assumed = [False] * n
    if equal_rows and adds_up and _consistent(rows + equal_rows, values + [0.0] * len(equal_rows), total):
        rows, values = rows + equal_rows, values + [0.0] * len(equal_rows)
        after = _determined(rows, n)
        assumed = [now and not was for was, now in zip(fixed_by_sizes, after)]
        if any(assumed):
            notes.append("Boxes without a written size were taken as wide as the similar ones. Check them against the sketch.")
        fixed_by_sizes = after

    # Stay as close to the drawing as the written sizes allow
    guess = np.array([d * total for d in drawn])
    weight = np.sqrt(np.maximum(guess, 1e-9))
    matrix = np.array(rows) * weight
    step, *_ = np.linalg.lstsq(matrix, np.array(values) - np.array(rows) @ guess, rcond=None)
    solved = guess + weight * step
    if np.any(solved <= 0.0):
        solved, adds_up = guess, False
    if not adds_up:
        odd = ", ".join(contradicting) or "one of them"
        notes.append(f"The sizes along the part do not add up: {odd} does not fit with the others. Check them.")
    provenance = ["inferred"] * n
    for k in range(n):
        if k in known:
            provenance[k] = "assumed" if k in repaired else "written"
        elif adds_up and fixed_by_sizes[k]:
            provenance[k] = "assumed" if assumed[k] else "computed"
    length_known = overall is not None or (adds_up and _is_fixed(rows, [1.0] * n))
    if overall is None and length_known and any(abs(sum(solved) - o) <= 0.004 * o for o in lengths_nearby):
        notes.append("The whole length is not written. The sizes make it as long as another part on this sheet.")
    unused = len(labels) - len(placed)
    odd = [v for v, source in zip(solved, provenance) if source == "assumed" and _finer_than_written(v, labels)]
    if odd:
        notes.append(
            f"A box without a written size comes out as {odd[0] / 25.4:g} inches, finer than any size on the sketch. "
            "One of the sizes may be misread."
        )

    def said(size_mm: float) -> str:
        return f"{size_mm / 25.4:.4g} inches" if labels[0].unit == Unit.INCH.value else f"{size_mm:.4g} mm"

    unlike = _box_unlike_drawn(drawn, solved) if adds_up else None
    uneven = _uneven_box(drawn, solved) if adds_up else None
    if unlike is not None:
        notes.append(f"The sizes add up, but the stretch of {said(solved[unlike])} is drawn much wider or narrower. Check the sizes.")
    if uneven is not None:
        size, others = (said(v) for v in uneven)
        notes.append(f"A box comes out as {size}, but it is drawn like the ones of {others}. Check its size against the sketch.")
    return Chain(
        overall, [float(v) for v in solved], provenance, notes, adds_up, labels[0].unit, unused, length_known,
        bool(odd) or unlike is not None or uneven is not None,
    )  # fmt: skip


def _misfit(share: float, drawn: float) -> float:
    """0 when a size is drawn to scale. Small boxes are drawn roughly: 3 inches of 69 can come out as 2, hence the 0.015."""
    return abs(math.log((share + 0.015) / (drawn + 0.015)))


def _box_unlike_drawn(drawn: Sequence[float], solved: Sequence[float]) -> int | None:
    """The stretch that suits its drawn width worst, if that is a lot (real sketches stay below 0.35)."""
    total = float(sum(solved))
    worst = max(range(len(drawn)), key=lambda k: _misfit(solved[k] / total, drawn[k]))
    return worst if _misfit(solved[worst] / total, drawn[worst]) > 0.5 else None


def _uneven_box(drawn: Sequence[float], solved: Sequence[float]) -> tuple[float, float] | None:
    """``(its size, the usual size)`` of a box that differs from at least two equal ones drawn about as wide."""
    for k, width in enumerate(drawn):
        alike = [solved[j] for j in range(len(drawn)) if j != k and max(width, drawn[j]) < 0.15 and abs(math.log(width / drawn[j])) < 0.35]
        for size in alike:
            if sum(abs(other - size) <= 0.01 * size for other in alike) >= 2 and abs(solved[k] - size) > 0.05 * size:
                return round(float(solved[k]), 3), round(float(size), 3)
    return None


def _finer_than_written(size_mm: float, labels: Sequence[BarLabel]) -> bool:
    """2 7/8 inches on a sketch with nothing finer than quarters."""
    if any(label.unit != Unit.INCH.value for label in labels):
        return False
    for step in (1.0, 0.5, 0.25, 0.125, 0.0625):
        if all(abs(label.value / step - round(label.value / step)) < 1e-6 for label in labels):
            return abs(size_mm / 25.4 / step - round(size_mm / 25.4 / step)) > 0.01
    return False


def _fit(ticks: Sequence[float], span: tuple[int, int], share: float, label: BarLabel) -> float:
    """How badly a size (as a share of the whole length) suits a stretch at the place of ``label``; 0 is perfect."""
    if label.also_at is not None:
        return min(_fit_at(ticks, span, share, label.at), _fit_at(ticks, span, share, label.also_at))
    return _fit_at(ticks, span, share, label.at)


def _fit_at(ticks: Sequence[float], span: tuple[int, int], share: float, at: float) -> float:
    a, b = ticks[span[0]], ticks[span[1]]
    # The model places a label up to a tenth of the picture off, so its value counts for more than its place
    away, off = abs(at - 0.5 * (a + b)), _misfit(share, b - a)
    if away <= 0.5 * (b - a) + 0.12:
        return off + away
    return off + away + 0.2 if away < 0.25 and off < 0.15 else math.inf  # not beside this stretch


def _with_leading_one(label: BarLabel) -> BarLabel:
    """The end tick of a dimension line swallows a leading 1 easily: 19 1/4 is then read as 9 1/4, and 1 1/2 as 1/2."""
    whole = int(label.value)
    if not whole and "/" not in label.text:
        return label
    value = label.value + (10 ** len(str(whole)) if whole else 1)
    text = f"1{label.text}" if whole else f"1 {label.text}"
    return BarLabel(text, label.mm * value / label.value, label.at, value, label.unit, also_at=label.also_at)


def _written_twice(label: BarLabel, labels: Sequence[BarLabel]) -> bool:
    """True when another place says the same: then 3" is a size of its own and not a 13" that lost its 1."""
    return any(abs(other.mm - label.mm) < 0.01 and abs(other.at - label.at) > 0.05 for other in labels)


def _place_labels(
    ticks: Sequence[float], labels: Sequence[BarLabel], lengths_nearby: Sequence[float] = (), *, repair: bool = True
) -> tuple[list[tuple[BarLabel, tuple[int, int], BarLabel]], float]:
    """Put every label beside the stretch it measures, so that all of them agree with each other.

    Returns ``(label, stretch, label as read)`` for the ones that found a place, and the whole length in mm. Tries the
    whole lengths that the labels suggest and keeps the arrangement that suits the drawing best. Sizes that confirm each
    other, such as 3 + 20 1/2 and 23 1/2, count extra.
    """
    n = len(ticks) - 1
    spans = [(i, j) for i in range(n) for j in range(i + 1, n + 1)]
    best: tuple[float, list[tuple[BarLabel, tuple[int, int], BarLabel]], float] = (0.0, [], max(lb.mm for lb in labels))
    for total in _likely_lengths(ticks, spans, labels):
        choices = []
        for label in labels:
            most = 0.2 if label.doubtful else 1.0
            places = []
            for span in spans:
                gain = most - _fit(ticks, span, label.mm / total, label) / 0.6
                if span == (0, n) and gain > 0.0 and any(abs(at - 0.5) < 0.35 for at in (label.at, label.also_at) if at is not None):
                    gain += 0.5  # nearly every sketch states the whole length
                places.append((gain, span, label))
            longer = _with_leading_one(label)
            fits_badly = max(places, key=lambda p: p[0])[0] < 0.5
            if repair and fits_badly and longer.mm < 1.03 * total and not _written_twice(label, labels):
                guesses = [(0.45 - _fit(ticks, span, longer.mm / total, label) / 0.6, span, longer) for span in spans]
                places += [guess for guess in guesses if guess[0] > 0.2]  # a guess has to fit well
            places = sorted((p for p in places if p[0] > 0.0), key=lambda p: -p[0])[:5]
            if places:
                choices.append((label, places))
        choices.sort(key=lambda c: -c[1][0][0])
        ahead = [0.0]  # the most that the labels from here on can still add
        for _label, places in reversed(choices):
            ahead.append(ahead[-1] + places[0][0] + 0.3)
        ahead.reverse()
        steps = 0

        def search(k: int, points: float, at: dict[int, tuple[int, float]], chosen: list) -> None:
            """``at`` maps every tick to its group and its place in it; ticks tied by sizes share a group."""
            nonlocal best, steps
            steps += 1
            (first, start), (last, end) = at[0], at[n]
            agrees = first == last and any(abs(end - start - other) <= 0.004 * other for other in lengths_nearby)
            against = sum(_unlike_drawn(ticks, s, at, total) for s in range(n))  # more sizes never make this less
            if points + 0.3 * agrees - against > best[0] + 1e-9:
                best = (points + 0.3 * agrees - against, list(chosen), total)
            if k == len(choices) or points - against + ahead[k] + 0.3 * bool(lengths_nearby) <= best[0] or steps > 4000:
                return
            old, places = choices[k]
            for gain, (i, j), label in places:
                (group_i, x_i), (group_j, x_j) = at[i], at[j]
                if group_i == group_j:
                    if abs(x_j - x_i - label.mm) > 0.002 * total:
                        continue
                    repeated = any(span == (i, j) for _l, span, _o in chosen)
                    search(k + 1, points + (0.1 * gain if repeated else gain + 0.3), at, [*chosen, (label, (i, j), old)])
                else:
                    shift = x_i + label.mm - x_j
                    moved = {t: (group_i, x + shift) if g == group_j else (g, x) for t, (g, x) in at.items()}
                    places_mm = [x for g, x in (moved[t] for t in range(n + 1)) if g == group_i]
                    if all(b > a for a, b in zip(places_mm, places_mm[1:])):
                        search(k + 1, points + gain, moved, [*chosen, (label, (i, j), old)])
            search(k + 1, points, at, chosen)

        too_long = sum(label.mm > 1.03 * total for label in labels)  # nothing on the part is longer than the part
        search(0, -1.0 * too_long, {t: (t, 0.0) for t in range(n + 1)}, [])
    return best[1], best[2]


def _unlike_drawn(ticks: Sequence[float], k: int, at: dict[int, tuple[int, float]], total: float) -> float:
    """What speaks against an arrangement that leaves a 1/4 inch for a box drawn as wide as the 3 inch ones."""
    (group, start), (other, end) = at[k], at[k + 1]
    if group != other:
        return 0.0  # not settled by the sizes
    return max(0.0, _misfit((end - start) / total, ticks[k + 1] - ticks[k]) - 0.35)


def _likely_lengths(ticks: Sequence[float], spans: Sequence[tuple[int, int]], labels: Sequence[BarLabel]) -> list[float]:
    """Whole lengths in mm that at least one label suggests, the ones that suit most labels first."""
    options = {
        lb.mm / (ticks[j] - ticks[i])
        for lb in labels
        for i, j in spans
        if math.isfinite(_fit(ticks, (i, j), ticks[j] - ticks[i], lb))
    }

    def score(total: float) -> float:
        costs = (min(_fit(ticks, s, lb.mm / total, lb) for s in spans) for lb in labels)
        # Nothing on the part is longer than the part
        return sum(max(0.0, 1.0 - cost / 0.3) for cost in costs) - sum(lb.mm > 1.03 * total for lb in labels)

    likely: list[float] = []
    for option in sorted(options, key=score, reverse=True):
        if all(abs(math.log(option / other)) > 0.03 for other in likely):
            likely.append(option)
        if len(likely) == 6:
            break
    return likely


def _consistent(rows: list[list[float]], values: list[float], total: float) -> bool:
    a, v = np.array(rows), np.array(values)
    x, *_ = np.linalg.lstsq(a, v, rcond=None)
    return bool(np.max(np.abs(a @ x - v)) <= 0.004 * total)


def _is_fixed(rows: list[list[float]], wanted: Sequence[float]) -> bool:
    """True when the equations leave only one possible value for ``wanted`` (weights of the sections)."""
    a = np.array(rows)
    return bool(np.linalg.matrix_rank(np.vstack([a, wanted])) == np.linalg.matrix_rank(a))


def _determined(rows: list[list[float]], n: int) -> list[bool]:
    """Which sections have exactly one possible size, given the equations."""
    return [_is_fixed(rows, list(np.eye(n)[k])) for k in range(n)]


# ---------------------------------------------------------------------------
# One bar
# ---------------------------------------------------------------------------


def _sized_for_places(bgr: np.ndarray, megapixels: float) -> np.ndarray:
    scale = math.sqrt(megapixels * 1e6 / (bgr.shape[0] * bgr.shape[1]))
    size = (max(1, round(bgr.shape[1] * scale)), max(1, round(bgr.shape[0] * scale)))
    return cv2.resize(bgr, size, interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)


def ask_labels(
    bgr: np.ndarray,
    x0: int,
    x1: int,
    client: VisionClient,
    *,
    megapixels: float = LABEL_IMAGE_MP,
    prompt: str = BAR_LABELS_PROMPT,
) -> list[dict[str, object]]:
    """The model's labels for the columns ``x0`` to ``x1``, with their places in the whole picture (0..1000)."""
    said = client.chat_json(
        READER_SYSTEM_PROMPT,
        prompt,
        images=[_sized_for_places(bgr[:, x0:x1], megapixels)],
        json_schema=BAR_LABELS_JSON_SCHEMA,
        max_tokens=1600,
        max_side_px=0,  # it has its size already
    )
    labels: list[dict[str, object]] = []
    width = bgr.shape[1]
    raw_labels = said.get("labels")
    for raw in raw_labels if isinstance(raw_labels, list) else []:
        if isinstance(raw, dict) and len(raw.get("bbox_2d") or []) == 4:
            a, y0, b, y1 = (float(v) for v in raw["bbox_2d"])
            place = [(x0 * 1000.0 + a * (x1 - x0)) / width, y0, (x0 * 1000.0 + b * (x1 - x0)) / width, y1]
            label = {"bbox_2d": place, "handwriting": raw.get("handwriting", "")}
            if not any(_is_repeat(label, other) for other in labels):
                labels.append(label)
    return labels


def _is_repeat(label: dict[str, object], other: dict[str, object]) -> bool:
    """The model sometimes gets stuck and lists the same label in the same place again and again."""
    return label["handwriting"] == other["handwriting"] and all(
        abs(a - b) <= 8.0 for a, b in zip(label["bbox_2d"], other["bbox_2d"])  # type: ignore[call-overload]
    )


def _places_made_up(raw_labels: list[dict[str, object]]) -> bool:
    """True when the model put its labels on a round grid (100, 150, 200 or 100, 120, 180) instead of where they are."""
    boxes = [raw["bbox_2d"] for raw in raw_labels]
    round_ones = max(sum(all(v % step == 0 for v in box) for box in boxes) for step in (20, 50))  # type: ignore[attr-defined]
    return len(boxes) >= 4 and round_ones >= 0.8 * len(boxes)


def _solve_labels(
    raw_labels: list[dict[str, object]],
    bar: Bar,
    h_px: int,
    w_px: int,
    default_unit: Unit,
    lengths_nearby: Sequence[float] = (),
) -> tuple[Chain, int]:
    mid_y = sum(c[1] for c in bar.corners) / 4.0
    sizes, count, middles = read_bar_notes(raw_labels, default_unit, bar_y=1000.0 * mid_y / h_px)
    left, right = bar.corners[0][0], bar.corners[1][0]

    def along(x_norm: float) -> float:
        return (x_norm * w_px / 1000.0 - left) / (right - left)

    labels = [
        BarLabel(text, value * (25.4 if unit == Unit.INCH else 1.0), along(center[0]), value, unit.value)
        for text, value, unit, center in sizes
    ]
    sure = [bool(re.search(r"[\"./a-z]", lb.text, re.IGNORECASE)) for lb in labels]
    if sum(sure) >= 0.5 * len(sure):
        for label, clear in zip(labels, sure):
            label.doubtful = not clear
    texts = [lb.text for lb in labels]
    if any(texts.count(t) > len(bar.ticks) for t in set(texts)):
        return Chain(None, [], [], ["The labels of this part could not be read."], False, length_known=False), count
    return solve_chain(bar.ticks, labels, [along(x) for x in middles], lengths_nearby), count


def certainty(chain: Chain) -> tuple[bool, bool, bool, int, int]:
    """To compare readings of one part: the higher, the more of it is confirmed by its own sizes."""
    solved = bool(chain.sections_mm) and chain.adds_up
    return solved, chain.length_known, not chain.odd_size, -chain.provenance.count("inferred"), -chain.unused


def is_doubtful(chain: Chain) -> bool:
    return not all(certainty(chain)[:3]) or "inferred" in chain.provenance


def _quiet_column(bgr: np.ndarray, bar: Bar, raw_labels: Sequence[dict[str, object]] = ()) -> int:
    """A column near the middle of the bar where no writing is cut, as far as the ink and the labels found so far tell."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((15, 15), np.uint8)) > 14
    x0, length = bar.corners[0][0], bar.corners[1][0] - bar.corners[0][0]
    lo, hi = int(x0 + 0.3 * length), int(x0 + 0.7 * length)
    window = max(5, int(0.02 * length))
    amount = np.convolve(np.count_nonzero(dark, axis=0), np.ones(window), mode="same")[lo:hi]
    for raw in raw_labels:
        a, _y0, b, _y1 = (float(v) * bgr.shape[1] / 1000.0 for v in raw["bbox_2d"])  # type: ignore[attr-defined]
        amount[max(0, int(a) - window - lo) : max(0, int(b) + window - lo)] += bgr.shape[0]
    return lo + int(np.argmin(amount + 0.05 * window * np.abs(np.arange(hi - lo) - 0.5 * (hi - lo)) / max(hi - lo, 1)))


def read_bar(
    bgr: np.ndarray,
    bar: Bar,
    client: VisionClient,
    *,
    default_unit: Unit = Unit.MM,
    lengths_nearby: Sequence[float] = (),
) -> dict[str, object]:
    """Read one bar (its corners in pixels of ``bgr``) into a view for the harness; ``warnings`` are notes for the user.

    A scribbled stretch is a notch, where another board crosses. ``lengths_nearby``: see ``solve_chain``.
    """
    h_px, w_px = bgr.shape[:2]
    raw_labels = ask_labels(bgr, 0, w_px, client)
    chain, count = _solve_labels(raw_labels, bar, h_px, w_px, default_unit, lengths_nearby)
    lost = _places_made_up(raw_labels)
    if lost or is_doubtful(chain):
        # On a crowded bar the model can lose its place and repeat itself. Half the bar at twice the size reads better.
        cut = _quiet_column(bgr, bar, () if lost else raw_labels)
        halves = ask_labels(bgr, 0, cut, client) + ask_labels(bgr, cut, w_px, client)
        again = _solve_labels(halves, bar, h_px, w_px, default_unit, lengths_nearby)
        if (lost and again[0].sections_mm) or certainty(again[0]) > certainty(chain):
            chain, count = again
    if is_doubtful(chain):
        larger = ask_labels(bgr, 0, w_px, client, megapixels=SECOND_LOOK_MP)
        again = _solve_labels(larger, bar, h_px, w_px, default_unit, lengths_nearby)
        if certainty(again[0]) > certainty(chain):
            chain, count = again
    notes = list(chain.notes)
    missing: dict[str, object] = {"value": None, "unit": "mm", "raw_text": "", "confidence": 0.0, "anchor_label": ""}
    width = dict(missing)
    if chain.length is not None:
        width = {**missing, "value": chain.length.value, "unit": chain.length.unit, "raw_text": chain.length.text, "confidence": 0.95}
    elif chain.sections_mm:
        unit = Unit(chain.unit)
        value = round(Length.from_mm(sum(chain.sections_mm)).to(unit), 4)
        width = {**missing, "value": value, "unit": unit.value, "raw_text": f"{value:g} {unit.value}"}
        width.update({"confidence": 0.95, "computed": True} if chain.length_known else {"confidence": 0.5, "estimated": True})
    sections: list[dict[str, object]] = []
    at = 0.0
    for k, size in enumerate(chain.sections_mm):
        sections.append(
            {
                "start_mm": at,
                "end_mm": at + size,
                "notched": bar.scribbled[k],
                "provenance": chain.provenance[k],
            }
        )
        at += size
    if len(sections) == 1:
        sections = []
    widest = max((s for s, dark in zip(chain.sections_mm, bar.scribbled) if dark), default=0.0)
    for k, section in enumerate(sections):
        if not section["notched"] and chain.sections_mm[k] <= 1.1 * widest:
            section["notched"] = True
            notes.append(f"Box {k + 1} from the left is empty, but as small as the scribbled ones: it was taken as a notch too.")
    mid_y = sum(c[1] for c in bar.corners) / 4.0
    left, right = bar.corners[0][0], bar.corners[1][0]
    view: dict[str, object] = {
        "role": "single_2_5d",
        "bbox_norm": [
            1000.0 * left / w_px, 1000.0 * (mid_y - 0.5 * bar.height_px) / h_px,
            1000.0 * right / w_px, 1000.0 * (mid_y + 0.5 * bar.height_px) / h_px,
        ],
        "profile_shape": "rectangle",
        "width": width,
        "height": missing,
        "features": [],
        "sections": sections,
        "sections_add_up": chain.adds_up,
        "quantity": count,
        "implied_symmetry": [],
        "notes": [],
        "warnings": notes,
    }
    return view
