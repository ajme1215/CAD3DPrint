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
from sketch_ingest.sketch_reader import READER_SYSTEM_PROMPT, Box, VisionClient, _box_gap, _model_image

MIN_BAR_ASPECT = 5.0
STRIP_ROWS = 48  # height of a bar once it is straightened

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
            "maxItems": 32,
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
    order = sorted(walls, key=lambda x: -(np.count_nonzero(near[:, int(x)]) + 1e-3 * np.count_nonzero(strip[:, max(0, int(x) - 2) : int(x) + 3])))
    kept: list[float] = []
    for wall in order:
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


@dataclass(slots=True)
class Chain:
    """Solved sections of a bar, left to right."""

    length: BarLabel | None  # the written overall length
    sections_mm: list[float]
    provenance: list[str]  # "written" | "computed" (from the other sizes) | "inferred" (from the drawing)
    notes: list[str]
    adds_up: bool
    length_known: bool = True  # written, or the sum of written sizes; otherwise estimated from the drawing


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


def solve_chain(ticks: Sequence[float], labels: Sequence[BarLabel], middles: Sequence[float] = ()) -> Chain:
    """Give every section between two cross lines its size, so that all written sizes add up."""
    n = len(ticks) - 1
    drawn = [b - a for a, b in zip(ticks, ticks[1:])]
    if not labels:
        return Chain(None, [], ["inferred"] * n, ["No size is written along the part."], True)
    notes: list[str] = []
    spans = [(i, j) for i in range(n) for j in range(i + 1, n + 1)]
    total, overall = _length_from_labels(ticks, spans, labels)
    inner = [s for s in spans if s != (0, n)]

    def fit(mm: float, span: tuple[int, int], at: float) -> float:
        return _fit(ticks, span, mm / total, at)

    placed: list[tuple[BarLabel, tuple[int, int]]] = []
    options: list[tuple[float, BarLabel, tuple[int, int]]] = []
    left_over: list[BarLabel] = []
    for label in labels:
        if (overall is not None and abs(label.mm - total) < 1e-6) or not inner:
            continue
        best = min((fit(label.mm, s, label.at), s) for s in inner)
        longer = _with_leading_one(label)
        retry = min((fit(longer.mm, s, label.at), s) for s in inner)
        if longer.mm < total and retry[0] < min(0.25, best[0] - 0.2):
            notes.append(f"Read '{label.text}' as {longer.text}, because {label.text} does not fit where it is written.")
            label, best = longer, retry
        if best[0] <= 0.6:
            options.append((best[0], label, best[1]))
        else:
            left_over.append(label)
    taken: dict[tuple[int, int], BarLabel] = {}
    for _cost, label, span in sorted(options, key=lambda o: o[0]):
        if span not in taken:
            taken[span] = label
            placed.append((label, span))
        elif abs(taken[span].mm - label.mm) > 1e-6:
            notes.append(f"'{label.text}' and '{taken[span].text}' are written for the same stretch. Check them.")
    for label in left_over:
        # Its place was read badly, but its value may still suit a free stretch nearby
        free = [
            (abs(label.at - 0.5 * (ticks[i] + ticks[j])), (i, j))
            for i, j in inner
            if (i, j) not in taken and abs(math.log(label.mm / (total * (ticks[j] - ticks[i])))) < 0.15
        ]
        if free and min(free)[0] < 0.25:
            taken[min(free)[1]] = label
            placed.append((label, min(free)[1]))
        else:
            notes.append(f"Also read '{label.text}', which was not used. Check it against the sketch.")

    rows: list[list[float]] = []
    values: list[float] = []
    if overall is not None:
        rows.append([1.0] * n)
        values.append(total)
    for label, (i, j) in placed:
        rows.append([1.0 if i <= k < j else 0.0 for k in range(n)])
        values.append(label.mm)
    if any(abs(at - 0.5) < 0.2 for at in middles):
        k = min(range(n), key=lambda s: abs(0.5 * (ticks[s] + ticks[s + 1]) - 0.5))
        if abs(0.5 * (ticks[k] + ticks[k + 1]) - 0.5) < 0.1:
            rows.append([0.5 if s < k else -0.5 if s > k else 0.0 for s in range(n)])  # as much left of it as right
            values.append(0.0)
    if not rows:
        return Chain(None, [], ["inferred"] * n, [*notes, "No written size fits along the part."], True)

    known = {s[0] for _, s in placed if s[1] == s[0] + 1}
    adds_up = _consistent(rows, values, total)
    # Notches of about the same drawn size without a size of their own are taken as equal
    equal_rows = []
    for a in range(n):
        for b in range(a + 1, n):
            if a not in known and b not in known and max(drawn[a], drawn[b]) < 0.15:
                if abs(math.log(drawn[a] / drawn[b])) < 0.35:
                    equal_rows.append([1.0 if s == a else -1.0 if s == b else 0.0 for s in range(n)])
    fixed_by_sizes = _determined(rows, n)
    if equal_rows and adds_up and _consistent(rows + equal_rows, values + [0.0] * len(equal_rows), total):
        before = _determined(rows, n)
        rows, values = rows + equal_rows, values + [0.0] * len(equal_rows)
        after = _determined(rows, n)
        if any(now and not was for was, now in zip(before, after)):
            notes.append("Notches without a written size were taken as equal, which makes the sizes add up.")
        fixed_by_sizes = after

    # Stay as close to the drawing as the written sizes allow
    guess = np.array([d * total for d in drawn])
    weight = np.sqrt(np.maximum(guess, 1e-9))
    matrix = np.array(rows) * weight
    step, *_ = np.linalg.lstsq(matrix, np.array(values) - np.array(rows) @ guess, rcond=None)
    solved = guess + weight * step
    if not adds_up or np.any(solved <= 0.0):
        written = ", ".join(lb.text for lb, _ in placed)
        notes.append(f"The sizes along the part ({written}) do not add up{f' to {overall.text}' if overall else ''}. Check them.")
        adds_up = False
        if np.any(solved <= 0.0):
            solved = guess
    provenance = [
        "written" if k in known else "computed" if fixed_by_sizes[k] and adds_up else "inferred" for k in range(n)
    ]
    length_known = overall is not None or (adds_up and _is_fixed(rows, [1.0] * n))
    return Chain(overall, [float(v) for v in solved], provenance, notes, adds_up, length_known)


def _fit(ticks: Sequence[float], span: tuple[int, int], share: float, at: float) -> float:
    """How badly a size (as a share of the whole length) written at ``at`` suits a stretch; 0 is perfect."""
    a, b = ticks[span[0]], ticks[span[1]]
    # The model places a label up to a tenth of the picture off, so its value counts for more than its place
    if abs(at - 0.5 * (a + b)) > 0.5 * (b - a) + 0.12:
        return math.inf  # the label is not beside this stretch
    return abs(math.log(share / (b - a))) + abs(at - 0.5 * (a + b))


def _with_leading_one(label: BarLabel) -> BarLabel:
    """The end tick of a dimension line swallows a leading 1 easily: 19 1/4 is then read as 9 1/4."""
    whole = int(label.value)
    value = label.value + 10 ** len(str(whole)) if whole else label.value
    return BarLabel(f"1{label.text}" if whole else label.text, label.mm * value / label.value, label.at, value, label.unit)


def _length_from_labels(
    ticks: Sequence[float], spans: Sequence[tuple[int, int]], labels: Sequence[BarLabel]
) -> tuple[float, BarLabel | None]:
    """The whole length in mm at which the most labels suit the drawing, and the label that states it, if any."""

    longest = max(labels, key=lambda lb: lb.mm)

    def score(total: float) -> float:
        points = 0.5 if total == longest.mm and abs(longest.at - 0.5) < 0.35 else 0.0
        for lb in labels:
            cost = min(_fit(ticks, s, lb.mm / total, lb.at) for s in spans)
            if _with_leading_one(lb).mm < total:
                cost = min(cost, 0.05 + min(_fit(ticks, s, _with_leading_one(lb).mm / total, lb.at) for s in spans))
            points += max(0.0, 1.0 - cost / 0.25)
        return points

    options = [longest.mm]
    options += [lb.mm / (ticks[j] - ticks[i]) for lb in labels for i, j in spans if math.isfinite(_fit(ticks, (i, j), 1.0, lb.at))]
    total = max(options, key=lambda t: round(score(t), 3))
    stated = [lb for lb in labels if abs(math.log(lb.mm / total)) < 0.08 and abs(lb.at - 0.5) < 0.35]
    if stated:
        overall = min(stated, key=lambda lb: abs(math.log(lb.mm / total)))
        return overall.mm, overall
    return total, None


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


def read_bar(
    bgr: np.ndarray, bar: Bar, client: VisionClient, *, default_unit: Unit = Unit.MM
) -> dict[str, object]:
    """Read one bar (its corners in pixels of ``bgr``) into a view for the harness; ``warnings`` are notes for the user.

    A scribbled stretch is a notch, where another board crosses.
    """
    h_px, w_px = bgr.shape[:2]
    said = client.chat_json(
        READER_SYSTEM_PROMPT, BAR_LABELS_PROMPT, images=[_model_image(bgr)], json_schema=BAR_LABELS_JSON_SCHEMA, max_tokens=1600
    )
    mid_y = sum(c[1] for c in bar.corners) / 4.0
    sizes, count, middles = read_bar_notes(said.get("labels"), default_unit, bar_y=1000.0 * mid_y / h_px)
    left, right = bar.corners[0][0], bar.corners[1][0]

    def along(x_norm: float) -> float:
        return (x_norm * w_px / 1000.0 - left) / (right - left)

    labels = [
        BarLabel(text, value * (25.4 if unit == Unit.INCH else 1.0), along(center[0]), value, unit.value)
        for text, value, unit, center in sizes
    ]
    chain = solve_chain(bar.ticks, labels, [along(x) for x in middles])
    notes = list(chain.notes)
    missing: dict[str, object] = {"value": None, "unit": "mm", "raw_text": "", "confidence": 0.0, "anchor_label": ""}
    width = dict(missing)
    if chain.length is not None:
        width = {**missing, "value": chain.length.value, "unit": chain.length.unit, "raw_text": chain.length.text, "confidence": 0.95}
    elif chain.sections_mm:
        unit = Unit(labels[0].unit)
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
