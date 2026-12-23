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

from cad_core.units import Unit
from sketch_ingest.ocr_dimensions import parse_dimension_text
from sketch_ingest.sketch_reader import READER_SYSTEM_PROMPT, Box, VisionClient, _box_gap, _model_image

MIN_BAR_ASPECT = 5.0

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
class Bar:
    """A long thin rectangle in the ink; ``ticks`` are the places of its cross lines along the length, 0..1."""

    corners: tuple[tuple[float, float], ...]  # top-left, top-right, bottom-right, bottom-left
    ticks: tuple[float, ...]  # first is 0.0, last is 1.0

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
            x0, x1 = max(top[0], bottom[0]), min(top[1], bottom[1])
            if x1 - x0 < 0.8 * max(top[1] - top[0], bottom[1] - bottom[0]):
                continue
            mid = 0.5 * (x0 + x1)
            gap = (bottom[2] * mid + bottom[3]) - (top[2] * mid + top[3])
            if not 0.01 * side <= gap <= (x1 - x0) / MIN_BAR_ASPECT or abs(top[2] - bottom[2]) * (x1 - x0) > 0.5 * gap:
                continue
            walls = _cross_lines(ink, top, bottom, x0 - 0.5 * gap, x1 + 0.5 * gap)
            if len(walls) < 2 or walls[-1] - walls[0] < 0.8 * (x1 - x0):
                continue
            a, b = walls[0], walls[-1]
            corners = (
                (a, top[2] * a + top[3]), (b, top[2] * b + top[3]),
                (b, bottom[2] * b + bottom[3]), (a, bottom[2] * a + bottom[3]),
            )
            found.append((gap, Bar(corners, (0.0, *((w - a) / (b - a) for w in walls[1:-1]), 1.0))))
    found.sort(key=lambda f: f[0])  # the closest pair first: a dimension line below is not the part's edge
    kept: list[Bar] = []
    for _gap, bar in found:
        if not any(_box_gap(bar.box, k.box) == 0 for k in kept):
            kept.append(bar)
    kept.sort(key=lambda b: b.length_px, reverse=True)
    return sorted(kept[:max_bars], key=lambda b: b.box[1])


def _long_lines(ink: np.ndarray, side: int) -> list[tuple[float, float, float, float]]:
    """Nearly horizontal lines as ``(x start, x end, slope, offset)``, top to bottom."""
    bridge, run = max(3, int(0.015 * side)), max(9, int(0.02 * side))
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, bridge), np.uint8))
    level = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, run), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(level, np.ones((3, bridge), np.uint8)))
    lines = []
    for lbl in range(1, count):
        x, y, w, h = (int(v) for v in stats[lbl, :4])
        if w < 0.2 * side:
            continue
        ys, xs = np.nonzero((labels[y : y + h, x : x + w] == lbl) & (level[y : y + h, x : x + w] > 0))
        slope, offset = np.polyfit(xs + x, ys + y, 1)
        off = np.abs(slope * (xs + x) + offset - (ys + y))
        if abs(slope) > 0.15 or np.median(off) > 0.006 * side:
            continue
        lines.append((float(xs.min() + x), float(xs.max() + x), float(slope), float(offset)))
    return sorted(lines, key=lambda ln: ln[2] * 0.5 * (ln[0] + ln[1]) + ln[3])


def _cross_lines(ink: np.ndarray, top: tuple[float, ...], bottom: tuple[float, ...], x0: float, x1: float) -> list[float]:
    """Places of the straight strokes that run from the top line to the bottom line (scribbles do not count)."""
    left, right = max(0, int(x0)), min(ink.shape[1], int(x1) + 1)
    xs = np.arange(left, right, dtype=np.float32)
    height = 48  # the strip between both lines, straightened
    y_top, y_bottom = top[2] * xs + top[3], bottom[2] * xs + bottom[3]
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    map_y = (y_top[None, :] * (1.0 - t) + y_bottom[None, :] * t).astype(np.float32)
    strip = cv2.remap(ink, np.repeat(xs[None, :], height, axis=0), map_y, cv2.INTER_LINEAR, borderValue=0)
    strip = (strip > 90).astype(np.uint8) * 255
    gap = float(np.median(y_bottom - y_top))
    strip = cv2.morphologyEx(strip, cv2.MORPH_CLOSE, np.ones((7, 1), np.uint8))
    straight = cv2.morphologyEx(strip, cv2.MORPH_OPEN, np.ones((2 * height // 3, 1), np.uint8))
    wide = cv2.dilate(straight, np.ones((1, max(3, int(0.12 * gap)) | 1), np.uint8))
    covered = np.count_nonzero(wide[height // 8 : -height // 8], axis=0) / float(height - 2 * (height // 8))
    walls: list[float] = []
    k = 0
    while k < len(covered):
        if covered[k] < 0.75:
            k += 1
            continue
        end = k
        while end + 1 < len(covered) and covered[end + 1] >= 0.75:
            end += 1
        walls.append(left + 0.5 * (k + end))
        k = end + 1
    merged: list[float] = []
    for wall in walls:
        if merged and wall - merged[-1] < 0.2 * gap:
            merged[-1] = 0.5 * (merged[-1] + wall)
        else:
            merged.append(wall)
    return merged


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

    length: BarLabel | None
    sections_mm: list[float]
    provenance: list[str]  # "written" | "computed" (from the other sizes) | "inferred" (from the drawing)
    notes: list[str]
    adds_up: bool


def clean_label_text(text: str) -> str:
    """Plain characters for the size parser: 1½″ -> 1 1/2"."""
    for sign, plain in (("½", "1/2"), ("¼", "1/4"), ("¾", "3/4"), ("⅛", "1/8"), ("⅜", "3/8"), ("⅝", "5/8"), ("⅞", "7/8")):
        text = text.replace(sign, " " + plain)
    text = text.replace("⁄", "/").replace("″", '"').replace("''", '"').replace("’’", '"')
    return re.sub(r"\s+", " ", text).strip()


def read_bar_notes(
    raw_labels: object, default_unit: Unit
) -> tuple[list[tuple[str, float, Unit, tuple[float, float]]], int, list[float]]:
    """``(sizes as (text, value, unit, center 0..1000), count, x of every "half" / "middle" note)``."""
    texts: list[tuple[str, tuple[float, float]]] = []
    for raw in raw_labels if isinstance(raw_labels, list) else []:
        if isinstance(raw, dict) and len(raw.get("bbox_2d") or []) == 4:
            x0, y0, x1, y1 = (float(v) for v in raw["bbox_2d"])
            texts.append((clean_label_text(str(raw.get("handwriting", ""))), (0.5 * (x0 + x1), 0.5 * (y0 + y1))))
    # One inch mark, or a fraction such as 3/4, means the sizes without a unit are inches too
    joined = " | ".join(t for t, _ in texts)
    if not re.search(r"\d\s*(mm|cm)\b", joined, re.IGNORECASE) and re.search(r'\d\s*("|in\b|/\s*\d)', joined):
        default_unit = Unit.INCH
    sizes, count, middles = [], 1, []
    for text, center in texts:
        times = _COUNT_RE.match(text)
        if times:
            count = max(1, int(times.group(1) or times.group(2)))
        elif _MIDDLE_RE.search(text) and not any(ch.isdigit() for ch in text):
            middles.append(center[0])
        else:
            parsed = parse_dimension_text(text, default_unit) if any(ch.isdigit() for ch in text) else None
            if parsed is not None and parsed.value > 0.0:
                sizes.append((text, parsed.value, parsed.unit, center))
    return sizes, count, middles


def solve_chain(ticks: Sequence[float], labels: Sequence[BarLabel], middles: Sequence[float] = ()) -> Chain:
    """Give every section between two cross lines its size, so that all written sizes add up."""
    n = len(ticks) - 1
    drawn = [b - a for a, b in zip(ticks, ticks[1:])]
    if not labels:
        return Chain(None, [], ["inferred"] * n, ["No size is written along the part."], True)
    notes: list[str] = []
    overall = max(labels, key=lambda lb: lb.mm)
    total = overall.mm
    spans = [(i, j) for i in range(n) for j in range(i + 1, n + 1) if (i, j) != (0, n)]

    def fit(mm: float, span: tuple[int, int], at: float) -> float:
        a, b = ticks[span[0]], ticks[span[1]]
        if abs(at - 0.5 * (a + b)) > 0.5 * (b - a) + 0.05:
            return math.inf  # the label is not beside this stretch
        return abs(math.log(mm / (total * (b - a)))) + 2.0 * abs(at - 0.5 * (a + b))

    placed: list[tuple[BarLabel, tuple[int, int]]] = []
    options: list[tuple[float, BarLabel, tuple[int, int]]] = []
    for label in labels:
        if label is overall or abs(label.mm - total) < 1e-6 or not spans:
            continue
        best = min((fit(label.mm, s, label.at), s) for s in spans)
        # The end tick of a dimension line swallows a leading 1 easily: 19 1/4 is then read as 9 1/4
        whole = int(label.value)
        longer = label.value + 10 ** len(str(whole)) if whole else label.value
        mm = label.mm * longer / label.value
        retry = min((fit(mm, s, label.at), s) for s in spans)
        if mm < total and retry[0] < min(0.2, best[0] - 0.2):
            fixed = f"1{label.text}"
            notes.append(f"Read '{label.text}' as {fixed}, because {label.text} does not fit where it is written.")
            label = BarLabel(fixed, mm, label.at, longer, label.unit)
            best = retry
        if best[0] <= 0.6:
            options.append((best[0], label, best[1]))
        else:
            notes.append(f"Also read '{label.text}', which was not used. Check it against the sketch.")
    taken: dict[tuple[int, int], BarLabel] = {}
    for _cost, label, span in sorted(options, key=lambda o: o[0]):
        if span not in taken:
            taken[span] = label
            placed.append((label, span))
        elif abs(taken[span].mm - label.mm) > 1e-6:
            notes.append(f"'{label.text}' and '{taken[span].text}' are written for the same stretch. Check them.")

    rows: list[list[float]] = [[1.0] * n]
    values: list[float] = [total]
    for label, (i, j) in placed:
        rows.append([1.0 if i <= k < j else 0.0 for k in range(n)])
        values.append(label.mm)
    for at in middles:
        k = min(range(n), key=lambda s: abs(0.5 * (ticks[s] + ticks[s + 1]) - at))
        if abs(0.5 * (ticks[k] + ticks[k + 1]) - 0.5) < 0.1:
            rows.append([1.0 if s < k else 0.5 if s == k else 0.0 for s in range(n)])
            values.append(0.5 * total)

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
        notes.append(f"The sizes along the part ({written}) do not add up to {overall.text}. Check them.")
        adds_up = False
        if np.any(solved <= 0.0):
            solved = guess
    provenance = [
        "written" if k in known else "computed" if fixed_by_sizes[k] and adds_up else "inferred" for k in range(n)
    ]
    return Chain(overall, [float(v) for v in solved], provenance, notes, adds_up)


def _consistent(rows: list[list[float]], values: list[float], total: float) -> bool:
    a, v = np.array(rows), np.array(values)
    x, *_ = np.linalg.lstsq(a, v, rcond=None)
    return bool(np.max(np.abs(a @ x - v)) <= 0.004 * total)


def _determined(rows: list[list[float]], n: int) -> list[bool]:
    """Which sections have exactly one possible size, given the equations."""
    a = np.array(rows)
    rank = np.linalg.matrix_rank(a)
    return [bool(np.linalg.matrix_rank(np.vstack([a, np.eye(n)[k]])) == rank) for k in range(n)]


# ---------------------------------------------------------------------------
# One bar
# ---------------------------------------------------------------------------


def _is_scribbled(ink: np.ndarray, bar: Bar, a: float, b: float) -> bool:
    """True when the stretch from ``a`` to ``b`` is scribbled over."""
    tl, tr, br, bl = (np.array(c) for c in bar.corners)
    pad = min(0.2 * (b - a), 0.2 * bar.height_px / bar.length_px)
    a, b = a + pad, b - pad
    top = tl + (tr - tl) * a, tl + (tr - tl) * b
    bottom = bl + (br - bl) * a, bl + (br - bl) * b
    y0, y1 = max(top[0][1], top[1][1]), min(bottom[0][1], bottom[1][1])
    inset = 0.15 * (y1 - y0)
    cell = ink[int(y0 + inset) : int(y1 - inset) + 1, int(top[0][0]) : int(top[1][0]) + 1]
    return cell.size > 0 and float(np.count_nonzero(cell)) / cell.size > 0.03


def read_bar(
    bgr: np.ndarray, binary_ink: np.ndarray, bar: Bar, client: VisionClient, *, default_unit: Unit = Unit.MM
) -> dict[str, object]:
    """Read one bar (its corners in pixels of ``bgr``) into a view for the harness; ``warnings`` are notes for the user.

    A scribbled stretch is a notch, where another board crosses.
    """
    h_px, w_px = bgr.shape[:2]
    said = client.chat_json(
        READER_SYSTEM_PROMPT, BAR_LABELS_PROMPT, images=[_model_image(bgr)], json_schema=BAR_LABELS_JSON_SCHEMA, max_tokens=1600
    )
    sizes, count, middles = read_bar_notes(said.get("labels"), default_unit)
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
    sections: list[dict[str, object]] = []
    at = 0.0
    for k, size in enumerate(chain.sections_mm):
        sections.append(
            {
                "start_mm": at,
                "end_mm": at + size,
                "notched": _is_scribbled(binary_ink, bar, bar.ticks[k], bar.ticks[k + 1]),
                "provenance": chain.provenance[k],
            }
        )
        at += size
    if len(sections) == 1:
        sections = []
    mid_y = sum(c[1] for c in bar.corners) / 4.0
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
