"""Reads flat things made of boards: a frame with openings, a front view of a table, boards side by side.

Such a drawing is a net of lines across and down. The free areas between the lines are exact in the ink: narrow ones are
boards, wide ones are openings. The local model only copies the labels. A label counts as the size of an area when many
labels agree on one drawing scale; whatever has no label is estimated from the drawing and marked so.

GUI-free: OpenCV, NumPy and the standard library only. The model client is passed in.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np

from cad_core.units import Length, Unit
from sketch_ingest.bar_reader import LABEL_IMAGE_MP, SECOND_LOOK_MP, ask_labels, read_bar_notes
from sketch_ingest.sketch_reader import Box, VisionClient

BIG_AREA = 0.08  # an area this large (share of the whole drawing) is a board or an opening of its own, not a rail
SAME_SCALE = 0.17  # how far (as a logarithm) a written size may be off the drawing scale: drawn by hand, about 18 %

PANEL_LABELS_PROMPT = (
    "This pencil sketch shows a part made of boards, with handwritten sizes on it and around it. "
    "List every handwritten size, one entry per place where it is written, even if several say the same. "
    "handwriting = exactly the characters on the paper, with fractions, inch marks and units. "
    "Dimension lines, arrows and small end ticks are not part of the characters. "
    "Report bbox_2d coordinates in JSON format."
)


@dataclass(frozen=True, slots=True)
class Panel:
    """One drawing made of boards, in pixels."""

    box: Box
    areas: tuple[Box, ...]  # every rectangular free area between the lines, in reading order
    openings: tuple[int, ...]  # which of the areas are openings; empty when the drawing is only boards side by side
    boards_across: bool = True  # boards side by side: next to each other (True) or on top of each other
    undrawn: tuple[str, ...] = ()  # sides without a line of their own ("left", "right"): the lines just end there

    @property
    def is_boards(self) -> bool:
        return not self.openings


def _strokes(ink: np.ndarray, side: int) -> list[tuple[int, int, int, int]]:
    """Nearly horizontal pencil lines as ``x0, y0, x1, y1``; letters and arrows are too short."""
    bridge, run = max(3, int(0.008 * side)), max(9, int(0.018 * side))
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, bridge), np.uint8))
    level = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, run), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(level, np.ones((3, bridge), np.uint8)))
    pieces: list[tuple[int, int, int, int]] = []
    for lbl in range(1, count):
        x, y, w, h = (int(v) for v in stats[lbl, :4])
        if w < run:
            continue
        ys, xs = np.nonzero((labels[y : y + h, x : x + w] == lbl) & (level[y : y + h, x : x + w] > 0))
        slope, offset = np.polyfit(xs, ys, 1)
        if abs(slope) <= 0.12:
            a, b = int(xs.min()), int(xs.max())
            pieces.append((x + a, round(y + offset + slope * a), x + b, round(y + offset + slope * b)))
    # Faint pencil comes out in pieces: put those of one line back together
    lines: list[list[tuple[int, int, int, int]]] = []
    for piece in sorted(pieces):
        near = [
            (max(0, piece[0] - line[-1][2]), line)
            for line in lines
            if -0.02 * side < piece[0] - line[-1][2] < 0.06 * side and abs(piece[1] - _level(line, piece[0])) <= 0.005 * side
        ]
        if near:
            min(near, key=lambda n: n[0])[1].append(piece)
        else:
            lines.append([piece])
    found = [(line[0][0], line[0][1], max(p[2] for p in line), max(line, key=lambda p: p[2])[3]) for line in lines]
    return [ln for ln in found if ln[2] - ln[0] >= 0.03 * side]


def _level(line: Sequence[tuple[int, int, int, int]], x: int) -> float:
    """Where a line made of pieces is at ``x``; its own slope only counts once it is long enough to tell."""
    x0, y0, x1, y1 = line[0][0], line[0][1], line[-1][2], line[-1][3]
    return y1 + (y1 - y0) / (x1 - x0) * (x - x1) if x1 - x0 > 200 else y1


def _closing_lines(
    lines: Sequence[tuple[int, int, int, int]], last: bool, along: Sequence[tuple[int, int, int, int]], side: int
) -> list[tuple[int, int, int, int]]:
    """Edges without a line of their own (the floor under a table, a frame drawn up to the edge of the paper).

    That is where at least four lines of one drawing end side by side and no line runs on. ``lines`` go in direction p, as
    ``p0, q0, p1, q1``, and it is about their ``last`` or their first ends; ``along`` go in direction q, ``q0, p0, q1, p1``.
    """
    ends = [line[2:] if last else line[:2] for line in lines]
    groups: list[list[tuple[int, int]]] = []
    for end in sorted(ends):
        if groups and end[0] - groups[-1][-1][0] <= 0.008 * side:
            groups[-1].append(end)
        else:
            groups.append([end])
    found: list[tuple[int, int, int, int]] = []
    for group in groups:
        # Lines of two drawings beside each other can end at one level: something must join them further on
        runs: list[list[tuple[int, int]]] = []
        for end in sorted(group, key=lambda e: e[1]):
            if runs and any(q0 <= runs[-1][-1][1] + 0.01 * side and q1 >= end[1] - 0.01 * side for q0, _p0, q1, _p1 in along):
                runs[-1].append(end)
            else:
                runs.append([end])
        for run in runs:
            ps, qs = np.array(run, dtype=float).T
            if len(run) < 4 or np.ptp(qs) < 0.1 * side:
                continue
            slope, offset = np.polyfit(qs, ps, 1)
            if abs(slope) > 0.12 or np.max(np.abs(slope * qs + offset - ps)) > 0.01 * side:
                continue
            q0, q1 = int(qs.min()), int(qs.max())
            middle = slope * 0.5 * (q0 + q1) + offset
            past = 0.02 * side
            if any(a < middle - past and b > middle + past and q0 < 0.5 * (c + d) < q1 for a, c, b, d in lines):
                continue
            there = sum(
                max(0, min(q1, d) - max(q0, c)) for c, p0, d, p1 in along if abs(0.5 * (p0 + p1) - middle) < 0.02 * side
            )
            if there < 0.8 * (q1 - q0):
                found.append((q0, round(slope * q0 + offset), q1, round(slope * q1 + offset)))
    return found


def _net(ink: np.ndarray) -> tuple[np.ndarray, dict[str, list[tuple[int, int, int, int]]]]:
    """The lines across and down, made a little longer so that they meet at the corners; and the sides added to them."""
    side = max(ink.shape[:2])
    reach = 0.014 * side
    net = np.zeros_like(ink)
    across, down = _strokes(ink, side), _strokes(np.ascontiguousarray(ink.T), side)
    added = {
        "left": _closing_lines(across, False, down, side),
        "right": _closing_lines(across, True, down, side),
    }
    floor = _closing_lines(down, True, across, side)
    down, across = [*down, *added["left"], *added["right"]], [*across, *floor]
    for turned, lines in ((False, across), (True, down)):
        for x0, y0, x1, y1 in lines:
            slope = (y1 - y0) / max(x1 - x0, 1)
            a, b = (round(x0 - reach), round(y0 - reach * slope)), (round(x1 + reach), round(y1 + reach * slope))
            cv2.line(net, a[::-1] if turned else a, b[::-1] if turned else b, 255, 3)
    # A drawing that runs to the edge of the photo is closed by that edge
    net[[0, -1], :] = net[:, [0, -1]] = 255
    return net, added


def find_panels(binary_ink: np.ndarray, *, max_panels: int = 4) -> list[Panel]:
    """The drawings made of boards, in reading order; empty when the sheet shows something else."""
    ink = (np.asarray(binary_ink) > 0).astype(np.uint8) * 255
    height, width = ink.shape[:2]
    side = max(height, width)
    net, added = _net(ink)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(255 - net, connectivity=4)
    outside = {int(labels[y, x]) for y in (1, height - 2) for x in (1, width - 2)}
    areas: list[tuple[Box, bool]] = []
    for lbl in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[lbl])
        if lbl not in outside and min(w, h) >= 0.008 * side and max(w, h) >= 0.03 * side:
            areas.append(((x, y, w, h), _is_rectangle(labels[y : y + h, x : x + w] == lbl, area)))
    panels: list[Panel] = []
    for group in _groups([box for box, _full in areas], gap=round(0.01 * side)):
        panel = _as_panel([areas[i] for i in group], side)
        if panel is not None:
            x, _y, w, _h = panel.box
            at = {"left": x, "right": x + w}
            undrawn = tuple(
                k for k, lines in added.items() if any(abs(0.5 * (ln[1] + ln[3]) - at[k]) < 0.02 * side for ln in lines)
            )
            panels.append(replace(panel, undrawn=undrawn))
    panels.sort(key=lambda p: p.box[2] * p.box[3], reverse=True)
    return sorted(panels[:max_panels], key=lambda p: (p.box[1], p.box[0]))


def _is_rectangle(mask: np.ndarray, area: int) -> bool:
    """Also for one that is a little tilted, which does not fill its upright box."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    _middle, (w, h), angle = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    return area >= 0.8 * (w + 1.0) * (h + 1.0) and min(angle % 90.0, 90.0 - angle % 90.0) <= 8.0


def _groups(boxes: Sequence[Box], gap: int) -> list[list[int]]:
    """Which areas share a line."""
    left = set(range(len(boxes)))
    groups: list[list[int]] = []
    while left:
        group = [left.pop()]
        for i in group:
            near = {k for k in left if _side_by_side(boxes[i], boxes[k], gap)}
            left -= near
            group.extend(near)
        groups.append(sorted(group))
    return groups


def _side_by_side(a: Box, b: Box, gap: int) -> bool:
    over_x = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    over_y = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(over_x, over_y) > 0 and min(over_x, over_y) >= -gap


def _as_panel(areas: Sequence[tuple[Box, bool]], side: int) -> Panel | None:
    x0, y0 = min(b[0] for b, _ in areas), min(b[1] for b, _ in areas)
    x1, y1 = max(b[0] + b[2] for b, _ in areas), max(b[1] + b[3] for b, _ in areas)
    whole = (x1 - x0) * (y1 - y0)
    boxes = sorted((b for b, full in areas if full), key=lambda b: (b[1] // max(1, side // 30), b[0]))
    big = [b for b in boxes if b[2] * b[3] >= BIG_AREA * whole]
    if len(big) < 3 or min(x1 - x0, y1 - y0) < 0.1 * side:
        return None
    outline = (x0, y0, x1 - x0, y1 - y0)
    for across in (True, False):
        k = 3 if across else 2  # the size the boards have in common
        if sum(b[k] >= 0.9 * outline[k] for b in big) == len(big) == len(boxes):
            return Panel(outline, tuple(sorted(boxes, key=lambda b: b[0 if across else 1])), (), across)
    narrow = [min(b[2:]) for b in boxes if b[2] * b[3] < BIG_AREA * whole] or [0.03 * side]
    openings = tuple(
        i
        for i, b in enumerate(boxes)
        if min(b[2:]) >= 1.3 * float(np.median(narrow))
        and b[2] * b[3] >= 0.6 * BIG_AREA * whole
        and min(b[0] - x0, x1 - b[0] - b[2], b[1] - y0) > 0.008 * side  # an opening has a board on every side but the floor
    )
    return Panel(outline, tuple(boxes), openings) if len(openings) >= 2 else None


def is_drawn_at_an_angle(binary_ink: np.ndarray) -> bool:
    """True for a drawing in 3D (seen from a corner): most of its long lines run neither across nor down."""
    ink = (np.asarray(binary_ink) > 0).astype(np.uint8) * 255
    side = max(ink.shape[:2])
    cv2.setRNGSeed(1)
    found = cv2.HoughLinesP(ink, 1, math.pi / 360, 50, minLineLength=int(0.08 * side), maxLineGap=int(0.008 * side))
    if found is None or len(found) < 12:
        return False
    x0, y0, x1, y1 = found.reshape(-1, 4).astype(float).T
    length, angle = np.hypot(x1 - x0, y1 - y0), np.degrees(np.arctan2(y1 - y0, x1 - x0)) % 90.0
    return float(length[np.minimum(angle, 90.0 - angle) > 8.0].sum() / length.sum()) > 0.5


# ---------------------------------------------------------------------------
# Sizes
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Size:
    """One written size; ``x`` and ``y`` are the middle of the label in pixels."""

    text: str
    mm: float
    unit: Unit
    x: float
    y: float


def _read_sizes(
    bgr: np.ndarray, ink: np.ndarray, client: VisionClient, default_unit: Unit
) -> tuple[list[_Size], list[_Size]]:
    """The written sizes, and those that are uncertain.

    On a sheet without any size the model still names one now and then. So a size only counts when two looks at the sheet,
    in different picture sizes, find it in the same place, and something is written there.
    """
    writing = _without_lines(ink)
    first, second = (
        _one_look(ask_labels(bgr, 0, bgr.shape[1], client, prompt=PANEL_LABELS_PROMPT, megapixels=mp), writing, default_unit)
        for mp in (LABEL_IMAGE_MP, SECOND_LOOK_MP)
    )
    near = 0.035 * max(ink.shape[:2])
    sure: list[_Size] = []
    unsure: list[_Size] = []
    for size in first:
        same = [o for o in second if abs(o.mm - size.mm) <= 0.002 * size.mm and math.dist((o.x, o.y), (size.x, size.y)) <= near]
        if same:
            other = min(same, key=lambda o: math.dist((o.x, o.y), (size.x, size.y)))
            second.remove(other)
            sure.append(replace(size, x=0.5 * (size.x + other.x), y=0.5 * (size.y + other.y)))
        else:
            unsure.append(size)
    return sure, [*unsure, *second]


def _one_look(raw_labels: list[dict[str, object]], writing: np.ndarray, default_unit: Unit) -> list[_Size]:
    h, w = writing.shape[:2]
    raw_labels = [r for r in _without_echoes(raw_labels) if "=" not in str(r["handwriting"]) and _is_written(r, writing)]
    notes, _count, _middles = read_bar_notes(raw_labels, default_unit)
    return [
        _Size(text, value * (25.4 if unit == Unit.INCH else 1.0), unit, x * w / 1000.0, y * h / 1000.0)
        for text, value, unit, (x, y) in notes
    ]


def _without_lines(ink: np.ndarray) -> np.ndarray:
    """What is left of the pencil without the long lines: writing, arrows and ticks."""
    ink = (np.asarray(ink) > 0).astype(np.uint8) * 255
    side = max(ink.shape[:2])
    lines = np.zeros_like(ink)
    for turned in (False, True):
        for x0, y0, x1, y1 in _strokes(np.ascontiguousarray(ink.T) if turned else ink, side):
            a, b = (x0, y0), (x1, y1)
            cv2.line(lines, a[::-1] if turned else a, b[::-1] if turned else b, 255, max(5, round(0.01 * side)))
    return cv2.bitwise_and(ink, cv2.bitwise_not(lines))


def _without_echoes(raw_labels: list[dict[str, object]]) -> list[dict[str, object]]:
    """Drop a row of four or more equal labels at equal distances: the model got stuck and repeats itself.

    One of them can be real, but nothing tells which.
    """
    stuck: set[int] = set()
    for text in {str(r["handwriting"]) for r in raw_labels}:
        same = [i for i, r in enumerate(raw_labels) if str(r["handwriting"]) == text]
        middles = [np.array(raw_labels[i]["bbox_2d"], dtype=float).reshape(2, 2).mean(axis=0) for i in same]
        steps = [b - a for a, b in zip(middles, middles[1:])]
        for k in range(len(steps) - 2):
            if all(float(np.abs(steps[k] - other).max()) <= 3.0 for other in steps[k + 1 : k + 3]):
                stuck.update(same[k : k + 4])
    return [r for i, r in enumerate(raw_labels) if i not in stuck]


def _is_written(raw: dict[str, object], writing: np.ndarray) -> bool:
    """False for a label on empty paper or on a drawn line, or in a box far too long for its few characters."""
    h, w = writing.shape[:2]
    x0, y0, x1, y1 = (float(v) / 1000.0 for v in raw["bbox_2d"])  # type: ignore[attr-defined]
    long, short = max((x1 - x0) * w, (y1 - y0) * h), min((x1 - x0) * w, (y1 - y0) * h)
    if short <= 0.0 or long > 1.5 * (len(str(raw["handwriting"])) + 1) * short:
        return False
    near = 0.5 * short  # the model's places are only roughly right
    there = writing[max(0, int(y0 * h - near)) : int(y1 * h + near) + 1, max(0, int(x0 * w - near)) : int(x1 * w + near) + 1]
    return int(np.count_nonzero(there)) >= 0.01 * max(h, w)  # about one short stroke


_Span = tuple[int, int, int]  # axis (0 = across, 1 = down), first and last pixel


def _spans(panel: Panel, size: _Size) -> list[_Span]:
    """What a label can measure: the area it is written in, or the whole drawing when it stands outside."""
    x, y, w, h = panel.box
    inside = [a for a in panel.areas if a[0] <= size.x <= a[0] + a[2] and a[1] <= size.y <= a[1] + a[3]]
    margin = 0.02 * max(w, h)
    if not (x + margin <= size.x <= x + w - margin and y + margin <= size.y <= y + h - margin) and not inside:
        x_in, y_in = x + margin <= size.x <= x + w - margin, y + margin <= size.y <= y + h - margin
        beside = x_in, y_in  # above or below: across; left or right: down
        spans = [(0, x, x + w)] if beside[0] else [(1, y, y + h)] if beside[1] else [(0, x, x + w), (1, y, y + h)]
        # Boards side by side also have their widths written along the edge
        k = 0 if panel.boards_across else 1
        if panel.is_boards and beside[k]:
            at = (size.x, size.y)[k]
            spans += [(k, a[k], a[k] + a[k + 2]) for a in panel.areas if a[k] <= at <= a[k] + a[k + 2]]
        return spans
    return [span for a in inside for span in ((0, a[0], a[0] + a[2]), (1, a[1], a[1] + a[3]))]


def _off(size: _Size, span: _Span, scale: float) -> float:
    return abs(math.log((span[2] - span[1]) / (size.mm * scale)))


def _fit_scale(panels: Sequence[Panel], sizes: Sequence[Sequence[_Size]]) -> tuple[float | None, int]:
    """Pixels per mm that most labels agree on, and how many labels that are; None when no two of them agree."""
    options = [[_spans(panel, s) for s in mine] for panel, mine in zip(panels, sizes)]
    pairs = [(s, spans) for mine, theirs in zip(sizes, options) for s, spans in zip(mine, theirs) if spans]
    best: tuple[int, float, float] | None = None
    for size, spans in pairs:
        for span in spans:
            scale = (span[2] - span[1]) / size.mm
            off = [min(_off(s, sp, scale) for sp in theirs) for s, theirs in pairs]
            good = [v for v in off if v <= SAME_SCALE]
            score = (len(good), -sum(good) / len(good), scale)
            if best is None or score > best:
                best = score
    if best is None or best[0] < 2:
        return None, 0
    # All labels that agree together, instead of the one that was tried: long sizes are drawn the most exactly
    close = [(s, min(spans, key=lambda sp: _off(s, sp, best[2]))) for s, spans in pairs]
    close = [(s, sp) for s, sp in close if _off(s, sp, best[2]) <= SAME_SCALE]
    return sum(sp[2] - sp[1] for _s, sp in close) / sum(s.mm for s, _sp in close), best[0]


def _place(
    panel: Panel, sizes: Sequence[_Size], scale: float | None, *, slack: float = 0.0
) -> tuple[dict[_Span, _Size], list[_Size]]:
    """Which label measures what, and the labels that fit nowhere. Two different sizes for one thing: neither counts.

    ``slack`` in pixels is about one line drawn twice: a narrow board can be that much off.
    """
    placed: dict[_Span, _Size] = {}
    unused: list[_Size] = []
    clash: set[_Span] = set()
    for size in sizes:
        fits = []
        for span in _spans(panel, size) if scale else []:
            off = _off(size, span, scale)
            if off > SAME_SCALE and abs(span[2] - span[1] - size.mm * scale) <= slack:
                off = SAME_SCALE  # allowed, but any better fit goes first
            fits.append((off, span))
        off, span = min(fits, default=(math.inf, (0, 0, 0)))
        if off > SAME_SCALE:
            unused.append(size)
        elif span not in placed:
            placed[span] = size
        elif abs(placed[span].mm - size.mm) > 0.002 * size.mm:
            clash.add(span)
            unused.append(size)
    for span in clash:
        unused.append(placed.pop(span))
    return placed, unused


def _solve_axis(
    axis: int, panel: Panel, placed: dict[_Span, _Size], scale: float, merge: float
) -> tuple[dict[int, float], bool]:
    """Every line position in mm along one axis, as drawn but with all written sizes exact; False when they disagree."""
    x0, x1 = panel.box[axis], panel.box[axis] + panel.box[axis + 2]
    edges = sorted({x0, x1, *(e for a in panel.areas for e in (a[axis], a[axis] + a[axis + 2]))})
    ends = {e for span in placed if span[0] == axis for e in span[1:]}
    ticks: list[list[int]] = []
    for edge in edges:
        # both sides of one line, or lines that were meant to be in line; but a written size stays between two lines
        if ticks and edge - ticks[-1][0] <= merge and not (edge in ends and ends & set(ticks[-1]) and _spanned(ticks[-1], edge, placed, axis)):
            ticks[-1].append(edge)
        else:
            ticks.append([edge])
    where = {edge: i for i, tick in enumerate(ticks) for edge in tick}
    middle = [float(np.mean(tick)) for tick in ticks]
    n = len(ticks)
    rows, values = [], []
    for i in range(n - 1):
        drawn = (middle[i + 1] - middle[i]) / scale
        row = np.zeros(n)
        row[i], row[i + 1] = -1.0, 1.0
        weight = 1.0 / math.sqrt(max(drawn, 1e-6))
        rows.append(row * weight)
        values.append(drawn * weight)
    written = [(where[a], where[b], s.mm) for (k, a, b), s in placed.items() if k == axis]
    for a, b, mm in written:
        row = np.zeros(n)
        row[a], row[b] = -1e4, 1e4
        rows.append(row)
        values.append(mm * 1e4)
    first = np.zeros(n)
    first[0] = 1e4
    at = np.linalg.lstsq(np.array([*rows, first]), np.array([*values, 0.0]), rcond=None)[0]
    agree = bool(np.all(np.diff(at) > 0.0)) and all(abs(at[b] - at[a] - mm) <= 0.005 * mm for a, b, mm in written)
    if not agree:
        at = (np.array(middle) - middle[0]) / scale
    return {edge: float(at[i]) for edge, i in where.items()}, agree


def _spanned(tick: Sequence[int], edge: int, placed: dict[_Span, _Size], axis: int) -> bool:
    return any(k == axis and a in tick and b == edge for k, a, b in placed)


# ---------------------------------------------------------------------------
# Views for the harness
# ---------------------------------------------------------------------------


def read_panels(
    bgr: np.ndarray,
    binary_ink: np.ndarray,
    panels: Sequence[Panel],
    client: VisionClient,
    *,
    default_unit: Unit = Unit.MM,
) -> list[dict[str, object]]:
    """One view for every drawing (for every board, when it shows boards side by side)."""
    sure, unsure = _read_sizes(bgr, binary_ink, client, default_unit)
    sizes, others = _by_panel(panels, sure), _by_panel(panels, unsure)
    scale, _count = _fit_scale(panels, sizes)
    views: list[dict[str, object]] = []
    for panel, mine, rest in zip(panels, sizes, others):
        own, agreed = _fit_scale([panel], [mine])
        views += _panel_views(
            panel, mine, rest, own if agreed >= 3 else scale, bgr.shape[1], bgr.shape[0], default_unit
        )
    return views


def _by_panel(panels: Sequence[Panel], sizes: Sequence[_Size]) -> list[list[_Size]]:
    """Each label belongs to the drawing it is closest to."""
    mine: list[list[_Size]] = [[] for _ in panels]
    for size in sizes:
        gaps = [
            math.hypot(max(x - size.x, 0.0, size.x - x - w), max(y - size.y, 0.0, size.y - y - h))
            for x, y, w, h in (p.box for p in panels)
        ]
        mine[int(np.argmin(gaps))].append(size)
    return mine


def _panel_views(
    panel: Panel, sizes: Sequence[_Size], unsure: Sequence[_Size], scale: float | None, w_px: int, h_px: int, default_unit: Unit
) -> list[dict[str, object]]:
    side = max(w_px, h_px)
    placed, unused = _place(panel, sizes, scale, slack=0.007 * side)
    unit = max((s.unit for s in sizes), key=[s.unit for s in sizes].count, default=default_unit)
    notes: list[str] = []
    if scale is None:
        scale = panel.box[2] / 100.0  # nothing to go by: drawn 100 mm wide, and marked as not written
        notes.append("No size on this drawing could be used. It is shown 100 mm wide until you type its real width and height.")
    solved = [_solve_axis(axis, panel, placed, scale, 0.008 * side) for axis in (0, 1)]
    agree = all(ok for _at, ok in solved)
    if not agree:
        notes.append("The written sizes do not add up. Check them against the sketch.")
    at = [positions for positions, _ok in solved]
    for size in unused:
        notes.append(f"Also read '{size.text}', which was not used. Check it against the sketch.")
    known = {round(size.mm, 3) for size in sizes}
    perhaps = list(dict.fromkeys(size.text for size in unsure if round(size.mm, 3) not in known))
    if perhaps:
        texts = ", ".join(f"'{text}'" for text in perhaps)
        notes.append(f"Perhaps {texts} is written here too. It was not read clearly, so it was not used.")
    if panel.undrawn:
        notes.append(f"No line is drawn at the {' and '.join(panel.undrawn)} edge. It was taken where the other lines end.")

    def measured(axis: int, a: int, b: int) -> dict[str, object]:
        written = placed.get((axis, a, b))
        mm = at[axis][b] - at[axis][a]
        if written is not None and agree:
            mm = written.mm
        value = round(Length.from_mm(mm).to(unit), 4)
        size: dict[str, object] = {
            "value": value, "unit": unit.value, "raw_text": f"{value:g} {unit.value}", "confidence": 0.5, "anchor_label": "",
            "check": not agree,
        }  # fmt: skip
        if written is not None and agree:
            size.update(raw_text=written.text, confidence=0.95)
        elif agree and _follows(axis, a, b, at[axis], placed):
            size.update(confidence=0.95, computed=True)
        else:
            size["estimated"] = True
        return size

    x, y, w, h = panel.box
    if panel.is_boards:
        return _board_views(panel, measured, notes, w_px, h_px)
    view = _view((x, y, w, h), w_px, h_px, measured(0, x, x + w), measured(1, y, y + h), notes)
    whole = at[0][x + w], at[1][y + h]

    def place(axis: int, edge: int) -> float:
        """A line in the numbers of the view box (0..1000 of the picture), at its solved place."""
        start, length = ((x, w), (y, h))[axis]
        return 1000.0 * (start + length * at[axis][edge] / whole[axis]) / (w_px, h_px)[axis]

    outline = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    features, inner, notches = [], [], []
    for n, i in enumerate(panel.openings, start=1):
        ax, ay, aw, ah = panel.areas[i]
        a, b, c, d = place(0, ax), place(1, ay), place(0, ax + aw), place(1, ay + ah)
        name = f"opening {n}"
        inner += [(name, "width", measured(0, ax, ax + aw)), (name, "height", measured(1, ay, ay + ah))]
        if at[1][ay + ah] >= whole[1] - 1e-6:
            notches.append((a, b, c))
        else:
            features.append(
                {
                    "id": f"opening_{n}", "kind": "rect_cutout", "center_norm": [0.5 * (a + c), 0.5 * (b + d)],
                    "width": measured(0, ax, ax + aw), "height": measured(1, ay, ay + ah), "through": True, "group_id": "",
                }
            )  # fmt: skip
    if notches:
        left, top, right, bottom = view["bbox_norm"]  # type: ignore[misc]
        outline = [(left, bottom), (left, top), (right, top), (right, bottom)]
        for a, b, c in sorted(notches, reverse=True):
            outline += [(c, bottom), (c, b), (a, b), (a, bottom)]
        view["profile_shape"] = "polygon"
        view["outline_points_norm"] = [list(p) for p in outline]
        notes.append("Openings without a line at the bottom were left open there.")
    # The boards themselves, as far as their sizes are written
    for (axis, a, b), size in placed.items():
        if agree and (axis, a, b) not in ((0, x, x + w), (1, y, y + h)) and not any(
            (axis, a, b) == (k, area[k], area[k] + area[k + 2]) for area in (panel.areas[i] for i in panel.openings) for k in (0, 1)
        ):
            inner.append(("board", "width" if axis == 0 else "height", measured(axis, a, b)))
    view["features"] = features
    view["inner_sizes"] = [{"target": f"{name}, {what}", "size": size} for name, what, size in inner]
    return [view]


def _follows(axis: int, a: int, b: int, at: dict[int, float], placed: dict[_Span, _Size]) -> bool:
    """True when written sizes that touch each other run exactly from ``a`` to ``b``."""
    steps = [(at[p], at[q]) for k, p, q in placed if k == axis]
    reached, grown = {round(at[a], 6)}, True
    while grown:
        more = {round(v, 6) for p, q in steps for u, v in ((p, q), (q, p)) if round(u, 6) in reached} - reached
        reached |= more
        grown = bool(more)
    return round(at[b], 6) in reached


def _board_views(panel: Panel, measured, notes: list[str], w_px: int, h_px: int) -> list[dict[str, object]]:
    """A cut list: every board lies on its side, with its length as the width of the view. Equal boards count once."""
    k = 0 if panel.boards_across else 1  # the boards are next to each other in this direction
    x, y, w, h = panel.box
    ends = ((x, x + w), (y, y + h))[1 - k]
    length = measured(1 - k, *ends)
    views: list[dict[str, object]] = []
    for area in panel.areas:
        width = measured(k, area[k], area[k] + area[k + 2])
        same = next((v for v in views if v["height"]["value"] == width["value"] and not width.get("estimated")), None)  # type: ignore[index]
        if same is not None:
            same["quantity"] += 1  # type: ignore[operator]
            continue
        view = _view(area, w_px, h_px, dict(length), width, notes)
        across = max(area[k + 2], 1)
        view["drawn_aspect"] = area[3 - k] / across
        views.append(view)
    return views


def _view(
    box: Box, w_px: int, h_px: int, width: dict[str, object], height: dict[str, object], notes: list[str]
) -> dict[str, object]:
    x, y, w, h = box
    return {
        "role": "single_2_5d",
        "bbox_norm": [1000.0 * x / w_px, 1000.0 * y / h_px, 1000.0 * (x + w) / w_px, 1000.0 * (y + h) / h_px],
        "profile_shape": "rectangle",
        "width": width,
        "height": height,
        "features": [],
        "quantity": 1,
        "implied_symmetry": [],
        "notes": [],
        "warnings": notes,
    }


SEEN_AT_AN_ANGLE = "It is drawn at an angle (3D), not straight from the front."


def read_drawing_at_an_angle(
    bgr: np.ndarray, binary_ink: np.ndarray, client: VisionClient, *, default_unit: Unit = Unit.MM
) -> dict[str, object]:
    """A drawing in 3D: its sizes are listed, but none is used, because nothing says for certain what it measures."""
    h, w = bgr.shape[:2]
    texts = [size.text for size in _read_sizes(bgr, binary_ink, client, default_unit)[0]]
    ys, xs = np.nonzero(binary_ink)
    x0, x1, y0, y1 = (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())) if len(xs) else (0, w, 0, h)
    nothing: dict[str, object] = {"value": None, "unit": "mm", "raw_text": "", "confidence": 0.0, "anchor_label": ""}
    notes = ["This drawing is seen at an angle (3D), so its shape could not be read. Draw it straight from the front."]
    if texts:
        notes.append("Sizes read on it, none of them used: " + ", ".join(texts) + ".")
    view = _view((x0, y0, x1 - x0, y1 - y0), w, h, nothing, dict(nothing), notes)
    view["not_understood"] = SEEN_AT_AN_ANGLE
    return view
