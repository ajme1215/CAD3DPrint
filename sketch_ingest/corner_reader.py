"""Reads a top that wraps a corner: boards side by side in two arms, mitered where the arms meet (a corner desk).

Seen from above, the edges of the boards are L-shaped lines inside each other. Every long line across meets one long line
down in a corner, and the corners lie on the miter. That tells the edges apart from the dimension lines beside them, and it
turns both arms into a chain of sizes ("5, 10, 5" and then the inner length) that has to add up, as on a rail.

GUI-free: OpenCV, NumPy and the standard library only. The model client is passed in.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from cad_core.units import Length, Unit
from sketch_ingest.bar_reader import (
    SECOND_LOOK_MP,
    BarLabel,
    Chain,
    _Line,
    _long_lines,
    ask_labels,
    certainty,
    is_doubtful,
    read_bar_notes,
    solve_chain,
)
from sketch_ingest.sketch_reader import VisionClient

CORNER_TOLERANCE = 0.02  # how far the ends of two lines that meet may be apart, as a share of the longer picture side
SAME_ARMS = 0.12  # arms drawn this close in length (as a logarithm) are first tried as equally long

CORNER_LABELS_PROMPT = (
    "This pencil sketch shows one part seen from above, with handwritten sizes around it and inside it. "
    "List every handwritten size, one entry per place where it is written, even if several say the same. "
    "handwriting = exactly the characters on the paper, with fractions and inch marks. "
    "Dimension lines, arrows and small end ticks are not part of the characters. "
    "Report bbox_2d coordinates in JSON format."
)


@dataclass(frozen=True, slots=True)
class CornerTop:
    """The board edges of a corner top. Positions are pixels in the picture mirrored so that the corner is top left."""

    size: tuple[int, int]  # width and height of the picture
    mirrored: tuple[bool, bool]  # left-right, top-bottom
    corners: tuple[tuple[float, float], ...]  # where the edges turn, from the outside to the inside
    ends: tuple[float, float]  # x where the arm across ends, y where the arm down ends
    mitered: bool  # the slanted joint is drawn

    @property
    def boards(self) -> int:
        return len(self.corners) - 1

    def ticks(self, axis: int) -> tuple[float, ...]:
        """The board edges and the far end along one arm (0 = across, 1 = down), 0..1 of its outer length."""
        start = self.corners[0][axis]
        return (*((corner[axis] - start) / (self.ends[axis] - start) for corner in self.corners), 1.0)

    def arm_px(self, axis: int) -> float:
        return self.ends[axis] - self.corners[0][axis]

    def place(self, x: float, y: float) -> tuple[float, float]:
        """Where a point of the picture lies along both arms, in the numbers of ``ticks``."""
        if self.mirrored[0]:
            x = self.size[0] - 1 - x
        if self.mirrored[1]:
            y = self.size[1] - 1 - y
        return ((x - self.corners[0][0]) / self.arm_px(0), (y - self.corners[0][1]) / self.arm_px(1))

    def board_box(self, board: int, axis: int) -> tuple[float, float, float, float]:
        """``x0, y0, x1, y1`` of one board in the picture as it is; board 0 is the outer one."""
        (x0, y0), (x1, y1) = self.corners[board], self.corners[board + 1]
        if axis == 0:
            x1 = self.ends[0]
        else:
            y1 = self.ends[1]
        if self.mirrored[0]:
            x0, x1 = self.size[0] - 1 - x1, self.size[0] - 1 - x0
        if self.mirrored[1]:
            y0, y1 = self.size[1] - 1 - y1, self.size[1] - 1 - y0
        return (x0, y0, x1, y1)

    @property
    def box(self) -> tuple[int, int, int, int]:
        """``x, y, w, h`` in the picture as it is."""
        x, y = self.corners[0]
        w, h = self.arm_px(0), self.arm_px(1)
        if self.mirrored[0]:
            x = self.size[0] - 1 - x - w
        if self.mirrored[1]:
            y = self.size[1] - 1 - y - h
        return (round(x), round(y), round(w), round(h))


def find_corner_top(binary_ink: np.ndarray) -> CornerTop | None:
    """The largest set of L-shaped lines inside each other; None when the sheet shows something else.

    Needs three of them, which is two boards side by side: two L-shaped lines are the outline of any bracket.
    """
    ink = (np.asarray(binary_ink) > 0).astype(np.uint8) * 255
    height, width = ink.shape[:2]
    side = max(ink.shape[:2])
    across = _long_lines(ink, side)
    down = _long_lines(np.ascontiguousarray(ink.T), side)  # x and y are swapped in these
    best: CornerTop | None = None
    for flip_x in (False, True):
        for flip_y in (False, True):
            top = _nested_corners(
                [_mirror(line, width if flip_x else 0, height if flip_y else 0) for line in across],
                [_mirror(line, height if flip_y else 0, width if flip_x else 0) for line in down],
                side,
            )
            if top is None or (best is not None and len(top[0]) <= len(best.corners)):
                continue
            seen = ink[:: -1 if flip_y else 1, :: -1 if flip_x else 1]
            best = CornerTop((width, height), (flip_x, flip_y), top[0], top[1], _miter_is_drawn(seen, top[0], side))
    return best


def _mirror(line: _Line, along: int, over: int) -> _Line:
    """Mirror a line in a picture of size ``along`` in its own direction and ``over`` across it; 0 leaves it as it is."""
    xs, ys = line.xs, line.ys
    if over:
        ys = over - 1 - ys
    return _Line(along - 1 - xs[::-1], ys[::-1]) if along else _Line(xs, ys)


def _nested_corners(
    across: Sequence[_Line], down: Sequence[_Line], side: int
) -> tuple[tuple[tuple[float, float], ...], tuple[float, float]] | None:
    """Corners at the top left, outside first, and where both arms end."""
    meets = sorted(
        (math.hypot(a.x0 - d.ys[0], a.ys[0] - d.x0), i, k) for i, a in enumerate(across) for k, d in enumerate(down)
    )
    pairs: dict[int, int] = {}
    for apart, i, k in meets:
        if apart <= CORNER_TOLERANCE * side and i not in pairs and k not in pairs.values():
            pairs[i] = k
    # Where the lines themselves are: a pencil line often starts a little before or after the corner
    found = sorted((float(down[k].ys[0]), float(across[i].ys[0]), i, k) for i, k in pairs.items())
    chains: list[list[tuple[float, float, int, int]]] = []
    for here in found:
        longest = max((c for c in chains if _is_inside(c[-1], here, side)), key=len, default=[])
        chains.append([*longest, here])
    chain = max(chains, key=len, default=[])
    if len(chain) < 3:
        return None
    ends_x, ends_y = [across[i].x1 for _x, _y, i, _k in chain], [down[k].x1 for _x, _y, _i, k in chain]
    depth = max(chain[-1][0] - chain[0][0], chain[-1][1] - chain[0][1])
    ends = (float(np.median(ends_x)), float(np.median(ends_y)))
    if max(np.ptp(ends_x), np.ptp(ends_y)) > 0.7 * depth:
        return None  # the lines turn again at the other end: a frame, not a corner top
    if min(ends[0] - chain[-1][0], ends[1] - chain[-1][1]) < 0.5 * depth:
        return None
    return tuple((x, y) for x, y, _i, _k in chain), ends


def _is_inside(outer: tuple[float, float, int, int], inner: tuple[float, float, int, int], side: int) -> bool:
    """The next corner lies inside the last one, at about 45 degrees: a board is as wide in one arm as in the other."""
    dx, dy = inner[0] - outer[0], inner[1] - outer[1]
    return min(dx, dy) >= 0.01 * side and 0.5 <= dx / dy <= 2.0


def _miter_is_drawn(ink: np.ndarray, corners: Sequence[tuple[float, float]], side: int) -> bool:
    """True when there is pencil most of the way between the corners, not only at the corners themselves."""
    reach = max(2, round(0.006 * side))
    near = cv2.dilate(np.ascontiguousarray(ink), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8))
    hits: list[bool] = []
    for (x0, y0), (x1, y1) in zip(corners, corners[1:]):
        for t in np.linspace(0.25, 0.75, 9):
            hits.append(bool(near[round(y0 + t * (y1 - y0)), round(x0 + t * (x1 - x0))]))
    return float(np.mean(hits)) >= 0.7


# ---------------------------------------------------------------------------
# Sizes and boards
# ---------------------------------------------------------------------------


def read_corner_top(
    bgr: np.ndarray,
    binary_ink: np.ndarray,
    top: CornerTop,
    client: VisionClient,
    *,
    default_unit: Unit = Unit.MM,
) -> list[dict[str, object]]:
    """The cut list of a corner top, outer boards first, as views for the harness; empty when no size could be read.

    Every board has one square end and one end at 45 degrees. A board of one arm fits the other one when it is turned
    over, so arms of the same length need every board twice.
    """
    chains = _solve_arms(ask_labels(bgr, 0, bgr.shape[1], client, prompt=CORNER_LABELS_PROMPT), binary_ink, top, default_unit)
    if any(is_doubtful(chain) for chain, _labels in chains):
        raw_labels = ask_labels(bgr, 0, bgr.shape[1], client, prompt=CORNER_LABELS_PROMPT, megapixels=SECOND_LOOK_MP)
        again = _solve_arms(raw_labels, binary_ink, top, default_unit)
        if min(certainty(chain) for chain, _labels in again) > min(certainty(chain) for chain, _labels in chains):
            chains = again
    if not any(chain.sections_mm for chain, _labels in chains):
        return []

    notes = [note for chain, _labels in chains for note in chain.notes]
    if len(chains) == 1:
        notes.append("Both arms are the same, so every board is needed twice: turned over, it fits the other arm.")
    else:
        chains = _fill_in_missing_arm(chains, top, notes)
        widths = [chain.sections_mm[:-1] for chain, _labels in chains]
        if any(abs(a - b) > 0.02 * a for a, b in zip(*widths)):
            notes.append("The boards come out with a different width in each arm. At a miter they must be the same: check them.")
    if not top.mitered:
        notes.append("No slanted joint is drawn at the corner. The boards were taken as mitered there: check their lengths.")

    views: list[dict[str, object]] = []
    for board in range(top.boards):
        for axis, (chain, labels) in enumerate(chains):
            x0, y0, x1, y1 = top.board_box(board, axis)
            long_edge, short_edge = sum(chain.sections_mm[board:]), sum(chain.sections_mm[board + 1 :])
            views.append(
                {
                    "role": "single_2_5d",
                    "bbox_norm": [1000.0 * v / size for v, size in zip((x0, y0, x1, y1), (*top.size, *top.size))],
                    "drawn_aspect": top.arm_px(axis) / max(x1 - x0 if axis else y1 - y0, 1.0),
                    "profile_shape": "mitered_board",
                    "width": _measured(long_edge, chain, labels, chain.provenance[board:]),
                    "height": _measured(chain.sections_mm[board], chain, labels, chain.provenance[board : board + 1]),
                    "short_edge": _measured(short_edge, chain, labels, chain.provenance[board + 1 :]),
                    "features": [],
                    "quantity": 2 if len(chains) == 1 else 1,
                    "implied_symmetry": [],
                    "notes": [],
                    "warnings": list(dict.fromkeys(notes)),
                }
            )
    return views


def _solve_arms(
    raw_labels: Sequence[dict[str, object]], binary_ink: np.ndarray, top: CornerTop, default_unit: Unit
) -> list[tuple[Chain, list[BarLabel]]]:
    """One solved chain with its labels when both arms are the same, otherwise one for each arm (across, down)."""
    raw_labels = [raw for raw in raw_labels if _is_written_there(raw, binary_ink) and "=" not in str(raw["handwriting"])]
    sizes, _count, _middles = read_bar_notes(list(raw_labels), default_unit)
    labels: list[BarLabel] = []
    beside: list[int] = []  # the arm each label is written at
    inner = top.corners[-1]
    for text, value, unit, (x, y) in sizes:
        across, down = top.place(x * top.size[0] / 1000.0, y * top.size[1] / 1000.0)
        # A width is measured across the boards: beside the end of one arm it lies along the other
        label = BarLabel(text, value * (25.4 if unit == Unit.INCH else 1.0), across, value, unit.value, also_at=down)
        label.doubtful = len(text.strip()) == 1  # a bare "7" without an inch mark is more likely a scribble
        labels.append(label)
        past = (across * top.arm_px(0) - (inner[0] - top.corners[0][0]), down * top.arm_px(1) - (inner[1] - top.corners[0][1]))
        beside.append(0 if past[0] >= past[1] else 1)

    same: list[tuple[Chain, list[BarLabel]]] = []
    if abs(math.log(top.arm_px(0) / top.arm_px(1))) <= SAME_ARMS:
        ticks = [0.5 * (a + b) for a, b in zip(top.ticks(0), top.ticks(1))]
        same = [(solve_chain(ticks, labels), labels)]
        if not is_doubtful(same[0][0]):
            return same
    each = [[lb for lb, arm in zip(labels, beside) if arm == axis] for axis in (0, 1)]
    apart = [(solve_chain(top.ticks(axis), mine), mine) for axis, mine in enumerate(each)]
    return same if same and not _really_differ(apart[0][0], apart[1][0]) else apart


def _really_differ(across: Chain, down: Chain) -> bool:
    """Arms drawn about as long as each other are different only if their sizes say so clearly.

    One misread label also makes a difference, but then the boards do not have the same widths in both arms.
    """
    if is_doubtful(across) or is_doubtful(down):
        return False
    widths_agree = all(abs(a - b) <= 0.005 * a for a, b in zip(across.sections_mm[:-1], down.sections_mm[:-1]))
    lengths = sum(across.sections_mm), sum(down.sections_mm)
    return widths_agree and abs(lengths[0] - lengths[1]) > 0.01 * max(lengths)


def _is_written_there(raw: dict[str, object], binary_ink: np.ndarray) -> bool:
    """False for a label on empty paper: the model sometimes gets stuck and lists a size again and again down the page."""
    h, w = binary_ink.shape[:2]
    x0, y0, x1, y1 = (float(v) / 1000.0 for v in raw["bbox_2d"])  # type: ignore[attr-defined]
    there = binary_ink[max(0, int(y0 * h)) : int(y1 * h) + 1, max(0, int(x0 * w)) : int(x1 * w) + 1]
    return int(np.count_nonzero(there)) >= 0.01 * max(h, w)  # about one short stroke


def _fill_in_missing_arm(
    chains: Sequence[tuple[Chain, list[BarLabel]]], top: CornerTop, notes: list[str]
) -> list[tuple[Chain, list[BarLabel]]]:
    """An arm without any size gets the widths of the other one, and its length from the drawing."""
    filled = list(chains)
    for axis in (0, 1):
        (chain, _labels), (other, other_labels) = chains[axis], chains[1 - axis]
        if chain.sections_mm:
            continue
        widths = other.sections_mm[:-1]
        length = sum(other.sections_mm) * top.arm_px(axis) / top.arm_px(1 - axis)
        sections = [*widths, max(length - sum(widths), 0.1 * length)]
        guess = Chain(None, sections, [*other.provenance[:-1], "inferred"], [], other.adds_up, other.unit, length_known=False)
        filled[axis] = (guess, other_labels)
        notes.append("One arm has no sizes of its own. Its length was estimated from the drawing: check it.")
    return filled


def _measured(size_mm: float, chain: Chain, labels: Sequence[BarLabel], sources: Sequence[str]) -> dict[str, object]:
    """A size of a board as a measurement for the harness."""
    unit = Unit(chain.unit)
    value = round(Length.from_mm(size_mm).to(unit), 4)
    size: dict[str, object] = {
        "value": value, "unit": unit.value, "raw_text": f"{value:g} {unit.value}", "confidence": 0.95, "anchor_label": "",
        "check": not chain.adds_up,
    }  # fmt: skip
    written = next((label for label in labels if abs(label.mm - size_mm) <= 0.002 * size_mm), None)
    if written is not None:
        size["raw_text"] = written.text
    elif "inferred" in sources or not chain.length_known and len(sources) > 1:
        size.update(confidence=0.5, estimated=True)
    else:
        size.update(confidence=0.7 if "assumed" in sources else 0.95, computed=True)
    return size
