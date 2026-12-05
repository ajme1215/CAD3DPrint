"""Deterministic, GUI-free editing helpers for the Sketch Import review dialog.

Everything here is pure geometry and bookkeeping on ``IngestResult`` data, so it is unit tested without Qt:

* ``PxMmMapper``: image-pixel (scene, Y-down) <-> sketch millimeter (Y-up) mapping, identical to the
  vectorizer's ``to_cad_mm`` and the review dialog's scene transform.
* Draw-on-canvas shape builders (line, rectangle, circle, 3-point arc, slot) that emit the same
  ``VectorLine`` / ``VectorCircle`` / ``VectorArc`` primitives the vectorizer produces.
* Draw-tool snapping (endpoint snap within the pick tolerance, Shift H/V ortho constraint) and the live
  rubber-band preview polylines.
* Primitive deletion, Shapes-conversion grouping, and a capped deep-copy snapshot undo/redo history.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from sketch_ingest.contracts import (
    DimensionBinding,
    DimensionCallout,
    IngestResult,
    VectorArc,
    VectorCircle,
    VectorLine,
    VectorSpline,
)
from sketch_ingest.vectorizer import _circumcircle_3pts, _next_primitive_id, convert_selected_primitives

PointPx = tuple[float, float]
PointMm = tuple[float, float]
Primitive = VectorLine | VectorCircle | VectorArc | VectorSpline

# Click roles per draw tool, in click order:
#   "point"   - a geometric point: snaps to existing endpoints and may be Shift-constrained to H/V
#   "radius"  - circle rim point: only its distance from the center matters
#   "through" - 3-point arc pass-through point: sets the bulge between the start and end points
#   "width"   - slot side point: twice its distance from the center axis is the slot width
DRAW_TOOL_STEPS: dict[str, tuple[str, ...]] = {
    "line": ("point", "point"),
    "rectangle": ("point", "point"),
    "circle": ("point", "radius"),
    "arc": ("point", "point", "through"),
    "slot": ("point", "point", "width"),
}
DRAW_TOOLS: tuple[str, ...] = tuple(DRAW_TOOL_STEPS)

# Shift = H/V applies to the second defining point of a line, an arc chord, or a slot axis.
# (A rectangle is axis-aligned by construction; H/V on its opposite corner would make it degenerate.)
_HV_STEPS: frozenset[tuple[str, int]] = frozenset({("line", 1), ("arc", 1), ("slot", 1)})

# Shapes smaller than this in image pixels are rejected as accidental double-clicks.
MIN_DRAW_SIZE_PX: float = 2.0

UNDO_LIMIT: int = 100


def draw_points_required(kind: str) -> int:
    """Number of canvas clicks that complete a shape of the given draw tool."""
    return len(DRAW_TOOL_STEPS[kind.lower()])


def step_snaps_to_endpoints(kind: str, step: int) -> bool:
    """True when click number ``step`` (0-based) of ``kind`` snaps to existing endpoints."""
    roles = DRAW_TOOL_STEPS[kind.lower()]
    return 0 <= step < len(roles) and roles[step] == "point"


def step_allows_hv(kind: str, step: int) -> bool:
    """True when Shift constrains click number ``step`` (0-based) of ``kind`` to H/V from the previous click."""
    return (kind.lower(), step) in _HV_STEPS


@dataclass(frozen=True, slots=True)
class PxMmMapper:
    """Image pixel (x right, y down) <-> sketch millimeter (x right, y up) mapping."""

    mm_per_px: float
    image_height_px: float

    @classmethod
    def from_result(cls, result: IngestResult) -> PxMmMapper:
        return cls(mm_per_px=max(float(result.mm_per_px), 1e-6), image_height_px=float(result.image_height_px))

    def to_mm(self, pt_px: Sequence[float]) -> PointMm:
        return (float(pt_px[0]) * self.mm_per_px, (self.image_height_px - float(pt_px[1])) * self.mm_per_px)

    def to_px(self, pt_mm: Sequence[float]) -> PointPx:
        return (float(pt_mm[0]) / self.mm_per_px, self.image_height_px - float(pt_mm[1]) / self.mm_per_px)

    def length_to_mm(self, length_px: float) -> float:
        return float(length_px) * self.mm_per_px


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))


def _point_to_line_distance(p: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    """Perpendicular distance from p to the infinite line through a and b."""
    dx, dy = float(b[0]) - float(a[0]), float(b[1]) - float(a[1])
    length = math.hypot(dx, dy)
    if length <= 1e-12:
        return _dist(p, a)
    return abs(dx * (float(p[1]) - float(a[1])) - dy * (float(p[0]) - float(a[0]))) / length


def _passes_through_ccw(center: Sequence[float], start: Sequence[float], through: Sequence[float], end: Sequence[float]) -> bool:
    """True when the arc start -> end that contains ``through`` runs counter-clockwise (math-positive)."""
    cx, cy = float(center[0]), float(center[1])
    a0 = math.atan2(float(start[1]) - cy, float(start[0]) - cx)
    am = math.atan2(float(through[1]) - cy, float(through[0]) - cx)
    a1 = math.atan2(float(end[1]) - cy, float(end[0]) - cx)
    d_ccw = (a1 - a0) % (2.0 * math.pi)
    dm_ccw = (am - a0) % (2.0 * math.pi)
    return 0.0 < dm_ccw < d_ccw


def _sample_arc(
    center: Sequence[float], radius: float, start: Sequence[float], through: Sequence[float], end: Sequence[float], steps: int = 32
) -> list[PointPx]:
    cx, cy = float(center[0]), float(center[1])
    a0 = math.atan2(float(start[1]) - cy, float(start[0]) - cx)
    a1 = math.atan2(float(end[1]) - cy, float(end[0]) - cx)
    if _passes_through_ccw(center, start, through, end):
        sweep = (a1 - a0) % (2.0 * math.pi)
    else:
        sweep = -((a0 - a1) % (2.0 * math.pi))
    return [
        (cx + radius * math.cos(a0 + sweep * (i / steps)), cy + radius * math.sin(a0 + sweep * (i / steps)))
        for i in range(steps + 1)
    ]


def _slot_corner_points(
    c1: Sequence[float], c2: Sequence[float], half_width: float
) -> tuple[PointPx, PointPx, PointPx, PointPx, tuple[float, float]]:
    """Return slot side points p1..p4 (right side c1->c2, then left side c2->c1) and the axis unit vector."""
    ux, uy = float(c2[0]) - float(c1[0]), float(c2[1]) - float(c1[1])
    length = math.hypot(ux, uy)
    ux, uy = ux / length, uy / length
    nx, ny = uy, -ux  # right-hand normal (math-positive axes)
    r = float(half_width)
    p1 = (float(c1[0]) + r * nx, float(c1[1]) + r * ny)
    p2 = (float(c2[0]) + r * nx, float(c2[1]) + r * ny)
    p3 = (float(c2[0]) - r * nx, float(c2[1]) - r * ny)
    p4 = (float(c1[0]) - r * nx, float(c1[1]) - r * ny)
    return p1, p2, p3, p4, (ux, uy)


# ---------------------------------------------------------------------------
# Draw-on-canvas shape builders
# ---------------------------------------------------------------------------


def existing_primitive_ids(result: IngestResult) -> set[str]:
    return {
        *(p.id for p in result.lines),
        *(p.id for p in result.circles),
        *(p.id for p in result.arcs),
        *(p.id for p in result.splines),
    }


def build_drawn_primitives(
    kind: str,
    points_px: Sequence[Sequence[float]],
    mapper: PxMmMapper,
    id_factory: Callable[[str], str],
) -> list[Primitive]:
    """Build pipeline primitives (millimeters, Y-up) from completed draw-tool clicks in image pixels.

    Click order per tool: line (start, end); rectangle (corner, opposite corner); circle (center, rim point);
    arc (start, end, pass-through point); slot (center 1, center 2, side point setting the width).
    Raises ValueError for degenerate input (coincident points, collinear arc, zero size).
    """
    tool = kind.strip().lower()
    if tool not in DRAW_TOOL_STEPS:
        raise ValueError(f"Unsupported draw tool: {kind!r}")
    need = draw_points_required(tool)
    if len(points_px) != need:
        raise ValueError(f"{tool.title()} needs {need} points, got {len(points_px)}.")
    pts: list[PointPx] = [(float(p[0]), float(p[1])) for p in points_px]

    if tool == "line":
        if _dist(pts[0], pts[1]) < MIN_DRAW_SIZE_PX:
            raise ValueError("Line is too short.")
        return [VectorLine(id=id_factory("line"), start_mm=mapper.to_mm(pts[0]), end_mm=mapper.to_mm(pts[1]))]

    if tool == "rectangle":
        if abs(pts[1][0] - pts[0][0]) < MIN_DRAW_SIZE_PX or abs(pts[1][1] - pts[0][1]) < MIN_DRAW_SIZE_PX:
            raise ValueError("Rectangle needs a non-zero width and height.")
        a_mm, b_mm = mapper.to_mm(pts[0]), mapper.to_mm(pts[1])
        x0, x1 = sorted((a_mm[0], b_mm[0]))
        y0, y1 = sorted((a_mm[1], b_mm[1]))
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        return [VectorLine(id=id_factory("line"), start_mm=corners[i], end_mm=corners[(i + 1) % 4]) for i in range(4)]

    if tool == "circle":
        r_px = _dist(pts[0], pts[1])
        if r_px < MIN_DRAW_SIZE_PX:
            raise ValueError("Circle radius is too small.")
        return [VectorCircle(id=id_factory("circle"), center_mm=mapper.to_mm(pts[0]), radius_mm=mapper.length_to_mm(r_px))]

    if tool == "arc":
        if _dist(pts[0], pts[1]) < MIN_DRAW_SIZE_PX:
            raise ValueError("Arc start and end points coincide.")
        if _point_to_line_distance(pts[2], pts[0], pts[1]) < MIN_DRAW_SIZE_PX:
            raise ValueError("Arc points are collinear; click a pass-through point off the chord.")
        start_mm, end_mm, through_mm = (mapper.to_mm(p) for p in pts)
        circ = _circumcircle_3pts(start_mm, through_mm, end_mm)
        if circ is None:
            raise ValueError("Arc points are collinear; click a pass-through point off the chord.")
        cx, cy, _ = circ
        return [
            VectorArc(
                id=id_factory("arc"),
                center_mm=(cx, cy),
                start_mm=start_mm,
                end_mm=end_mm,
                ccw=_passes_through_ccw((cx, cy), start_mm, through_mm, end_mm),
            )
        ]

    # Slot: two cap centers + a side point (half width = distance from the center axis)
    if _dist(pts[0], pts[1]) < MIN_DRAW_SIZE_PX:
        raise ValueError("Slot centers coincide.")
    half_w_px = _point_to_line_distance(pts[2], pts[0], pts[1])
    if 2.0 * half_w_px < MIN_DRAW_SIZE_PX:
        raise ValueError("Slot width is too small.")
    c1_mm, c2_mm = mapper.to_mm(pts[0]), mapper.to_mm(pts[1])
    p1, p2, p3, p4, _ = _slot_corner_points(c1_mm, c2_mm, mapper.length_to_mm(half_w_px))
    # Same topology/orientation as convert_selected_primitives(..., "slot"): line, cap arc, line, cap arc
    l1 = VectorLine(id=id_factory("line"), start_mm=p1, end_mm=p2)
    a1 = VectorArc(id=id_factory("arc"), center_mm=c2_mm, start_mm=p2, end_mm=p3, ccw=True)
    l2 = VectorLine(id=id_factory("line"), start_mm=p3, end_mm=p4)
    a2 = VectorArc(id=id_factory("arc"), center_mm=c1_mm, start_mm=p4, end_mm=p1, ccw=True)
    return [l1, a1, l2, a2]


def add_drawn_shape(result: IngestResult, kind: str, points_px: Sequence[Sequence[float]]) -> list[str]:
    """Append a drawn shape to ``result`` (pixel clicks mapped through ``result.mm_per_px``); return new IDs."""
    used = existing_primitive_ids(result)
    prims = build_drawn_primitives(kind, points_px, PxMmMapper.from_result(result), lambda prefix: _next_primitive_id(prefix, used))
    for prim in prims:
        if isinstance(prim, VectorLine):
            result.lines.append(prim)
        elif isinstance(prim, VectorCircle):
            result.circles.append(prim)
        elif isinstance(prim, VectorArc):
            result.arcs.append(prim)
        else:
            result.splines.append(prim)
    return [p.id for p in prims]


def preview_polylines_px(kind: str, points_px: Sequence[Sequence[float]]) -> list[list[PointPx]]:
    """Live rubber-band preview polylines (image px) for committed clicks plus the current cursor point.

    Returns an empty list while fewer than 2 points are known or when the partial shape is degenerate.
    """
    tool = kind.strip().lower()
    pts: list[PointPx] = [(float(p[0]), float(p[1])) for p in points_px][: draw_points_required(tool)]
    if len(pts) < 2:
        return []
    if tool == "line":
        return [[pts[0], pts[1]]]
    if tool == "rectangle":
        (ax, ay), (bx, by) = pts[0], pts[1]
        return [[(ax, ay), (bx, ay), (bx, by), (ax, by), (ax, ay)]]
    if tool == "circle":
        r = _dist(pts[0], pts[1])
        if r <= 1e-9:
            return []
        cx, cy = pts[0]
        return [[(cx + r * math.cos(2.0 * math.pi * i / 72), cy + r * math.sin(2.0 * math.pi * i / 72)) for i in range(73)]]
    if tool == "arc":
        if len(pts) == 2 or _point_to_line_distance(pts[2], pts[0], pts[1]) < 1e-6:
            return [[pts[0], pts[1]]]
        circ = _circumcircle_3pts(pts[0], pts[2], pts[1])
        if circ is None:
            return [[pts[0], pts[1]]]
        cx, cy, r = circ
        return [_sample_arc((cx, cy), r, pts[0], pts[2], pts[1])]
    if tool == "slot":
        if len(pts) == 2 or _dist(pts[0], pts[1]) <= 1e-9:
            return [[pts[0], pts[1]]]
        half_w = _point_to_line_distance(pts[2], pts[0], pts[1])
        if half_w <= 1e-9:
            return [[pts[0], pts[1]]]
        p1, p2, p3, p4, (ux, uy) = _slot_corner_points(pts[0], pts[1], half_w)
        cap2_mid = (pts[1][0] + half_w * ux, pts[1][1] + half_w * uy)
        cap1_mid = (pts[0][0] - half_w * ux, pts[0][1] - half_w * uy)
        outline = [p1, p2]
        outline.extend(_sample_arc(pts[1], half_w, p2, cap2_mid, p3)[1:])
        outline.append(p4)
        outline.extend(_sample_arc(pts[0], half_w, p4, cap1_mid, p1)[1:])
        return [outline]
    raise ValueError(f"Unsupported draw tool: {kind!r}")


# ---------------------------------------------------------------------------
# Draw-tool snapping
# ---------------------------------------------------------------------------


def collect_snap_endpoints_px(result: IngestResult) -> list[PointPx]:
    """Endpoints (image px) of lines, arcs and open splines that draw clicks snap onto."""
    mapper = PxMmMapper.from_result(result)
    pts: list[PointPx] = []
    for ln in result.lines:
        pts.append(mapper.to_px(ln.start_mm))
        pts.append(mapper.to_px(ln.end_mm))
    for ar in result.arcs:
        pts.append(mapper.to_px(ar.start_mm))
        pts.append(mapper.to_px(ar.end_mm))
    for sp in result.splines:
        if not sp.closed and len(sp.control_points_mm) >= 2:
            pts.append(mapper.to_px(sp.control_points_mm[0]))
            pts.append(mapper.to_px(sp.control_points_mm[-1]))
    return pts


def constrain_hv(anchor: Sequence[float], pt: Sequence[float]) -> PointPx:
    """Project ``pt`` onto the horizontal or vertical line through ``anchor``, whichever is closer."""
    dx = float(pt[0]) - float(anchor[0])
    dy = float(pt[1]) - float(anchor[1])
    if abs(dx) >= abs(dy):
        return (float(pt[0]), float(anchor[1]))
    return (float(anchor[0]), float(pt[1]))


def snap_draw_point(
    raw: Sequence[float],
    *,
    endpoints: Iterable[Sequence[float]] = (),
    tolerance_px: float = 0.0,
    anchor: Sequence[float] | None = None,
    constrain: bool = False,
) -> tuple[PointPx, str]:
    """Resolve a draw click: nearest endpoint within ``tolerance_px`` wins, else optional H/V constraint.

    Endpoint snap takes priority over the H/V constraint (as object snaps override ortho mode in CAD),
    because exact endpoint coincidence is what closes a sketch profile. Ties resolve to the first
    endpoint in iteration order, so the result is deterministic. Returns (point, "endpoint" | "hv" | "").
    """
    rx, ry = float(raw[0]), float(raw[1])
    best: PointPx | None = None
    best_d = float("inf")
    if tolerance_px > 0.0:
        for ep in endpoints:
            d = math.hypot(float(ep[0]) - rx, float(ep[1]) - ry)
            if d <= tolerance_px and d < best_d:
                best_d = d
                best = (float(ep[0]), float(ep[1]))
    if best is not None:
        return best, "endpoint"
    if constrain and anchor is not None:
        return constrain_hv(anchor, (rx, ry)), "hv"
    return (rx, ry), ""


# ---------------------------------------------------------------------------
# Deletion and Shapes-conversion grouping
# ---------------------------------------------------------------------------


def delete_primitives(result: IngestResult, ids: Iterable[str]) -> list[str]:
    """Remove primitives by ID and prune bindings that targeted them; return removed IDs in list order."""
    sel = set(ids)
    removed = [p.id for lst in (result.lines, result.circles, result.arcs, result.splines) for p in lst if p.id in sel]
    if not removed:
        return []
    result.lines = [p for p in result.lines if p.id not in sel]
    result.circles = [p for p in result.circles if p.id not in sel]
    result.arcs = [p for p in result.arcs if p.id not in sel]
    result.splines = [p for p in result.splines if p.id not in sel]
    result.bindings = [b for b in result.bindings if b.target_primitive_id not in sel]
    return removed


def _closed_extent_mm(prim: Primitive) -> tuple[float, float, float] | None:
    """Bounding circle (cx, cy, r) of a closed primitive (circle or closed spline), else None."""
    if isinstance(prim, VectorCircle):
        return (prim.center_mm[0], prim.center_mm[1], prim.radius_mm)
    if isinstance(prim, VectorSpline) and prim.closed and len(prim.control_points_mm) >= 3:
        n = len(prim.control_points_mm)
        cx = sum(p[0] for p in prim.control_points_mm) / n
        cy = sum(p[1] for p in prim.control_points_mm) / n
        return (cx, cy, max(math.hypot(p[0] - cx, p[1] - cy) for p in prim.control_points_mm))
    return None


def plan_conversion_groups(result: IngestResult, selected_ids: Sequence[str], target_shape: str) -> list[list[str]]:
    """Split a Shapes-conversion selection into independent conversion groups.

    ``convert_selected_primitives`` fits ONE shape to everything selected. For the Circle target, a
    selection made only of closed shapes (circles / closed splines) whose bounding circles are pairwise
    disjoint, e.g. after "Select All Holes", is converted hole-by-hole so N separate holes stay N clean
    circles instead of collapsing into one fitted circle. Every other selection is one group (unchanged).
    Groups keep the caller's selection order.
    """
    ordered = list(dict.fromkeys(selected_ids))
    prim_by_id = {p.id: p for lst in (result.lines, result.circles, result.arcs, result.splines) for p in lst}
    known = [pid for pid in ordered if pid in prim_by_id]
    if target_shape.strip().lower() != "circle" or len(known) < 2:
        return [ordered] if ordered else []
    extents: list[tuple[float, float, float]] = []
    for pid in known:
        ext = _closed_extent_mm(prim_by_id[pid])
        if ext is None:
            return [ordered]
        extents.append(ext)
    for i in range(len(extents)):
        for j in range(i + 1, len(extents)):
            (xi, yi, ri), (xj, yj, rj) = extents[i], extents[j]
            if math.hypot(xi - xj, yi - yj) <= ri + rj:
                return [ordered]
    return [[pid] for pid in known]


def convert_selection_grouped(
    result: IngestResult,
    selected_ids: Sequence[str],
    target_shape: str,
    *,
    diameter_mm: float | None = None,
    width_mm: float | None = None,
    height_mm: float | None = None,
) -> tuple[list[str], dict[str, str | None]]:
    """Run ``convert_selected_primitives`` once per ``plan_conversion_groups`` group, all-or-nothing.

    Returns ``(new_ids, id_map)``: ``id_map`` maps each converted old ID to its single replacement ID, or to
    None when its group became several primitives (rectangle / slot), so dimension rows on it are dropped.
    Bindings follow ``convert_selected_primitives`` per group. If any group fails, ``result`` is restored to
    its state before the call and the exception propagates.
    """
    groups = plan_conversion_groups(result, selected_ids, target_shape)
    backup = capture_snapshot(result)
    new_ids: list[str] = []
    id_map: dict[str, str | None] = {}
    try:
        for group in groups:
            ids = convert_selected_primitives(
                result, group, target_shape, diameter_mm=diameter_mm, width_mm=width_mm, height_mm=height_mm
            )
            replacement = ids[0] if len(ids) == 1 else None
            for old_id in group:
                id_map[old_id] = replacement
            new_ids.extend(ids)
    except Exception:
        restore_snapshot(result, backup)
        raise
    return new_ids, id_map


# ---------------------------------------------------------------------------
# Deep-copy snapshot undo/redo history
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DimensionRow:
    """One row of the review dialog's editable dimension table (the live dimension state)."""

    callout_id: str
    raw_text: str
    value_text: str
    unit: str
    kind: str
    target_id: str
    needs_review: bool = False
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class EditSnapshot:
    """Immutable deep copy of the editable primitive + dimension state. ``label`` is not compared."""

    lines: tuple[VectorLine, ...] = ()
    circles: tuple[VectorCircle, ...] = ()
    arcs: tuple[VectorArc, ...] = ()
    splines: tuple[VectorSpline, ...] = ()
    callouts: tuple[DimensionCallout, ...] = ()
    bindings: tuple[DimensionBinding, ...] = ()
    rows: tuple[DimensionRow, ...] = ()
    label: str = field(default="", compare=False)


def capture_snapshot(result: IngestResult, rows: Iterable[DimensionRow] = (), label: str = "") -> EditSnapshot:
    """Deep-copy the primitive, callout/binding and dimension-row state of ``result`` into a snapshot."""
    return EditSnapshot(
        lines=tuple(copy.deepcopy(result.lines)),
        circles=tuple(copy.deepcopy(result.circles)),
        arcs=tuple(copy.deepcopy(result.arcs)),
        splines=tuple(copy.deepcopy(result.splines)),
        callouts=tuple(copy.deepcopy(result.callouts)),
        bindings=tuple(copy.deepcopy(result.bindings)),
        rows=tuple(copy.deepcopy(list(rows))),
        label=label,
    )


def restore_snapshot(result: IngestResult, snapshot: EditSnapshot) -> list[DimensionRow]:
    """Write deep copies of a snapshot back into ``result``; return the dimension rows to show."""
    result.lines = list(copy.deepcopy(snapshot.lines))
    result.circles = list(copy.deepcopy(snapshot.circles))
    result.arcs = list(copy.deepcopy(snapshot.arcs))
    result.splines = list(copy.deepcopy(snapshot.splines))
    result.callouts = list(copy.deepcopy(snapshot.callouts))
    result.bindings = list(copy.deepcopy(snapshot.bindings))
    return list(copy.deepcopy(snapshot.rows))


class EditHistory:
    """Linear undo/redo history of committed snapshots, capped at ``limit`` undo steps.

    ``commit`` is called *after* each edit with the new state; the previous current state becomes
    undoable and the redo branch is discarded. Committing a state equal to the current one is a no-op.
    When more than ``limit`` steps exist, the oldest are dropped first.
    """

    def __init__(self, initial: EditSnapshot | None = None, *, limit: int = UNDO_LIMIT) -> None:
        if limit < 1:
            raise ValueError("Undo history limit must be >= 1")
        self._limit = int(limit)
        self._undo: deque[EditSnapshot] = deque(maxlen=self._limit)
        self._redo: list[EditSnapshot] = []
        self._current: EditSnapshot | None = initial

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def current(self) -> EditSnapshot | None:
        return self._current

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_depth(self) -> int:
        return len(self._undo)

    @property
    def redo_depth(self) -> int:
        return len(self._redo)

    @property
    def undo_label(self) -> str:
        """Label of the edit that ``undo`` would revert."""
        return self._current.label if (self._undo and self._current is not None) else ""

    @property
    def redo_label(self) -> str:
        """Label of the edit that ``redo`` would re-apply."""
        return self._redo[-1].label if self._redo else ""

    def reset(self, state: EditSnapshot | None) -> None:
        self._undo.clear()
        self._redo.clear()
        self._current = state

    def commit(self, state: EditSnapshot) -> bool:
        if self._current is not None and state == self._current:
            return False
        if self._current is not None:
            self._undo.append(self._current)
        self._current = state
        self._redo.clear()
        return True

    def undo(self) -> EditSnapshot | None:
        if not self._undo or self._current is None:
            return None
        self._redo.append(self._current)
        self._current = self._undo.pop()
        return self._current

    def redo(self) -> EditSnapshot | None:
        if not self._redo or self._current is None:
            return None
        self._undo.append(self._current)
        self._current = self._redo.pop()
        return self._current
