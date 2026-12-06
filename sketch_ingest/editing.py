"""Deterministic, GUI-free editing helpers for the Sketch Import review dialog.

Everything here is pure geometry and bookkeeping on ``IngestResult`` data, so it is unit tested without Qt:

* ``PxMmMapper``: image-pixel (scene, Y-down) <-> sketch millimeter (Y-up) mapping, identical to the
  vectorizer's ``to_cad_mm`` and the review dialog's scene transform.
* Draw-on-canvas shape builders (line, rectangle, circle, 3-point arc, slot) that emit the same
  ``VectorLine`` / ``VectorCircle`` / ``VectorArc`` primitives the vectorizer produces.
* Draw-tool snapping (endpoint snap within the pick tolerance, Shift H/V ortho constraint) and the live
  rubber-band preview polylines (re-exported from the shared ``cad_core.sketch.draw_tools``).
* Primitive deletion, Shapes-conversion grouping, and a capped deep-copy snapshot undo/redo history
  (``EditHistory`` is the generic ``cad_core.undo.UndoHistory`` over ``EditSnapshot``).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from cad_core.sketch.draw_tools import (
    DRAW_TOOL_STEPS,
    DRAW_TOOLS,
    circumcircle_3pts as _circumcircle_3pts,
    constrain_hv,
    dist as _dist,
    draw_points_required,
    passes_through_ccw as _passes_through_ccw,
    point_to_line_distance as _point_to_line_distance,
    preview_polylines,
    slot_corner_points as _slot_corner_points,
    snap_draw_point,
    step_allows_hv,
    step_snaps_to_endpoints,
)
from cad_core.undo import UNDO_LIMIT, UndoHistory
from sketch_ingest.contracts import (
    DimensionBinding,
    DimensionCallout,
    IngestResult,
    VectorArc,
    VectorCircle,
    VectorLine,
    VectorSpline,
)
from sketch_ingest.vectorizer import _next_primitive_id, convert_selected_primitives

PointPx = tuple[float, float]
PointMm = tuple[float, float]
Primitive = VectorLine | VectorCircle | VectorArc | VectorSpline

# Draw-tool click roles, Shift H/V steps, snapping, previews and arc/slot geometry live in the shared
# GUI-free module ``cad_core.sketch.draw_tools`` (also used by the main window's sketch mode) and are
# re-exported here unchanged. The generic undo history lives in ``cad_core.undo``.

# Shapes smaller than this in image pixels are rejected as accidental double-clicks.
MIN_DRAW_SIZE_PX: float = 2.0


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
    Thin alias of ``cad_core.sketch.draw_tools.preview_polylines`` (the geometry is unit-agnostic).
    """
    return preview_polylines(kind, points_px)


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
    check_value: bool = False  # the read does not fit the drawing (red "Check value")
    suggested_value: float | None = None
    note: str = ""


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


class EditHistory(UndoHistory[EditSnapshot]):
    """Linear undo/redo history of committed ``EditSnapshot`` states, capped at ``limit`` undo steps.

    ``commit`` is called *after* each edit with the new state; the previous current state becomes
    undoable and the redo branch is discarded. Committing a state equal to the current one is a no-op.
    When more than ``limit`` steps exist, the oldest are dropped first. (Implementation: the generic
    ``cad_core.undo.UndoHistory``.)
    """
