"""Shared, GUI-free draw-tool geometry: click roles, snapping, Shift H/V, previews and arc/slot math.

Used by both the paper-sketch review dialog (``sketch_ingest.editing``, image pixels) and the interactive
sketch mode (``cad_core.sketch.tool_state``, sketch-plane millimeters). Every function works on plain 2D
coordinates in whatever unit the caller uses; arc orientation (``passes_through_ccw``) is math-positive in
the caller's axes.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Point2 = tuple[float, float]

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
HV_STEPS: frozenset[tuple[str, int]] = frozenset({("line", 1), ("arc", 1), ("slot", 1)})


def draw_points_required(kind: str) -> int:
    """Number of canvas clicks that complete a shape of the given draw tool."""
    return len(DRAW_TOOL_STEPS[kind.lower()])


def step_snaps_to_endpoints(kind: str, step: int) -> bool:
    """True when click number ``step`` (0-based) of ``kind`` snaps to existing endpoints."""
    roles = DRAW_TOOL_STEPS[kind.lower()]
    return 0 <= step < len(roles) and roles[step] == "point"


def step_allows_hv(kind: str, step: int) -> bool:
    """True when Shift constrains click number ``step`` (0-based) of ``kind`` to H/V from the previous click."""
    return (kind.lower(), step) in HV_STEPS


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------


def dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))


def point_to_line_distance(p: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    """Perpendicular distance from p to the infinite line through a and b."""
    dx, dy = float(b[0]) - float(a[0]), float(b[1]) - float(a[1])
    length = math.hypot(dx, dy)
    if length <= 1e-12:
        return dist(p, a)
    return abs(dx * (float(p[1]) - float(a[1])) - dy * (float(p[0]) - float(a[0]))) / length


def point_to_segment_distance(p: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    """Distance from p to the closed segment a-b."""
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-24:
        return dist(p, a)
    t = max(0.0, min(1.0, ((float(p[0]) - ax) * dx + (float(p[1]) - ay) * dy) / l2))
    return math.hypot(float(p[0]) - (ax + t * dx), float(p[1]) - (ay + t * dy))


def circumcircle_3pts(p1: Sequence[float], p2: Sequence[float], p3: Sequence[float]) -> tuple[float, float, float] | None:
    """Circle (cx, cy, r) through three points, or None when they are (nearly) collinear."""
    ax, ay = float(p1[0]), float(p1[1])
    bx, by = float(p2[0]), float(p2[1])
    cx, cy = float(p3[0]), float(p3[1])
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    if not math.isfinite(r) or r <= 1e-6:
        return None
    return (ux, uy, r)


def passes_through_ccw(center: Sequence[float], start: Sequence[float], through: Sequence[float], end: Sequence[float]) -> bool:
    """True when the arc start -> end that contains ``through`` runs counter-clockwise (math-positive)."""
    cx, cy = float(center[0]), float(center[1])
    a0 = math.atan2(float(start[1]) - cy, float(start[0]) - cx)
    am = math.atan2(float(through[1]) - cy, float(through[0]) - cx)
    a1 = math.atan2(float(end[1]) - cy, float(end[0]) - cx)
    d_ccw = (a1 - a0) % (2.0 * math.pi)
    dm_ccw = (am - a0) % (2.0 * math.pi)
    return 0.0 < dm_ccw < d_ccw


def sample_arc(
    center: Sequence[float], radius: float, start: Sequence[float], through: Sequence[float], end: Sequence[float], steps: int = 32
) -> list[Point2]:
    """Polyline of the arc start -> end that passes through ``through``."""
    cx, cy = float(center[0]), float(center[1])
    a0 = math.atan2(float(start[1]) - cy, float(start[0]) - cx)
    a1 = math.atan2(float(end[1]) - cy, float(end[0]) - cx)
    if passes_through_ccw(center, start, through, end):
        sweep = (a1 - a0) % (2.0 * math.pi)
    else:
        sweep = -((a0 - a1) % (2.0 * math.pi))
    return [
        (cx + radius * math.cos(a0 + sweep * (i / steps)), cy + radius * math.sin(a0 + sweep * (i / steps)))
        for i in range(steps + 1)
    ]


def sample_arc_directed(
    center: Sequence[float], start: Sequence[float], end: Sequence[float], ccw: bool, steps: int = 32
) -> list[Point2]:
    """Polyline of the arc around ``center`` from ``start`` to ``end`` in the given direction.

    The radius is |start - center|; coincident start/end give a full circle (as the wire builder does).
    """
    cx, cy = float(center[0]), float(center[1])
    r = math.hypot(float(start[0]) - cx, float(start[1]) - cy)
    a0 = math.atan2(float(start[1]) - cy, float(start[0]) - cx)
    a1 = math.atan2(float(end[1]) - cy, float(end[0]) - cx)
    if ccw:
        sweep = (a1 - a0) % (2.0 * math.pi)
        if sweep < 1e-9:
            sweep = 2.0 * math.pi
    else:
        sweep = -((a0 - a1) % (2.0 * math.pi))
        if abs(sweep) < 1e-9:
            sweep = -2.0 * math.pi
    return [(cx + r * math.cos(a0 + sweep * (i / steps)), cy + r * math.sin(a0 + sweep * (i / steps))) for i in range(steps + 1)]


def slot_corner_points(
    c1: Sequence[float], c2: Sequence[float], half_width: float
) -> tuple[Point2, Point2, Point2, Point2, tuple[float, float]]:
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
# Live rubber-band previews
# ---------------------------------------------------------------------------


def preview_polylines(kind: str, points: Sequence[Sequence[float]]) -> list[list[Point2]]:
    """Live rubber-band preview polylines for committed clicks plus the current cursor point.

    Returns an empty list while fewer than 2 points are known or when the partial shape is degenerate.
    """
    tool = kind.strip().lower()
    pts: list[Point2] = [(float(p[0]), float(p[1])) for p in points][: draw_points_required(tool)]
    if len(pts) < 2:
        return []
    if tool == "line":
        return [[pts[0], pts[1]]]
    if tool == "rectangle":
        (ax, ay), (bx, by) = pts[0], pts[1]
        return [[(ax, ay), (bx, ay), (bx, by), (ax, by), (ax, ay)]]
    if tool == "circle":
        r = dist(pts[0], pts[1])
        if r <= 1e-9:
            return []
        cx, cy = pts[0]
        return [[(cx + r * math.cos(2.0 * math.pi * i / 72), cy + r * math.sin(2.0 * math.pi * i / 72)) for i in range(73)]]
    if tool == "arc":
        if len(pts) == 2 or point_to_line_distance(pts[2], pts[0], pts[1]) < 1e-6:
            return [[pts[0], pts[1]]]
        circ = circumcircle_3pts(pts[0], pts[2], pts[1])
        if circ is None:
            return [[pts[0], pts[1]]]
        cx, cy, r = circ
        return [sample_arc((cx, cy), r, pts[0], pts[2], pts[1])]
    if tool == "slot":
        if len(pts) == 2 or dist(pts[0], pts[1]) <= 1e-9:
            return [[pts[0], pts[1]]]
        half_w = point_to_line_distance(pts[2], pts[0], pts[1])
        if half_w <= 1e-9:
            return [[pts[0], pts[1]]]
        p1, p2, p3, p4, (ux, uy) = slot_corner_points(pts[0], pts[1], half_w)
        cap2_mid = (pts[1][0] + half_w * ux, pts[1][1] + half_w * uy)
        cap1_mid = (pts[0][0] - half_w * ux, pts[0][1] - half_w * uy)
        outline = [p1, p2]
        outline.extend(sample_arc(pts[1], half_w, p2, cap2_mid, p3)[1:])
        outline.append(p4)
        outline.extend(sample_arc(pts[0], half_w, p4, cap1_mid, p1)[1:])
        return [outline]
    raise ValueError(f"Unsupported draw tool: {kind!r}")


# ---------------------------------------------------------------------------
# Snapping
# ---------------------------------------------------------------------------


def constrain_hv(anchor: Sequence[float], pt: Sequence[float]) -> Point2:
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
) -> tuple[Point2, str]:
    """Resolve a draw click: nearest endpoint within ``tolerance_px`` wins, else optional H/V constraint.

    Endpoint snap takes priority over the H/V constraint (as object snaps override ortho mode in CAD),
    because exact endpoint coincidence is what closes a sketch profile. Ties resolve to the first
    endpoint in iteration order, so the result is deterministic. Returns (point, "endpoint" | "hv" | "").
    ``tolerance_px`` is in the same unit as the coordinates.
    """
    rx, ry = float(raw[0]), float(raw[1])
    best: Point2 | None = None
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


def snap_to_grid(value: float, step: float) -> float:
    """Round ``value`` to the nearest multiple of ``step`` (no-op for step <= 0). -0.0 becomes 0.0."""
    if step <= 0.0:
        return float(value)
    return float(round(float(value) / step) * step) + 0.0
