"""GUI-free sketch-mode tool state machine (Select / Draw tools / Dimension).

The viewport converts every click and mouse move to sketch-plane (u, v) mm (``cad_core.sketch.picking``)
and feeds it here together with the pick tolerance in mm and the Shift state. The state machine resolves
snapping and returns *actions* for the window to apply to the ``SketchEditSession``:

* ``DrawAction(kind, clicks)`` when a draw shape is complete,
* ``DimensionAction(request)`` when the Dimension tool has picked its target(s),
* ``SelectAction(entity_id | None, additive)`` for the Select tool.

Snapping per click role (``draw_tools.DRAW_TOOL_STEPS``), in priority order:

* "point": existing sketch point within tolerance (-> coincident) > Shift H/V from the previous click
  (-> horizontal / vertical) > grid; with H/V only the free coordinate is grid-snapped.
* "radius" / "width": the circle radius / slot half width is rounded to the grid step.
* "through": grid.

Esc: first clears a shape / dimension in progress, then returns to Select; it never leaves sketch mode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from cad_core.sketch import draw_tools
from cad_core.sketch.editor import ClickInfo, DimensionRequest, SketchEditSession
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchLine

SELECT = "select"
DIMENSION = "dimension"
SKETCH_TOOLS: tuple[str, ...] = (SELECT, *draw_tools.DRAW_TOOLS, DIMENSION)

Point2 = tuple[float, float]


@dataclass(frozen=True, slots=True)
class DrawAction:
    kind: str
    clicks: tuple[ClickInfo, ...]


@dataclass(frozen=True, slots=True)
class DimensionAction:
    request: DimensionRequest


@dataclass(frozen=True, slots=True)
class SelectAction:
    entity_id: str | None
    additive: bool = False


SketchAction = DrawAction | DimensionAction | SelectAction


@dataclass(slots=True)
class PreviewState:
    """What to draw while hovering: rubber-band polylines and the snap marker (all sketch mm)."""

    polylines: list[list[Point2]] = field(default_factory=list)
    snap_marker: Point2 | None = None
    snap_kind: str = ""  # "point" | "hv" | "grid" | ""
    hover_entity_id: str | None = None


class SketchToolState:
    """Active tool + clicks in progress. Pure logic; reads geometry from the session it is given."""

    def __init__(self, *, grid_step_mm: float = 1.0, grid_snap: bool = True) -> None:
        self.tool: str = SELECT
        self.pending: list[ClickInfo] = []
        self.pending_dim_point: str | None = None
        self.grid_step_mm = float(grid_step_mm)
        self.grid_snap = bool(grid_snap)

    # -- tool switching ---------------------------------------------------------

    def set_tool(self, tool: str) -> None:
        t = tool.strip().lower()
        if t not in SKETCH_TOOLS:
            raise ValueError(f"Unknown sketch tool: {tool!r}")
        self.tool = t
        self.clear_pending()

    def clear_pending(self) -> None:
        self.pending.clear()
        self.pending_dim_point = None

    @property
    def busy(self) -> bool:
        return bool(self.pending) or self.pending_dim_point is not None

    def escape(self) -> str:
        """Esc: "cleared" (dropped the shape in progress), "select" (back to Select) or "" (nothing to do)."""
        if self.busy:
            self.clear_pending()
            return "cleared"
        if self.tool != SELECT:
            self.set_tool(SELECT)
            return "select"
        return ""

    def prompt(self) -> str:
        if self.tool == SELECT:
            return "Select: click geometry (Ctrl = add to selection), Delete removes it."
        if self.tool == DIMENSION:
            if self.pending_dim_point:
                return "Dimension: click a second point for a distance (Esc cancels)."
            return "Dimension: click a line (length), circle (diameter), arc (radius), or a point then another point (distance)."
        names = {
            ("line", 0): "start point", ("line", 1): "end point (Shift = H/V)",
            ("rectangle", 0): "first corner", ("rectangle", 1): "opposite corner",
            ("circle", 0): "center", ("circle", 1): "rim point",
            ("arc", 0): "start point", ("arc", 1): "end point (Shift = H/V)", ("arc", 2): "a point on the arc",
            ("slot", 0): "first cap center", ("slot", 1): "second cap center (Shift = H/V)", ("slot", 2): "side point (width)",
        }
        step = len(self.pending)
        return f"{self.tool.title()}: click the {names.get((self.tool, step), 'next point')} (Esc cancels)."

    # -- snapping -----------------------------------------------------------------

    def _grid(self, value: float) -> float:
        return draw_tools.snap_to_grid(value, self.grid_step_mm) if self.grid_snap else float(value)

    def resolve(self, session: SketchEditSession, raw: Point2, *, tol_mm: float, shift: bool = False) -> tuple[ClickInfo, str]:
        """Resolve the next draw click of the active tool. Returns (click, snap kind)."""
        step = len(self.pending)
        roles = draw_tools.DRAW_TOOL_STEPS.get(self.tool, ())
        role = roles[step] if step < len(roles) else "point"
        rx, ry = float(raw[0]), float(raw[1])

        if role == "point":
            hit = session.nearest_point((rx, ry), tol_mm)
            if hit is not None:
                return ClickInfo(hit[1], snap_point_id=hit[0]), "point"
            if shift and draw_tools.step_allows_hv(self.tool, step) and self.pending:
                ax, ay = self.pending[-1].pos
                hx, hy = draw_tools.constrain_hv((ax, ay), (rx, ry))
                if hy == ay:
                    return ClickInfo((self._grid(hx), ay), hv="h"), "hv"
                return ClickInfo((ax, self._grid(hy)), hv="v"), "hv"
            return ClickInfo((self._grid(rx), self._grid(ry))), ("grid" if self.grid_snap else "")

        if role in ("radius", "width") and self.pending:
            if role == "radius":
                cx, cy = self.pending[0].pos
                d = math.hypot(rx - cx, ry - cy)
                if d <= 1e-12 or not self.grid_snap:
                    return ClickInfo((rx, ry)), ""
                r = max(self._grid(d), self.grid_step_mm)
                return ClickInfo((cx + (rx - cx) * r / d, cy + (ry - cy) * r / d)), "grid"
            # width: snap the half width (perpendicular distance from the slot axis)
            (ax, ay), (bx, by) = self.pending[0].pos, self.pending[1].pos
            length = math.hypot(bx - ax, by - ay)
            if length <= 1e-12 or not self.grid_snap:
                return ClickInfo((rx, ry)), ""
            nx, ny = (by - ay) / length, -(bx - ax) / length
            signed = (rx - ax) * nx + (ry - ay) * ny
            half = max(self._grid(abs(signed)), self.grid_step_mm / 2.0)
            along = (rx - ax) * (bx - ax) / length + (ry - ay) * (by - ay) / length
            ux, uy = (bx - ax) / length, (by - ay) / length
            sign = 1.0 if signed >= 0 else -1.0
            return ClickInfo((ax + along * ux + sign * half * nx, ay + along * uy + sign * half * ny)), "grid"

        return ClickInfo((self._grid(rx), self._grid(ry))), ("grid" if self.grid_snap else "")

    # -- events ---------------------------------------------------------------------

    def click(
        self, session: SketchEditSession, raw: Point2, *, tol_mm: float, shift: bool = False, ctrl: bool = False
    ) -> SketchAction | None:
        """Feed a left click (sketch mm). Returns an action when something is complete."""
        if self.tool == SELECT:
            return SelectAction(session.nearest_entity(raw, tol_mm), additive=ctrl)

        if self.tool == DIMENSION:
            hit = session.nearest_point(raw, tol_mm)
            if hit is not None:
                if self.pending_dim_point is None:
                    self.pending_dim_point = hit[0]
                    return None
                if hit[0] == self.pending_dim_point:
                    return None
                first, self.pending_dim_point = self.pending_dim_point, None
                return DimensionAction(DimensionRequest("distance", (first, hit[0])))
            eid = session.nearest_entity(raw, tol_mm)
            if eid is None:
                return None
            self.pending_dim_point = None
            ent = session.sketch.entities[eid]
            if isinstance(ent, SketchLine):
                return DimensionAction(DimensionRequest("line_length", (eid,)))
            if isinstance(ent, SketchCircle):
                return DimensionAction(DimensionRequest("diameter", (eid,)))
            if isinstance(ent, SketchArc):
                return DimensionAction(DimensionRequest("radius", (eid,)))
            return None

        click, _ = self.resolve(session, raw, tol_mm=tol_mm, shift=shift)
        self.pending.append(click)
        if len(self.pending) < draw_tools.draw_points_required(self.tool):
            return None
        action = DrawAction(self.tool, tuple(self.pending))
        self.pending.clear()
        return action

    def hover(self, session: SketchEditSession, raw: Point2, *, tol_mm: float, shift: bool = False) -> PreviewState:
        """Live preview for the cursor position (sketch mm)."""
        if self.tool == SELECT:
            return PreviewState(hover_entity_id=session.nearest_entity(raw, tol_mm))
        if self.tool == DIMENSION:
            hit = session.nearest_point(raw, tol_mm)
            if hit is not None:
                return PreviewState(snap_marker=hit[1], snap_kind="point")
            return PreviewState(hover_entity_id=session.nearest_entity(raw, tol_mm))
        click, kind = self.resolve(session, raw, tol_mm=tol_mm, shift=shift)
        pts = [c.pos for c in self.pending] + [click.pos]
        return PreviewState(
            polylines=draw_tools.preview_polylines(self.tool, pts),
            snap_marker=click.pos if kind in ("point", "hv") else None,
            snap_kind=kind,
        )
