"""GUI-free sketch-mode tool state machine (Select / Draw tools / Dimension).

The viewport converts every click and mouse move to sketch-plane (u, v) mm (``cad_core.sketch.picking``)
and feeds it here together with the pick tolerance in mm and the Shift / Ctrl state. The state machine
resolves snapping and returns *actions* for the window to apply to the ``SketchEditSession``:

* ``DrawAction(kind, clicks, typed)`` when a draw shape is complete (``typed``: HUD values -> dimensions),
* ``DimensionAction(request)`` when the Dimension tool has picked its target(s),
* ``SelectAction(entity_id | None, additive)`` for the Select tool.

Snapping per click role (``draw_tools.DRAW_TOOL_STEPS``), in priority order:

* "point": inference (``cad_core.sketch.inference``): existing point / intersection (-> coincident /
  on-curve) > midpoint > quadrant > Shift H/V from the previous click (-> horizontal / vertical) > loci
  (direction hints H / V / parallel / perpendicular / tangent on line segments, on-curve, alignment
  guides; two of them combine) > grid; with a single locus only its free coordinate is grid-snapped.
* "radius" / "width": the circle radius / slot half width is rounded to the grid step.
* "through": grid.
* Ctrl held: no snapping at all (raw cursor), grid included.

Typed values (``cad_core.sketch.hud``): after the first click of a shape the HUD shows the step's fields
(line: length / angle, rectangle: width / height, circle: diameter, ...). ``hud_type`` / ``hud_tab`` /
``hud_backspace`` edit them; locked values override where the click lands (inference is then ignored),
and ``hud_enter`` commits the click at the last cursor position.

Dimension tool: line -> length, circle -> diameter, arc -> radius, point then point -> distance, point then
line -> point-to-line distance, Shift+click a line then click a second line -> angle.

Esc: first clears a shape / dimension in progress, then returns to Select; it never leaves sketch mode.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from cad_core.sketch import draw_tools, hud as hud_mod
from cad_core.sketch.editor import ClickInfo, DimensionRequest, SketchEditSession
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchLine
from cad_core.sketch.inference import Anchor, Inference, SnapIndex, infer

SELECT = "select"
DIMENSION = "dimension"
SKETCH_TOOLS: tuple[str, ...] = (SELECT, *draw_tools.DRAW_TOOLS, DIMENSION)

# Draw steps whose click ends a straight segment from the previous click (direction hints apply)
_SEGMENT_STEPS: frozenset[tuple[str, int]] = frozenset({("line", 1)})

Point2 = tuple[float, float]


@dataclass(frozen=True, slots=True)
class DrawAction:
    kind: str
    clicks: tuple[ClickInfo, ...]
    typed: tuple[tuple[str, float], ...] = ()  # HUD values (mm / degrees) -> dimensions


@dataclass(frozen=True, slots=True)
class DimensionAction:
    request: DimensionRequest


@dataclass(frozen=True, slots=True)
class SelectAction:
    entity_id: str | None
    additive: bool = False


SketchAction = DrawAction | DimensionAction | SelectAction


@dataclass(frozen=True, slots=True)
class HudView:
    """What the HUD box shows: one row per field (label, text typed or live value, locked?) + the active row."""

    labels: tuple[str, ...]
    texts: tuple[str, ...]
    locked: tuple[bool, ...]
    active: int
    anchor_uv: Point2  # where the HUD box follows (the preview position)


@dataclass(slots=True)
class PreviewState:
    """What to draw while hovering: rubber-band polylines and the snap marker (all sketch mm)."""

    polylines: list[list[Point2]] = field(default_factory=list)
    snap_marker: Point2 | None = None
    snap_kind: str = ""  # "point" | "hv" | "grid" | "" | an inference kind ("midpoint", "on_curve", ...)
    hover_entity_id: str | None = None
    glyph: str = ""  # inference glyph text drawn next to the snap marker
    guides: list[tuple[Point2, Point2]] = field(default_factory=list)  # dotted alignment guides
    hud: HudView | None = None


def _compat_kind(inf: Inference) -> str:
    """Map inference kinds onto the 3A resolve() vocabulary where one exists."""
    if inf.kind in ("endpoint", "center"):
        return "point"
    if inf.kind in ("h", "v") and len(inf.kinds) <= 1:
        return "hv"
    if inf.kind == "none":
        return ""
    return inf.kind


class SketchToolState:
    """Active tool + clicks in progress. Pure logic; reads geometry from the session it is given."""

    def __init__(self, *, grid_step_mm: float = 1.0, grid_snap: bool = True) -> None:
        self.tool: str = SELECT
        self.pending: list[ClickInfo] = []
        self.pending_dim_point: str | None = None
        self.pending_dim_line: str | None = None
        self.grid_step_mm = float(grid_step_mm)
        self.grid_snap = bool(grid_snap)
        self.hud = hud_mod.HudState()
        self.mm_per_display_unit = 1.0  # HUD lengths are typed in display units
        self.typed: dict[str, float] = {}  # HUD values of the shape in progress (mm / degrees)
        self.last_raw: Point2 | None = None
        self.last_tol_mm = 1.0
        self.last_shift = False
        self._recent_lines: deque[str] = deque(maxlen=2)
        self._index_key: tuple[int, int] | None = None
        self._index: SnapIndex | None = None
        self.last_inference: Inference | None = None  # of the last resolve() of a "point" click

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
        self.pending_dim_line = None
        self.typed = {}
        self.hud.configure(())
        self.hud.clear()

    @property
    def busy(self) -> bool:
        return bool(self.pending) or self.pending_dim_point is not None or self.pending_dim_line is not None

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
            if self.pending_dim_line:
                return "Dimension: click a second line for the angle between them (Esc cancels)."
            if self.pending_dim_point:
                return "Dimension: click a second point (distance) or a line (point-to-line distance); Esc cancels."
            return (
                "Dimension: click a line (length), circle (diameter), arc (radius), a point then a point / line "
                "(distance), or Shift+click a line then another line (angle)."
            )
        names = {
            ("line", 0): "start point", ("line", 1): "end point (Shift = H/V)",
            ("rectangle", 0): "first corner", ("rectangle", 1): "opposite corner",
            ("circle", 0): "center", ("circle", 1): "rim point",
            ("arc", 0): "start point", ("arc", 1): "end point (Shift = H/V)", ("arc", 2): "a point on the arc",
            ("slot", 0): "first cap center", ("slot", 1): "second cap center (Shift = H/V)", ("slot", 2): "side point (width)",
        }
        step = len(self.pending)
        tail = " Type a value (Tab = next field, Enter = place)." if self.hud.visible else ""
        return f"{self.tool.title()}: click the {names.get((self.tool, step), 'next point')} (Ctrl = no snap, Esc cancels).{tail}"

    # -- snapping -----------------------------------------------------------------

    def _grid(self, value: float) -> float:
        return draw_tools.snap_to_grid(value, self.grid_step_mm) if self.grid_snap else float(value)

    def snap_index(self, session: SketchEditSession) -> SnapIndex:
        key = (id(session.sketch), session.revision)
        if self._index is None or self._index_key != key:
            self._index = SnapIndex(session.sketch)
            self._index_key = key
        return self._index

    def _step_fields(self) -> tuple[hud_mod.HudField, ...]:
        if self.tool in (SELECT, DIMENSION):
            return ()
        return hud_mod.hud_fields(self.tool, len(self.pending))

    def _typed_values(self) -> dict[str, float]:
        return self.hud.locked(self.mm_per_display_unit)

    def resolve(
        self, session: SketchEditSession, raw: Point2, *, tol_mm: float, shift: bool = False, ctrl: bool = False
    ) -> tuple[ClickInfo, str]:
        """Resolve the next draw click of the active tool. Returns (click, snap kind)."""
        step = len(self.pending)
        roles = draw_tools.DRAW_TOOL_STEPS.get(self.tool, ())
        role = roles[step] if step < len(roles) else "point"
        rx, ry = float(raw[0]), float(raw[1])
        self.last_inference = None

        # Locked HUD values decide the position (inference does not apply to a typed click)
        self.hud.configure(self._step_fields())
        typed = self._typed_values()
        if typed and self.pending:
            pos = hud_mod.apply_typed(self.tool, step, [c.pos for c in self.pending], (rx, ry), typed)
            return ClickInfo(pos), "typed"

        if ctrl:
            return ClickInfo((rx, ry)), ""

        if role == "point":
            anchor = None
            if self.pending:
                anchor = Anchor(self.pending[-1].pos, self.pending[-1].snap_point_id)
            inf = infer(
                self.snap_index(session),
                (rx, ry),
                tol_mm,
                anchor=anchor,
                allow_direction=(self.tool, step) in _SEGMENT_STEPS,
                allow_hv=draw_tools.step_allows_hv(self.tool, step),
                shift=shift,
                recent_lines=tuple(self._recent_lines),
                grid_step=self.grid_step_mm,
                grid_snap=self.grid_snap,
            )
            self.last_inference = inf
            return ClickInfo(inf.pos, snap_point_id=inf.point_id, hv=inf.hv, inferred=inf.constraints), _compat_kind(inf)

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

    # -- HUD (typed values) -------------------------------------------------------

    def hud_type(self, text: str) -> bool:
        """Type into the active HUD field (only while a shape is in progress). True when consumed."""
        if not self.pending:
            return False
        self.hud.configure(self._step_fields())
        return self.hud.type_text(text)

    def hud_backspace(self) -> bool:
        return bool(self.pending) and self.hud.backspace()

    def hud_tab(self, backwards: bool = False) -> bool:
        if not self.pending or not self.hud.visible:
            return False
        self.hud.tab(backwards)
        return True

    def hud_enter(self, session: SketchEditSession) -> SketchAction | None:
        """Enter: place the click at the last cursor position (with the typed values applied)."""
        if not self.pending or self.last_raw is None:
            return None
        return self.click(session, self.last_raw, tol_mm=self.last_tol_mm, shift=self.last_shift)

    def hud_view(self, session: SketchEditSession, pos: Point2) -> HudView | None:
        fields = self._step_fields()
        if not fields or not self.pending:
            return None
        self.hud.configure(fields)
        live = hud_mod.measure(self.tool, len(self.pending), [c.pos for c in self.pending], pos)
        texts, locked = [], []
        for f in fields:
            typed = self.hud.texts.get(f.key, "")
            if typed.strip():
                texts.append(typed)
                locked.append(self.hud.raw_value(f.key) is not None)
            else:
                v = live.get(f.key)
                if v is None:
                    texts.append("")
                elif f.kind == hud_mod.LENGTH:
                    texts.append(f"{v / self.mm_per_display_unit:.4g}")
                elif f.kind == hud_mod.ANGLE:
                    texts.append(f"{v:.1f}")
                else:
                    texts.append(f"{v:g}")
                locked.append(False)
        return HudView(tuple(f.label for f in fields), tuple(texts), tuple(locked), self.hud.active, pos)

    # -- events ---------------------------------------------------------------------

    def click(
        self, session: SketchEditSession, raw: Point2, *, tol_mm: float, shift: bool = False, ctrl: bool = False
    ) -> SketchAction | None:
        """Feed a left click (sketch mm). Returns an action when something is complete."""
        if self.tool == SELECT:
            return SelectAction(session.nearest_entity(raw, tol_mm), additive=ctrl)

        if self.tool == DIMENSION:
            return self._dimension_click(session, raw, tol_mm, shift)

        self.last_raw = (float(raw[0]), float(raw[1]))
        self.last_tol_mm = float(tol_mm)
        self.last_shift = bool(shift)
        # Values typed for this step are locked into the shape (they become dimensions)
        self.hud.configure(self._step_fields())
        step_typed = self._typed_values() if self.pending else {}
        click, _ = self.resolve(session, raw, tol_mm=tol_mm, shift=shift, ctrl=ctrl)
        self.pending.append(click)
        self.typed.update(step_typed)
        self.hud.configure(self._step_fields())
        self.hud.clear()
        if len(self.pending) < draw_tools.draw_points_required(self.tool):
            return None
        # typed values keep the HUD field order (so a line's length is named before its angle)
        action = DrawAction(self.tool, tuple(self.pending), tuple(self.typed.items()))
        self.pending.clear()
        self.typed = {}
        self.hud.configure(())
        return action

    def _dimension_click(self, session: SketchEditSession, raw: Point2, tol_mm: float, shift: bool) -> SketchAction | None:
        sk = session.sketch
        if self.pending_dim_line is not None:
            eid = session.nearest_entity(raw, tol_mm)
            if eid is None or eid == self.pending_dim_line or not isinstance(sk.entities.get(eid), SketchLine):
                return None
            first, self.pending_dim_line = self.pending_dim_line, None
            return DimensionAction(DimensionRequest("angle", (first, eid)))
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
        ent = sk.entities[eid]
        if self.pending_dim_point is not None and isinstance(ent, SketchLine):
            first, self.pending_dim_point = self.pending_dim_point, None
            if first in (ent.start_id, ent.end_id):
                return None
            return DimensionAction(DimensionRequest("point_line_distance", (first, eid)))
        self.pending_dim_point = None
        if isinstance(ent, SketchLine):
            if shift:
                self.pending_dim_line = eid
                return None
            return DimensionAction(DimensionRequest("line_length", (eid,)))
        if isinstance(ent, SketchCircle):
            return DimensionAction(DimensionRequest("diameter", (eid,)))
        if isinstance(ent, SketchArc):
            return DimensionAction(DimensionRequest("radius", (eid,)))
        return None

    def hover(
        self, session: SketchEditSession, raw: Point2, *, tol_mm: float, shift: bool = False, ctrl: bool = False
    ) -> PreviewState:
        """Live preview for the cursor position (sketch mm)."""
        self.last_raw = (float(raw[0]), float(raw[1]))
        self.last_tol_mm = float(tol_mm)
        self.last_shift = bool(shift)
        if self.tool == SELECT:
            return PreviewState(hover_entity_id=session.nearest_entity(raw, tol_mm))
        if self.tool == DIMENSION:
            hit = session.nearest_point(raw, tol_mm)
            if hit is not None:
                return PreviewState(snap_marker=hit[1], snap_kind="point")
            return PreviewState(hover_entity_id=session.nearest_entity(raw, tol_mm))
        near = session.nearest_entity(raw, tol_mm)
        if near is not None and isinstance(session.sketch.entities.get(near), SketchLine):
            if near in self._recent_lines:
                self._recent_lines.remove(near)
            self._recent_lines.append(near)
        click, kind = self.resolve(session, raw, tol_mm=tol_mm, shift=shift, ctrl=ctrl)
        pts = [c.pos for c in self.pending] + [click.pos]
        inf = self.last_inference
        glyph, guides = (inf.glyph, list(inf.guides)) if inf is not None else ("", [])
        marker = click.pos if kind not in ("grid", "", "typed") else None
        return PreviewState(
            polylines=draw_tools.preview_polylines(self.tool, pts),
            snap_marker=marker,
            snap_kind=kind,
            glyph=glyph,
            guides=guides,
            hud=self.hud_view(session, click.pos),
        )
