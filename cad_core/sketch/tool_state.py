"""GUI-free sketch-mode tool state machine (Select / Draw tools / Dimension).

The viewport converts every click and mouse move to sketch-plane (u, v) mm (``cad_core.sketch.picking``)
and feeds it here together with the pick tolerance in mm and the Shift / Ctrl state. The state machine
resolves snapping and returns *actions* for the window to apply to the ``SketchEditSession``:

* ``DrawAction(kind, clicks, typed)`` when a draw shape is complete (``typed``: HUD values -> dimensions),
* ``DimensionAction(request)`` when the Dimension tool has picked its target(s),
* ``SelectAction(entity_id | None, additive)`` for the Select tool,
* ``ModifyAction(kind, target, pos, value)`` for the modify tools: trim / extend / offset / mirror pick an
  entity, fillet / chamfer pick a corner point; ``value`` is the radius / distance (HUD, remembered).

Multi-click tools: Polyline chains segments -- after the window applied a segment it calls
``on_applied`` and the next segment starts at its end; A toggles tangent-arc mode (``toggle_arc``); Enter or
Esc ends the chain. Spline adds a through point per click; Enter (``finish``) or clicking its first point
(closed) completes it.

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
line -> point-to-line distance, Shift+click a line then click a second line -> angle. A circle / arc stands for
its center when paired: after a line / circle / arc pick (whose length / diameter / radius value is still open)
a click on a second curve switches to a distance instead -- circle / arc then line (or line then circle / arc)
-> center-to-line distance, circle / arc then circle / arc -> center-to-center distance; point then circle /
arc -> point-to-center distance. The window calls ``end_dimension_pick`` once that first value is committed or
cancelled, so the next click starts a fresh dimension.

Esc: first clears a shape / dimension in progress, then returns to Select; it never leaves sketch mode.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from cad_core.sketch import draw_tools, hud as hud_mod
from cad_core.sketch.editor import ClickInfo, DimensionRequest, EditOutcome, SketchEditSession, segment_exit_direction
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchLine
from cad_core.sketch.inference import Anchor, Inference, InferredConstraint, SnapIndex, infer

SELECT = "select"
DIMENSION = "dimension"
MODIFY_TOOLS: tuple[str, ...] = ("trim", "extend", "fillet", "chamfer", "offset", "mirror")
SKETCH_TOOLS: tuple[str, ...] = (SELECT, *draw_tools.SKETCH_DRAW_TOOLS, *MODIFY_TOOLS, DIMENSION)

# Draw steps whose click ends a straight segment from the previous click (direction hints apply)
_SEGMENT_STEPS: frozenset[tuple[str, int]] = frozenset({("line", 1), ("polyline", 1)})
# Modify tools that pick a corner point (the others pick an entity)
_POINT_PICK_TOOLS = frozenset({"fillet", "chamfer"})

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
    entity_id: str | None  # an entity id, or a point id when the click was on a sketch point
    additive: bool = False


@dataclass(frozen=True, slots=True)
class ModifyAction:
    kind: str  # one of MODIFY_TOOLS
    target: str  # entity id (trim / extend / offset / mirror axis) or corner point id (fillet / chamfer)
    pos: Point2  # the pick position (trim piece, extend end, offset side)
    value: float | None = None  # fillet radius / chamfer or offset distance, mm


SketchAction = DrawAction | DimensionAction | SelectAction | ModifyAction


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


POLYGON_SIDES_MIN, POLYGON_SIDES_MAX = 3, 64


def clamp_sides(n: float) -> int:
    """A polygon side count limited to 3..64."""
    return int(max(POLYGON_SIDES_MIN, min(POLYGON_SIDES_MAX, int(round(n)))))


class SketchToolState:
    """Active tool + clicks in progress. Pure logic; reads geometry from the session it is given."""

    def __init__(self, *, grid_step_mm: float = 1.0, grid_snap: bool = True) -> None:
        self.tool: str = SELECT
        self.pending: list[ClickInfo] = []
        self.pending_dim_point: str | None = None
        self.pending_dim_line: str | None = None
        # Dimension tool: the line / circle / arc just dimensioned on its own; a click on a second curve
        # turns the pick into a distance (a circle / arc standing for its center) while its value is open
        self.dim_followup: str | None = None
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
        self.arc_mode = False  # polyline: next segment is a tangent arc
        self.chain_ref: str | None = None  # polyline: entity the next segment continues from
        self.polygon_sides = 6
        # Modify tool values (mm); a typed HUD value replaces them for later picks
        self.values: dict[str, float] = {"fillet": 2.0, "chamfer": 1.0, "offset": 2.0}

    # -- tool switching ---------------------------------------------------------

    def set_tool(self, tool: str) -> None:
        t = tool.strip().lower()
        if t not in SKETCH_TOOLS:
            raise ValueError(f"Unknown sketch tool: {tool!r}")
        self.tool = t
        self.clear_pending()

    def clear_pending(self) -> None:
        self.pending.clear()
        self.chain_ref = None
        self.pending_dim_point = None
        self.pending_dim_line = None
        self.dim_followup = None
        self.typed = {}
        self.hud.configure(())
        self.hud.clear()

    def end_dimension_pick(self) -> None:
        """The window committed or cancelled the Dimension tool's value: the next click starts afresh."""
        self.dim_followup = None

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
            return "Select: click a line, circle or point (Ctrl = add to selection), Delete removes it."
        if self.tool == DIMENSION:
            if self.pending_dim_line:
                return "Dimension: click a second line for the angle between them (Esc cancels)."
            if self.pending_dim_point:
                return (
                    "Dimension: click a second point (distance), a line (point-to-line distance) or a circle / arc "
                    "(distance to its center); Esc cancels."
                )
            if self.dim_followup:
                return (
                    "Dimension: type the value (Enter), or click another line / circle / arc for the distance "
                    "between them (circles and arcs count from their center)."
                )
            return (
                "Dimension: click a line (length), circle (diameter), arc (radius), a point then a point / line "
                "(distance), or Shift+click a line then another line (angle)."
            )
        modify_prompts = {
            "trim": "Trim: click the piece of a line / arc / circle to remove (Esc = Select).",
            "extend": "Extend: click near the end of a line / arc to extend it to the next curve.",
            "fillet": "Fillet: click a corner where two lines meet (type R for the radius).",
            "chamfer": "Chamfer: click a corner where two lines meet (type D for the distance).",
            "offset": "Offset: click the selection or a chain on the side to offset to (type D for the distance).",
            "mirror": "Mirror: click the line to mirror the selection about.",
        }
        if self.tool in modify_prompts:
            return modify_prompts[self.tool]
        if self.tool == "polyline" and self.pending:
            mode = "tangent arc" if self._kind() == "tangent_arc" else "line"
            return (
                f"Polyline ({mode}): click the next point; A toggles line / tangent arc, Enter or Esc ends the chain."
                + (" Type a value (Tab = next field)." if self.hud.visible else "")
            )
        if self.tool == "spline":
            return "Spline: click through points; Enter finishes, clicking the first point closes it (Esc cancels)."
        names = {
            ("line", 0): "start point", ("line", 1): "end point (Shift = H/V)",
            ("polyline", 0): "start point",
            ("center_rectangle", 0): "center", ("center_rectangle", 1): "corner",
            ("polygon", 0): "center", ("polygon", 1): f"first vertex ({self.polygon_sides} sides; type N to change)",
            ("ellipse", 0): "center", ("ellipse", 1): "end of the first axis", ("ellipse", 2): "a point setting the other axis",
            ("rectangle", 0): "first corner", ("rectangle", 1): "opposite corner",
            ("circle", 0): "center", ("circle", 1): "rim point",
            ("arc", 0): "start point", ("arc", 1): "end point (Shift = H/V)", ("arc", 2): "a point on the arc",
            ("slot", 0): "first cap center", ("slot", 1): "second cap center (Shift = H/V)", ("slot", 2): "side point (width)",
        }
        step = len(self.pending)
        tail = " Type a value (Tab = next field, Enter = place)." if self.hud.visible else ""
        title = self.tool.replace("_", " ").title()
        return f"{title}: click the {names.get((self.tool, step), 'next point')} (Ctrl = no snap, Esc cancels).{tail}"

    # -- snapping -----------------------------------------------------------------

    def _grid(self, value: float) -> float:
        return draw_tools.snap_to_grid(value, self.grid_step_mm) if self.grid_snap else float(value)

    def snap_index(self, session: SketchEditSession) -> SnapIndex:
        key = (id(session.sketch), session.revision)
        if self._index is None or self._index_key != key:
            self._index = SnapIndex(session.sketch)
            self._index_key = key
        return self._index

    def _kind(self) -> str:
        """The shape the next click builds: the tool, or "tangent_arc" for a polyline in arc mode."""
        if self.tool == "polyline" and self.arc_mode and self.chain_ref is not None and self.pending:
            return "tangent_arc"
        return self.tool

    def _role(self, step: int) -> str:
        roles = draw_tools.SKETCH_TOOL_STEPS.get(self._kind(), ())
        return roles[step] if step < len(roles) else "point"

    def _step_fields(self) -> tuple[hud_mod.HudField, ...]:
        if self.tool in (SELECT, DIMENSION):
            return ()
        if self.tool in MODIFY_TOOLS:
            return hud_mod.hud_fields(self.tool, 0)
        return hud_mod.hud_fields(self._kind(), len(self.pending))

    def toggle_arc(self) -> bool:
        """Polyline: switch the next segment between line and tangent arc (A). Returns the new arc mode."""
        self.arc_mode = not self.arc_mode
        self.hud.configure(self._step_fields())
        return self.arc_mode

    def _tangent_dir(self, session: SketchEditSession) -> Point2 | None:
        if self._kind() != "tangent_arc" or self.chain_ref is None or not self.pending:
            return None
        pid = self.pending[0].snap_point_id
        if pid is None or self.chain_ref not in session.sketch.entities:
            return None
        return segment_exit_direction(session.sketch, self.chain_ref, pid)

    def _typed_values(self) -> dict[str, float]:
        return self.hud.locked(self.mm_per_display_unit)

    def _typed_position_values(self) -> dict[str, float]:
        """Typed values that place the click (counts such as a polygon's N do not)."""
        return {k: v for k, v in self._typed_values().items() if k != "sides"}

    def effective_sides(self) -> int:
        """The polygon side count in effect: a typed N (3..64), else the current count."""
        v = self.hud.raw_value("sides") if any(f.key == "sides" for f in self.hud.fields) else None
        if v is not None and v >= POLYGON_SIDES_MIN and float(v).is_integer():
            return clamp_sides(v)
        return self.polygon_sides

    def adjust_polygon_sides(self, delta: int) -> bool:
        """+/- or the mouse wheel while drawing a polygon: change the side count by ``delta`` (3..64)."""
        if self.tool != "polygon":
            return False
        self.polygon_sides = clamp_sides(self.effective_sides() + int(delta))
        self.hud.texts.pop("sides", None)  # the HUD shows the new live count
        return True

    def resolve(
        self, session: SketchEditSession, raw: Point2, *, tol_mm: float, shift: bool = False, ctrl: bool = False
    ) -> tuple[ClickInfo, str]:
        """Resolve the next draw click of the active tool. Returns (click, snap kind)."""
        step = len(self.pending)
        kind = self._kind()
        role = self._role(step)
        rx, ry = float(raw[0]), float(raw[1])
        self.last_inference = None

        # Locked HUD values decide the position (inference does not apply to a typed click)
        self.hud.configure(self._step_fields())
        typed = self._typed_position_values()
        if typed and self.pending:
            pos = hud_mod.apply_typed(kind, step, [c.pos for c in self.pending], (rx, ry), typed)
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
                allow_direction=(kind, step) in _SEGMENT_STEPS,
                allow_hv=draw_tools.step_allows_hv(kind, step),
                shift=shift,
                recent_lines=tuple(self._recent_lines),
                grid_step=self.grid_step_mm,
                grid_snap=self.grid_snap,
            )
            self.last_inference = inf
            return ClickInfo(inf.pos, snap_point_id=inf.point_id, hv=inf.hv, inferred=inf.constraints), _compat_kind(inf)

        if role == "minor" and len(self.pending) >= 2:
            # ellipse: only the distance from the first axis matters; snap it to the grid
            minor = draw_tools.ellipse_minor_point(self.pending[0].pos, self.pending[1].pos, (rx, ry))
            cx, cy = self.pending[0].pos
            b = math.hypot(minor[0] - cx, minor[1] - cy)
            if b <= 1e-12 or not self.grid_snap:
                return ClickInfo(minor), ""
            k = max(self._grid(b), self.grid_step_mm) / b
            return ClickInfo((cx + (minor[0] - cx) * k, cy + (minor[1] - cy) * k)), "grid"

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
        """Type into the active HUD field (while a shape is in progress, or a modify tool's value). True when consumed."""
        if not self._hud_live():
            return False
        self.hud.configure(self._step_fields())
        ok = self.hud.type_text(text)
        if ok and self.tool == "polygon":
            self.polygon_sides = self.effective_sides()  # a valid typed N updates the preview live
        return ok

    def _hud_live(self) -> bool:
        return bool(self.pending) or self.tool in MODIFY_TOOLS

    def hud_backspace(self) -> bool:
        ok = self._hud_live() and self.hud.backspace()
        if ok and self.tool == "polygon":
            self.polygon_sides = self.effective_sides()
        return ok

    def hud_tab(self, backwards: bool = False) -> bool:
        if not self._hud_live() or not self.hud.visible:
            return False
        self.hud.tab(backwards)
        return True

    def hud_enter(self, session: SketchEditSession) -> SketchAction | None:
        """Enter: place the click at the last cursor position (with the typed values applied). With nothing
        typed it finishes a spline / ends a polyline chain."""
        if self.tool in MODIFY_TOOLS:
            v = self._typed_values()
            if v:  # keep the typed value for the next picks
                self.values[self.tool] = next(iter(v.values()))
                self.hud.clear()
            return None
        if not self.pending or self.last_raw is None:
            return None
        if not self.hud.typing and self.tool in draw_tools.MULTI_CLICK_TOOLS and (self.tool == "spline" or self.chain_ref):
            return self.finish(session)
        return self.click(session, self.last_raw, tol_mm=self.last_tol_mm, shift=self.last_shift)

    def finish(self, session: SketchEditSession) -> SketchAction | None:
        """Complete a multi-click tool: a spline with its points so far; ends a polyline chain."""
        if self.tool == "spline" and len(self.pending) >= 2:
            action = DrawAction("spline", tuple(self.pending))
            self.clear_pending()
            return action
        if self.tool == "polyline":
            self.clear_pending()
        return None

    def on_applied(self, session: SketchEditSession, action: SketchAction, outcome: EditOutcome) -> None:
        """The window applied ``action``: a polyline continues from the end of the segment it drew."""
        if self.tool != "polyline" or not isinstance(action, DrawAction):
            return
        if not outcome.ok or not outcome.entity_ids:
            self.pending = [action.clicks[0]]  # retry this segment from the same start
            return
        eid = outcome.entity_ids[0]
        ent = session.sketch.entities.get(eid)
        if ent is None or not hasattr(ent, "end_id"):
            return
        end = session.sketch.points[ent.end_id]
        self.pending = [ClickInfo((end.x, end.y), snap_point_id=ent.end_id)]
        self.chain_ref = eid
        self.typed = {}
        self.hud.configure(self._step_fields())
        self.hud.clear()

    def hud_view(self, session: SketchEditSession, pos: Point2) -> HudView | None:
        fields = self._step_fields()
        if not fields or not self._hud_live():
            return None
        self.hud.configure(fields)
        if self.tool in MODIFY_TOOLS:
            live = {f.key: self.values[self.tool] for f in fields}
        else:
            live = hud_mod.measure(self._kind(), len(self.pending), [c.pos for c in self.pending], pos)
            if self._kind() == "polygon":
                live["sides"] = float(self.polygon_sides)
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
            return SelectAction(self.select_target(session, raw, tol_mm), additive=ctrl)

        if self.tool == DIMENSION:
            return self._dimension_click(session, raw, tol_mm, shift)

        if self.tool in MODIFY_TOOLS:
            return self._modify_click(session, raw, tol_mm)

        # Spline: clicking its first point again closes it
        if self.tool == "spline" and len(self.pending) >= 3 and not ctrl:
            first = self.pending[0].pos
            if math.hypot(raw[0] - first[0], raw[1] - first[1]) <= tol_mm:
                action = DrawAction("spline", tuple(self.pending), (("closed", 1.0),))
                self.clear_pending()
                return action

        self.last_raw = (float(raw[0]), float(raw[1]))
        self.last_tol_mm = float(tol_mm)
        self.last_shift = bool(shift)
        # Values typed for this step are locked into the shape (they become dimensions)
        kind = self._kind()
        self.hud.configure(self._step_fields())
        step_typed = self._typed_values() if self.pending else {}
        click, _ = self.resolve(session, raw, tol_mm=tol_mm, shift=shift, ctrl=ctrl)
        self.pending.append(click)
        self.typed.update(step_typed)
        if self.tool == "spline":
            self.hud.configure(())
            return None
        if len(self.pending) < draw_tools.draw_points_required(kind):
            self.hud.configure(self._step_fields())
            self.hud.clear()
            return None
        clicks = list(self.pending)
        if kind == "tangent_arc" and self.chain_ref is not None:
            start = clicks[0]
            clicks[0] = ClickInfo(
                start.pos, snap_point_id=start.snap_point_id, hv=start.hv,
                inferred=(InferredConstraint("tangent", self.chain_ref, "segment"),),
            )
        typed = dict(self.typed)
        if kind == "polygon":
            if "sides" in typed:
                self.polygon_sides = clamp_sides(typed["sides"])
            typed["sides"] = float(self.polygon_sides)
        # typed values keep the HUD field order (so a line's length is named before its angle)
        action = DrawAction(kind, tuple(clicks), tuple(typed.items()))
        self.pending.clear()  # a polyline continues in on_applied
        self.typed = {}
        self.hud.configure(())
        self.hud.clear()
        return action

    def _modify_click(self, session: SketchEditSession, raw: Point2, tol_mm: float) -> SketchAction | None:
        typed = self._typed_values()
        if typed:
            self.values[self.tool] = next(iter(typed.values()))
            self.hud.clear()
        pos = (float(raw[0]), float(raw[1]))
        value = self.values.get(self.tool)
        if self.tool in _POINT_PICK_TOOLS:
            hit = session.nearest_point(raw, tol_mm)
            return ModifyAction(self.tool, hit[0], pos, value) if hit is not None else None
        eid = session.nearest_entity(raw, tol_mm)
        if eid is None:
            return None
        if self.tool == "mirror" and not isinstance(session.sketch.entities.get(eid), SketchLine):
            return None
        return ModifyAction(self.tool, eid, pos, value)

    @staticmethod
    def select_target(session: SketchEditSession, raw: Point2, tol_mm: float) -> str | None:
        """What a Select click picks: a sketch point close to the cursor, else the nearest entity."""
        hit = session.nearest_point(raw, 0.6 * tol_mm)
        if hit is not None:
            return hit[0]
        return session.nearest_entity(raw, tol_mm)

    def _dimension_click(self, session: SketchEditSession, raw: Point2, tol_mm: float, shift: bool) -> SketchAction | None:
        sk = session.sketch
        # picks made before an edit / undo that removed them are forgotten (no stale ids in a request)
        if self.pending_dim_point is not None and self.pending_dim_point not in sk.points:
            self.pending_dim_point = None
        if self.pending_dim_line is not None and self.pending_dim_line not in sk.entities:
            self.pending_dim_line = None
        if self.dim_followup is not None and self.dim_followup not in sk.entities:
            self.dim_followup = None
        if self.pending_dim_line is not None:
            eid = session.nearest_entity(raw, tol_mm)
            if eid is None or eid == self.pending_dim_line or not isinstance(sk.entities.get(eid), SketchLine):
                return None
            first, self.pending_dim_line = self.pending_dim_line, None
            return DimensionAction(DimensionRequest("angle", (first, eid)))
        followup, self.dim_followup = self.dim_followup, None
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
        if self.pending_dim_point is not None and isinstance(ent, (SketchLine, SketchCircle, SketchArc)):
            first, self.pending_dim_point = self.pending_dim_point, None
            if isinstance(ent, SketchLine):
                if first in (ent.start_id, ent.end_id):
                    return None
                return DimensionAction(DimensionRequest("point_line_distance", (first, eid)))
            # point then circle / arc: the distance to its center (nothing on the center itself)
            if first == ent.center_id:
                return None
            return DimensionAction(DimensionRequest("distance", (first, ent.center_id)))
        self.pending_dim_point = None
        if followup is not None and followup != eid and not shift:
            pair = self._curve_pair_request(sk, followup, eid)
            if pair is not None:
                return pair
        if isinstance(ent, SketchLine):
            if shift:
                self.pending_dim_line = eid
                return None
            self.dim_followup = eid
            return DimensionAction(DimensionRequest("line_length", (eid,)))
        if isinstance(ent, SketchCircle):
            self.dim_followup = eid
            return DimensionAction(DimensionRequest("diameter", (eid,)))
        if isinstance(ent, SketchArc):
            self.dim_followup = eid
            return DimensionAction(DimensionRequest("radius", (eid,)))
        return None

    @staticmethod
    def _curve_pair_request(sk, first_id: str, second_id: str) -> SketchAction | None:
        """The distance for a second curve picked right after a single-curve dimension (circles / arcs count
        from their center). None when the pair has no distance -- line + line (the new line's length), or a
        center that lies on the line / on the other center (a zero distance): the new curve's own dimension."""
        a, b = sk.entities.get(first_id), sk.entities.get(second_id)
        round_types = (SketchCircle, SketchArc)
        eps = 1e-6  # mm
        if isinstance(a, round_types) and isinstance(b, round_types):
            pa, pb = sk.points[a.center_id], sk.points[b.center_id]
            if math.hypot(pa.x - pb.x, pa.y - pb.y) <= eps:
                return None  # concentric
            return DimensionAction(DimensionRequest("distance", (a.center_id, b.center_id)))
        if isinstance(a, round_types) and isinstance(b, SketchLine):
            center, line = a.center_id, b
        elif isinstance(a, SketchLine) and isinstance(b, round_types):
            center, line = b.center_id, a
        else:
            return None
        c, p0, p1 = sk.points[center], sk.points[line.start_id], sk.points[line.end_id]
        dx, dy = p1.x - p0.x, p1.y - p0.y
        length = math.hypot(dx, dy)
        if center in (line.start_id, line.end_id) or (
            length > eps and abs(dx * (c.y - p0.y) - dy * (c.x - p0.x)) / length <= eps
        ):
            return None  # the center lies on the line: the distance is zero
        return DimensionAction(DimensionRequest("point_line_distance", (center, line.id)))

    def hover(
        self, session: SketchEditSession, raw: Point2, *, tol_mm: float, shift: bool = False, ctrl: bool = False
    ) -> PreviewState:
        """Live preview for the cursor position (sketch mm)."""
        self.last_raw = (float(raw[0]), float(raw[1]))
        self.last_tol_mm = float(tol_mm)
        self.last_shift = bool(shift)
        if self.tool == SELECT:
            target = self.select_target(session, raw, tol_mm)
            if target is not None and target in session.sketch.points:
                return PreviewState(snap_marker=(session.sketch.points[target].x, session.sketch.points[target].y), snap_kind="point")
            return PreviewState(hover_entity_id=target)
        if self.tool == DIMENSION:
            hit = session.nearest_point(raw, tol_mm)
            if hit is not None:
                return PreviewState(snap_marker=hit[1], snap_kind="point")
            return PreviewState(hover_entity_id=session.nearest_entity(raw, tol_mm))
        if self.tool in MODIFY_TOOLS:
            hud = self.hud_view(session, (float(raw[0]), float(raw[1])))
            if self.tool in _POINT_PICK_TOOLS:
                hit = session.nearest_point(raw, tol_mm)
                return PreviewState(snap_marker=hit[1] if hit else None, snap_kind="point" if hit else "", hud=hud)
            return PreviewState(hover_entity_id=session.nearest_entity(raw, tol_mm), hud=hud)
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
            polylines=draw_tools.preview_polylines(
                self._kind(), pts, sides=self.effective_sides(), tangent=self._tangent_dir(session)
            ),
            snap_marker=marker,
            snap_kind=kind,
            glyph=glyph,
            guides=guides,
            hud=self.hud_view(session, click.pos),
        )
