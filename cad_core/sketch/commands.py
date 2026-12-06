"""GUI-free sketch command registry (discoverability, Phase 3A.5 hand-test feedback).

One table describes every sketch command the UI offers -- its name, group (Draw / Modify / Constrain /
Dimension / Sketch), keyboard shortcut, a one-line how-to and an icon key -- so the grouped tool panel,
rich tooltips, the command prompt line, the right-click menu and the cheat sheet all say the same thing.

Constraint commands work both ways:

* **preselect, then the tool**: ``match_constraint(kind, categories)`` says whether the selection is a
  complete set of references for ``kind`` (it is applied at once) or a valid start (picking continues);
* **tool, then pick**: ``ConstraintPick`` collects references click by click, ignores picks that do not
  fit (with a hint), applies automatically when the set is complete, and produces the prompt line text
  (``"Equal: select 2 lines or circles (1/2 selected)... Enter to apply, Esc to cancel"``).

``valid_actions`` lists the constraints and dimensions that fit a selection (the right-click menu), and
``describe_ref`` / ``describe_constraint`` name geometry and constraints for hover tooltips.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from cad_core.sketch.constraints import HorizontalConstraint, VerticalConstraint
from cad_core.sketch.editor import DimensionRequest, constraint_references
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchEllipse, SketchLine, SketchSpline
from cad_core.sketch.solver import Sketch

GROUPS = ("Draw", "Modify", "Constrain", "Dimension", "Sketch")

POINT, LINE, CIRCLE, ELLIPSE, OTHER = "point", "line", "circle", "ellipse", "other"


@dataclass(frozen=True, slots=True)
class CommandInfo:
    key: str  # tool / constraint / command id
    name: str  # button text
    group: str  # one of GROUPS
    shortcut: str  # "" when none
    howto: str  # one-line how-to (tooltip, prompt)
    icon: str  # icon key (drawn by the Qt side)


def _c(key: str, name: str, group: str, shortcut: str, howto: str, icon: str | None = None) -> CommandInfo:
    return CommandInfo(key, name, group, shortcut, howto, icon or key)


SKETCH_COMMANDS: dict[str, CommandInfo] = {
    c.key: c
    for c in (
        # Draw
        _c("line", "Line", "Draw", "L", "Click the start point, then the end point. Type a length / angle to set them."),
        _c("polyline", "Polyline", "Draw", "P", "Click point after point; A switches to a tangent arc, Enter ends the chain."),
        _c("rectangle", "Rectangle", "Draw", "R", "Click one corner, then the opposite corner (or type width / height)."),
        _c("center_rectangle", "Center Rect", "Draw", "", "Click the center, then a corner."),
        _c("circle", "Circle", "Draw", "C", "Click the center, then a point on the rim (or type the diameter)."),
        _c("arc", "Arc", "Draw", "A", "Click the start, the end, then a point the arc passes through."),
        _c("polygon", "Polygon", "Draw", "", "Click the center, then a corner; type N or press +/- for the side count."),
        _c("ellipse", "Ellipse", "Draw", "", "Click the center, the end of one axis, then a point setting the other axis."),
        _c("spline", "Spline", "Draw", "", "Click through points; Enter finishes, clicking the first point closes it."),
        _c("slot", "Slot", "Draw", "", "Click both cap centers, then a point setting the width."),
        # Modify
        _c("trim", "Trim", "Modify", "T", "Click the piece of a line / arc / circle to cut away."),
        _c("extend", "Extend", "Modify", "", "Click near the end of a line / arc to stretch it to the next curve."),
        _c("fillet", "Fillet", "Modify", "", "Type the radius, then click a corner where two lines meet."),
        _c("chamfer", "Chamfer", "Modify", "", "Type the distance, then click a corner where two lines meet."),
        _c("offset", "Offset", "Modify", "O", "Type the distance, then click the chain on the side to offset to."),
        _c("mirror", "Mirror", "Modify", "", "Select geometry, then click the line to mirror it about."),
        _c("construction", "Construction", "Modify", "X", "Select geometry, then press X: it becomes a reference (not part of the profile)."),
        _c("linear_pattern", "Linear Pattern", "Modify", "", "Select geometry, then choose the count and spacing."),
        _c("circular_pattern", "Circular Pattern", "Modify", "", "Select geometry, then choose the count and angle (around the origin)."),
        # Constrain
        _c("coincident", "Coincident", "Constrain", "", "Join 2 points, or put a point on a line / circle."),
        _c("horizontal", "Horizontal", "Constrain", "", "Make a line horizontal, or line up 2 points horizontally."),
        _c("vertical", "Vertical", "Constrain", "", "Make a line vertical, or line up 2 points vertically."),
        _c("parallel", "Parallel", "Constrain", "", "Make 2 lines parallel."),
        _c("perpendicular", "Perpendicular", "Constrain", "", "Make 2 lines meet at 90 degrees."),
        _c("tangent", "Tangent", "Constrain", "", "Make a line and a circle / arc (or 2 circles) touch smoothly."),
        _c("equal", "Equal", "Constrain", "", "Give 2 lines the same length, or 2 circles the same size."),
        _c("concentric", "Concentric", "Constrain", "", "Give 2 circles / arcs the same center."),
        _c("midpoint", "Midpoint", "Constrain", "", "Put a point at the middle of a line."),
        _c("fix", "Fix", "Constrain", "", "Lock points (or the points of geometry) where they are."),
        _c("symmetric", "Symmetric", "Constrain", "", "Mirror 2 points (or 2 lines / circles) about a line: pick the line last."),
        # Dimension
        _c("dimension", "Dimension", "Dimension", "D",
           "Click a line (length), circle (diameter), arc (radius), 2 points (distance), or Shift+click 2 lines (angle)."),
        # Sketch
        _c("select", "Select", "Sketch", "Esc", "Click to select (Ctrl adds), drag on geometry to move it, drag on empty space to window-select."),
        _c("look_at", "Look At", "Sketch", "N", "View straight down onto the sketch plane."),
        _c("grid_snap", "Grid Snap", "Sketch", "", "Snap clicks to the grid when nothing else is close."),
        _c("undo", "Undo", "Sketch", "Ctrl+Z", "Undo the last sketch edit."),
        _c("redo", "Redo", "Sketch", "Ctrl+Y", "Redo."),
        _c("delete", "Delete", "Sketch", "Del", "Delete the selected geometry / constraints."),
        _c("finish", "Finish Sketch", "Sketch", "", "Keep the sketch and return to the 3D model."),
        _c("cancel", "Cancel Sketch", "Sketch", "", "Throw the sketch changes away."),
    )
}

CONSTRAINT_COMMANDS = tuple(k for k, c in SKETCH_COMMANDS.items() if c.group == "Constrain")


def rich_tooltip(key: str) -> str:
    """HTML tooltip: name, shortcut, one-line how-to."""
    c = SKETCH_COMMANDS[key]
    sc = f" <span style='color:#E8D58A'>({c.shortcut})</span>" if c.shortcut else ""
    return f"<b>{c.name}</b>{sc}<br>{c.howto}"


# ---------------------------------------------------------------------------
# Constraint reference matching
# ---------------------------------------------------------------------------


def classify_ref(sketch: Sketch, ref: str) -> str:
    """POINT, LINE, CIRCLE (circle or arc), ELLIPSE or OTHER."""
    if ref in sketch.points:
        return POINT
    ent = sketch.entities.get(ref)
    if isinstance(ent, SketchLine):
        return LINE
    if isinstance(ent, (SketchCircle, SketchArc)):
        return CIRCLE
    if isinstance(ent, SketchEllipse):
        return ELLIPSE
    return OTHER


NEEDS: dict[str, str] = {
    "coincident": "2 points, or a point and a line / circle",
    "horizontal": "a line, or 2 points",
    "vertical": "a line, or 2 points",
    "parallel": "2 lines",
    "perpendicular": "2 lines",
    "tangent": "a line and a circle / arc, or 2 circles / arcs",
    "equal": "2 lines or circles",
    "concentric": "2 circles / arcs",
    "midpoint": "a point and a line",
    "fix": "a point or geometry",
    "symmetric": "2 points (or 2 lines / circles), then the mirror line",
}


def target_count(kind: str, cats: Sequence[str]) -> int:
    """How many picks complete ``kind`` given the picks so far (for "(n/N selected)")."""
    if kind in ("horizontal", "vertical"):
        return 1 if (cats and cats[0] == LINE) else 2
    if kind == "fix":
        return 1
    if kind == "symmetric":
        return 3
    return 2


def match_constraint(kind: str, cats: Sequence[str]) -> str:
    """"complete" (apply), "partial" (a valid start: keep picking) or "invalid" for picks ``cats``."""
    cats = list(cats)
    n = len(cats)
    np_, nl, nc, ne = cats.count(POINT), cats.count(LINE), cats.count(CIRCLE), cats.count(ELLIPSE)
    if n == 0:
        return "partial"
    if OTHER in cats and kind != "fix":
        return "invalid"
    if kind == "coincident":
        if n == 2 and (np_ == 2 or (np_ == 1 and nl + nc == 1)):
            return "complete"
        return "partial" if n == 1 and ne == 0 else "invalid"
    if kind in ("horizontal", "vertical"):
        if nl == n:
            return "complete"
        if np_ == n:
            return "complete" if n == 2 else ("partial" if n == 1 else "invalid")
        return "invalid"
    if kind == "parallel":
        return "invalid" if nl != n else ("complete" if n >= 2 else "partial")
    if kind == "perpendicular":
        return "invalid" if nl != n or n > 2 else ("complete" if n == 2 else "partial")
    if kind == "tangent":
        if np_ or ne or n > 2 or (n == 2 and nc == 0):
            return "invalid"
        return "complete" if n == 2 else "partial"
    if kind == "equal":
        if np_ or ne or (nl and nc):
            return "invalid"
        return "complete" if n >= 2 else "partial"
    if kind == "concentric":
        if np_ or nl:
            return "invalid"
        return "complete" if n >= 2 else "partial"
    if kind == "midpoint":
        if n > 2 or np_ > 1 or nl > 1 or nc or ne:
            return "invalid"
        return "complete" if n == 2 else "partial"
    if kind == "fix":
        return "complete"
    if kind == "symmetric":
        if n > 3 or ne:
            return "invalid"
        if np_:
            # two points + the axis line (any order)
            if np_ > 2 or nc or nl > 1:
                return "invalid"
            return "complete" if (np_ == 2 and nl == 1) else "partial"
        # two lines / two circles, then the axis line (last)
        if n < 3:
            return "partial" if (nl == n or nc == n) else "invalid"
        pair = cats[:2]
        if cats[2] == LINE and (pair == [LINE, LINE] or pair == [CIRCLE, CIRCLE]):
            return "complete"
        return "invalid"
    return "invalid"


@dataclass
class ConstraintPick:
    """"Tool first, then pick": collects references for one constraint command."""

    kind: str
    refs: list[str] = field(default_factory=list)
    cats: list[str] = field(default_factory=list)
    message: str = ""  # feedback on the last pick (e.g. why it was ignored)

    @classmethod
    def start(cls, sketch: Sketch, kind: str, preselected: Sequence[str] = ()) -> ConstraintPick:
        """Begin picking, keeping the preselected references that fit (in selection order)."""
        pick = cls(kind)
        for ref in preselected:
            pick.try_add(sketch, ref)
        pick.message = ""
        return pick

    @property
    def title(self) -> str:
        return SKETCH_COMMANDS[self.kind].name

    @property
    def complete(self) -> bool:
        return bool(self.refs) and match_constraint(self.kind, self.cats) == "complete"

    @property
    def ready(self) -> bool:
        """Complete *and* at the usual count: apply without waiting for Enter."""
        return self.complete and len(self.refs) >= target_count(self.kind, self.cats)

    def try_add(self, sketch: Sketch, ref: str | None) -> str:
        """Pick ``ref``: "added", "removed" (picked again), "rejected" (does not fit) or "none" (empty)."""
        if ref is None:
            self.message = f"Nothing there: pick {NEEDS[self.kind]}."
            return "none"
        if ref in self.refs:
            i = self.refs.index(ref)
            del self.refs[i]
            del self.cats[i]
            self.message = ""
            return "removed"
        cat = classify_ref(sketch, ref)
        if match_constraint(self.kind, [*self.cats, cat]) == "invalid":
            self.message = f"{self.title} can't use a {cat} here: pick {NEEDS[self.kind]}."
            return "rejected"
        self.refs.append(ref)
        self.cats.append(cat)
        self.message = ""
        return "added"

    def prompt(self) -> str:
        n, total = len(self.refs), max(target_count(self.kind, self.cats), len(self.refs))
        tail = "Enter to apply, Esc to cancel" if self.complete else "Esc to cancel"
        msg = f" {self.message}" if self.message else ""
        return f"{self.title}: select {NEEDS[self.kind]} ({n}/{total} selected)... {tail}.{msg}"


# ---------------------------------------------------------------------------
# Right-click menu: what fits the selection
# ---------------------------------------------------------------------------


def valid_constraints(sketch: Sketch, refs: Sequence[str]) -> list[str]:
    """Constraint kinds the selection is a complete reference set for (selection order counts)."""
    cats = [classify_ref(sketch, r) for r in refs]
    if not refs:
        return []
    kinds = [k for k in CONSTRAINT_COMMANDS if match_constraint(k, cats) == "complete"]
    # A line that is already horizontal / vertical can take neither again (redundant or conflicting)
    hv_lines = {c.line_id for c in sketch.constraints if isinstance(c, (HorizontalConstraint, VerticalConstraint))}
    if any(r in hv_lines for r in refs):
        kinds = [k for k in kinds if k not in ("horizontal", "vertical")]
    return kinds


def valid_dimensions(sketch: Sketch, refs: Sequence[str]) -> list[DimensionRequest]:
    """Dimensions that fit the selection: length, diameter, radius, distance, point-line, angle."""
    cats = [classify_ref(sketch, r) for r in refs]
    if len(refs) == 1:
        ent = sketch.entities.get(refs[0])
        if isinstance(ent, SketchLine):
            return [DimensionRequest("line_length", (refs[0],))]
        if isinstance(ent, SketchCircle):
            return [DimensionRequest("diameter", (refs[0],))]
        if isinstance(ent, SketchArc):
            return [DimensionRequest("radius", (refs[0],))]
        return []
    if len(refs) == 2:
        if cats == [POINT, POINT]:
            return [DimensionRequest("distance", tuple(refs))]
        if sorted(cats) == [LINE, POINT]:
            pt = refs[cats.index(POINT)]
            ln = refs[cats.index(LINE)]
            line = sketch.entities[ln]
            if pt in (line.start_id, line.end_id):  # type: ignore[attr-defined]
                return []
            return [DimensionRequest("point_line_distance", (pt, ln))]
        if cats == [LINE, LINE]:
            return [DimensionRequest("angle", tuple(refs))]
    return []


DIMENSION_TITLES = {
    "line_length": "Length", "diameter": "Diameter", "radius": "Radius", "distance": "Distance",
    "point_line_distance": "Distance to Line", "angle": "Angle",
}


# ---------------------------------------------------------------------------
# Hover names
# ---------------------------------------------------------------------------


def pretty_id(ref: str) -> str:
    """``line_3`` -> ``Line 3``, ``pt_12`` -> ``Point 12``, ``origin`` -> ``Origin``."""
    m = re.fullmatch(r"([A-Za-z]+)_?(\d*)", ref)
    if not m:
        return ref
    word = {"pt": "Point", "point": "Point"}.get(m.group(1).lower(), m.group(1).title())
    return f"{word} {m.group(2)}".strip()


def describe_ref(sketch: Sketch, ref: str, constrained_ids: set[str] | frozenset[str] = frozenset()) -> str:
    """Hover text for a point or entity: ``Line 3 -- fully constrained`` / ``Circle 2 -- free (construction)``."""
    if ref in sketch.points:
        p = sketch.points[ref]
        return f"{pretty_id(ref)} ({p.x:.4g}, {p.y:.4g})"
    ent = sketch.entities.get(ref)
    if ent is None:
        return ref
    kind = {SketchLine: "Line", SketchCircle: "Circle", SketchArc: "Arc", SketchEllipse: "Ellipse", SketchSpline: "Spline"}
    name = pretty_id(ref)
    word = kind.get(type(ent), "")
    if word and not name.startswith(word):
        name = f"{word} ({name})"
    state = "fully constrained" if ref in constrained_ids else "free to move"
    return f"{name} — {state}" + (" (construction)" if ent.construction else "")


_CONSTRAINT_NAMES = {
    "PointOnLine": "Point on Line", "PointOnCircle": "Point on Circle", "FixedPoint": "Fix",
    "HorizontalPoints": "Horizontal", "VerticalPoints": "Vertical", "LineLength": "Length",
    "DirectionAngle": "Angle to X", "PointLineDistance": "Distance to Line",
}
_SEP = {"Parallel": " ∥ ", "Perpendicular": " ⊥ "}


def describe_constraint(sketch: Sketch, c: object) -> str:
    """Hover text for a constraint glyph: ``Parallel: Line 2 ∥ Line 5``."""
    raw = type(c).__name__.replace("Constraint", "")
    title = _CONSTRAINT_NAMES.get(raw, re.sub(r"(?<!^)(?=[A-Z])", " ", raw))
    p_refs, e_refs = constraint_references(c)  # type: ignore[arg-type]
    names = [pretty_id(e) for e in sorted(e_refs)] + [pretty_id(p) for p in sorted(p_refs)]
    return f"{title}: " + _SEP.get(title, ", ").join(names) if names else title
