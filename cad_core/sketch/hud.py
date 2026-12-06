"""GUI-free typed-value entry ("HUD") for sketch draw tools (Phase 3A.5).

While a shape is in progress the HUD offers the fields of the current click step (e.g. a line's length and
angle). Typing a number fills the active field and *locks* it; Tab moves to the next field; Enter (or a
mouse click) commits the click. Locked values constrain where the click lands -- the cursor only controls
the free ones -- and become driving dimensions of the new shape (see ``editor.add_shape(typed=...)``).

Values are typed in display units (mm or inch; angles in degrees, counts as integers). ``parse_number``
accepts decimals and simple fractions (``1/2``, ``1 1/2``, ``1-1/2``). The Qt side only renders the fields
and forwards key presses; all logic lives here.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Mapping, Sequence

Point2 = tuple[float, float]

LENGTH, ANGLE, COUNT = "length", "angle", "count"


@dataclass(frozen=True, slots=True)
class HudField:
    key: str  # value key, also the dimension role: length, angle, width, height, diameter, radius, sides, major, minor
    label: str  # short ASCII label shown in the HUD box
    kind: str  # LENGTH | ANGLE | COUNT


_L = HudField("length", "L", LENGTH)
_A = HudField("angle", "A", ANGLE)
_W = HudField("width", "W", LENGTH)
_H = HudField("height", "H", LENGTH)
_D = HudField("diameter", "D", LENGTH)
_R = HudField("radius", "R", LENGTH)
_N = HudField("sides", "N", COUNT)

# Fields per (tool, click step). The step is the number of clicks already placed.
HUD_FIELDS: dict[tuple[str, int], tuple[HudField, ...]] = {
    ("line", 1): (_L, _A),
    ("polyline", 1): (_L, _A),
    ("rectangle", 1): (_W, _H),
    ("center_rectangle", 1): (_W, _H),
    ("circle", 1): (_D,),
    ("arc", 2): (_R,),
    ("slot", 1): (_L,),
    ("slot", 2): (_W,),
    ("polygon", 1): (_D, _N),
    ("ellipse", 1): (HudField("major", "R1", LENGTH),),
    ("ellipse", 2): (HudField("minor", "R2", LENGTH),),
    # Modify tools: the operation's value, shown and typed before picking (step 0)
    ("fillet", 0): (_R,),
    ("chamfer", 0): (HudField("distance", "D", LENGTH),),
    ("offset", 0): (HudField("distance", "D", LENGTH),),
}

_NUM_RE = re.compile(r"^\s*(-?)\s*(?:(\d+(?:\.\d*)?|\.\d+)\s*(?:[ -]\s*(\d+)\s*/\s*(\d+))?|(\d+)\s*/\s*(\d+))\s*$")
_ALLOWED = set("0123456789.-/ ")


def hud_fields(tool: str, step: int) -> tuple[HudField, ...]:
    """HUD fields for click number ``step`` (0-based) of ``tool`` (polyline: every segment after the first click)."""
    if tool == "polyline" and step >= 1:
        step = 1
    return HUD_FIELDS.get((tool, step), ())


def parse_number(text: str) -> float | None:
    """Decimal or fraction (``2.5``, ``1/2``, ``1 1/2``, ``1-1/2``, ``-3``); None when not a number."""
    m = _NUM_RE.match(text or "")
    if not m:
        return None
    sign = -1.0 if m.group(1) else 1.0
    if m.group(5) is not None:  # pure fraction a/b
        den = int(m.group(6))
        return None if den == 0 else sign * int(m.group(5)) / den
    whole = float(m.group(2))
    if m.group(3) is not None:
        den = int(m.group(4))
        if den == 0:
            return None
        whole += int(m.group(3)) / den
    return sign * whole


class HudState:
    """Typed text per field, the active field, and which values are locked."""

    def __init__(self) -> None:
        self.fields: tuple[HudField, ...] = ()
        self.active = 0
        self.texts: dict[str, str] = {}

    def configure(self, fields: Sequence[HudField]) -> None:
        """Show ``fields`` (a new click step); typed text is kept only when the field set is unchanged."""
        fields = tuple(fields)
        if fields != self.fields:
            self.fields = fields
            self.active = 0
            self.texts = {}

    def clear(self) -> None:
        self.active = 0
        self.texts = {}

    @property
    def visible(self) -> bool:
        return bool(self.fields)

    @property
    def typing(self) -> bool:
        return any(t.strip() for t in self.texts.values())

    @property
    def active_field(self) -> HudField | None:
        return self.fields[self.active] if self.fields else None

    def type_text(self, text: str) -> bool:
        """Append typed characters to the active field (digits, '.', '-', '/', space). False if rejected."""
        f = self.active_field
        if f is None or not text or any(ch not in _ALLOWED for ch in text):
            return False
        if f.kind == COUNT and any(ch not in "0123456789" for ch in text):
            return False
        self.texts[f.key] = self.texts.get(f.key, "") + text
        return True

    def backspace(self) -> bool:
        f = self.active_field
        if f is None or not self.texts.get(f.key):
            return False
        self.texts[f.key] = self.texts[f.key][:-1]
        return True

    def tab(self, backwards: bool = False) -> None:
        if self.fields:
            self.active = (self.active + (-1 if backwards else 1)) % len(self.fields)

    def raw_value(self, key: str) -> float | None:
        """Parsed typed value of a field in display units / degrees / count; None when empty or invalid."""
        text = self.texts.get(key, "")
        if not text.strip():
            return None
        return parse_number(text)

    def invalid_keys(self) -> list[str]:
        return [f.key for f in self.fields if self.texts.get(f.key, "").strip() and self.raw_value(f.key) is None]

    def locked(self, mm_per_display_unit: float = 1.0) -> dict[str, float]:
        """Locked values in mm (lengths, converted from display units), degrees (angles) or counts.

        Non-positive lengths and counts below 3 are not locked (angles may be any sign)."""
        out: dict[str, float] = {}
        for f in self.fields:
            v = self.raw_value(f.key)
            if v is None:
                continue
            if f.kind == LENGTH:
                if v > 0.0:
                    out[f.key] = v * mm_per_display_unit
            elif f.kind == ANGLE:
                out[f.key] = v
            elif v >= 3 and float(v).is_integer():
                out[f.key] = float(int(v))
        return out


# ---------------------------------------------------------------------------
# Geometry: typed values -> click position, and live measurements for display
# ---------------------------------------------------------------------------


def _unit(dx: float, dy: float, default: Point2 = (1.0, 0.0)) -> Point2:
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if n > 1e-12 else default


def _sign(v: float) -> float:
    return -1.0 if v < 0 else 1.0


def apply_typed(tool: str, step: int, pending: Sequence[Point2], cursor: Point2, values: Mapping[str, float]) -> Point2:
    """Where click ``step`` of ``tool`` lands given locked ``values`` (mm / degrees) and the cursor."""
    if tool == "polyline" and step >= 1:
        tool, step = "line", 1
    cx, cy = cursor
    if not values or not pending:
        return (cx, cy)
    if (tool, step) == ("line", 1):
        ax, ay = pending[-1]
        if "angle" in values:
            t = math.radians(values["angle"])
            u = (math.cos(t), math.sin(t))
        else:
            u = _unit(cx - ax, cy - ay)
        if "length" in values:
            dist = values["length"]
        else:
            dist = (cx - ax) * u[0] + (cy - ay) * u[1]
        return (ax + dist * u[0], ay + dist * u[1])
    if (tool, step) == ("rectangle", 1):
        ax, ay = pending[0]
        x = ax + _sign(cx - ax) * values["width"] if "width" in values else cx
        y = ay + _sign(cy - ay) * values["height"] if "height" in values else cy
        return (x, y)
    if (tool, step) == ("center_rectangle", 1):
        ax, ay = pending[0]
        x = ax + _sign(cx - ax) * values["width"] / 2.0 if "width" in values else cx
        y = ay + _sign(cy - ay) * values["height"] / 2.0 if "height" in values else cy
        return (x, y)
    if (tool, step) in (("circle", 1), ("polygon", 1)):
        ax, ay = pending[0]
        if "diameter" not in values:
            return (cx, cy)
        u = _unit(cx - ax, cy - ay)
        r = values["diameter"] / 2.0
        return (ax + r * u[0], ay + r * u[1])
    if (tool, step) == ("arc", 2) and "radius" in values:
        (sx, sy), (ex, ey) = pending[0], pending[1]
        chord = math.hypot(ex - sx, ey - sy)
        if chord < 1e-12:
            return (cx, cy)
        r = max(values["radius"], chord / 2.0)
        mx, my = (sx + ex) / 2.0, (sy + ey) / 2.0
        nx, ny = -(ey - sy) / chord, (ex - sx) / chord
        side = _sign((cx - mx) * nx + (cy - my) * ny)
        sagitta = r - math.sqrt(max(r * r - (chord / 2.0) ** 2, 0.0))
        return (mx + side * sagitta * nx, my + side * sagitta * ny)
    if (tool, step) == ("slot", 1) and "length" in values:
        ax, ay = pending[0]
        u = _unit(cx - ax, cy - ay)
        return (ax + values["length"] * u[0], ay + values["length"] * u[1])
    if (tool, step) == ("slot", 2) and "width" in values:
        (ax, ay), (bx, by) = pending[0], pending[1]
        u = _unit(bx - ax, by - ay)
        n = (u[1], -u[0])
        along = (cx - ax) * u[0] + (cy - ay) * u[1]
        side = _sign((cx - ax) * n[0] + (cy - ay) * n[1])
        half = values["width"] / 2.0
        return (ax + along * u[0] + side * half * n[0], ay + along * u[1] + side * half * n[1])
    if (tool, step) == ("ellipse", 1) and "major" in values:
        ax, ay = pending[0]
        u = _unit(cx - ax, cy - ay)
        return (ax + values["major"] * u[0], ay + values["major"] * u[1])
    if (tool, step) == ("ellipse", 2) and "minor" in values:
        (ax, ay), (mx, my) = pending[0], pending[1]
        u = _unit(mx - ax, my - ay)
        n = (-u[1], u[0])
        side = _sign((cx - ax) * n[0] + (cy - ay) * n[1])
        return (ax + side * values["minor"] * n[0], ay + side * values["minor"] * n[1])
    return (cx, cy)


def measure(tool: str, step: int, pending: Sequence[Point2], pos: Point2) -> dict[str, float]:
    """Live values of the HUD fields for the current preview position (mm / degrees), for display."""
    if tool == "polyline" and step >= 1:
        tool, step = "line", 1
    if not pending:
        return {}
    px, py = pos
    ax, ay = pending[0]
    if (tool, step) == ("line", 1):
        ax, ay = pending[-1]
        return {"length": math.hypot(px - ax, py - ay), "angle": math.degrees(math.atan2(py - ay, px - ax)) % 360.0}
    if (tool, step) == ("rectangle", 1):
        return {"width": abs(px - ax), "height": abs(py - ay)}
    if (tool, step) == ("center_rectangle", 1):
        return {"width": 2 * abs(px - ax), "height": 2 * abs(py - ay)}
    if (tool, step) in (("circle", 1), ("polygon", 1)):
        return {"diameter": 2 * math.hypot(px - ax, py - ay)}
    if (tool, step) == ("slot", 1):
        return {"length": math.hypot(px - ax, py - ay)}
    if (tool, step) == ("slot", 2):
        (bx, by) = pending[1]
        u = _unit(bx - ax, by - ay)
        return {"width": 2 * abs((px - ax) * u[1] - (py - ay) * u[0])}
    if (tool, step) == ("ellipse", 1):
        return {"major": math.hypot(px - ax, py - ay)}
    if (tool, step) == ("ellipse", 2):
        return {"minor": math.hypot(px - ax, py - ay)}
    if (tool, step) == ("arc", 2) and len(pending) >= 2:
        (sx, sy), (ex, ey) = pending[0], pending[1]
        from cad_core.sketch.draw_tools import circumcircle_3pts

        circ = circumcircle_3pts((sx, sy), (px, py), (ex, ey))
        return {"radius": circ[2]} if circ else {}
    return {}
