"""Phase 3A.5 step 2: inference snaps and typed values (HUD), GUI-free."""

from __future__ import annotations

import math
import time

import pytest

from cad_core.modeling.planes import SketchPlane
from cad_core.sketch import (
    AngleConstraint,
    DirectionAngleConstraint,
    HorizontalPointsConstraint,
    LineLengthConstraint,
    MidpointConstraint,
    ParallelConstraint,
    PerpendicularConstraint,
    PointLineDistanceConstraint,
    PointOnCircleConstraint,
    PointOnLineConstraint,
    TangentConstraint,
    VerticalPointsConstraint,
)
from cad_core.sketch import hud as hud_mod
from cad_core.sketch.editor import ClickInfo, DimensionRequest, SketchEditSession, dimension_value
from cad_core.sketch.entities import SketchLine
from cad_core.sketch.inference import Anchor, InferredConstraint, SnapIndex, infer
from cad_core.sketch.tool_state import DimensionAction, DrawAction, SketchToolState

TOL = 1.0


def _session() -> SketchEditSession:
    return SketchEditSession(SketchPlane.XY())


def _line(s: SketchEditSession, a, b, **kw) -> str:
    out = s.add_shape("line", [ClickInfo(a, **kw), ClickInfo(b)])
    assert out.ok, out.message
    return out.entity_ids[0]


def _circle(s: SketchEditSession, c, r) -> str:
    out = s.add_shape("circle", [ClickInfo(c), ClickInfo((c[0] + r, c[1]))])
    assert out.ok
    return out.entity_ids[0]


def _arc(s: SketchEditSession, start, end, through) -> str:
    out = s.add_shape("arc", [ClickInfo(start), ClickInfo(end), ClickInfo(through)])
    assert out.ok
    return out.entity_ids[0]


# ---------------------------------------------------------------------------
# Inference: one test per snap type
# ---------------------------------------------------------------------------


def test_endpoint_and_center_snaps_are_coincident():
    s = _session()
    ln = _line(s, (10.0, 10.0), (30.0, 17.0))
    c = _circle(s, (60.0, 0.0), 5.0)
    idx = SnapIndex(s.sketch)
    inf = infer(idx, (29.6, 17.3), TOL)
    assert inf.kind == "endpoint" and inf.point_id == s.sketch.entities[ln].end_id and inf.pos == (30.0, 17.0)
    assert inf.glyph == "pt"
    inf = infer(idx, (60.4, 0.3), TOL)
    assert inf.kind == "center" and inf.point_id == s.sketch.entities[c].center_id and inf.glyph == "ctr"
    inf = infer(idx, (0.3, -0.2), TOL)
    assert inf.kind == "endpoint" and inf.point_id == "origin"


def test_midpoint_snap():
    s = _session()
    ln = _line(s, (10.0, 10.0), (30.0, 18.0))
    inf = infer(SnapIndex(s.sketch), (20.3, 13.6), TOL)
    assert inf.kind == "midpoint" and inf.pos == pytest.approx((20.0, 14.0))
    assert inf.constraints == (InferredConstraint("midpoint", ln),)


def test_quadrant_snap_adds_on_curve_and_center_alignment():
    s = _session()
    c = _circle(s, (50.0, 50.0), 10.0)
    ctr = s.sketch.entities[c].center_id
    idx = SnapIndex(s.sketch)
    inf = infer(idx, (50.4, 60.5), TOL)
    assert inf.kind == "quadrant" and inf.pos == pytest.approx((50.0, 60.0))
    assert inf.constraints == (InferredConstraint("on_curve", c), InferredConstraint("align_v", ctr))
    inf = infer(idx, (39.6, 50.2), TOL)
    assert inf.constraints[1] == InferredConstraint("align_h", ctr)


def test_intersection_snap_line_line_and_line_circle():
    s = _session()
    a = _line(s, (0.0, 10.0), (40.0, 10.0))
    b = _line(s, (20.0, 0.0), (20.0, 30.0))
    c = _circle(s, (60.0, 10.0), 10.0)
    idx = SnapIndex(s.sketch)
    inf = infer(idx, (20.4, 10.5), TOL)
    assert inf.kind == "intersection" and inf.pos == pytest.approx((20.0, 10.0))
    assert set(inf.constraints) == {InferredConstraint("on_curve", a), InferredConstraint("on_curve", b)}
    # line a ends at x=40 so it does not reach the circle; extend with another line through the circle
    d = _line(s, (45.0, 20.0), (75.0, 20.0))
    idx = SnapIndex(s.sketch)
    inf = infer(idx, (60.3, 19.6), TOL)  # the circle top (60, 20) is on line d
    assert inf.kind == "intersection" and inf.pos == pytest.approx((60.0, 20.0))
    assert set(inf.constraints) == {InferredConstraint("on_curve", c), InferredConstraint("on_curve", d)}


def test_on_curve_snaps_line_circle_arc_and_respects_arc_sweep():
    s = _session()
    ln = _line(s, (0.0, 0.0), (40.0, 20.0), snap_point_id="origin")
    c = _circle(s, (100.0, 0.0), 10.0)
    arc = _arc(s, (60.0, 50.0), (40.0, 50.0), (50.0, 60.0))  # upper half of a circle around (50, 50), r = 10
    idx = SnapIndex(s.sketch)
    inf = infer(idx, (30.0, 15.6), TOL, grid_snap=False)
    assert inf.kind == "on_curve" and inf.constraints == (InferredConstraint("on_curve", ln),)
    assert inf.pos[1] == pytest.approx(inf.pos[0] / 2.0)
    inf = infer(idx, (107.4, 7.3), TOL)
    assert inf.kind == "on_curve" and math.hypot(inf.pos[0] - 100.0, inf.pos[1]) == pytest.approx(10.0)
    inf = infer(idx, (57.3, 57.2), TOL)
    assert inf.kind == "on_curve" and inf.constraints[0].ref == arc
    # Below the arc's center: outside its sweep -> no on-curve
    inf = infer(idx, (57.3, 42.8), TOL)
    assert inf.kind not in ("on_curve", "intersection")


def test_direction_hints_h_v_parallel_perpendicular_and_tangent():
    s = _session()
    ln = _line(s, (0.0, 0.0), (30.0, 10.0), snap_point_id="origin")
    end = s.sketch.entities[ln].end_id
    idx = SnapIndex(s.sketch)
    anchor = Anchor((30.0, 10.0), end)
    # Horizontal from the anchor (no Shift): hv
    inf = infer(idx, (51.3, 10.6), TOL, anchor=anchor, allow_direction=True)
    assert inf.kind == "h" and inf.hv == "h" and inf.pos == (51.0, 10.0)
    inf = infer(idx, (30.4, 31.2), TOL, anchor=anchor, allow_direction=True)
    assert inf.kind == "v" and inf.pos == (30.0, 31.0)
    # Parallel to the attached line (direction (3, 1)): continue it
    inf = infer(idx, (60.0, 20.4), TOL, anchor=anchor, allow_direction=True)
    assert inf.kind == "parallel" and inf.constraints == (InferredConstraint("parallel", ln, "segment"),)
    # Perpendicular: direction (-1, 3)
    inf = infer(idx, (30.0 - 5.2, 10.0 + 15.0), TOL, anchor=anchor, allow_direction=True)
    assert inf.kind == "perpendicular" and inf.constraints[0] == InferredConstraint("perpendicular", ln, "segment")
    # Direction hints only where a line segment is being drawn
    inf = infer(idx, (60.0, 20.4), TOL, anchor=anchor, allow_direction=False)
    assert inf.kind != "parallel"
    # Tangent from an arc's end point
    arc = _arc(s, (100.0, 0.0), (120.0, 0.0), (110.0, -10.0))  # lower half circle around (110, 0)
    a_end = s.sketch.entities[arc].end_id
    idx = SnapIndex(s.sketch)
    inf = infer(idx, (120.3, 15.0), TOL, anchor=Anchor((120.0, 0.0), a_end), allow_direction=True)
    assert inf.kind in ("tangent", "v")
    tan = infer(idx, (120.3, 15.0), TOL, anchor=Anchor((120.0, 0.0), a_end), allow_direction=True, recent_lines=())
    assert any(k in ("tangent", "v") for k in tan.kinds)


def test_tangent_hint_on_a_tilted_arc_end():
    s = _session()
    arc = _arc(s, (10.0, 0.0), (0.0, 10.0), (7.0710678, 7.0710678))  # quarter circle r = 10 around the origin
    start = s.sketch.entities[arc].start_id
    idx = SnapIndex(s.sketch)
    # Tangent at (10, 0) is vertical -> covered by V; use the 45-degree point instead: make an arc ending there
    arc2 = _arc(s, (40.0, 0.0), (30.0 + 7.0710678, 7.0710678), (30.0 + 9.2387953, 3.8268343))  # r = 10 around (30, 0)
    e2 = s.sketch.entities[arc2].end_id
    idx = SnapIndex(s.sketch)
    p = (30.0 + 7.0710678, 7.0710678)
    tdir = (-math.sqrt(0.5), math.sqrt(0.5))
    cursor = (p[0] + 12.0 * tdir[0] + 0.3, p[1] + 12.0 * tdir[1])
    inf = infer(idx, cursor, TOL, anchor=Anchor(p, e2), allow_direction=True)
    assert inf.kind == "tangent" and inf.constraints == (InferredConstraint("tangent", arc2, "segment"),)
    assert start in s.sketch.points


def test_alignment_guides_position_without_constraints_and_combine():
    s = _session()
    _line(s, (10.0, 40.0), (10.0, 60.0))
    _circle(s, (70.0, 20.0), 3.0)
    idx = SnapIndex(s.sketch)
    # Vertical guide from (10, 60): x snaps to 10
    inf = infer(idx, (10.6, 85.3), TOL)
    assert inf.kind == "guide" and inf.pos[0] == 10.0 and inf.constraints == ()
    assert inf.guides and inf.guides[0][0] == (10.0, 60.0)
    # Horizontal guide from the circle center + vertical guide from the line end -> both
    inf = infer(idx, (10.5, 20.4), TOL)
    assert inf.pos == pytest.approx((10.0, 20.0)) and len(inf.guides) == 2 and inf.constraints == ()


def test_direction_hint_combines_with_on_curve():
    s = _session()
    c = _circle(s, (50.0, 30.0), 10.0)
    idx = SnapIndex(s.sketch)
    # Horizontal from (0, 34) meets the circle at x = 50 - sqrt(100 - 16)
    x_hit = 50.0 - math.sqrt(84.0)
    inf = infer(idx, (x_hit + 0.4, 34.5), TOL, anchor=Anchor((0.0, 34.0)), allow_direction=True)
    assert inf.pos == pytest.approx((x_hit, 34.0))
    assert inf.hv == "h" and inf.constraints == (InferredConstraint("on_curve", c),)
    assert "H" in inf.glyph and "on" in inf.glyph


def test_priorities_and_ctrl_suppression_and_grid():
    s = _session()
    ln = _line(s, (0.0, 0.0), (2.0, 0.0), snap_point_id="origin")  # midpoint (1, 0) is within 1 mm of an endpoint
    idx = SnapIndex(s.sketch)
    assert infer(idx, (1.6, 0.1), TOL).kind == "endpoint"  # endpoint beats a slightly nearer midpoint tier
    assert infer(idx, (1.0, 0.2), 0.5).kind == "midpoint"
    assert infer(idx, (1.6, 0.1), TOL, suppress=True).pos == (1.6, 0.1)  # Ctrl: raw cursor
    assert infer(idx, (5.4, 7.6), TOL).kind == "grid" and infer(idx, (5.4, 7.6), TOL).pos == (5.0, 8.0)
    assert infer(idx, (5.4, 7.6), TOL, grid_snap=False).pos == (5.4, 7.6)
    assert ln


def test_inference_clicks_create_constraints_that_survive_edits():
    s = _session()
    t = SketchToolState()
    base = _line(s, (0.0, 0.0), (40.0, 0.0), snap_point_id="origin")
    circ = _circle(s, (20.0, 40.0), 10.0)
    t.set_tool("line")
    assert t.click(s, (20.3, 0.4), tol_mm=TOL) is None  # midpoint of the base line
    act = t.click(s, (27.3, 33.0), tol_mm=TOL)  # on the circle
    assert isinstance(act, DrawAction)
    out = s.add_shape(act.kind, list(act.clicks), dict(act.typed))
    assert out.ok, out.message
    cons = s.sketch.constraints
    assert any(isinstance(c, MidpointConstraint) and c.line_id == base for c in cons)
    assert any(isinstance(c, PointOnCircleConstraint) and c.circle_or_arc_id == circ for c in cons)
    # Lengthen the base: the new line's start follows the midpoint
    assert s.add_dimension(DimensionRequest("line_length", (base,)), 60.0).ok
    new_line = s.sketch.entities[out.entity_ids[0]]
    st = s.sketch.points[new_line.start_id]
    b = s.sketch.entities[base]
    a0, a1 = s.sketch.points[b.start_id], s.sketch.points[b.end_id]
    assert (st.x, st.y) == pytest.approx(((a0.x + a1.x) / 2, (a0.y + a1.y) / 2), abs=1e-7)


def test_parallel_and_tangent_inference_become_constraints():
    s = _session()
    t = SketchToolState()
    ln = _line(s, (0.0, 0.0), (30.0, 10.0), snap_point_id="origin")
    end = s.sketch.entities[ln].end_id
    t.set_tool("line")
    t.click(s, (30.2, 9.9), tol_mm=TOL)  # snaps to the end point
    act = t.click(s, (60.0, 20.4), tol_mm=TOL)
    out = s.add_shape(act.kind, list(act.clicks))
    assert out.ok
    assert any(isinstance(c, ParallelConstraint) for c in s.sketch.constraints)
    t.click(s, (30.2, 9.9), tol_mm=TOL)
    act = t.click(s, (30.0 - 5.2, 10.0 + 15.0), tol_mm=TOL)
    assert s.add_shape(act.kind, list(act.clicks)).ok
    assert any(isinstance(c, PerpendicularConstraint) for c in s.sketch.constraints)
    assert end
    # Tangent line from an arc end; the line stays tangent when the arc radius changes
    arc = _arc(s, (110.0, 0.0), (100.0 + 7.0710678, 7.0710678), (100.0 + 9.2387953, 3.8268343))  # r = 10 around (100, 0)
    sk = s.sketch
    a = sk.entities[arc]
    p = (sk.points[a.end_id].x, sk.points[a.end_id].y)
    c = sk.points[a.center_id]
    rx, ry = p[0] - c.x, p[1] - c.y
    tdir = (-ry / math.hypot(rx, ry), rx / math.hypot(rx, ry))
    t.click(s, p, tol_mm=TOL)
    act = t.click(s, (p[0] + 12 * tdir[0] + 0.2, p[1] + 12 * tdir[1]), tol_mm=TOL)
    out = s.add_shape(act.kind, list(act.clicks))
    assert out.ok and any(isinstance(cc, TangentConstraint) for cc in s.sketch.constraints)
    assert s.add_dimension(DimensionRequest("radius", (arc,)), 14.0).ok
    sk = s.sketch
    a = sk.entities[arc]
    tl = sk.entities[out.entity_ids[0]]
    c = sk.points[a.center_id]
    t0, t1 = sk.points[tl.start_id], sk.points[tl.end_id]
    # tangent at the shared end: radius . line direction == 0
    dot = (t0.x - c.x) * (t1.x - t0.x) + (t0.y - c.y) * (t1.y - t0.y)
    assert dot == pytest.approx(0.0, abs=1e-6)


def test_quadrant_and_on_line_clicks_become_constraints():
    s = _session()
    t = SketchToolState()
    circ = _circle(s, (50.0, 50.0), 10.0)
    base = _line(s, (0.0, 0.0), (40.0, 0.0), snap_point_id="origin")
    t.set_tool("line")
    t.click(s, (50.3, 60.4), tol_mm=TOL)  # quadrant (top)
    act = t.click(s, (13.3, 0.4), tol_mm=TOL)  # on the base line
    out = s.add_shape(act.kind, list(act.clicks))
    assert out.ok
    cons = s.sketch.constraints
    assert any(isinstance(c, VerticalPointsConstraint) for c in cons)
    assert any(isinstance(c, PointOnCircleConstraint) and c.circle_or_arc_id == circ for c in cons)
    assert any(isinstance(c, PointOnLineConstraint) and c.line_id == base for c in cons)
    assert not any(isinstance(c, HorizontalPointsConstraint) for c in cons)


def test_tool_state_ctrl_suppresses_snapping():
    s = _session()
    _line(s, (0.0, 0.0), (20.0, 0.0), snap_point_id="origin")
    t = SketchToolState()
    t.set_tool("line")
    c, kind = t.resolve(s, (19.7, 0.3), tol_mm=TOL, ctrl=True)
    assert c.pos == (19.7, 0.3) and c.snap_point_id is None and kind == ""
    c, kind = t.resolve(s, (19.7, 0.3), tol_mm=TOL)
    assert kind == "point" and c.pos == (20.0, 0.0)


def test_hover_preview_has_glyph_and_guides():
    s = _session()
    _line(s, (10.0, 40.0), (10.0, 60.0))
    t = SketchToolState()
    t.set_tool("line")
    pv = t.hover(s, (10.3, 50.2), tol_mm=TOL)
    assert pv.snap_kind == "midpoint" and pv.glyph == "mid" and pv.snap_marker == pytest.approx((10.0, 50.0))
    pv = t.hover(s, (10.6, 85.3), tol_mm=TOL)
    assert pv.snap_kind == "guide" and pv.guides and pv.hud is None


def test_inference_speed_budget():
    s = _session()
    for i in range(100):
        _line(s, (i * 3.0, 0.0), (i * 3.0 + 2.0, 5.0 + (i % 7)))
    for i in range(100):
        _circle(s, (i * 3.0, 40.0), 1.0 + (i % 3) * 0.3)
    t = SketchToolState()
    t.set_tool("line")
    t.click(s, (1.0, 70.0), tol_mm=TOL)
    t.hover(s, (50.0, 20.0), tol_mm=TOL)  # builds the snap index once
    t0 = time.perf_counter()
    n = 50
    for k in range(n):
        t.hover(s, (k * 6.0 + 0.3, 40.8 + (k % 5)), tol_mm=TOL)
    per_move_ms = (time.perf_counter() - t0) / n * 1e3
    # target ~3 ms per mouse move at 200 entities; loose bound so a busy machine does not fail it
    assert per_move_ms < 20.0, f"{per_move_ms:.2f} ms per hover"


# ---------------------------------------------------------------------------
# HUD: typed values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, value",
    [("25", 25.0), ("2.5", 2.5), (".5", 0.5), ("-3", -3.0), ("1/2", 0.5), ("1 1/2", 1.5), ("1-1/2", 1.5), ("3.", 3.0)],
)
def test_parse_number_accepts_decimals_and_fractions(text, value):
    assert hud_mod.parse_number(text) == pytest.approx(value)


@pytest.mark.parametrize("text", ["", "abc", "1/0", "1..2", "/2", "--1"])
def test_parse_number_rejects_garbage(text):
    assert hud_mod.parse_number(text) is None


def test_hud_state_typing_tab_backspace_and_locking():
    h = hud_mod.HudState()
    h.configure(hud_mod.hud_fields("line", 1))
    assert h.active_field.key == "length"
    assert h.type_text("2") and h.type_text("5") and not h.type_text("x")
    h.tab()
    assert h.active_field.key == "angle" and h.type_text("-30")
    assert h.locked() == {"length": 25.0, "angle": -30.0}
    assert h.locked(25.4)["length"] == pytest.approx(635.0)  # inch display: 25 in
    assert h.backspace() and h.locked()["angle"] == -3.0
    h.tab()
    assert h.active_field.key == "length"
    h.configure(hud_mod.hud_fields("polygon", 1))  # new field set resets
    assert h.texts == {} and h.active_field.key == "diameter"
    h.tab()
    assert not h.type_text(".") and h.type_text("6") and h.locked()["sides"] == 6.0
    h.configure(hud_mod.hud_fields("circle", 1))
    assert h.type_text("0") and h.locked() == {}  # non-positive length is not locked


def test_apply_typed_geometry():
    ap = hud_mod.apply_typed
    assert ap("line", 1, [(0.0, 0.0)], (3.0, 4.0), {"length": 10.0}) == pytest.approx((6.0, 8.0))
    assert ap("line", 1, [(1.0, 1.0)], (9.0, 1.0), {"length": 10.0, "angle": 90.0}) == pytest.approx((1.0, 11.0))
    assert ap("line", 1, [(0.0, 0.0)], (10.0, 3.0), {"angle": 45.0}) == pytest.approx((6.5, 6.5))
    assert ap("rectangle", 1, [(5.0, 5.0)], (-2.0, 9.0), {"width": 20.0}) == pytest.approx((-15.0, 9.0))
    assert ap("center_rectangle", 1, [(0.0, 0.0)], (1.0, -1.0), {"width": 20.0, "height": 10.0}) == pytest.approx((10.0, -5.0))
    assert ap("circle", 1, [(0.0, 0.0)], (0.0, 3.0), {"diameter": 12.0}) == pytest.approx((0.0, 6.0))
    # 3-point arc through-point for radius 10 on a 12 mm chord: sagitta 10 - 8 = 2, on the cursor side
    assert ap("arc", 2, [(0.0, 0.0), (12.0, 0.0)], (6.0, -3.0), {"radius": 10.0}) == pytest.approx((6.0, -2.0))
    assert ap("slot", 1, [(0.0, 0.0)], (0.0, 2.0), {"length": 30.0}) == pytest.approx((0.0, 30.0))
    assert ap("slot", 2, [(0.0, 0.0), (30.0, 0.0)], (12.0, 4.0), {"width": 10.0}) == pytest.approx((12.0, 5.0))
    assert hud_mod.measure("line", 1, [(0.0, 0.0)], (0.0, 5.0)) == pytest.approx({"length": 5.0, "angle": 90.0})


def test_typed_line_length_and_angle_become_dimensions():
    s = _session()
    t = SketchToolState()
    t.set_tool("line")
    assert not t.hud_type("5")  # nothing in progress yet
    assert t.click(s, (0.2, -0.1), tol_mm=TOL) is None  # snaps to the origin
    pv = t.hover(s, (17.0, 3.0), tol_mm=TOL)
    assert pv.hud is not None and pv.hud.labels == ("L", "A") and not any(pv.hud.locked)
    assert float(pv.hud.texts[0]) == pytest.approx(math.hypot(17.0, 3.0), rel=1e-3)
    for ch in "25":
        assert t.hud_type(ch)
    assert t.hud_tab()
    assert t.hud_type("30")
    pv = t.hover(s, (17.0, 3.0), tol_mm=TOL)
    assert pv.hud.texts == ("25", "30") and pv.hud.locked == (True, True) and pv.snap_kind == "typed"
    act = t.hud_enter(s)
    assert isinstance(act, DrawAction) and dict(act.typed) == {"length": 25.0, "angle": 30.0}
    out = s.add_shape(act.kind, list(act.clicks), dict(act.typed))
    assert out.ok, out.message
    ln = s.sketch.entities[out.entity_ids[0]]
    dims = {type(c).__name__: c for c in s.sketch.constraints if dimension_value(c) is not None}
    assert dims["LineLengthConstraint"].length.mm == pytest.approx(25.0) and dims["LineLengthConstraint"].name == "d1"
    assert dims["DirectionAngleConstraint"].angle.degrees == pytest.approx(30.0)
    e = s.sketch.points[ln.end_id]
    assert (e.x, e.y) == pytest.approx((25 * math.cos(math.radians(30)), 25 * math.sin(math.radians(30))), abs=1e-7)
    assert s.dof_analysis().dof == 0  # anchored at the origin + length + angle
    # The typed dimensions drive the geometry afterwards
    assert s.set_dimension_value(dims["LineLengthConstraint"].id, 40.0).ok
    assert s.set_dimension_value(dims["DirectionAngleConstraint"].id, 60.0).ok
    e = s.sketch.points[ln.end_id]
    assert (e.x, e.y) == pytest.approx((20.0, 40.0 * math.sin(math.radians(60))), abs=1e-6)


def test_typed_values_in_inches_rectangle_and_mouse_click_commit():
    s = _session()
    t = SketchToolState()
    t.mm_per_display_unit = 25.4
    t.set_tool("rectangle")
    t.click(s, (0.1, 0.1), tol_mm=TOL)  # origin
    t.hud_type("2")
    t.hud_tab()
    t.hud_type("1/2")
    act = t.click(s, (30.0, 20.0), tol_mm=TOL)  # a mouse click commits with the typed values
    assert dict(act.typed) == pytest.approx({"width": 50.8, "height": 12.7})
    out = s.add_shape(act.kind, list(act.clicks), dict(act.typed))
    assert out.ok
    lens = sorted(c.length.mm for c in s.sketch.constraints if isinstance(c, LineLengthConstraint))
    assert lens == pytest.approx([12.7, 50.8])
    xs = sorted({round(p.x, 6) for p in s.sketch.points.values()})
    assert xs == [0.0, 50.8]


def test_typed_circle_diameter_and_slot_and_arc():
    s = _session()
    t = SketchToolState()
    t.set_tool("circle")
    t.click(s, (50.0, 50.0), tol_mm=TOL)
    t.hud_type("16")
    act = t.hud_enter(s)
    out = s.add_shape(act.kind, list(act.clicks), dict(act.typed))
    assert out.ok and s.sketch.entities[out.entity_ids[0]].radius == pytest.approx(8.0)
    t.set_tool("slot")
    t.click(s, (100.0, 0.0), tol_mm=TOL)
    t.hover(s, (120.0, 0.0), tol_mm=TOL)
    t.hud_type("40")
    assert t.hud_enter(s) is None  # second click placed: 40 mm along the cursor direction
    assert t.pending[1].pos == pytest.approx((140.0, 0.0))
    t.hover(s, (120.0, 3.0), tol_mm=TOL)
    t.hud_type("12")
    act = t.hud_enter(s)
    assert dict(act.typed) == {"length": 40.0, "width": 12.0}
    out = s.add_shape(act.kind, list(act.clicks), dict(act.typed))
    assert out.ok, out.message
    t.set_tool("arc")
    t.click(s, (0.0, 100.0), tol_mm=TOL)
    t.click(s, (12.0, 100.0), tol_mm=TOL)
    t.hover(s, (6.0, 103.0), tol_mm=TOL)
    t.hud_type("10")
    act = t.hud_enter(s)
    out = s.add_shape(act.kind, list(act.clicks), dict(act.typed))
    assert out.ok
    arc = s.sketch.entities[out.entity_ids[0]]
    c, st = s.sketch.points[arc.center_id], s.sketch.points[arc.start_id]
    assert math.hypot(st.x - c.x, st.y - c.y) == pytest.approx(10.0)


def test_typed_conflict_rolls_back_whole_shape():
    s = _session()
    t = SketchToolState()
    base = _line(s, (0.0, 0.0), (20.0, 0.0), snap_point_id="origin")
    assert s.add_dimension(DimensionRequest("line_length", (base,)), 20.0).ok
    before = s.snapshot()
    t.set_tool("line")
    t.click(s, (0.1, 0.1), tol_mm=TOL)  # origin
    t.hover(s, (19.8, 0.2), tol_mm=TOL)
    t.hud_type("35")
    act = t.click(s, (19.9, 0.1), tol_mm=TOL)  # typed 35 mm; lands at (35, 0) on the cursor ray
    clicks = list(act.clicks)
    # Force the end onto the 20 mm base end point: 35 mm cannot be satisfied
    clicks[1] = ClickInfo(clicks[1].pos, snap_point_id=s.sketch.entities[base].end_id)
    out = s.add_shape(act.kind, clicks, dict(act.typed))
    assert not out.ok and s.snapshot() == before


def test_dimension_tool_angle_and_point_line_distance():
    s = _session()
    a = _line(s, (0.0, 0.0), (40.0, 0.0), snap_point_id="origin")
    b = _line(s, (0.0, 0.0), (20.0, 20.0))
    p_line = _line(s, (10.0, 30.0), (12.0, 33.0))
    t = SketchToolState()
    t.set_tool("dimension")
    assert t.click(s, (30.0, 0.2), tol_mm=TOL, shift=True) is None and t.busy  # Shift+click: angle mode
    act = t.click(s, (10.2, 10.0), tol_mm=TOL)
    assert isinstance(act, DimensionAction) and act.request == DimensionRequest("angle", (a, b))
    assert s.current_measure_mm(act.request) == pytest.approx(45.0)
    out = s.add_dimension(act.request, 60.0)
    assert out.ok
    ang = next(c for c in s.sketch.constraints if isinstance(c, AngleConstraint))
    assert dimension_value(ang) == pytest.approx((60.0, "angle"))
    bl = s.sketch.entities[b]
    p0, p1 = s.sketch.points[bl.start_id], s.sketch.points[bl.end_id]
    assert math.degrees(math.atan2(abs(p1.y - p0.y), p1.x - p0.x)) == pytest.approx(60.0, abs=1e-6)
    assert s.set_dimension_value(ang.id, 75.0).ok and ang.angle.degrees == pytest.approx(75.0)
    assert not s.set_dimension_value(ang.id, 190.0).ok
    # Point then line -> point-to-line distance
    p_id = s.sketch.entities[p_line].start_id
    assert t.click(s, (10.1, 30.1), tol_mm=TOL) is None
    act = t.click(s, (30.0, 0.1), tol_mm=TOL)
    assert act.request == DimensionRequest("point_line_distance", (p_id, a))
    assert s.current_measure_mm(act.request) == pytest.approx(30.0)
    assert s.add_dimension(act.request, 25.0).ok
    assert s.sketch.points[p_id].y == pytest.approx(25.0, abs=1e-7)
    assert any(isinstance(c, PointLineDistanceConstraint) for c in s.sketch.constraints)
    assert all(isinstance(e, SketchLine) for e in s.sketch.entities.values())
    assert any(isinstance(c, DirectionAngleConstraint) for c in s.sketch.constraints) is False
