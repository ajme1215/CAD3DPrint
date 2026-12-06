"""Phase 3A.5 step 3: new draw tools, modify operations and manual constraints (GUI-free)."""

from __future__ import annotations

import math

import pytest
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

from cad_core.modeling.planes import SketchPlane
from cad_core.sketch import (
    CoincidentConstraint,
    DistanceConstraint,
    EqualConstraint,
    LineLengthConstraint,
    OffsetConstraint,
    RadiusConstraint,
    SymmetricConstraint,
    TangentConstraint,
)
from cad_core.sketch.editor import CONSTRAINT_KINDS, ClickInfo, DimensionRequest, SketchEditSession
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchEllipse, SketchLine, SketchSpline
from cad_core.sketch.modify import intersections
from cad_core.sketch.tool_state import DrawAction, ModifyAction, SketchToolState
from cad_core.sketch.wire_builder import sketch_to_faces

TOL = 1.0


def _session() -> SketchEditSession:
    return SketchEditSession(SketchPlane.XY())


def _shape(s: SketchEditSession, kind: str, *pts, typed=None, snap0: str | None = None):
    clicks = [ClickInfo(p) for p in pts]
    if snap0:
        clicks[0] = ClickInfo(pts[0], snap_point_id=snap0)
    out = s.add_shape(kind, clicks, typed)
    assert out.ok, out.message
    return out


def _rect(s: SketchEditSession, a=(0.0, 0.0), b=(40.0, 20.0), **kw):
    return _shape(s, "rectangle", a, b, **kw).entity_ids


def _area(s: SketchEditSession) -> float:
    total = 0.0
    for f in sketch_to_faces(s.sketch, s.plane):
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, props)
        total += props.Mass()
    return total


def _flat(seq) -> list[float]:
    return [float(c) for p in seq for c in p]


def _xy(s: SketchEditSession, pid: str) -> tuple[float, float]:
    p = s.sketch.points[pid]
    return (p.x, p.y)


def _radius(s: SketchEditSession, eid: str) -> float:
    e = s.sketch.entities[eid]
    if isinstance(e, SketchCircle):
        return e.radius
    c, st = s.sketch.points[e.center_id], s.sketch.points[e.start_id]
    return math.hypot(st.x - c.x, st.y - c.y)


def _length(s: SketchEditSession, eid: str) -> float:
    ln = s.sketch.entities[eid]
    a, b = _xy(s, ln.start_id), _xy(s, ln.end_id)
    return math.dist(a, b)


# ---------------------------------------------------------------------------
# New draw tools
# ---------------------------------------------------------------------------


def test_center_rectangle_is_centered_and_has_four_dof():
    s = _session()
    out = _shape(s, "center_rectangle", (10.0, 5.0), (25.0, 13.0), typed={"width": 40.0, "height": 20.0})
    sk = s.sketch
    ctr_id = next(c.point_id for c in sk.constraints if type(c).__name__ == "MidpointConstraint")
    assert _xy(s, ctr_id) == pytest.approx((10.0, 5.0), abs=1e-7)
    xs = sorted({round(p.x, 6) for pid, p in sk.points.items() if pid not in ("origin", ctr_id)})
    ys = sorted({round(p.y, 6) for pid, p in sk.points.items() if pid not in ("origin", ctr_id)})
    assert xs == [-10.0, 30.0] and ys == [-5.0, 15.0]
    # center + width + height: 2 DOF left (the center position)
    assert s.dof_analysis().dof == 2
    assert sum(1 for e in sk.entities.values() if e.construction) == 2
    assert _area(s) == pytest.approx(800.0, rel=1e-6)
    assert len(out.entity_ids) == 6


def test_polygon_regular_n_sides_dof_and_diameter():
    s = _session()
    out = _shape(s, "polygon", (0.0, 0.0), (10.0, 0.0), typed={"sides": 5.0, "diameter": 30.0}, snap0="origin")
    sk = s.sketch
    lines = [sk.entities[e] for e in out.entity_ids if isinstance(sk.entities[e], SketchLine)]
    assert len(lines) == 5
    lens = [_length(s, ln.id) for ln in lines]
    assert lens == pytest.approx([2 * 15.0 * math.sin(math.pi / 5)] * 5, rel=1e-9)
    # center on the origin + diameter: only the rotation remains
    assert s.dof_analysis().dof == 1
    assert _area(s) == pytest.approx(0.5 * 5 * 15.0 ** 2 * math.sin(2 * math.pi / 5), rel=1e-6)


def test_tool_state_polygon_remembers_typed_sides():
    s = _session()
    t = SketchToolState()
    t.set_tool("polygon")
    t.click(s, (50.0, 50.0), tol_mm=TOL)
    t.hud_tab()  # D -> N
    t.hud_type("8")
    act = t.click(s, (60.0, 50.0), tol_mm=TOL)
    assert dict(act.typed)["sides"] == 8.0 and t.polygon_sides == 8
    t.click(s, (100.0, 50.0), tol_mm=TOL)
    act = t.click(s, (110.0, 50.0), tol_mm=TOL)
    assert dict(act.typed) == {"sides": 8.0}


def test_ellipse_builds_face_and_keeps_axes_perpendicular():
    s = _session()
    out = _shape(s, "ellipse", (0.0, 0.0), (20.0, 0.0), (3.0, 8.0), typed={"major": 20.0, "minor": 8.0}, snap0="origin")
    e = s.sketch.entities[out.entity_ids[0]]
    assert isinstance(e, SketchEllipse)
    assert _xy(s, e.minor_id) == pytest.approx((0.0, 8.0), abs=1e-7)
    assert _area(s) == pytest.approx(math.pi * 20.0 * 8.0, rel=1e-6)
    # make the "minor" axis the longer one: the wire builder swaps axes for OpenCascade
    minor_dim = [c for c in s.sketch.constraints if isinstance(c, DistanceConstraint) and e.minor_id in (c.point_a_id, c.point_b_id)][0]
    assert s.set_dimension_value(minor_dim.id, 30.0).ok
    assert _area(s) == pytest.approx(math.pi * 20.0 * 30.0, rel=1e-6)
    # a center + 3 dims: the only free motion is the axis rotation
    assert s.dof_analysis().dof == 1


def test_polyline_chains_segments_and_tangent_arc_mode():
    s = _session()
    t = SketchToolState()
    t.set_tool("polyline")
    assert t.click(s, (0.2, 0.1), tol_mm=TOL) is None  # origin
    act = t.click(s, (30.0, 0.0), tol_mm=TOL)
    assert isinstance(act, DrawAction) and act.kind == "polyline"
    out = s.add_shape(act.kind, list(act.clicks), dict(act.typed))
    t.on_applied(s, act, out)
    first = out.entity_ids[0]
    assert t.pending and t.pending[0].snap_point_id == s.sketch.entities[first].end_id
    assert t.toggle_arc() is True
    assert "tangent arc" in t.prompt()
    pv = t.hover(s, (30.0, 20.0), tol_mm=TOL)
    assert pv.polylines and len(pv.polylines[0]) > 3  # arc preview
    act = t.click(s, (30.0, 20.0), tol_mm=TOL)
    assert act.kind == "tangent_arc"
    out = s.add_shape(act.kind, list(act.clicks), dict(act.typed))
    assert out.ok, out.message
    t.on_applied(s, act, out)
    arc = s.sketch.entities[out.entity_ids[0]]
    assert isinstance(arc, SketchArc) and _radius(s, arc.id) == pytest.approx(10.0, abs=1e-7)
    assert any(isinstance(c, TangentConstraint) for c in s.sketch.constraints)
    # back to lines: continue from the arc end, leaving it tangentially (direction -x)
    t.toggle_arc()
    act = t.click(s, (0.0, 20.0), tol_mm=TOL)
    out = s.add_shape(act.kind, list(act.clicks), dict(act.typed))
    assert out.ok and act.kind == "polyline"
    t.on_applied(s, act, out)
    # The line stays attached when the first segment's length changes
    assert s.add_dimension(DimensionRequest("line_length", (first,)), 45.0).ok
    a_end = _xy(s, s.sketch.entities[arc.id].start_id)
    assert a_end == pytest.approx((45.0, 0.0), abs=1e-6)
    # (the arc radius is free; it stays tangent to the first line at the shared point)
    ac = _xy(s, s.sketch.entities[arc.id].center_id)
    assert ac[0] == pytest.approx(45.0, abs=1e-6)
    assert t.hud_enter(s) is None and not t.pending  # Enter ends the chain


def test_spline_open_and_closed():
    s = _session()
    t = SketchToolState()
    t.set_tool("spline")
    for p in [(0.0, 0.0), (10.0, 6.0), (20.0, -3.0), (30.0, 4.0)]:
        assert t.click(s, p, tol_mm=TOL) is None
    act = t.hud_enter(s)  # Enter finishes
    assert isinstance(act, DrawAction) and act.kind == "spline" and len(act.clicks) == 4
    out = s.add_shape(act.kind, list(act.clicks))
    assert out.ok and isinstance(s.sketch.entities[out.entity_ids[0]], SketchSpline)
    assert s.sketch.entities[out.entity_ids[0]].control_point_ids[0] != "origin"
    assert any(isinstance(c, CoincidentConstraint) for c in s.sketch.constraints)  # first point snapped to origin
    s2 = _session()
    t.set_tool("spline")
    for p in [(50.0, 0.0), (70.0, 0.0), (70.0, 20.0), (50.0, 20.0)]:
        t.click(s2, p, tol_mm=TOL)
    act = t.click(s2, (50.3, 0.2), tol_mm=TOL)  # back on the first point: closed
    assert dict(act.typed) == {"closed": 1.0}
    out = s2.add_shape(act.kind, list(act.clicks), dict(act.typed))
    assert out.ok and s2.sketch.entities[out.entity_ids[0]].closed
    assert _area(s2) > 300.0


# ---------------------------------------------------------------------------
# Trim / extend
# ---------------------------------------------------------------------------


def test_intersections_line_circle_arc():
    s = _session()
    ln = _shape(s, "line", (-20.0, 0.0), (20.0, 0.0)).entity_ids[0]
    c = _shape(s, "circle", (0.0, 0.0), (10.0, 0.0)).entity_ids[0]
    arc = _shape(s, "arc", (10.0, 5.0), (-10.0, 5.0), (0.0, 15.0)).entity_ids[0]
    assert _flat(sorted(intersections(s.sketch, ln, c))) == pytest.approx(_flat([(-10.0, 0.0), (10.0, 0.0)]))
    assert intersections(s.sketch, ln, arc) == []  # the arc's lower part is not drawn
    assert intersections(s.sketch, c, arc) == []  # they cross only on the undrawn lower half (y = 2.5)
    top = _shape(s, "circle", (0.0, 15.0), (3.0, 15.0)).entity_ids[0]
    hits = intersections(s.sketch, top, arc)
    assert len(hits) == 2 and all(h[1] == pytest.approx(14.55) for h in hits)


def test_trim_line_middle_piece_splits_and_keeps_collinear():
    s = _session()
    base = _shape(s, "line", (0.0, 0.0), (60.0, 0.0), snap0="origin").entity_ids[0]
    s.add_constraint("horizontal", [base])
    _shape(s, "line", (20.0, -10.0), (20.0, 10.0))
    _shape(s, "line", (40.0, -10.0), (40.0, 10.0))
    out = s.trim(base, (30.0, 0.3))
    assert out.ok, out.message
    pieces = [e for e in out.entity_ids if isinstance(s.sketch.entities[e], SketchLine)]
    assert len(pieces) == 2
    spans = sorted(tuple(sorted((_xy(s, s.sketch.entities[e].start_id)[0], _xy(s, s.sketch.entities[e].end_id)[0]))) for e in pieces)
    assert _flat(spans) == pytest.approx([0.0, 20.0, 40.0, 60.0], abs=1e-7)
    assert s.undo() and len([e for e in s.sketch.entities.values() if isinstance(e, SketchLine)]) == 3


def test_trim_end_piece_and_dimension_removed():
    s = _session()
    base = _shape(s, "line", (0.0, 0.0), (60.0, 0.0)).entity_ids[0]
    cut = _shape(s, "line", (20.0, -10.0), (20.0, 10.0)).entity_ids[0]
    assert s.add_dimension(DimensionRequest("line_length", (base,)), 60.0).ok
    out = s.trim(base, (50.0, 0.0))
    assert out.ok and "dimension" in out.message
    ln = s.sketch.entities[base]
    assert _xy(s, ln.end_id) == pytest.approx((20.0, 0.0), abs=1e-7)
    assert not any(isinstance(c, LineLengthConstraint) and c.line_id == base for c in s.sketch.constraints)
    # the new end stays on the cutter
    assert any(type(c).__name__ == "PointOnLineConstraint" and c.line_id == cut for c in s.sketch.constraints)


def test_trim_circle_becomes_arc_and_isolated_line_is_deleted():
    s = _session()
    c = _shape(s, "circle", (0.0, 0.0), (10.0, 0.0)).entity_ids[0]
    _shape(s, "line", (-20.0, 0.0), (20.0, 0.0))
    out = s.trim(c, (0.0, -10.0))  # remove the lower half
    assert out.ok, out.message
    arc = s.sketch.entities[c]
    assert isinstance(arc, SketchArc)
    st, en = _xy(s, arc.start_id), _xy(s, arc.end_id)
    assert _flat(sorted([st, en])) == pytest.approx(_flat([(-10.0, 0.0), (10.0, 0.0)]), abs=1e-7)
    from cad_core.sketch.editor import distance_to_entity

    assert distance_to_entity(s.sketch, c, (0.0, 10.0)) == pytest.approx(0.0, abs=1e-7)
    assert distance_to_entity(s.sketch, c, (0.0, -10.0)) > 5.0
    lone = _shape(s, "line", (100.0, 100.0), (120.0, 100.0)).entity_ids[0]
    assert s.trim(lone, (110.0, 100.0)).ok and lone not in s.sketch.entities


def test_trim_arc_split_keeps_radius_equal():
    s = _session()
    arc = _shape(s, "arc", (10.0, 0.0), (-10.0, 0.0), (0.0, 10.0)).entity_ids[0]
    _shape(s, "line", (-3.0, -5.0), (-3.0, 20.0))
    _shape(s, "line", (3.0, -5.0), (3.0, 20.0))
    out = s.trim(arc, (0.0, 10.0))
    assert out.ok, out.message
    arcs = [e for e in out.entity_ids if isinstance(s.sketch.entities.get(e), SketchArc)]
    assert len(arcs) == 2
    assert any(isinstance(c, EqualConstraint) for c in s.sketch.constraints)
    assert s.add_dimension(DimensionRequest("radius", (arcs[0],)), 12.0).ok
    assert _radius(s, arcs[1]) == pytest.approx(12.0, abs=1e-6)


def test_extend_line_and_arc():
    s = _session()
    ln = _shape(s, "line", (0.0, 0.0), (10.0, 0.0)).entity_ids[0]
    wall = _shape(s, "line", (30.0, -10.0), (30.0, 10.0)).entity_ids[0]
    out = s.extend(ln, (9.0, 0.5))
    assert out.ok, out.message
    assert _xy(s, s.sketch.entities[ln].end_id) == pytest.approx((30.0, 0.0), abs=1e-7)
    assert wall in s.sketch.entities
    assert not s.extend(ln, (29.0, 0.0)).ok  # already on the wall: nothing further ahead
    arc = _shape(s, "arc", (60.0, 10.0), (50.0, 0.0), (60.0 - 7.0710678, 7.0710678)).entity_ids[0]  # around (60, 0)
    _shape(s, "line", (40.0, -5.0), (80.0, -5.0))
    out = s.extend(arc, (50.5, 0.5))
    assert out.ok, out.message
    end = _xy(s, s.sketch.entities[arc].end_id)
    assert end[1] == pytest.approx(-5.0, abs=1e-7) and end[0] < 60.0
    assert _radius(s, arc) == pytest.approx(10.0, abs=1e-7)


def test_extend_refuses_connected_end():
    s = _session()
    ids = _rect(s)
    _shape(s, "line", (60.0, -10.0), (60.0, 30.0))
    assert not s.extend(ids[0], (39.0, 0.0)).ok


# ---------------------------------------------------------------------------
# Fillet / chamfer
# ---------------------------------------------------------------------------


def _corner(s: SketchEditSession, xy) -> str:
    hit = s.nearest_point(xy, 0.5)
    assert hit is not None
    return hit[0]


def test_fillet_rectangle_corner_geometry_tangency_and_dof():
    s = _session()
    ids = _rect(s, snap0="origin")
    assert s.add_dimension(DimensionRequest("line_length", (ids[0],)), 40.0).ok
    assert s.add_dimension(DimensionRequest("line_length", (ids[1],)), 20.0).ok
    dof_before = s.dof_analysis().dof
    out = s.fillet(_corner(s, (40.0, 20.0)), 5.0)
    assert out.ok, out.message
    arc = s.sketch.entities[out.entity_ids[0]]
    assert isinstance(arc, SketchArc)
    assert _xy(s, arc.center_id) == pytest.approx((35.0, 15.0), abs=1e-7)
    assert _flat(sorted([_xy(s, arc.start_id), _xy(s, arc.end_id)])) == pytest.approx(_flat([(35.0, 20.0), (40.0, 15.0)]), abs=1e-7)
    assert sum(isinstance(c, TangentConstraint) for c in s.sketch.constraints) == 2
    rad = next(c for c in s.sketch.constraints if isinstance(c, RadiusConstraint))
    assert rad.name and rad.radius.mm == 5.0
    assert s.dof_analysis().dof == dof_before  # radius dim balances the new freedom
    # the line-length dimensions now measure to the virtual sharp
    length_dims = [c for c in s.sketch.constraints if isinstance(c, (LineLengthConstraint, DistanceConstraint))]
    assert len(length_dims) == 2
    assert _area(s) == pytest.approx(800.0 - (4 - math.pi) * 25.0 / 4.0, rel=1e-6)
    # change the radius: still tangent, outer size unchanged
    assert s.set_dimension_value(rad.id, 8.0).ok
    assert _xy(s, arc.center_id) == pytest.approx((32.0, 12.0), abs=1e-6)
    assert _area(s) == pytest.approx(800.0 - (4 - math.pi) * 64.0 / 4.0, rel=1e-6)


def test_fillet_too_large_and_not_a_corner():
    s = _session()
    _rect(s, b=(10.0, 4.0))
    bad = s.fillet(_corner(s, (10.0, 4.0)), 6.0)
    assert not bad.ok and "too large" in bad.message
    s2 = _session()
    _shape(s2, "line", (0.0, 0.0), (10.0, 0.0))
    assert not s2.fillet(_corner(s2, (10.0, 0.0)), 1.0).ok


def test_chamfer_corner():
    s = _session()
    ids = _rect(s, snap0="origin")
    assert s.add_dimension(DimensionRequest("line_length", (ids[2],)), 40.0).ok  # top and left: fix the size
    assert s.add_dimension(DimensionRequest("line_length", (ids[3],)), 20.0).ok
    out = s.chamfer(_corner(s, (40.0, 0.0)), 3.0)
    assert out.ok, out.message
    ch = s.sketch.entities[out.entity_ids[0]]
    assert _flat(sorted([_xy(s, ch.start_id), _xy(s, ch.end_id)])) == pytest.approx(_flat([(37.0, 0.0), (40.0, 3.0)]), abs=1e-7)
    dims = [c for c in s.sketch.constraints if isinstance(c, DistanceConstraint)]
    assert len(dims) == 2 and len({c.name for c in dims}) == 2 and all(c.distance.mm == 3.0 for c in dims)
    assert _area(s) == pytest.approx(800.0 - 4.5, rel=1e-6)
    assert s.set_dimension_value(dims[0].id, 5.0).ok and s.set_dimension_value(dims[1].id, 5.0).ok
    assert _area(s) == pytest.approx(800.0 - 12.5, rel=1e-6)


# ---------------------------------------------------------------------------
# Offset / mirror / patterns / construction
# ---------------------------------------------------------------------------


def test_offset_closed_rectangle_outward_and_inward_linked():
    s = _session()
    ids = _rect(s, snap0="origin")
    assert s.add_dimension(DimensionRequest("line_length", (ids[0],)), 40.0).ok
    assert s.add_dimension(DimensionRequest("line_length", (ids[1],)), 20.0).ok
    assert s.chain_of(ids[0]) == list(ids)
    out = s.offset(ids, 2.0, (45.0, 10.0))  # outside
    assert out.ok, out.message
    off = next(c for c in s.sketch.constraints if isinstance(c, OffsetConstraint))
    assert off.name and len(off.pairs) == 4
    new_pts = {round(v, 6) for e in out.entity_ids for pid in s.sketch.entity_point_ids(e) for v in _xy(s, pid)}
    assert new_pts == {-2.0, 42.0, 22.0}
    assert _area(s) == pytest.approx(44.0 * 24.0 - 800.0, rel=1e-6)  # ring between the profiles
    assert s.set_dimension_value(off.id, 5.0).ok
    assert _area(s) == pytest.approx(50.0 * 30.0 - 800.0, rel=1e-6)
    assert s.dof_analysis().dof == 0  # the offset profile is fully defined by its source
    s2 = _session()
    ids2 = _rect(s2)
    assert s2.offset(ids2, 3.0, (20.0, 10.0)).ok  # inside
    assert _area(s2) == pytest.approx(800.0 - 34.0 * 14.0, rel=1e-6)


def test_offset_circle_and_line_arc_chain():
    s = _session()
    c = _shape(s, "circle", (0.0, 0.0), (10.0, 0.0)).entity_ids[0]
    out = s.offset([c], 4.0, (0.0, 2.0))
    assert out.ok and s.sketch.entities[out.entity_ids[0]].radius == pytest.approx(6.0)
    assert s.sketch.entities[out.entity_ids[0]].center_id == s.sketch.entities[c].center_id
    s2 = _session()
    t = SketchToolState()
    t.set_tool("polyline")
    t.click(s2, (100.0, 0.0), tol_mm=TOL)
    act = t.click(s2, (130.0, 0.0), tol_mm=TOL)
    o = s2.add_shape(act.kind, list(act.clicks))
    t.on_applied(s2, act, o)
    t.toggle_arc()
    act = t.click(s2, (130.0, 20.0), tol_mm=TOL)
    o = s2.add_shape(act.kind, list(act.clicks))
    chain = s2.chain_of(o.entity_ids[0])
    assert len(chain) == 2
    out = s2.offset(chain, 2.0, (115.0, 3.0))  # left of the travel direction = inside of the arc
    assert out.ok, out.message
    new_line, new_arc = (s2.sketch.entities[e] for e in out.entity_ids)
    assert isinstance(new_line, SketchLine) and isinstance(new_arc, SketchArc)
    assert _xy(s2, new_line.end_id) == pytest.approx((130.0, 2.0), abs=1e-7)
    assert new_line.end_id == new_arc.start_id
    assert _radius(s2, new_arc.id) == pytest.approx(8.0, abs=1e-7)


def test_mirror_symmetric_and_follows_source():
    s = _session()
    axis = _shape(s, "line", (0.0, -50.0), (0.0, 50.0)).entity_ids[0]  # drawn vertical: automatic V
    ln = _shape(s, "line", (0.0, 10.0), (20.0, 30.0)).entity_ids[0]  # starts on the axis
    circ = _shape(s, "circle", (15.0, -10.0), (19.0, -10.0)).entity_ids[0]
    out = s.mirror([ln, circ, axis], axis)
    assert out.ok, out.message
    m_ln, m_circ = (s.sketch.entities[e] for e in out.entity_ids)
    assert m_ln.start_id == s.sketch.entities[ln].start_id  # the point on the axis is shared
    assert _xy(s, m_ln.end_id) == pytest.approx((-20.0, 30.0), abs=1e-7)
    assert _xy(s, m_circ.center_id) == pytest.approx((-15.0, -10.0), abs=1e-7)
    assert sum(isinstance(c, SymmetricConstraint) for c in s.sketch.constraints) == 2
    assert s.add_dimension(DimensionRequest("diameter", (circ,)), 12.0).ok
    assert m_circ.radius == pytest.approx(6.0, abs=1e-7)
    assert s.add_dimension(DimensionRequest("line_length", (ln,)), 40.0).ok
    assert _length(s, m_ln.id) == pytest.approx(40.0, abs=1e-6)


def test_linear_and_circular_patterns_equal_copies():
    s = _session()
    c = _shape(s, "circle", (10.0, 0.0), (12.0, 0.0)).entity_ids[0]
    out = s.linear_pattern([c], (10.0, 0.0), 4)
    assert out.ok and len(out.entity_ids) == 3
    centers = sorted(_xy(s, s.sketch.entities[e].center_id) for e in out.entity_ids)
    assert _flat(centers) == pytest.approx([20.0, 0.0, 30.0, 0.0, 40.0, 0.0])
    assert s.add_dimension(DimensionRequest("diameter", (c,)), 6.0).ok
    assert all(s.sketch.entities[e].radius == pytest.approx(3.0, abs=1e-7) for e in out.entity_ids)
    s2 = _session()
    ln = _shape(s2, "line", (20.0, 0.0), (30.0, 0.0)).entity_ids[0]
    out = s2.circular_pattern([ln], (0.0, 0.0), 6)
    assert out.ok and len(out.entity_ids) == 5
    ends = sorted(round(math.degrees(math.atan2(*reversed(_xy(s2, s2.sketch.entities[e].start_id)))) % 360, 6) for e in out.entity_ids)
    assert ends == pytest.approx([60.0, 120.0, 180.0, 240.0, 300.0])
    assert sum(isinstance(cc, EqualConstraint) for cc in s2.sketch.constraints) == 5
    half = s2.circular_pattern([ln], (0.0, 0.0), 3, 90.0)
    assert half.ok
    angs = sorted(round(math.degrees(math.atan2(*reversed(_xy(s2, s2.sketch.entities[e].start_id)))) % 360, 6) for e in half.entity_ids)
    assert angs == pytest.approx([45.0, 90.0])
    assert not s2.linear_pattern([ln], (0.0, 0.0), 3).ok


def test_construction_toggle_excludes_from_profile():
    s = _session()
    ids = _rect(s)
    c = _shape(s, "circle", (20.0, 10.0), (25.0, 10.0)).entity_ids[0]
    assert _area(s) == pytest.approx(800.0 - math.pi * 25.0, rel=1e-6)
    assert s.toggle_construction([c]).ok and s.sketch.entities[c].construction
    assert _area(s) == pytest.approx(800.0, rel=1e-6)
    assert s.toggle_construction([c, ids[0]]).ok  # mixed -> all construction
    assert s.sketch.entities[c].construction and s.sketch.entities[ids[0]].construction
    assert s.toggle_construction([c, ids[0]]).ok
    assert not s.sketch.entities[c].construction


# ---------------------------------------------------------------------------
# Manual constraints
# ---------------------------------------------------------------------------


def test_each_manual_constraint_solves():
    s = _session()
    a = _shape(s, "line", (0.0, 0.0), (30.0, 3.0)).entity_ids[0]
    b = _shape(s, "line", (5.0, 10.0), (25.0, 16.0)).entity_ids[0]
    c1 = _shape(s, "circle", (60.0, 0.0), (65.0, 0.0)).entity_ids[0]
    c2 = _shape(s, "circle", (62.0, 1.0), (70.0, 1.0)).entity_ids[0]
    arc = _shape(s, "arc", (100.0, 0.0), (80.0, 0.0), (90.0, 9.0)).entity_ids[0]
    sk = s.sketch
    la, lb = sk.entities[a], sk.entities[b]

    def ok(kind, refs):
        out = s.add_constraint(kind, refs)
        assert out.ok, (kind, out.message)
        return out

    ok("horizontal", [a])
    assert _xy(s, la.start_id)[1] == pytest.approx(_xy(s, la.end_id)[1], abs=1e-9)
    ok("parallel", [a, b])
    assert _xy(s, lb.start_id)[1] == pytest.approx(_xy(s, lb.end_id)[1], abs=1e-9)
    ok("equal", [a, b])
    assert _length(s, a) == pytest.approx(_length(s, b), abs=1e-7)
    ok("concentric", [c1, c2])
    assert _xy(s, sk.entities[c1].center_id) == pytest.approx(_xy(s, sk.entities[c2].center_id), abs=1e-9)
    ok("equal", [c1, arc])
    assert sk.entities[c1].radius == pytest.approx(_radius(s, arc), abs=1e-7)
    ok("tangent", [b, arc])
    ca = _xy(s, sk.entities[arc].center_id)
    from cad_core.sketch.draw_tools import point_to_line_distance

    assert point_to_line_distance(ca, _xy(s, lb.start_id), _xy(s, lb.end_id)) == pytest.approx(_radius(s, arc), abs=1e-7)
    p_free = _shape(s, "line", (200.0, 0.0), (210.0, 5.0)).entity_ids[0]
    lf = sk.entities[p_free]
    ok("midpoint", [lf.start_id, a])
    mid = ((_xy(s, la.start_id)[0] + _xy(s, la.end_id)[0]) / 2, (_xy(s, la.start_id)[1] + _xy(s, la.end_id)[1]) / 2)
    assert _xy(s, lf.start_id) == pytest.approx(mid, abs=1e-7)
    ok("coincident", [lf.end_id, sk.entities[c2].center_id])
    assert _xy(s, lf.end_id) == pytest.approx(_xy(s, sk.entities[c2].center_id), abs=1e-9)
    q = _shape(s, "line", (300.0, 0.0), (310.0, 10.0)).entity_ids[0]
    lq = sk.entities[q]
    ok("coincident", [lq.start_id, b])  # point on line
    ok("vertical", [q])
    axis = _shape(s, "line", (400.0, -10.0), (400.0, 10.0)).entity_ids[0]  # automatic V
    m = _shape(s, "line", (390.0, 0.0), (395.0, 2.0)).entity_ids[0]
    lm = sk.entities[m]
    ok("symmetric", [lm.start_id, lm.end_id, axis])
    sa, sb = _xy(s, lm.start_id), _xy(s, lm.end_id)
    assert (sa[0] + sb[0]) / 2 == pytest.approx(_xy(s, sk.entities[axis].start_id)[0], abs=1e-7)
    assert sa[1] == pytest.approx(sb[1], abs=1e-7)
    ok("fix", [c1])
    before = _xy(s, sk.entities[c1].center_id)
    assert s.add_dimension(DimensionRequest("diameter", (c2,)), 30.0).ok
    assert _xy(s, sk.entities[c1].center_id) == pytest.approx(before, abs=1e-9)
    assert set(CONSTRAINT_KINDS) >= {"perpendicular", "symmetric", "fix"}
    p1 = _shape(s, "line", (500.0, 0.0), (520.0, 3.0)).entity_ids[0]
    p2 = _shape(s, "line", (500.0, 10.0), (505.0, 25.0)).entity_ids[0]
    ok("perpendicular", [p1, p2])
    l1, l2 = sk.entities[p1], sk.entities[p2]
    d1 = (_xy(s, l1.end_id)[0] - _xy(s, l1.start_id)[0], _xy(s, l1.end_id)[1] - _xy(s, l1.start_id)[1])
    d2 = (_xy(s, l2.end_id)[0] - _xy(s, l2.start_id)[0], _xy(s, l2.end_id)[1] - _xy(s, l2.start_id)[1])
    assert d1[0] * d2[0] + d1[1] * d2[1] == pytest.approx(0.0, abs=1e-6)


def test_redundant_and_invalid_manual_constraints_are_rejected_and_named():
    s = _session()
    ids = _rect(s)
    out = s.add_constraint("horizontal", [ids[0]])  # already horizontal
    assert not out.ok and "Redundant with" in out.message and out.conflict_ids
    assert not s.add_constraint("tangent", [ids[0], ids[1]]).ok  # two lines
    assert not s.add_constraint("teleport", [ids[0]]).ok
    assert not s.add_constraint("midpoint", [ids[0], ids[1]]).ok


def test_symmetric_lines_and_circles_about_axis():
    s = _session()
    axis = _shape(s, "line", (0.0, -20.0), (0.0, 20.0)).entity_ids[0]  # automatic V
    a = _shape(s, "line", (5.0, 0.0), (10.0, 10.0)).entity_ids[0]
    b = _shape(s, "line", (-11.0, 9.0), (-4.0, 1.0)).entity_ids[0]  # roughly mirrored, reversed direction
    assert s.add_constraint("symmetric", [a, b, axis]).ok
    la, lb = s.sketch.entities[a], s.sketch.entities[b]
    assert _xy(s, lb.end_id) == pytest.approx((-_xy(s, la.start_id)[0], _xy(s, la.start_id)[1]), abs=1e-7)
    c1 = _shape(s, "circle", (20.0, 5.0), (23.0, 5.0)).entity_ids[0]
    c2 = _shape(s, "circle", (-19.0, 4.0), (-15.0, 4.0)).entity_ids[0]
    assert s.add_constraint("symmetric", [c1, c2, axis]).ok
    assert s.sketch.entities[c1].radius == pytest.approx(s.sketch.entities[c2].radius, abs=1e-7)


# ---------------------------------------------------------------------------
# Tool state: modify tools
# ---------------------------------------------------------------------------


def test_modify_tools_emit_actions_with_hud_values():
    s = _session()
    ids = _rect(s)
    t = SketchToolState()
    t.set_tool("fillet")
    pv = t.hover(s, (40.2, 19.8), tol_mm=TOL)
    assert pv.snap_marker == pytest.approx((40.0, 20.0)) and pv.hud is not None and pv.hud.labels == ("R",)
    assert pv.hud.texts == ("2",)
    assert t.hud_type("4")
    act = t.click(s, (40.2, 19.8), tol_mm=TOL)
    assert isinstance(act, ModifyAction) and act.kind == "fillet" and act.value == 4.0
    assert t.values["fillet"] == 4.0  # remembered
    assert s.fillet(act.target, act.value).ok
    t.set_tool("trim")
    act = t.click(s, (20.0, 0.2), tol_mm=TOL)
    assert act == ModifyAction("trim", ids[0], (20.0, 0.2), None)
    assert t.click(s, (200.0, 200.0), tol_mm=TOL) is None
    t.set_tool("mirror")
    assert t.click(s, (20.0, 0.2), tol_mm=TOL).target == ids[0]
    t.set_tool("offset")
    t.hud_type("3")
    assert t.hud_enter(s) is None and t.values["offset"] == 3.0
    act = t.click(s, (20.0, -0.3), tol_mm=TOL)
    assert act.kind == "offset" and act.value == 3.0
    assert s.offset(s.chain_of(act.target), act.value, act.pos).ok
