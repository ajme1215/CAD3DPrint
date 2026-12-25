"""Convert solved 2D sketches into OpenCascade TopoDS_Wire and planar TopoDS_Face."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING

from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.GC import GC_MakeArcOfCircle
from OCP.GProp import GProp_GProps
from OCP.GeomAPI import GeomAPI_PointsToBSpline
from OCP.GeomAbs import GeomAbs_C2
from OCP.ShapeFix import ShapeFix_Face
from OCP.TColgp import TColgp_Array1OfPnt
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopTools import TopTools_ListOfShape
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shape, TopoDS_Wire
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Elips, gp_Pln, gp_Pnt, gp_Vec

from cad_core.sketch.entities import SketchArc, SketchCircle, SketchEllipse, SketchLine, SketchSpline
from cad_core.sketch.solver import Sketch, SolveStatus

if TYPE_CHECKING:
    from cad_core.modeling.planes import SketchPlane


@dataclass(slots=True)
class _2DEdgeSegment:
    """2D representation of an entity for loop chaining and area classification."""

    edge_3d: TopoDS_Edge
    start_2d: tuple[float, float]
    end_2d: tuple[float, float]
    sample_2d: list[tuple[float, float]]
    closed_single: bool = False
    start_id: str = ""
    end_id: str = ""


def _dist2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _polygon_signed_area(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _point_in_polygon(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-18) + x1):
            inside = not inside
    return inside


def _lies_in(inner: Sequence[tuple[float, float]], outer: Sequence[tuple[float, float]]) -> bool:
    """Whether the outline ``inner`` lies in ``outer``. They may touch, and a curve comes as straight pieces, so it goes by most of the
    places a hair inside each line of ``inner``."""
    for axis in (0, 1):  # far apart: said quickly
        a, b = [p[axis] for p in inner], [p[axis] for p in outer]
        if max(a) < min(b) or min(a) > max(b):
            return False
    if _polygon_signed_area(list(inner)) < 0.0:
        inner = inner[::-1]
    yes = no = 0
    for (x0, y0), (x1, y1) in zip(inner, [*inner[1:], inner[0]]):
        size = math.hypot(x1 - x0, y1 - y0)
        if size < 1e-9:
            continue
        off = min(1e-4, 1e-3 * size) / size
        if _point_in_polygon(((x0 + x1) / 2 - off * (y1 - y0), (y0 + y1) / 2 + off * (x1 - x0)), list(outer)):
            yes += 1
        else:
            no += 1
    return yes > no


def _sample_arc_2d(
    cx: float, cy: float, sx: float, sy: float, ex: float, ey: float, ccw: bool, steps: int = 24
) -> tuple[list[tuple[float, float]], tuple[float, float]]:
    r = math.hypot(sx - cx, sy - cy)
    a0 = math.atan2(sy - cy, sx - cx)
    a1 = math.atan2(ey - cy, ex - cx)
    if ccw:
        sweep = (a1 - a0) % (2.0 * math.pi)
        if sweep < 1e-9:
            sweep = 2.0 * math.pi
    else:
        sweep = -((a0 - a1) % (2.0 * math.pi))
        if abs(sweep) < 1e-9:
            sweep = -2.0 * math.pi
    mid_angle = a0 + 0.5 * sweep
    mid_pt = (cx + r * math.cos(mid_angle), cy + r * math.sin(mid_angle))
    pts = [
        (cx + r * math.cos(a0 + sweep * (i / steps)), cy + r * math.sin(a0 + sweep * (i / steps)))
        for i in range(steps + 1)
    ]
    return pts, mid_pt


def _build_edge_segments(sketch: Sketch, plane: SketchPlane) -> list[_2DEdgeSegment]:
    segments: list[_2DEdgeSegment] = []

    for ent in sketch.entities.values():
        if ent.construction:
            continue

        if isinstance(ent, SketchLine):
            ps = sketch.points[ent.start_id]
            pe = sketch.points[ent.end_id]
            if _dist2d((ps.x, ps.y), (pe.x, pe.y)) < 1e-6:
                continue
            p3s = plane.to_3d(ps.x, ps.y)
            p3e = plane.to_3d(pe.x, pe.y)
            edge = BRepBuilderAPI_MakeEdge(p3s, p3e).Edge()
            segments.append(
                _2DEdgeSegment(
                    edge_3d=edge,
                    start_2d=(ps.x, ps.y),
                    end_2d=(pe.x, pe.y),
                    sample_2d=[(ps.x, ps.y), (pe.x, pe.y)],
                    start_id=ent.start_id,
                    end_id=ent.end_id,
                )
            )

        elif isinstance(ent, SketchCircle):
            pc = sketch.points[ent.center_id]
            if ent.radius <= 1e-5:
                continue
            ax2 = plane.to_gp_ax2_at(pc.x, pc.y)
            circ = gp_Circ(ax2, ent.radius)
            edge = BRepBuilderAPI_MakeEdge(circ).Edge()
            pts = [
                (pc.x + ent.radius * math.cos(2.0 * math.pi * i / 32), pc.y + ent.radius * math.sin(2.0 * math.pi * i / 32))
                for i in range(32)
            ]
            segments.append(
                _2DEdgeSegment(
                    edge_3d=edge,
                    start_2d=pts[0],
                    end_2d=pts[0],
                    sample_2d=pts,
                    closed_single=True,
                )
            )

        elif isinstance(ent, SketchArc):
            pc = sketch.points[ent.center_id]
            ps = sketch.points[ent.start_id]
            pe = sketch.points[ent.end_id]
            pts_2d, mid_2d = _sample_arc_2d(pc.x, pc.y, ps.x, ps.y, pe.x, pe.y, ent.ccw)
            p3s = plane.to_3d(ps.x, ps.y)
            p3m = plane.to_3d(mid_2d[0], mid_2d[1])
            p3e = plane.to_3d(pe.x, pe.y)
            arc_curve = GC_MakeArcOfCircle(p3s, p3m, p3e).Value()
            edge = BRepBuilderAPI_MakeEdge(arc_curve).Edge()
            segments.append(
                _2DEdgeSegment(
                    edge_3d=edge,
                    start_2d=(ps.x, ps.y),
                    end_2d=(pe.x, pe.y),
                    sample_2d=pts_2d,
                    start_id=ent.start_id,
                    end_id=ent.end_id,
                )
            )

        elif isinstance(ent, SketchEllipse):
            pc = sketch.points[ent.center_id]
            pm = sketch.points[ent.major_id]
            pn = sketch.points[ent.minor_id]
            a = _dist2d((pc.x, pc.y), (pm.x, pm.y))
            b = _dist2d((pc.x, pc.y), (pn.x, pn.y))
            if a <= 1e-5 or b <= 1e-5:
                continue
            # OpenCascade needs major >= minor: swap the axes when the "minor" one is longer
            ax_pt = pm if a >= b else pn
            big, small = max(a, b), min(a, b)
            p3c = plane.to_3d(pc.x, pc.y)
            xdir = gp_Dir(gp_Vec(p3c, plane.to_3d(ax_pt.x, ax_pt.y)))
            normal = plane.to_gp_ax2_at(pc.x, pc.y).Direction()
            elips = gp_Elips(gp_Ax2(p3c, normal, xdir), big, small)
            edge = BRepBuilderAPI_MakeEdge(elips).Edge()
            ux, uy = pm.x - pc.x, pm.y - pc.y
            vx, vy = pn.x - pc.x, pn.y - pc.y
            pts = [
                (pc.x + ux * math.cos(2.0 * math.pi * i / 48) + vx * math.sin(2.0 * math.pi * i / 48),
                 pc.y + uy * math.cos(2.0 * math.pi * i / 48) + vy * math.sin(2.0 * math.pi * i / 48))
                for i in range(48)
            ]
            segments.append(_2DEdgeSegment(edge_3d=edge, start_2d=pts[0], end_2d=pts[0], sample_2d=pts, closed_single=True))

        elif isinstance(ent, SketchSpline):
            ctrl_pts = [sketch.points[pid] for pid in ent.control_point_ids]
            if len(ctrl_pts) < 2:
                continue
            pts_2d = [(p.x, p.y) for p in ctrl_pts]
            if ent.closed and _dist2d(pts_2d[0], pts_2d[-1]) > 1e-5:
                pts_2d = pts_2d + [pts_2d[0]]
            arr = TColgp_Array1OfPnt(1, len(pts_2d))
            for idx, (x2d, y2d) in enumerate(pts_2d, start=1):
                arr.SetValue(idx, plane.to_3d(x2d, y2d))
            deg_min = min(ent.degree, max(1, len(pts_2d) - 1))
            deg_max = max(deg_min, min(8, len(pts_2d) - 1))
            bspline = GeomAPI_PointsToBSpline(arr, deg_min, deg_max, GeomAbs_C2, 1e-4).Curve()
            edge = BRepBuilderAPI_MakeEdge(bspline).Edge()
            is_closed = _dist2d(pts_2d[0], pts_2d[-1]) < 1e-4
            # Sample densely for polygon containment/area tests
            u0 = bspline.FirstParameter()
            u1 = bspline.LastParameter()
            sampled_2d: list[tuple[float, float]] = []
            for k in range(33):
                u = u0 + (u1 - u0) * (k / 32.0)
                p3 = gp_Pnt()
                bspline.D0(u, p3)
                sampled_2d.append(plane.project_3d(p3))
            segments.append(
                _2DEdgeSegment(
                    edge_3d=edge,
                    start_2d=pts_2d[0],
                    end_2d=pts_2d[-1],
                    sample_2d=sampled_2d,
                    closed_single=is_closed,
                    start_id=ent.control_point_ids[0],
                    end_id=ent.control_point_ids[-1],
                )
            )

    return segments


def _chain_loops(segments: list[_2DEdgeSegment], tol: float = 1e-3) -> list[tuple[TopoDS_Wire, list[tuple[float, float]]]]:
    """Chain 2D segments into closed TopoDS_Wires and their 2D boundary polygons."""
    loops: list[tuple[TopoDS_Wire, list[tuple[float, float]]]] = []
    remaining: list[_2DEdgeSegment] = []

    for seg in segments:
        if seg.closed_single:
            wb = BRepBuilderAPI_MakeWire()
            wb.Add(seg.edge_3d)
            if not wb.IsDone():
                raise ValueError("Failed to build closed single-edge wire")
            loops.append((wb.Wire(), seg.sample_2d))
        else:
            remaining.append(seg)

    chain: list[tuple[_2DEdgeSegment, bool]] = []
    closed: list[list[tuple[_2DEdgeSegment, bool]]] = []
    while remaining or chain:
        if not chain:
            chain = [(remaining.pop(0), False)]
        seg, rev = chain[-1]
        curr_pt, curr_id = (seg.start_2d, seg.start_id) if rev else (seg.end_2d, seg.end_id)
        # back at a corner it has passed: what lies between is an outline of its own (two shapes may touch in that corner)
        back = next((k for k in range(len(chain) - 1, -1, -1) if _dist2d(curr_pt, chain[k][0].end_2d if chain[k][1] else chain[k][0].start_2d) <= tol), None)
        if back is not None:
            closed.append(chain[back:])
            del chain[back:]
            continue
        near = [
            ((pid != curr_id, _dist2d(curr_pt, p)), -i, r)
            for i, cand in enumerate(remaining)
            for r, pid, p in ((False, cand.start_id, cand.start_2d), (True, cand.end_id, cand.end_2d))
            if _dist2d(curr_pt, p) <= tol
        ]
        if not near:
            start_pt = chain[0][0].start_2d
            raise ValueError(
                f"Sketch profile is not closed (gap of {_dist2d(curr_pt, start_pt):.4f} mm "
                f"between {curr_pt} and {start_pt})"
            )
        _d, i, r = min(near)
        chain.append((remaining.pop(-i), r))

    for chain in closed:
        if len(chain) == 2 and all(len(c.sample_2d) == 2 for c, _rev in chain):
            continue  # one line drawn twice: the side that two shapes share
        wb = BRepBuilderAPI_MakeWire()
        poly: list[tuple[float, float]] = []
        for seg, rev in chain:
            edge = TopoDS.Edge_s(seg.edge_3d.Reversed()) if rev else seg.edge_3d
            pts = list(reversed(seg.sample_2d)) if rev else seg.sample_2d
            wb.Add(edge)
            if not poly:
                poly.extend(pts)
            else:
                poly.extend(pts[1:])

        if not wb.IsDone():
            raise ValueError("Failed to assemble closed TopoDS_Wire from sketch edges")
        loops.append((wb.Wire(), poly))

    return loops


def _face_area(shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, props)
    return abs(props.Mass())


def _refuse_crossing_loops(loops: list[tuple[TopoDS_Wire, list[tuple[float, float]]]], plane: gp_Pln) -> set[tuple[int, int]]:
    """The pairs of outlines that touch; raises if two of them cross. OpenCascade makes a face of them that counts as valid, but its area is wrong.

    Outlines that lie beside or inside each other, or that only touch, are fine.
    """
    touching: set[tuple[int, int]] = set()
    boxes = [(min(xs), min(ys), max(xs), max(ys)) for xs, ys in (zip(*poly) for _, poly in loops)]
    for i, j in combinations(range(len(loops)), 2):
        a, b = boxes[i], boxes[j]
        # the samples of an arc lie a little inside its true outline
        slack = 0.02 * max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
        if a[0] > b[2] + slack or b[0] > a[2] + slack or a[1] > b[3] + slack or b[1] > a[3] + slack:
            continue
        if BRepExtrema_DistShapeShape(loops[i][0], loops[j][0]).Value() > 1e-6:
            continue
        touching.add((i, j))
        faces = [BRepBuilderAPI_MakeFace(plane, loops[k][0], True).Face() for k in (i, j)]
        shared, smaller = _face_area(BRepAlgoAPI_Common(*faces).Shape()), min(map(_face_area, faces))
        if 1e-6 * smaller < shared < (1.0 - 1e-6) * smaller:
            raise ValueError("two outlines cross each other. Move them apart, or draw them as one outline")
    return touching


def _cut_out(plane: gp_Pln, outer: TopoDS_Wire, holes: list[TopoDS_Wire], name: str) -> list[TopoDS_Face]:
    """The face inside ``outer`` without the ``holes``, for holes that touch the rim or each other: those are no holes of a face."""
    shape: TopoDS_Shape = BRepBuilderAPI_MakeFace(plane, outer, True).Face()
    want = _face_area(shape)
    body, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    body.Append(shape)
    for wire in holes:
        hole = BRepBuilderAPI_MakeFace(plane, wire, True).Face()
        want -= _face_area(hole)
        tools.Append(hole)
    cut = BRepAlgoAPI_Cut()
    cut.SetArguments(body)
    cut.SetTools(tools)
    cut.Build()
    shape = cut.Shape()
    explorer, faces = TopExp_Explorer(shape, TopAbs_FACE), []
    while explorer.More():
        faces.append(TopoDS.Face_s(explorer.Current()))
        explorer.Next()
    if not faces or abs(sum(map(_face_area, faces)) - want) > 1e-6 * max(want, 1.0):
        raise ValueError(f"In sketch '{name}' a hole touches the outline and could not be cut out. Move it a little")
    return [TopoDS.Face_s(f.Reversed()) if f.Orientation() == TopAbs_REVERSED else f for f in faces]


def sketch_to_faces(sketch: Sketch, plane: SketchPlane) -> list[TopoDS_Face]:
    """Solve a 2D sketch and construct planar OCCT TopoDS_Faces with inner holes."""
    solve_res = sketch.solve()
    if solve_res.status == SolveStatus.CONFLICTING:
        raise ValueError(f"Cannot build face from conflicting sketch '{sketch.name}': {solve_res.message}")

    segments = _build_edge_segments(sketch, plane)
    if not segments:
        raise ValueError(f"Sketch '{sketch.name}' has no non-construction geometry")

    loops = _chain_loops(segments)
    if not loops:
        raise ValueError(f"Sketch '{sketch.name}' produced no closed loops")

    # the same outline drawn twice counts once
    loops = list({frozenset((round(x, 4), round(y, 4)) for x, y in poly): (wire, poly) for wire, poly in reversed(loops)}.values())[::-1]
    gp_plane = gp_Pln(plane.to_gp_ax3())
    touching = _refuse_crossing_loops(loops, gp_plane)

    # Classify containment depth: even depth -> outer profile, odd depth -> hole
    areas = [abs(_polygon_signed_area(poly)) for _, poly in loops]
    n_loops = len(loops)
    parents: list[int | None] = [None] * n_loops
    depths = [0] * n_loops

    for i in range(n_loops):
        containing: list[int] = []
        for j in range(n_loops):
            if i == j or areas[j] <= areas[i]:
                continue
            if _lies_in(loops[i][1], loops[j][1]):
                containing.append(j)
        depths[i] = len(containing)
        if containing:
            # Immediate parent is the smallest containing loop
            parents[i] = min(containing, key=lambda idx: areas[idx])

    faces: list[TopoDS_Face] = []

    for i in range(n_loops):
        if depths[i] % 2 != 0:
            continue  # Skip holes; they are attached to their outer loop
        outer_wire, outer_poly = loops[i]
        # Ensure outer wire is CCW relative to plane normal (positive 2D signed area)
        if _polygon_signed_area(outer_poly) < 0:
            outer_wire = TopoDS.Wire_s(outer_wire.Reversed())

        holes = [j for j in range(n_loops) if parents[j] == i]
        if any({a, b} <= {i, *holes} for a, b in touching):
            faces += _cut_out(gp_plane, outer_wire, [loops[j][0] for j in holes], sketch.name)
            continue
        face_maker = BRepBuilderAPI_MakeFace(gp_plane, outer_wire, True)
        for j in holes:
            hole_wire, hole_poly = loops[j]
            # Hole wire must be CW relative to plane normal (negative 2D signed area)
            if _polygon_signed_area(hole_poly) > 0:
                hole_wire = TopoDS.Wire_s(hole_wire.Reversed())
            face_maker.Add(hole_wire)

        if not face_maker.IsDone():
            raise ValueError(f"Failed to construct planar face from sketch '{sketch.name}'")

        raw_face = face_maker.Face()
        fixer = ShapeFix_Face(raw_face)
        fixer.FixOrientation()
        fixer.Perform()
        fixed_face = fixer.Face()
        if fixed_face.Orientation() == TopAbs_REVERSED:
            fixed_face = TopoDS.Face_s(fixed_face.Reversed())
        faces.append(fixed_face)

    return faces
