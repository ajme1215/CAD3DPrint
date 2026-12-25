"""Does a hole fit where it is? Finds holes that touch or cross an edge, break out at the side, go through although they have
a depth, or miss the part, and names the distance or diameter that would fit. Nothing is moved here.

A hole fits when its circle lies inside the flat face it starts on, and when no wall that runs along the hole is closer to
its middle than its radius (a wide face can sit on a narrow body: the rim of a bushing). A hole that starts on no flat face
of the body, for example on a plane inside it, is only checked against the walls.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_ON, TopAbs_REVERSED
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt

from cad_core.modeling.features import SketchFeature
from cad_core.modeling.operations import _parts
from cad_core.sketch.constraints import HorizontalDistanceConstraint, VerticalDistanceConstraint

#: The thinnest wall (mm) next to a hole that counts as one: less is "touches an edge"
WALL_TOL_MM = 0.01
_ON_PLANE_MM = 1e-4
_PARALLEL = 1e-6
_CURVE_PIECES = 96  # a curved edge that is no full circle is looked at as this many straight pieces
_SEARCH_STEPS = 400

Vec = tuple[float, float, float]


@dataclass(slots=True)
class HoleRoom:
    """The room for holes of one direction on one body: ``margin`` says how much wall is left around a hole."""

    target: TopoDS_Shape
    plane: object  # SketchPlane
    axis: Vec
    end: float  # how far the holes go
    start_radius: float  # with the counterbore or countersink
    radius: float
    _faces: list[TopoDS_Face] = field(default_factory=list)
    _segments: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    _circles: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    _walls: list[tuple[TopoDS_Shape, Bnd_Box, tuple[float, float, float] | None]] = field(default_factory=list)
    _lines: IntCurvesFace_ShapeIntersector = field(default_factory=IntCurvesFace_ShapeIntersector)

    def __post_init__(self) -> None:
        axis, origin = np.asarray(self.axis), np.asarray(self.plane.origin_mm)
        for shape in _parts(self.target, TopAbs_FACE):
            face = TopoDS.Face_s(shape)
            surface = BRepAdaptor_Surface(face)
            if surface.GetType() == GeomAbs_Plane:
                pln = surface.Plane()
                n, p = pln.Axis().Direction(), pln.Location()
                along = abs(float(np.dot((n.X(), n.Y(), n.Z()), axis)))
                off = float(np.dot(np.asarray((p.X(), p.Y(), p.Z())) - origin, axis))
                if along >= 1.0 - _PARALLEL and abs(off) <= _ON_PLANE_MM:
                    self._faces.append(face)
                is_wall = along <= _PARALLEL
            elif surface.GetType() == GeomAbs_Cylinder:
                d = surface.Cylinder().Axis().Direction()
                is_wall = abs(float(np.dot((d.X(), d.Y(), d.Z()), axis))) >= 1.0 - _PARALLEL
            else:
                is_wall = False
            if is_wall:
                box = Bnd_Box()
                BRepBndLib.Add_s(face, box)
                self._walls.append((face, box, self._as_a_hole(surface, face)))
        self._read_outline()
        self._lines.Load(self.target, 1e-7)

    def _as_a_hole(self, surface: BRepAdaptor_Surface, face: TopoDS_Face) -> tuple[float, float, float] | None:
        """(x, y, radius) of a round wall with the material around it, like the wall of a hole; ``None`` for others."""
        if surface.GetType() != GeomAbs_Cylinder:
            return None
        cylinder = surface.Cylinder()
        if cylinder.Position().Direct() != (face.Orientation() == TopAbs_REVERSED):
            return None
        return (*self._to_2d(cylinder.Axis().Location()), cylinder.Radius())

    def _read_outline(self) -> None:
        """The edges around the faces the holes start on, in sketch coordinates."""
        numbers, seen = TopTools_IndexedMapOfShape(), Counter()  # (the same edge has the same number, whichever way it runs)
        edges = [(numbers.Add(e), e) for face in self._faces for e in _parts(face, TopAbs_EDGE)]
        seen.update(k for k, _e in edges)
        segments, circles = [], []
        for number, shape in edges:
            if seen[number] > 1:
                continue  # between two faces on one level, or the seam of a face: nothing ends there
            edge = TopoDS.Edge_s(shape)
            if BRep_Tool.Degenerated_s(edge):
                continue
            curve = BRepAdaptor_Curve(edge)
            first, last = curve.FirstParameter(), curve.LastParameter()
            if curve.GetType() == GeomAbs_Circle and abs(last - first) >= 2.0 * math.pi - 1e-9:
                circle = curve.Circle()
                circles.append((*self._to_2d(circle.Location()), circle.Radius()))
                continue
            pieces = 1 if curve.GetType() == GeomAbs_Line else _CURVE_PIECES
            points = [self._to_2d(curve.Value(first + (last - first) * k / pieces)) for k in range(pieces + 1)]
            segments += [(*a, *b) for a, b in zip(points, points[1:])]
        if segments:
            self._segments = np.asarray(segments, float)
        if circles:
            self._circles = np.asarray(circles, float)

    def _to_2d(self, p: gp_Pnt) -> tuple[float, float]:
        d = np.asarray((p.X(), p.Y(), p.Z())) - np.asarray(self.plane.origin_mm)
        return float(d @ np.asarray(self.plane.x_dir)), float(d @ np.asarray(self.plane.y_dir))

    @property
    def on_a_face(self) -> bool:
        return bool(self._faces)

    def thickness(self, at: tuple[float, float], radius: float = 0.0) -> float:
        """How deep the material goes from the start, where it is thinnest under a hole of ``radius``; infinite without material there."""
        around = [(at[0] + 0.999 * radius * math.cos(a), at[1] + 0.999 * radius * math.sin(a)) for a in np.arange(8) * math.pi / 4.0] if radius > 0.0 else []
        ends = [next((end for start, end in self.material(p) if start <= _ON_PLANE_MM), math.inf) for p in (at, *around)]
        return min(ends)

    def head_breaks_out(self, at: tuple[float, float], depth: float, *, straight: bool) -> bool:
        """Does the room for the screw head, ``depth`` deep and as wide as ``start_radius``, come out on the other side? ``straight``: a
        counterbore; else a countersink, which gets narrower down to the hole."""
        if straight:
            return depth >= self.thickness(at, self.start_radius) - WALL_TOL_MM
        half = (self.radius + self.start_radius) / 2.0
        return depth >= self.thickness(at, self.radius) - WALL_TOL_MM or depth / 2.0 >= self.thickness(at, half) - WALL_TOL_MM

    def room_at_the_start(self, at: tuple[float, float], radius: float = 0.0) -> float:
        """Distance (mm) to the nearest edge of the start face; negative outside it, infinite without such a face.

        Edges that lie wholly inside a hole of ``radius`` are drilled away and do not count (a smaller hole made wider).
        """
        if not self._faces:
            return math.inf
        q = np.asarray(at, float)
        near, drilled = math.inf, False
        gone = radius - WALL_TOL_MM
        if len(self._segments):
            a, b = self._segments[:, :2], self._segments[:, 2:]
            ab = b - a
            t = np.clip(((q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-24), 0.0, 1.0)
            far = np.maximum(np.linalg.norm(a - q, axis=1), np.linalg.norm(b - q, axis=1))
            left = far >= gone
            drilled = not left.all()
            near = float(np.linalg.norm(a + t[:, None] * ab - q, axis=1)[left].min(initial=math.inf))
        if len(self._circles):
            to_middle = np.linalg.norm(self._circles[:, :2] - q, axis=1)
            left = to_middle + self._circles[:, 2] >= gone
            drilled = drilled or not left.all()
            near = min(near, float(np.abs(to_middle - self._circles[:, 2])[left].min(initial=math.inf)))
        # Where something is drilled away, the middle may be in the air: then the border of the hole says if it is on the face
        p = gp_Pnt(*self.plane.to_3d_tuple(at[0] + (radius if drilled else 0.0), at[1]))
        inside = any(BRepClass_FaceClassifier(f, p, 1e-7).State() in (TopAbs_IN, TopAbs_ON) for f in self._faces)
        if not inside and math.isinf(near):
            return -radius  # it takes the whole face away
        return near if inside else -near

    def material(self, at: tuple[float, float]) -> list[tuple[float, float]]:
        """(from, to) of the pieces of material along the middle of the hole, up to its end."""
        self._lines.Perform(gp_Lin(gp_Pnt(*self.plane.to_3d_tuple(*at)), gp_Dir(*self.axis)), -_ON_PLANE_MM, 1e7)
        depths = sorted(self._lines.WParameter(i) for i in range(1, self._lines.NbPnt() + 1)) if self._lines.IsDone() else []
        depths = [d for i, d in enumerate(depths) if i == 0 or d - depths[i - 1] > _ON_PLANE_MM]
        if len(depths) % 2:
            depths.insert(0, 0.0)  # it starts inside the material
        return [(max(a, 0.0), b) for a, b in zip(depths[::2], depths[1::2]) if a < self.end]

    def room_along(self, at: tuple[float, float]) -> float:
        """Distance (mm) from the middle of the hole to the nearest wall that runs along it."""
        base, axis = np.asarray(self.plane.to_3d_tuple(*at)), np.asarray(self.axis)
        near = math.inf
        pieces = self.material(at)
        for x, y in ((0.9, 0.0), (-0.9, 0.0), (0.0, 0.9), (0.0, -0.9)):
            if not pieces:  # its middle is in the air, for example over a smaller hole
                pieces = self.material((at[0] + x * self.radius, at[1] + y * self.radius))
        for start, stop in pieces:
            stop = min(stop, self.end)
            for share in (0.1, 0.5, 0.9):
                q = base + (start + share * (stop - start)) * axis
                box = Bnd_Box()
                box.Add(gp_Pnt(*q))
                box.Enlarge(2.0 * self.start_radius + 1.0)
                vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*q)).Vertex()
                for face, around, hole in self._walls:
                    if around.IsOut(box):
                        continue
                    if hole is not None and math.dist(hole[:2], at) + hole[2] <= self.radius + WALL_TOL_MM:
                        continue  # a smaller hole that is drilled away
                    dist = BRepExtrema_DistShapeShape(vertex, face)
                    if not dist.IsDone() or dist.NbSolution() < 1:
                        continue
                    p = dist.PointOnShape2(1)
                    depth = float((np.asarray((p.X(), p.Y(), p.Z())) - base) @ axis)
                    if start + _ON_PLANE_MM < depth < stop - _ON_PLANE_MM:
                        near = min(near, float(dist.Value()))
        return near

    def in_a_wider_hole(self, at: tuple[float, float]) -> bool:
        """Does the hole start in the opening of a wider one, to make that deeper?"""
        return any(h is not None and math.dist(h[:2], at) + self.start_radius <= h[2] + WALL_TOL_MM for _, _, h in self._walls)

    def margin(self, at: tuple[float, float], *, in_a_hole: bool = False) -> float:
        """The thinnest wall (mm) left around a hole here; negative: it crosses an edge. ``in_a_hole``: a hole that starts
        in the opening of a wider one has nothing around it at the start, and that is as it should be."""
        start = self.room_at_the_start(at, self.start_radius) - self.start_radius
        if in_a_hole and start <= WALL_TOL_MM and self.in_a_wider_hole(at):
            start = math.inf
        return start if start <= WALL_TOL_MM else min(start, self.room_along(at) - self.radius)


def _placed_by(sketch: SketchFeature, point_id: str) -> list[tuple[str, float, tuple[float, float]]]:
    """(name, distance now, way the point goes when it grows) of the named distances that place a point from a fixed one."""
    out = []
    points = sketch.sketch.points
    for c in sketch.sketch.constraints:
        if not isinstance(c, (HorizontalDistanceConstraint, VerticalDistanceConstraint)) or not c.name:
            continue
        if point_id not in (c.point_a_id, c.point_b_id):
            continue
        other = c.point_a_id if point_id == c.point_b_id else c.point_b_id
        if other == point_id or other not in points or not points[other].fixed:
            continue
        sign = 1.0 if point_id == c.point_b_id else -1.0
        way = (sign, 0.0) if isinstance(c, HorizontalDistanceConstraint) else (0.0, sign)
        out.append((c.name, c.distance.mm, way))
    return out


def _nearest_fit(room: HoleRoom, at: tuple[float, float], way: tuple[float, float], reach: float) -> float | None:
    """The smallest change of a distance along ``way`` after which the hole fits; ``None`` if there is none."""

    def fits(change: float) -> bool:
        return room.margin((at[0] + change * way[0], at[1] + change * way[1])) > 0.0

    best: float | None = None
    for sign in (-1.0, 1.0):
        for k in range(1, _SEARCH_STEPS + 1):
            step = sign * reach * k / _SEARCH_STEPS
            if best is not None and abs(step) - reach / _SEARCH_STEPS >= abs(best):
                break
            if fits(step):
                bad, good = sign * reach * (k - 1) / _SEARCH_STEPS, step
                for _ in range(40):
                    middle = 0.5 * (bad + good)
                    bad, good = (bad, middle) if fits(middle) else (middle, good)
                if best is None or abs(good) < abs(best):
                    best = good
                break
    return best


def describe_misfit(
    room: HoleRoom, sketch: SketchFeature, at: tuple[float, float], point_id: str, which: str, *, missed: bool, text
) -> str:
    """What is wrong with the hole at ``at``, and what would fit; empty if it fits. ``text``: mm -> text with the unit."""
    margin = -math.inf if missed else room.margin(at, in_a_hole=True)
    if margin > WALL_TOL_MM:
        return ""
    what = "misses the part" if missed else "touches an edge" if margin >= -WALL_TOL_MM else "crosses an edge"
    if not missed and margin < -2.0 * room.start_radius:
        what = "is no longer on its face"
    box = Bnd_Box()
    BRepBndLib.Add_s(room.target, box)
    low, high = box.CornerMin(), box.CornerMax()
    corners = [(x, y, z) for x in (low.X(), high.X()) for y in (low.Y(), high.Y()) for z in (low.Z(), high.Z())]
    here = room.plane.to_3d_tuple(*at)
    reach = max(math.dist(here, c) for c in corners)
    limits = []
    if room.on_a_face:
        for name, now, way in _placed_by(sketch, point_id):
            change = _nearest_fit(room, at, way, reach)
            if change is not None and now + change > 0.0:
                word, most = ("under", "largest") if change < 0.0 else ("over", "smallest")
                limits.append((abs(change), f"{name} is {text(now)}, the {most} that fits is just {word} {text(now + change)}"))
    if limits:
        return f"{which} {what}: " + ", or ".join(t for _, t in sorted(limits)[:2])
    if not missed:
        space = min(room.room_at_the_start(at), room.room_along(at))
        if 0.0 < space < math.inf:
            return f"{which} {what}: the largest diameter that fits here is just under {text(2.0 * space)}"
    return f"{which} {what}"
