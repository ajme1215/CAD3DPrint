"""The outer edge of a flat face: its corners, its middle, and which flat faces look one way.

A corner is a place where two straight edges meet and the part sticks out. One that was rounded or beveled counts as the corner it was made
from, where the two straight edges would meet. Nothing here changes the part.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.GeomAbs import GeomAbs_Line, GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopoDS import TopoDS_Face, TopoDS_Shape
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt

from cad_core.modeling.operations import get_indexed_faces, outward_normal
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import _face_sample_points
from cad_core.modeling.shape_facts import HOLE, ShapeFacts

UV = tuple[float, float]
Vec3 = tuple[float, float, float]

_SAME_WAY = 1.0 - 1e-6
_STRAIGHT = math.radians(0.5)  # less than this is no corner
#: A bevel is at most this share of the shorter edge beside it. Longer ones are sides of their own, as in an octagon
_BEVEL_SHARE = 0.5
#: A rounding or bevel turns at most this far. The end of a slot turns by 180 degrees and has no corners
_MOST_TURN = math.radians(170.0)
_BEVEL_TURN = math.radians(135.0)
_CURVE_PIECES = 360


@dataclass(frozen=True, slots=True)
class Corner:
    """``at``: where the two edges (would) meet; ``before`` / ``after``: the ways they run there, as unit vectors, the part on their left."""

    at: UV
    before: UV
    after: UV

    def inside(self, distance: float) -> UV:
        """The place that is ``distance`` from both edges."""
        (ax, ay), (bx, by) = self.before, self.after
        share = distance / (1.0 + ax * bx + ay * by)
        return (self.at[0] - share * (ay + by), self.at[1] + share * (ax + bx))


@dataclass(frozen=True, slots=True)
class FaceOutline:
    """In the coordinates of ``plane``, mm. ``odd``: places where a curved edge meets another at an angle; they are no corners here.
    ``middle``: of the outer edge, whatever holes there are. ``evenly``: turned half around it is the same, so everybody means that middle."""

    plane: SketchPlane
    corners: tuple[Corner, ...]
    odd: int
    middle: UV
    evenly: bool
    sides: tuple[tuple[UV, UV], ...] = ()  # the straight edges, without the bevels that stand for a corner
    points: tuple[UV, ...] = ()  # along the outer edge

    def edges_facing(self, way: UV) -> list[float]:
        """How far out, along the unit vector ``way``, the straight edges lie that look that way. Two on one line count once."""
        out: list[float] = []
        for a, b in self.sides:
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy)
            if (dy * way[0] - dx * way[1]) / length > _SAME_WAY:
                at = a[0] * way[0] + a[1] * way[1]
                if all(abs(at - o) > 1e-4 for o in out):
                    out.append(at)
        return out

    def reach(self, way: UV) -> tuple[float, float]:
        """From where to where the outline goes along ``way``."""
        along = [x * way[0] + y * way[1] for x, y in self.points]
        return min(along), max(along)

    def inside(self, along: UV, across: UV, v: float, near: float) -> tuple[float, float]:
        """From where to where the line at ``v`` (measured along ``across``) lies inside the outline, for the piece that has ``near`` in it or
        lies nearest to it. Holes in the face do not count."""
        v += 1e-7  # not exactly along an edge
        flat = [(x * along[0] + y * along[1], x * across[0] + y * across[1]) for x, y in self.points]
        cuts = sorted(a[0] + (b[0] - a[0]) * (v - a[1]) / (b[1] - a[1]) for a, b in zip(flat, [*flat[1:], flat[0]], strict=True) if (a[1] < v) != (b[1] < v))
        pieces = list(zip(cuts[::2], cuts[1::2]))
        return min(pieces, key=lambda p: max(p[0] - near, near - p[1], 0.0)) if pieces else self.reach(along)

    def nearest_side(self, at: UV) -> float:
        """Distance from ``at`` to the nearest of the ``sides``."""
        near = math.inf
        for a, b in self.sides:
            q, start, way = np.array(at), np.array(a), np.subtract(b, a)
            t = min(1.0, max(0.0, float((q - start) @ way / (way @ way))))
            near = min(near, float(np.linalg.norm(start + t * way - q)))
        return near


@dataclass(slots=True)
class _Piece:
    start: np.ndarray
    end: np.ndarray
    way_in: np.ndarray
    way_out: np.ndarray
    straight: bool
    points: np.ndarray

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-30)


def _turn(a: np.ndarray, b: np.ndarray) -> float:
    """From ``a`` to ``b`` in radians, to the left positive."""
    return math.atan2(float(a[0] * b[1] - a[1] * b[0]), float(a @ b))


def _pieces(shape: TopoDS_Shape, face_index: int, plane: SketchPlane) -> tuple[list[_Piece], object]:
    face = get_indexed_faces(shape)[face_index]
    wire = BRepTools.OuterWire_s(face)
    out: list[_Piece] = []
    explorer = BRepTools_WireExplorer(wire, face)
    while explorer.More():
        edge = explorer.Current()
        curve = BRepAdaptor_Curve(edge)
        straight = curve.GetType() == GeomAbs_Line
        t = np.linspace(curve.FirstParameter(), curve.LastParameter(), 2 if straight else _CURVE_PIECES + 1)
        points = plane.to_local(np.array([(p.X(), p.Y(), p.Z()) for p in (curve.Value(float(v)) for v in t)]))
        if edge.Orientation() == TopAbs_REVERSED:
            points = points[::-1]
        if np.linalg.norm(np.diff(points, axis=0), axis=1).sum() > 1e-7:
            out.append(_Piece(points[0], points[-1], _unit(points[1] - points[0]), _unit(points[-1] - points[-2]), straight, points))
        explorer.Next()
    return out, wire


def _joined(pieces: list[_Piece]) -> list[_Piece]:
    """Straight edges that go on in a line are one."""
    out: list[_Piece] = []
    for p in pieces:
        if out and out[-1].straight and p.straight and abs(_turn(out[-1].way_out, p.way_in)) < _STRAIGHT:
            p = _Piece(out[-1].start, p.end, *[_unit(p.end - out[-1].start)] * 2, True, np.array([out[-1].start, p.end]))
            out.pop()
        out.append(p)
    if len(out) > 2 and out[0].straight and out[-1].straight and abs(_turn(out[-1].way_out, out[0].way_in)) < _STRAIGHT:
        first, last = out.pop(0), out.pop()
        out.append(_Piece(last.start, first.end, *[_unit(first.end - last.start)] * 2, True, np.array([last.start, first.end])))
    return out


def _meet(a: _Piece, b: _Piece) -> np.ndarray:
    """Where two straight edges would meet."""
    d, e = a.way_out, b.way_in
    cross = d[0] * e[1] - d[1] * e[0]
    w = b.start - a.end
    return a.end + d * ((w[0] * e[1] - w[1] * e[0]) / cross)


def _corner(a: _Piece, b: _Piece) -> Corner:
    return Corner(*(tuple(float(x) for x in v) for v in (_meet(a, b), a.way_out, b.way_in)))  # type: ignore[arg-type]


def _corners(pieces: list[_Piece]) -> tuple[list[Corner], int, set[int]]:
    """(corners, places at a curve, the pieces that stand for a corner)"""
    n = len(pieces)
    if n < 2:
        return [], 0, set()
    rounded: set[int] = set()  # pieces that stand for a corner
    out: dict[int, Corner] = {}
    for i, p in enumerate(pieces):
        a, b = pieces[i - 1], pieces[(i + 1) % n]
        if not (a.straight and b.straight) or n < 4:
            continue
        turn_in, turn_out, whole = _turn(a.way_out, p.way_in), _turn(p.way_out, b.way_in), _turn(a.way_out, b.way_in)
        if p.straight:
            is_one = (
                turn_in > _STRAIGHT and turn_out > _STRAIGHT and turn_in + turn_out < _BEVEL_TURN
                and p.length <= _BEVEL_SHARE * min(a.length, b.length) and not {(i - 1) % n, (i + 1) % n} & rounded
            )
        else:  # a rounding goes on from one edge and into the other without a kink, and bulges out
            is_one = abs(turn_in) < math.radians(2.0) and abs(turn_out) < math.radians(2.0) and _STRAIGHT < whole < _MOST_TURN and _bulges(p)
        if is_one:
            rounded.add(i)
            out[i] = _corner(a, b)
    odd = 0
    for i, p in enumerate(pieces):
        a = pieces[i - 1]
        if i in rounded or (i - 1) % n in rounded:
            continue
        turn = _turn(a.way_out, p.way_in)
        if a.straight and p.straight:
            if turn > _STRAIGHT:
                out[i] = _corner(a, p)
        elif turn > math.radians(5.0):
            odd += 1
    return [out[i] for i in sorted(out)], odd, rounded


def _bulges(p: _Piece) -> bool:
    ways = np.diff(p.points, axis=0)
    cross = ways[:-1, 0] * ways[1:, 1] - ways[:-1, 1] * ways[1:, 0]
    return bool((cross > -1e-12).all())


def face_outline(shape: TopoDS_Shape, face_index: int) -> FaceOutline:
    """``ValueError`` for a face that is not flat, ``IndexError`` for a bad index."""
    plane = SketchPlane.from_shape_face(shape, face_index)
    pieces, wire = _pieces(shape, face_index, plane)
    points = np.concatenate([p.points[:-1] for p in pieces]) if pieces else np.zeros((0, 2))
    x, y = points[:, 0], points[:, 1]
    if float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) < 0.0:  # the part on the left
        pieces = [_Piece(p.end, p.start, -p.way_out, -p.way_in, p.straight, p.points[::-1]) for p in reversed(pieces)]
    pieces = _joined(pieces)
    corners, odd, rounded = _corners(pieces)
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(BRepBuilderAPI_MakeFace(wire, True).Face(), props)
    c = props.CentreOfMass()
    middle = plane.to_local(np.array([(c.X(), c.Y(), c.Z())]))[0]
    sides = tuple((tuple(p.start.tolist()), tuple(p.end.tolist())) for i, p in enumerate(pieces) if p.straight and i not in rounded)
    return FaceOutline(plane, tuple(corners), odd, (float(middle[0]), float(middle[1])), _is_even(pieces, middle), sides, tuple((float(x), float(y)) for p in pieces for x, y in p.points))  # type: ignore[arg-type]


def _is_even(pieces: list[_Piece], middle: np.ndarray) -> bool:
    """Is the outline the same when it is turned half around its middle?"""
    size = max(float(np.ptp(np.concatenate([p.points for p in pieces]), axis=0).max()), 1e-9)
    near = 1e-3 * size
    left = [(p.straight, p.start, p.end, p.points[len(p.points) // 2]) for p in pieces]
    if len(left) == 1:  # one closed curve: a circle, an ellipse
        points = pieces[0].points[:-1]
        return bool(np.linalg.norm(2 * middle - points - np.roll(points, len(points) // 2, axis=0), axis=1).max() < near)
    for straight, start, end, half in left:
        turned = [2 * middle - q for q in (start, end)]
        across = 2 * middle - half
        if not any(
            s == straight and np.linalg.norm(turned[0] - a) < near and np.linalg.norm(turned[1] - b) < near and (straight or np.linalg.norm(across - h) < near)
            for s, a, b, h in left
        ):
            return False
    return True


def faces_looking(shape: TopoDS_Shape, way: Sequence[float]) -> list[int]:
    """The flat faces that look exactly that way and can be seen from there. The floor of a hole and the ledge in one are left out:
    nobody means those."""
    facts, out, all_faces = ShapeFacts(shape), [], get_indexed_faces(shape)
    want = np.asarray(way, dtype=float) / np.linalg.norm(way)
    beside: dict[int, set[int]] = {}
    for faces in facts.faces_of_edge:
        for f in faces:
            beside.setdefault(f, set()).update(g for g in faces if g != f)
    for i, face in enumerate(all_faces):
        if BRepAdaptor_Surface(face, False).GetType() != GeomAbs_Plane or float(np.dot(outward_normal(face), want)) < _SAME_WAY:
            continue
        around = beside.get(i, set())
        if around and all(facts.face(g).kind == HOLE for g in around):
            continue
        out.append(i)
    if len(out) < 2:
        return out
    lines = IntCurvesFace_ShapeIntersector()
    lines.Load(shape, 1e-7)
    return [i for i in out if not _covered(lines, all_faces[i], want)]


def _covered(lines: IntCurvesFace_ShapeIntersector, face: TopoDS_Face, way: np.ndarray) -> bool:
    """Is there material over all of the face, as over the floor of a tunnel? ``lines``: loaded with the part."""
    points = _face_sample_points(face)
    for p in points:
        lines.Perform(gp_Lin(gp_Pnt(*p.tolist()), gp_Dir(*way.tolist())), 1e-4, 1e7)
        if not lines.IsDone() or lines.NbPnt() == 0:
            return False
    return len(points) > 0
