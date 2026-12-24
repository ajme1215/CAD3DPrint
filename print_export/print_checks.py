"""Print checks: what may go wrong when a part is printed on a hobby printer (filament, layer on layer).

The part stands as it is drawn: up is Z, and its lowest point lies on the plate. Every check takes the mesh that gets printed and
gives ``Problem``s with their places on the part. The rules and why they are so: ``docs/PRINT_TOOLS_PLAN.md``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopoDS import TopoDS_Shape
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree

from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import reference, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator

from cad_core.modeling.operations import get_indexed_faces
from cad_core.tessellation import DisplayMesh, PrintMesh
from print_export.validator import validate_mesh

#: How far a ledge may stick out, and how wide a ceiling between walls may be, before filament sags
LEDGE_MM = 2.0
CEILING_MM = 10.0
#: The mesh of a round face leans a little more or less than the face itself
ANGLE_SLACK_DEG = 1.0
_LENGTH_SLACK_MM = 0.05
_ON_PLATE_MM = 0.05
_BED_SLACK_MM = 0.01
#: Two sides of a wall are about parallel; more than this and it is a wedge, whose edge is meant to be sharp
_WALL_ANGLE_DEG = 15.0
_WALL_STEP_MM = 1.0  # distance of the points where the thickness is measured,
_WALL_POINTS = 60_000  # and about how many at most: on a big part they lie farther apart
_SAME_PLACE_STEPS = 5.0  # a narrow thin strip has few points
_JUST_INSIDE_MM = 1e-3
#: Round walls that go this far around are a hole; the end of a slot goes half around, a pocket corner a quarter
_HOLE_SHARE = 0.75
_SAME_MM = 1e-3
_ALONG_MM = 0.5  # distance of the points in which an edge is measured
_ACROSS_MM = 0.7  # and an area


@dataclass(frozen=True, slots=True)
class Limits:
    """What the printer can do. The start values are common ones, not those of one printer."""

    bed_x_mm: float = 220.0
    bed_y_mm: float = 220.0
    bed_z_mm: float = 250.0
    wall_mm: float = 0.8
    overhang_deg: float = 45.0
    hole_mm: float = 1.5


@dataclass(frozen=True, slots=True)
class Problem:
    """One row for the user. ``kind``: too_big, turn, lay_down, ledge, ceiling, air, thin, hole."""

    kind: str
    size_mm: float = 0.0
    part_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bed_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    turn_deg: float = 0.0
    count: int = 1  # how many such holes
    areas: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))  # triangles to mark, mm
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # dots to mark, mm
    lines: tuple[np.ndarray, ...] = ()  # to draw beside the part, (N, 3) each

    @property
    def is_note(self) -> bool:
        """Good to know, but nothing is wrong with the part."""
        return self.kind == "turn"


def problem_text(problem: Problem, length: Callable[[float], str]) -> str:
    """The problem in plain words. ``length``: mm -> text in the units of the part."""
    size = length(problem.size_mm)
    support = "It may need supports, or lay the part on another side."
    if problem.kind == "turn":
        return f"Fits if turned about {problem.turn_deg:g} degrees on the plate."
    if problem.kind in ("lay_down", "too_big"):
        part, bed = (" x ".join(length(v) for v in sizes) for sizes in (problem.part_mm, problem.bed_mm))
        what = f"The part is {part}, the printer has room for {bed}."
        if problem.kind == "lay_down":
            return f"Too big as it stands: {what} Laid on another side it fits."
        return f"Too big: it does not fit in any position. {what} Make it smaller or in two parts."
    if problem.kind == "ledge":
        return f"A steep overhang sticks out {size} with nothing under it. {support}"
    if problem.kind == "ceiling":
        return f"A ceiling {size} wide between its walls has nothing under it. {support}"
    if problem.kind == "air":
        return f"This place starts in the air, with nothing under it. {support}"
    if problem.kind == "thin":
        return f"This wall is only about {size} thick. It may come out weak or not at all."
    if problem.kind == "hole":
        if problem.count == 1:
            return f"A round hole only {size} wide. It may close up: drill it after printing."
        return f"{problem.count} round holes only {size} wide. They may close up: drill them after printing."
    raise ValueError(problem.kind)


# ---- Too big for the printer ---------------------------------------------------------------------------


def _outline(points: np.ndarray) -> np.ndarray:
    """The corners that matter when flat points are turned."""
    try:
        return points[ConvexHull(points).vertices]
    except QhullError:  # all on one line
        return points


def _turn_that_fits(points: np.ndarray, up: int, limits: Limits) -> int | None:
    """Degrees to turn the part on the plate until it fits, standing with axis ``up`` upwards; ``None`` when it never does."""
    if np.ptp(points[:, up]) > limits.bed_z_mm + _BED_SLACK_MM:
        return None
    flat = _outline(points[:, [i for i in range(3) if i != up]])
    angles = np.radians(np.arange(180))
    wide = np.ptp(flat @ np.array([np.cos(angles), -np.sin(angles)]), axis=0)
    deep = np.ptp(flat @ np.array([np.sin(angles), np.cos(angles)]), axis=0)
    fits = np.nonzero((wide <= limits.bed_x_mm + _BED_SLACK_MM) & (deep <= limits.bed_y_mm + _BED_SLACK_MM))[0]
    if not len(fits):
        return None
    run = fits[: int(np.argmin(np.append(np.diff(fits) == 1, False))) + 1]  # the first angles in a row
    return 0 if run[0] == 0 else int(run[len(run) // 2])


def _printer_box(points: np.ndarray, limits: Limits) -> tuple[np.ndarray, ...]:
    low, high = points.min(axis=0), points.max(axis=0)
    size = np.array([limits.bed_x_mm, limits.bed_y_mm, limits.bed_z_mm])
    start = np.array([*(0.5 * (low + high)[:2] - 0.5 * size[:2]), low[2]])
    corner = [start + size * c for c in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))]
    around = (0, 1, 2, 3, 0, 4, 5, 6, 7, 4)
    return (np.array([corner[i] for i in around]), *(np.array([corner[i], corner[i + 4]]) for i in (1, 2, 3)))


def too_big(mesh: PrintMesh, limits: Limits) -> list[Problem]:
    points = np.asarray(mesh.vertices, dtype=float)
    turn = _turn_that_fits(points, 2, limits)
    if turn == 0:
        return []
    lies = turn is None and any(_turn_that_fits(points, up, limits) is not None for up in (0, 1))
    return [Problem(
        "turn" if turn is not None else "lay_down" if lies else "too_big",
        part_mm=tuple(float(v) for v in np.ptp(points, axis=0)),  # type: ignore[arg-type]
        bed_mm=(limits.bed_x_mm, limits.bed_y_mm, limits.bed_z_mm),
        turn_deg=float(turn or 0),
        lines=_printer_box(points, limits),
    )]


# ---- Steep overhangs -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Triangles:
    corners: np.ndarray  # (N, 3, 3)
    normals: np.ndarray  # unit
    areas: np.ndarray


def _triangles(mesh: PrintMesh) -> _Triangles:
    corners = np.asarray(mesh.vertices, dtype=float)[mesh.triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(cross, axis=1)
    return _Triangles(corners, cross / np.maximum(size, 1e-300)[:, None], 0.5 * size)


def _joined(pairs: np.ndarray, count: int) -> np.ndarray:
    """A number for each of ``count`` things, the same for all that ``pairs`` (K, 2) join."""
    links = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(count, count))
    return connected_components(links, directed=False)[1]


def _spread(shape: _Triangles, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points about ``step`` mm apart all over the triangles, at least one on each, and the triangle of each point.
    The same ones every time."""
    c = shape.corners
    longest = np.linalg.norm(c - np.roll(c, 1, axis=1), axis=2).max(axis=1)
    count = np.maximum(np.ceil(shape.areas / step**2), np.ceil(longest / (2.0 * step))).astype(int)
    count = np.maximum(count, 1)
    of = np.repeat(np.arange(len(c)), count)
    k = np.arange(len(of)) - np.repeat(np.cumsum(count) - count, count)
    # an even spread over a triangle (the R2 sequence); a single point goes to the middle
    u, v = (0.5 + k * 0.7548776662466927) % 1.0, (0.5 + k * 0.5698402909980532) % 1.0
    s = np.sqrt(u)
    share = np.stack([1.0 - s, s * (1.0 - v), s * v], axis=1)
    share[count[of] == 1] = 1.0 / 3.0
    return np.einsum("ij,ijk->ik", share, c[of]), of


def _along(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points on the lines a-b, both ends included, and the line of each point."""
    count = (np.linalg.norm(b - a, axis=1) / _ALONG_MM).astype(int) + 2
    of = np.repeat(np.arange(len(a)), count)
    k = np.arange(len(of)) - np.repeat(np.cumsum(count) - count, count)
    return a[of] + (b - a)[of] * (k / (count[of] - 1))[:, None], of


def _reach(held: np.ndarray, free_a: np.ndarray, free_b: np.ndarray) -> float:
    """The farthest a free edge is from what holds the area up, measured across that edge and seen from above."""
    size = np.linalg.norm(free_b - free_a, axis=1)
    upright = size <= 1e-6
    free_a, free_b, size = free_a[~upright], free_b[~upright], size[~upright]
    if not len(size):
        return 0.0
    points, of = _along(free_a, free_b)
    to = held[cKDTree(held).query(points)[1]] - points
    way = ((free_b - free_a) / size[:, None])[of]
    return float(np.abs(to[:, 0] * way[:, 1] - to[:, 1] * way[:, 0]).max())


def steep_overhangs(mesh: PrintMesh, limits: Limits) -> list[Problem]:
    """Areas that look down, lean out too far, and reach too far from what holds them up."""
    shape, tris = _triangles(mesh), np.asarray(mesh.triangles)
    points = np.asarray(mesh.vertices, dtype=float)
    on_plate = points[:, 2] < points[:, 2].min() + _ON_PLATE_MM
    lean = math.radians(min(limits.overhang_deg + ANGLE_SLACK_DEG, 90.0))
    steep = (shape.normals[:, 2] < -math.sin(lean)) & ~on_plate[tris].all(axis=1)
    if not steep.any():
        return []

    # every edge with its two triangles, and the corner of each triangle that is not on the edge
    edges = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    of, third = np.tile(np.arange(len(tris)), 3), np.concatenate([tris[:, 2], tris[:, 0], tris[:, 1]])
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, of, third = edges[order], of[order], third[order]
    first = np.nonzero((edges[1:] == edges[:-1]).all(axis=1))[0]
    a, b = of[first], of[first + 1]
    area_of = _joined(np.stack([a, b], axis=1)[steep[a] & steep[b]], len(tris))

    border = steep[a] != steep[b]
    edge = edges[first][border]
    inside = np.where(steep[a], a, b)[border]
    beyond = np.where(steep[a], third[first + 1], third[first])[border]  # the corner of the neighbour
    z = points[:, 2]
    holds = (z[beyond] < z[edge].min(axis=1) - 1e-3) | on_plate[edge].all(axis=1)  # material goes down from here

    picked = np.nonzero(steep)[0]
    spots, spot_of = _spread(_Triangles(shape.corners[picked], shape.normals[picked], shape.areas[picked]), _ACROSS_MM)
    spot_area = area_of[picked[spot_of]]
    found = []
    for area in np.unique(area_of[picked]):
        mine = picked[area_of[picked] == area]
        at_border = area_of[inside] == area
        corners = np.unique(tris[mine])
        held = np.vstack([
            _along(points[edge[at_border & holds, 0]], points[edge[at_border & holds, 1]])[0], points[corners[on_plate[corners]]],
        ])[:, :2]
        marks = shape.corners[mine]
        if not len(held):
            found.append(Problem("air", areas=marks))
            continue
        free = edge[at_border & ~holds]
        ledge = _reach(held, points[free[:, 0]][:, :2], points[free[:, 1]][:, :2])
        inner = np.vstack([spots[spot_area == area], points[corners]])[:, :2]
        ceiling = 2.0 * float(cKDTree(held).query(inner)[0].max())
        if ledge > LEDGE_MM + _LENGTH_SLACK_MM:
            found.append(Problem("ledge", ledge, areas=marks))
        elif ceiling > CEILING_MM + 2.0 * _LENGTH_SLACK_MM:
            found.append(Problem("ceiling", ceiling, areas=marks))
    return found


# ---- Thin walls ----------------------------------------------------------------------------------------


def _wall_points(shape: _Triangles) -> tuple[np.ndarray, np.ndarray, float]:
    """(points on the surface, the triangle of each, their distance)."""
    step = max(_WALL_STEP_MM, math.sqrt(float(shape.areas.sum()) / _WALL_POINTS))
    if len(shape.areas) <= _WALL_POINTS:
        return (*_spread(shape, step), step)
    # so many small triangles that the middles of some of them, chosen evenly by area, do
    chosen = np.nonzero(np.diff(np.floor(np.append(0.0, np.cumsum(shape.areas)) / step**2)) > 0)[0]
    return shape.corners[chosen].mean(axis=1), chosen, step


def _first_hits(mesh: PrintMesh, start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every line start-end: which share of it lies before the first triangle, and that triangle (-1: none)."""
    points, cells, data = vtkPoints(), vtkCellArray(), vtkPolyData()
    points.SetDataTypeToDouble()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(mesh.vertices, dtype=np.float64), deep=True))
    threes = np.insert(np.asarray(mesh.triangles, dtype=np.int64), 0, 3, axis=1)
    cells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(np.ascontiguousarray(threes.ravel()), deep=True))
    data.SetPoints(points)
    data.SetPolys(cells)
    finder = vtkStaticCellLocator()
    finder.SetDataSet(data)
    finder.BuildLocator()
    share, part, cell, place, local = reference(0.0), reference(0), reference(0), [0.0] * 3, [0.0] * 3
    shares, hit = np.full(len(start), np.inf), np.full(len(start), -1)
    for i, (a, b) in enumerate(zip(start.tolist(), end.tolist())):
        if finder.IntersectWithLine(a, b, 0.0, share, place, local, part, cell):
            shares[i], hit[i] = share.get(), cell.get()
    return shares, hit


def thin_walls(mesh: PrintMesh, limits: Limits) -> list[Problem]:
    """Places with less material than ``limits.wall_mm`` between two sides, the thinnest first."""
    shape = _triangles(mesh)
    points, of, step = _wall_points(shape)
    into = -shape.normals[of]
    share, hit = _first_hits(mesh, points + _JUST_INSIDE_MM * into, points + (_JUST_INSIDE_MM + limits.wall_mm) * into)
    thick = _JUST_INSIDE_MM + share * limits.wall_mm
    faces_it = np.einsum("ij,ij->i", into, shape.normals[hit]) >= math.cos(math.radians(_WALL_ANGLE_DEG))
    thin = (hit >= 0) & faces_it & (thick < limits.wall_mm - _LENGTH_SLACK_MM)
    if not thin.any():
        return []
    points, thick = points[thin], thick[thin]
    # points close to each other, also those on the two sides of the wall, are one place
    near = cKDTree(points).query_pairs(max(_SAME_PLACE_STEPS * step, 1.2 * limits.wall_mm), output_type="ndarray")
    place = _joined(near, len(points))
    found = [Problem("thin", float(thick[place == p].min()), points=points[place == p]) for p in np.unique(place)]
    return sorted(found, key=lambda problem: problem.size_mm)


# ---- Holes that close up -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _RoundWall:
    """A cylinder face with the material around it."""

    face: int
    radius: float
    way: np.ndarray  # unit direction of the axis, always the same one for the same axis
    foot: np.ndarray  # the point of the axis nearest to the origin
    start: float  # along the axis
    stop: float
    around: float  # radians

    def is_on(self, other: _RoundWall) -> bool:
        return (
            abs(self.radius - other.radius) < _SAME_MM and float(self.way @ other.way) > 1.0 - 1e-9
            and float(np.linalg.norm(self.foot - other.foot)) < _SAME_MM
        )


def _round_walls(shape: TopoDS_Shape, below_mm: float) -> list[_RoundWall]:
    walls = []
    for i, face in enumerate(get_indexed_faces(shape)):
        surface = BRepAdaptor_Surface(face, True)
        if surface.GetType() != GeomAbs_Cylinder:
            continue
        cylinder = surface.Cylinder()
        if 2.0 * cylinder.Radius() >= below_mm - _SAME_MM:
            continue
        if cylinder.Position().Direct() != (face.Orientation() == TopAbs_REVERSED):
            continue  # a pin
        d, p = cylinder.Axis().Direction(), cylinder.Axis().Location()
        way, point = np.array([d.X(), d.Y(), d.Z()]), np.array([p.X(), p.Y(), p.Z()])
        ends = np.array([surface.FirstVParameter(), surface.LastVParameter()]) + float(point @ way)
        if way[np.argmax(np.abs(way) > 1e-6)] < 0.0:
            way, ends = -way, -ends[::-1]
        around = surface.LastUParameter() - surface.FirstUParameter()
        walls.append(_RoundWall(i, cylinder.Radius(), way, point - float(point @ way) * way, float(ends[0]), float(ends[1]), around))
    return walls


def _holes_of(walls: list[_RoundWall]) -> list[list[_RoundWall]]:
    """The walls that make up each hole: on one axis, one behind the other, and round most of the way."""
    holes: list[list[_RoundWall]] = []
    left = sorted(walls, key=lambda w: w.start)
    while left:
        hole = [left[0]]
        for wall in left[1:]:
            if wall.is_on(hole[0]) and wall.start <= max(w.stop for w in hole) + _SAME_MM:
                hole.append(wall)
        left = [w for w in left if not any(w is h for h in hole)]
        long = max(w.stop for w in hole) - hole[0].start
        if sum(w.around * (w.stop - w.start) for w in hole) >= _HOLE_SHARE * 2.0 * math.pi * long:
            holes.append(hole)
    return holes


def small_holes(shape: TopoDS_Shape, display: DisplayMesh, limits: Limits) -> list[Problem]:
    """Round, straight holes narrower than ``limits.hole_mm``, one row for each width. ``display``: the mesh of ``shape``."""
    by_width: dict[float, list[list[_RoundWall]]] = {}
    for hole in _holes_of(_round_walls(shape, limits.hole_mm)):
        by_width.setdefault(round(2.0 * hole[0].radius, 3), []).append(hole)
    corners = display.vertices[display.triangles]
    return [
        Problem("hole", width, count=len(holes), areas=corners[np.isin(display.face_ids, [w.face for h in holes for w in h])])
        for width, holes in sorted(by_width.items())
    ]


# ---- All of them ---------------------------------------------------------------------------------------


class CannotCheck(ValueError):
    """The part cannot be checked; the text says why, in plain words."""


def check_part(shape: TopoDS_Shape, display: DisplayMesh, mesh: PrintMesh, limits: Limits) -> list[Problem]:
    """Every problem of a part. ``CannotCheck`` when it is no closed body: the checks would miss things."""
    report = validate_mesh(mesh)
    if not report.is_print_ready:
        raise CannotCheck(f"The part could not be checked, and it cannot be exported either: {'; '.join(report.issues)}.")
    return [
        *too_big(mesh, limits), *steep_overhangs(mesh, limits), *thin_walls(mesh, limits), *small_holes(shape, display, limits),
    ]
