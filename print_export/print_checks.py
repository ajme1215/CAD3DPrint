"""Print checks: what may go wrong when a part is printed on a hobby printer (filament, layer on layer).

The part stands as it is drawn: up is Z, and its lowest point lies on the plate. Every check takes the mesh that gets printed and
gives ``Problem``s with their places on the part. The rules and why they are so: ``docs/PRINT_TOOLS_PLAN.md``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_BSplineSurface, GeomAbs_Cylinder
from OCP.ShapeAnalysis import ShapeAnalysis_Surface
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopoDS import TopoDS_Shape
from OCP.gp import gp_Pnt, gp_Vec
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
_SAME_MM = 1e-3
_FLAT_MM = 1e-5
#: Where the mesh of a computed face (a thread) looks more than this another way than the face itself, it says nothing
_ROUGH_DEG = 10.0
_LEVEL = 0.1  # an edge that rises less than this share of its length starts in one layer
_ON_PLATE_MM = 0.05
_BED_SLACK_MM = 0.01
_SIDES = 40  # so many flat sides of a part that is too big are tried at most
_OVER_STEP_MM = 0.1  # by how much a part is too big is said in these steps
#: Two sides of a wall are about parallel; more than this and it is a wedge, whose edge is meant to be sharp
_WALL_ANGLE_DEG = 15.0
_WALL_STEP_MM = 1.0  # distance of the points where the thickness is measured,
_WALL_POINTS = 60_000  # and about how many at most: on a big part they lie farther apart
_AIR_ROWS = 5
_SAME_PLACE_STEPS = 5.0  # a narrow thin strip has few points
_JUST_INSIDE_MM = 1e-3
#: Round walls that go this far around are a hole; the end of a slot goes half around, a pocket corner a quarter
_HOLE_SHARE = 0.75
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
    bed_round: bool = False  # then ``bed_x_mm`` and ``bed_y_mm`` are both the width of the round bed


@dataclass(frozen=True, slots=True)
class Problem:
    """One row for the user. ``kind``: too_big, turn, lay_down, ledge, ceiling, air, thin, hole."""

    kind: str
    size_mm: float = 0.0
    part_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bed_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bed_round: bool = False
    over_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)  # what does not fit, turned by ``turn_deg``: across X, Y and up; round: X only
    other_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)  # the same on another side, when it misses by less there
    turn_deg: float = 0.0
    count: int = 1  # how many such holes or places
    areas: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))  # triangles to mark, mm
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # dots to mark, mm
    lines: tuple[np.ndarray, ...] = ()  # to draw beside the part, (N, 3) each

    @property
    def is_note(self) -> bool:
        """Good to know, but nothing is wrong with the part."""
        return self.kind == "turn"


def _turn_text(turn_deg: float) -> str:
    way = "" if turn_deg == 90 else " clockwise" if turn_deg < 0 else " counter-clockwise"
    return f"{abs(turn_deg):g} degrees{way}"


def _over_text(over_mm: tuple[float, float, float], bed_round: bool, length: Callable[[float], str]) -> str:
    """By how much, rounded up to 0.1 mm: a part made that much smaller does fit."""
    across = (" too wide for the round bed", "") if bed_round else (" too wide (X)", " too deep (Y)")
    parts = [
        length(math.ceil(round(over / _OVER_STEP_MM, 3)) * _OVER_STEP_MM) + way
        for over, way in zip(over_mm, (*across, " too tall")) if over > _BED_SLACK_MM
    ]
    return " and ".join(filter(None, [", ".join(parts[:-1]), *parts[-1:]]))


def problem_text(problem: Problem, length: Callable[[float], str]) -> str:
    """The problem in plain words. ``length``: mm -> text in the units of the part."""
    size = length(problem.size_mm)
    support = "It may need supports, or lay the part on another side."
    if problem.kind == "turn":
        return f"Fits if turned about {_turn_text(problem.turn_deg)} on the plate, seen from above."
    if problem.kind in ("lay_down", "too_big"):
        part = " x ".join(length(v) for v in problem.part_mm)
        x, y, z = (length(v) for v in problem.bed_mm)
        room = f"a round bed {x} wide, and {z} in height" if problem.bed_round else f"{x} x {y} x {z}"
        what = f"the part is {part}, the printer has room for {room}."
        over = _over_text(problem.over_mm, problem.bed_round, length)
        miss = f"Turned about {_turn_text(problem.turn_deg)} it is still {over}." if problem.turn_deg else f"It is {over}."
        if problem.kind == "lay_down":
            return f"Too big as it stands: {what} {miss} Laid on another side it fits, if need be turned on the plate."
        if any(problem.other_mm):
            miss += f" On another side it would only be {_over_text(problem.other_mm, problem.bed_round, length)}."
        return f"Too big, also when turned or laid on another side: {what} It does not fit. {miss} Make it smaller or in two parts."
    if problem.kind == "ledge":
        return f"A steep overhang sticks out {size} with nothing under it. {support}"
    if problem.kind == "ceiling":
        return f"A ceiling {size} wide between its walls has nothing under it. {support}"
    if problem.kind == "air" and problem.count > 1:
        return (
            f"{problem.count} places start in the air, with nothing under them. The part may need supports, or lay it on another "
            "side. A thread prints best standing up."
        )
    if problem.kind == "air":
        return f"This place starts in the air, with nothing under it. {support}"
    if problem.kind == "thin":
        if problem.size_mm < 0.05:
            return f"This wall runs out to less than {length(0.1)} thick. Its edge may come out weak or not at all."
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


def _circle_around(points: np.ndarray) -> tuple[np.ndarray, float]:
    """The smallest circle around flat points: its middle and radius."""

    def through(of: list[np.ndarray]) -> tuple[np.ndarray, float] | None:
        a = of[0]
        if len(of) < 3:
            middle = 0.5 * (a + of[-1])
        else:
            sides = np.array([of[1] - a, of[2] - a])
            if abs(np.linalg.det(sides)) < 1e-12:
                return None
            middle = a + np.linalg.solve(sides, 0.5 * (sides**2).sum(axis=1))
        return middle, float(np.linalg.norm(a - middle))

    points = _outline(points)
    size = max(float(np.ptp(points, axis=0).max()), 1e-9)
    held = [points[0]]  # the two or three points the circle goes through
    middle, radius = points[0], 0.0
    for _ in range(len(points) + 100):  # the circle grows each time, so this ends long before
        far = np.linalg.norm(points - middle, axis=1)
        k = int(np.argmax(far))
        if far[k] <= radius + 1e-9 * size:
            break
        # the smallest circle through some of these at most four points that has all of them inside
        some = [*held, points[k]]
        fits = []
        for n in (2, 3):
            for of in combinations(some, n):
                circle = through(list(of))
                if circle is not None and all(np.linalg.norm(p - circle[0]) <= circle[1] + 1e-9 * size for p in some):
                    fits.append((circle[1], circle[0], list(of)))
        radius, middle, held = min(fits, key=lambda f: f[0])
    return middle, radius


def _shorter_way(turn: float) -> float:
    """Half a turn more is the same."""
    return turn if turn <= 90 else turn - 180


def _over_when_turned(flat: np.ndarray, limits: Limits, degrees: np.ndarray) -> np.ndarray:
    """(2, N): how much flat points reach over a rectangular bed along X and Y (below 0: room left) for each turn."""
    angles = np.radians(degrees)
    wide = np.ptp(flat @ np.array([np.cos(angles), -np.sin(angles)]), axis=0)
    deep = np.ptp(flat @ np.array([np.sin(angles), np.cos(angles)]), axis=0)
    return np.array([wide - limits.bed_x_mm, deep - limits.bed_y_mm])


def _best_turn(points: np.ndarray, limits: Limits) -> tuple[float, tuple[float, float, float]]:
    """How to turn the part on the plate, standing as it is (up is Z), and what still reaches over the room of the printer
    then: across X, across Y (a round bed: only the first) and up, each 0 when it fits. Degrees are counter-clockwise seen from
    above, less than 0: clockwise. When it fits, it does so at the very angle given."""
    tall = max(float(np.ptp(points[:, 2])) - limits.bed_z_mm, 0.0)
    tall = tall if tall > _BED_SLACK_MM else 0.0
    flat = _outline(points[:, :2])
    if limits.bed_round:
        over = 2.0 * _circle_around(flat)[1] - limits.bed_x_mm
        return 0.0, (over if over > _BED_SLACK_MM else 0.0, 0.0, tall)
    whole = np.arange(180.0)
    fits = np.nonzero(_over_when_turned(flat, limits, whole).max(axis=0) <= _BED_SLACK_MM)[0]
    if len(fits):
        if fits[0] == 0:
            return 0.0, (0.0, 0.0, tall)
        # the middle of each row of angles that fit
        middles = [float(run[len(run) // 2]) for run in np.split(fits, np.nonzero(np.diff(fits) > 1)[0] + 1)]
        return min((_shorter_way(m) for m in middles), key=abs), (0.0, 0.0, tall)
    # Between the whole degrees: what misses the least there, or even fits. First roughly, then closely around the best places.
    rough = np.arange(0.0, 180.0, 0.1)
    miss = _over_when_turned(flat, limits, rough).max(axis=0)
    low = np.nonzero((miss <= np.roll(miss, 1)) & (miss <= np.roll(miss, -1)))[0]
    low = low[np.argsort(miss[low], kind="stable")][:8]
    close = np.unique(np.concatenate([[0.0], (rough[low][:, None] + np.linspace(-0.1, 0.1, 101)).ravel() % 180.0]))
    over = _over_when_turned(flat, limits, close)
    miss = over.max(axis=0)
    ways = np.array([_shorter_way(float(a)) for a in close])
    if miss.min() <= _BED_SLACK_MM:
        for digits in (1, 2, 3):  # an angle that is as short to say as it can be, and still enough
            said = np.unique(np.round(ways[miss <= _BED_SLACK_MM], digits))
            said = said[(said != 0) & (_over_when_turned(flat, limits, said).max(axis=0) <= _BED_SLACK_MM)]
            if len(said):
                return float(min(said, key=abs)), (0.0, 0.0, tall)
    # of turns that are as good, no turn or the shortest one
    good = np.nonzero(miss <= float(miss.min()) + _BED_SLACK_MM)[0]
    ways = ways[good]
    k = good[int(np.lexsort((over.sum(axis=0)[good].round(2), np.abs(ways)))[0])]
    x, y = (float(v) if v > _BED_SLACK_MM else 0.0 for v in over[:, k])
    return round(_shorter_way(float(close[k])), 1), (x, y, tall)


def _other_sides(points: np.ndarray) -> list[np.ndarray]:
    """The part standing on its other sides: on its left or front, and on each flat side of what a sheet pulled tight around it
    looks like, the largest ones. Upside down it needs the same room as now."""
    sides = [points[:, [1, 2, 0]], points[:, [2, 0, 1]]]
    try:
        hull = ConvexHull(points)
    except QhullError:
        return sides
    points = points[hull.vertices]
    corners = hull.points[hull.simplices]
    areas = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    normals = hull.equations[:, :3]
    normals = np.round(normals * np.where(normals[np.arange(len(normals)), np.abs(normals).argmax(axis=1)] < 0, -1.0, 1.0)[:, None], 9) + 0.0
    ways, of = np.unique(normals.round(6), axis=0, return_inverse=True)
    size = np.bincount(of.ravel(), weights=areas, minlength=len(ways))
    for i in np.argsort(-size, kind="stable")[:_SIDES]:
        up = normals[np.nonzero(of.ravel() == i)[0][0]]
        up = up / np.linalg.norm(up)
        if np.abs(up).max() > 1.0 - 1e-9:
            continue  # it stands so already, or that is one of the first two
        x = np.cross(up, np.eye(3)[int(np.argmin(np.abs(up)))])
        x /= np.linalg.norm(x)
        sides.append(points @ np.stack([x, np.cross(up, x), up], axis=1))
    return sides


def is_too_big(mesh: PrintMesh, limits: Limits) -> bool:
    """As it stands, however it is turned on the plate."""
    return any(_best_turn(np.asarray(mesh.vertices, dtype=float), limits)[1])


def bed_middle(points: np.ndarray, limits: Limits) -> tuple[float, float]:
    """Where the middle of the bed is when the part stands on it as well as it can without turning it."""
    if limits.bed_round:
        middle = _circle_around(np.asarray(points, dtype=float)[:, :2])[0]
    else:
        middle = 0.5 * (points[:, :2].min(axis=0) + points[:, :2].max(axis=0))
    return float(middle[0]), float(middle[1])


def bed_outline(middle: tuple[float, float], limits: Limits) -> np.ndarray:
    """(N, 2), closed: the edge of the bed."""
    if limits.bed_round:
        a = np.linspace(0.0, 2.0 * np.pi, 97)
        return np.array(middle) + 0.5 * limits.bed_x_mm * np.stack([np.cos(a), np.sin(a)], axis=1)
    corners = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)], dtype=float)
    return np.array(middle) + 0.5 * corners * (limits.bed_x_mm, limits.bed_y_mm)


def _printer_box(points: np.ndarray, limits: Limits) -> tuple[np.ndarray, ...]:
    edge = bed_outline(bed_middle(points, limits), limits)
    low = float(points[:, 2].min())
    bottom, top = (np.column_stack([edge, np.full(len(edge), z)]) for z in (low, low + limits.bed_z_mm))
    quarter = (len(edge) - 1) // 4
    return (np.vstack([bottom, top]), *(np.array([bottom[i], top[i]]) for i in range(quarter, 4 * quarter, quarter)))


def too_big(mesh: PrintMesh, limits: Limits) -> list[Problem]:
    points = np.asarray(mesh.vertices, dtype=float)
    turn, over = _best_turn(points, limits)
    if not turn and not any(over):
        return []
    others = [_best_turn(side, limits)[1] for side in _other_sides(points)] if any(over) else []
    lies = any(not any(o) for o in others)
    other = min(others, key=max, default=over)
    return [Problem(
        "turn" if not any(over) else "lay_down" if lies else "too_big",
        part_mm=tuple(float(v) for v in np.ptp(points, axis=0)),  # type: ignore[arg-type]
        bed_mm=(limits.bed_x_mm, limits.bed_y_mm, limits.bed_z_mm),
        bed_round=limits.bed_round,
        over_mm=over,
        other_mm=other if not lies and max(other) < max(over) - _OVER_STEP_MM else (0.0, 0.0, 0.0),
        turn_deg=turn,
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


def _groups(of: np.ndarray, count: int) -> Callable[[int], np.ndarray]:
    """``of``: the group (0 .. ``count`` - 1) of each thing. Gives a function: group -> the things in it, in their order."""
    order = np.argsort(of, kind="stable")
    start = np.searchsorted(of[order], np.arange(count + 1))
    return lambda group: order[start[group] : start[group + 1]]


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


def _unheld(points: np.ndarray, free: np.ndarray, is_held: np.ndarray, held: cKDTree) -> tuple[float, float]:
    """(longest ledge, widest bridge) along the edges ``free`` ((K, 2) corner numbers) that have nothing below them, seen from above.

    A run of such edges from one held corner to another that stays near the straight line between them is a bridge: filament is
    pulled across. Every other one is the rim of a ledge, as long as its farthest point is from what holds it.
    ``held``: points on what holds the area up; ``is_held``: the corners that lie on it.
    """
    ledge = bridge = 0.0
    if not len(free):
        return ledge, bridge
    end = is_held[free]
    # a run stops at a held corner, so there each edge gets a corner of its own
    own = np.where(end, len(points) + np.arange(free.size).reshape(-1, 2), free)
    corner = np.unique(own, return_inverse=True)[1].reshape(-1, 2)
    run_of = _joined(corner, int(corner.max()) + 1)[corner[:, 0]]
    spots, of = _along(points[free[:, 0], :2], points[free[:, 1], :2])
    far = held.query(spots)[0]
    for run in np.unique(run_of[of[far > LEDGE_MM + _LENGTH_SLACK_MM]]):
        mine, ends = run_of[of] == run, np.unique(free[run_of == run][end[run_of == run]])
        if len(ends) == 2:
            start, line = points[ends[0], :2], points[ends[1], :2] - points[ends[0], :2]
            along = np.clip((spots[mine] - start) @ line / max(float(line @ line), 1e-12), 0.0, 1.0)
            if np.linalg.norm(spots[mine] - start - along[:, None] * line, axis=1).max() <= LEDGE_MM + _LENGTH_SLACK_MM:
                bridge = max(bridge, float(np.linalg.norm(line)))
                continue
        ledge = max(ledge, float(far[mine].max()))
    return ledge, bridge


def _ledge_or_ceiling(ledge: float, ceiling: float, marks: np.ndarray) -> list[Problem]:
    if ledge > LEDGE_MM + _LENGTH_SLACK_MM:
        return [Problem("ledge", ledge, areas=marks)]
    if ceiling > CEILING_MM + 2.0 * _LENGTH_SLACK_MM:
        return [Problem("ceiling", ceiling, areas=marks)]
    return []


@dataclass(frozen=True, slots=True)
class _Edges:
    """The edges of a closed mesh, each once, with its two triangles."""

    ends: np.ndarray  # (E, 2) corner numbers
    sides: np.ndarray  # (E, 2) triangle numbers
    rise: np.ndarray  # (E, 2) how far each triangle goes up from the edge, straight away from it; down is negative


def _edges(points: np.ndarray, tris: np.ndarray) -> _Edges:
    edges = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    of, third = np.tile(np.arange(len(tris)), 3), np.concatenate([tris[:, 2], tris[:, 0], tris[:, 1]])
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, of, third = edges[order], of[order], third[order]
    first = np.nonzero((edges[1:] == edges[:-1]).all(axis=1))[0]
    ends, pair = edges[first], np.stack([first, first + 1], axis=1)
    start, way = points[ends[:, 0]], points[ends[:, 1]] - points[ends[:, 0]]
    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-300)[:, None]
    # not simply the height of the third corner: on a round end face that is often the bottom of the circle, far to the side
    out = points[third[pair]] - start[:, None]
    rise = out[:, :, 2] - np.einsum("ijk,ik->ij", out, way) * way[:, None, 2]
    return _Edges(ends, of[pair], rise)


def _starts_in_the_air(points: np.ndarray, tris: np.ndarray, shape: _Triangles, edges: _Edges, steep: np.ndarray, on_plate: np.ndarray) -> list[Problem]:
    """Points and level edges that hang down although no face beside them is steep: a bar standing on its edge, the tip of a hook."""
    down = shape.normals[:, 2] <= 1e-6
    high = points[edges.ends[:, 1], 2] - points[edges.ends[:, 0], 2]
    long = np.linalg.norm(points[edges.ends[:, 1], :2] - points[edges.ends[:, 0], :2], axis=1)
    ridge = (
        (edges.rise > _SAME_MM).all(axis=1) & (down & ~steep)[edges.sides].all(axis=1)
        & (np.abs(high) <= _LEVEL * long) & ~on_plate[edges.ends].all(axis=1)
    )
    has_lower = np.zeros(len(points), dtype=bool)  # a corner from which some edge goes down
    has_lower[edges.ends[high > _SAME_MM, 1]] = True
    has_lower[edges.ends[high < -_SAME_MM, 0]] = True
    # a tip: every edge goes up from it, and every face beside it looks down
    tip = ~on_plate & ~has_lower
    tip[edges.ends[ridge | (np.abs(high) <= _SAME_MM)]] = False
    tip[tris[~down | steep]] = False
    tip[np.setdiff1d(np.arange(len(points)), tris)] = False
    if not ridge.any() and not tip.any():
        return []

    n = len(points)
    beside = coo_matrix((np.ones(len(edges.ends)), edges.ends.T), shape=(n, n)).tocsr()
    beside = (beside + beside.T).tocsr()

    def is_held_near(corners: np.ndarray) -> bool:
        """Material goes down lower than ``corners`` within the reach of a ledge."""
        low, middle = points[corners, 2].min() - _SAME_MM, points[corners, :2]
        seen, todo = set(corners.tolist()), corners.tolist()
        while todo:
            at = todo.pop()
            for other in beside.indices[beside.indptr[at] : beside.indptr[at + 1]].tolist():
                if points[other, 2] < low:
                    return True
                if other not in seen and np.linalg.norm(middle - points[other, :2], axis=1).min() <= LEDGE_MM + _LENGTH_SLACK_MM:
                    seen.add(other)
                    todo.append(other)
        return False

    found = []
    ridges = edges.ends[ridge]
    ridge_of = _joined(ridges, n)[ridges[:, 0]] if len(ridges) else np.zeros(0, dtype=int)
    is_held = on_plate.copy()  # or some other edge goes down from there
    is_held[edges.ends[~ridge & (high > _SAME_MM), 1]] = True
    is_held[edges.ends[~ridge & (high < -_SAME_MM), 0]] = True
    for r in np.unique(ridge_of):
        mine = ridges[ridge_of == r]
        corners = np.unique(mine)
        marks = shape.corners[np.unique(edges.sides[ridge][ridge_of == r])]
        held = corners[is_held[corners]]
        if len(held):
            found += _ledge_or_ceiling(*_unheld(points, mine, is_held, cKDTree(points[held, :2])), marks)
        elif not is_held_near(corners):
            found.append(Problem("air", areas=marks))
    for corner in np.nonzero(tip)[0]:
        if not is_held_near(np.array([corner])):
            found.append(Problem("air", areas=shape.corners[(tris == corner).any(axis=1)]))
    return found


def steep_overhangs(mesh: PrintMesh, limits: Limits) -> list[Problem]:
    """Areas that look down, lean out too far, and reach too far from what holds them up."""
    shape, tris = _triangles(mesh), np.asarray(mesh.triangles)
    points = np.asarray(mesh.vertices, dtype=float)
    on_plate = points[:, 2] < points[:, 2].min() + _ON_PLATE_MM
    lean = math.radians(min(limits.overhang_deg + ANGLE_SLACK_DEG, 89.0))  # a level ceiling is steep at any limit
    steep = (shape.normals[:, 2] < -math.sin(lean)) & ~on_plate[tris].all(axis=1)
    edges = _edges(points, tris)
    air = _starts_in_the_air(points, tris, shape, edges, steep, on_plate)
    if not steep.any():
        return _in_one_row(air)

    a, b = edges.sides.T
    area_of = _joined(edges.sides[steep[a] & steep[b]], len(tris))
    border = steep[a] != steep[b]
    edge = edges.ends[border]
    inside = np.where(steep[a], a, b)[border]
    beyond = np.where(steep[a], edges.rise[:, 1], edges.rise[:, 0])[border]
    out = np.where(steep[a], b, a)[border]
    # a slope that starts on a floor: it goes up in front of a face that looks up, so the floor is under it
    over = np.einsum("ijk,ik->ij", shape.corners[inside] - points[edge[:, 0]][:, None], shape.normals[out]).max(axis=1, initial=0.0)
    on_floor = (shape.normals[out, 2] > _LEVEL) & (over > _FLAT_MM)
    holds = (beyond < -_SAME_MM) | on_floor | on_plate[edge].all(axis=1)  # material goes down from here

    picked = np.nonzero(steep)[0]
    areas, area_at = np.unique(area_of[picked], return_inverse=True)
    n = len(areas)
    triangles_in = _groups(area_at, n)
    border_in = _groups(np.searchsorted(areas, area_of[inside]), n)
    # a long thread has thousands of steep bits, each a fraction of a mm: they cannot be too long wherever they are held
    corners_at = np.repeat(area_at, 3)
    low, high = np.full((n, 2), np.inf), np.full((n, 2), -np.inf)
    seen = shape.corners[picked].reshape(-1, 3)[:, :2]
    np.minimum.at(low, corners_at, seen)
    np.maximum.at(high, corners_at, seen)
    is_small = np.linalg.norm(high - low, axis=1) <= min(LEDGE_MM, 0.5 * CEILING_MM)
    has_hold = np.zeros(n, dtype=bool)
    has_hold[np.searchsorted(areas, area_of[inside[holds]])] = True
    has_hold[area_at[on_plate[tris[picked]].any(axis=1)]] = True

    spots, spot_of = _spread(_Triangles(shape.corners[picked], shape.normals[picked], shape.areas[picked]), _ACROSS_MM)
    spots_in = _groups(area_at[spot_of], n)
    found = []
    is_held = on_plate.copy()
    for area in np.nonzero(~(is_small & has_hold))[0]:
        mine, at_border = picked[triangles_in(area)], border_in(area)
        corners = np.unique(tris[mine])
        marks = shape.corners[mine]
        rim, rim_holds = edge[at_border], holds[at_border]
        holding = rim[rim_holds]
        held = np.vstack([_along(points[holding[:, 0]], points[holding[:, 1]])[0], points[corners[on_plate[corners]]]])[:, :2]
        if not len(held):
            found.append(Problem("air", areas=marks))
            continue
        near = cKDTree(held)
        is_held[holding] = True
        ledge, bridge = _unheld(points, rim[~rim_holds], is_held, near)
        is_held[holding] = on_plate[holding]
        inner = np.vstack([spots[spots_in(area)], points[corners]])[:, :2]
        found += _ledge_or_ceiling(ledge, max(bridge, 2.0 * float(near.query(inner)[0].max())), marks)
    return _in_one_row(found + air)


def _in_one_row(found: list[Problem]) -> list[Problem]:
    """Many places that start in the air (every turn of a thread that lies down) are one row."""
    air = [p for p in found if p.kind == "air"]
    if len(air) <= _AIR_ROWS:
        return found
    return [p for p in found if p.kind != "air"] + [Problem("air", count=len(air), areas=np.concatenate([p.areas for p in air]))]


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


def _is_rough(triangles: np.ndarray, normals: np.ndarray, part: TopoDS_Shape, display: DisplayMesh) -> np.ndarray:
    """Which triangles ((K, 3, 3) corners) look another way than the computed face they stand for: slivers at the end of a thread."""
    faces = [BRepAdaptor_Surface(face, False) for face in get_indexed_faces(part)]
    computed = {i: ShapeAnalysis_Surface(BRep_Tool.Surface_s(face)) for i, face in enumerate(get_indexed_faces(part))
                if faces[i].GetType() == GeomAbs_BSplineSurface}
    rough = np.zeros(len(triangles), dtype=bool)
    if not computed or not len(triangles):
        return rough
    middles = triangles.mean(axis=1)
    face_of = display.face_ids[cKDTree(display.vertices[display.triangles].mean(axis=1)).query(middles)[1]]
    for k in np.nonzero(np.isin(face_of, list(computed)))[0]:
        surface = computed[int(face_of[k])]
        uv = surface.ValueOfUV(gp_Pnt(*middles[k].tolist()), _SAME_MM)
        point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        surface.Surface().D1(uv.X(), uv.Y(), point, du, dv)
        n = du.Crossed(dv)
        size = n.Magnitude()
        if size > 1e-12:
            along = abs(n.X() * normals[k, 0] + n.Y() * normals[k, 1] + n.Z() * normals[k, 2]) / size
            rough[k] = along < math.cos(math.radians(_ROUGH_DEG))
    return rough


def thin_walls(mesh: PrintMesh, limits: Limits, part: TopoDS_Shape | None = None, display: DisplayMesh | None = None) -> list[Problem]:
    """Places with less material than ``limits.wall_mm`` between two sides, the thinnest first. With ``part`` and its ``display``
    mesh, places that are only in the mesh and not on the part are left out."""
    shape = _triangles(mesh)
    points, of, step = _wall_points(shape)
    into = -shape.normals[of]
    share, hit = _first_hits(mesh, points + _JUST_INSIDE_MM * into, points + (_JUST_INSIDE_MM + limits.wall_mm) * into)
    thick = _JUST_INSIDE_MM + share * limits.wall_mm
    faces_it = np.einsum("ij,ij->i", into, shape.normals[hit]) >= math.cos(math.radians(_WALL_ANGLE_DEG))
    thin = (hit >= 0) & faces_it & (thick < limits.wall_mm - _LENGTH_SLACK_MM)
    if part is not None and display is not None:
        for side in (of, hit):
            found_thin = np.nonzero(thin)[0]
            one, back = np.unique(side[found_thin], return_inverse=True)
            thin[found_thin] = ~_is_rough(shape.corners[one], shape.normals[one], part, display)[back]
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
        by_width.setdefault(round(2.0 * hole[0].radius, 1), []).append(hole)
    corners = display.vertices[display.triangles]
    return [
        Problem("hole", min(2.0 * h[0].radius for h in holes), count=len(holes), areas=corners[np.isin(display.face_ids, [w.face for h in holes for w in h])])
        for _width, holes in sorted(by_width.items())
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
        *too_big(mesh, limits), *steep_overhangs(mesh, limits), *thin_walls(mesh, limits, shape, display),
        *small_holes(shape, display, limits),
    ]
