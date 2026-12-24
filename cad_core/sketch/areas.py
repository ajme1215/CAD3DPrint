"""The closed areas of a sketch, for picking: a click inside a closed outline takes the area, a click on a line the line.

Only looks at the sketch. What Extrude makes of it is decided in ``wire_builder.py``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from cad_core.sketch.editor import entity_polyline
from cad_core.sketch.solver import Sketch
from cad_core.sketch.wire_builder import _point_in_polygon, _polygon_signed_area

Point2 = tuple[float, float]
Corner = tuple[int, int]
_JOIN_MM = 1e-3


@dataclass(frozen=True, slots=True)
class Area:
    """``ids``: the lines and curves around it, in order. ``holes``: the outlines directly inside it."""

    ids: tuple[str, ...]
    outline: tuple[Point2, ...]
    holes: tuple[tuple[Point2, ...], ...] = ()

    @property
    def mm2(self) -> float:
        return abs(_polygon_signed_area(list(self.outline))) - sum(abs(_polygon_signed_area(list(h))) for h in self.holes)

    @property
    def half_width_mm(self) -> float:
        """About how far it is from the middle to the rim: the radius of a circle."""
        around = sum(math.dist(a, b) for a, b in zip(self.outline, self.outline[1:] + self.outline[:1]))
        return 2.0 * abs(_polygon_signed_area(list(self.outline))) / max(around, 1e-9)

    def holds(self, p: Point2) -> bool:
        return _point_in_polygon(p, list(self.outline)) and not any(_point_in_polygon(p, list(h)) for h in self.holes)


def _just_inside(outline: tuple[Point2, ...]) -> Point2:
    """A point a hair to the left of the first line of a counterclockwise outline."""
    (x0, y0), (x1, y1) = outline[0], next(p for p in outline[1:] if math.dist(p, outline[0]) > 1e-9)
    size = math.dist((x0, y0), (x1, y1))
    off = min(1e-4, 1e-3 * size) / size
    return (x0 + x1) / 2 - off * (y1 - y0), (y0 + y1) / 2 + off * (x1 - x0)


def _around_corners(ends: dict[str, tuple[Corner, Corner]], lines: dict[str, list[Point2]]) -> list[tuple[tuple[str, ...], tuple[Point2, ...]]]:
    """Walk along the lines with the area on the left, at every corner into the next line to the left: the smallest closed areas."""
    out: dict[Corner, list[tuple[float, str, bool]]] = defaultdict(list)  # the lines that leave a corner by their direction
    for eid, (a, b) in ends.items():
        for corner, line, forward in ((a, lines[eid], True), (b, lines[eid][::-1], False)):
            out[corner].append((math.atan2(line[1][1] - line[0][1], line[1][0] - line[0][0]), eid, forward))
    follow: dict[tuple[str, bool], tuple[str, bool]] = {}
    for leaving in out.values():
        leaving.sort()
        for k, (_angle, eid, forward) in enumerate(leaving):
            follow[eid, not forward] = leaving[k - 1][1:]  # who comes in along this line goes out along the one clockwise of it
    found = []
    left = dict.fromkeys(follow)
    while left:
        step = first = next(iter(left))
        ids: list[str] = []
        points: list[Point2] = []
        while step in left:
            del left[step]
            eid, forward = step
            ids.append(eid)
            points += (lines[eid] if forward else lines[eid][::-1])[:-1]
            step = follow[step]
        if step == first and len(points) > 2 and _polygon_signed_area(points) > 1e-9:  # (the way around the outside runs clockwise)
            found.append((tuple(dict.fromkeys(ids)), tuple(points)))
    return found


def closed_areas(sketch: Sketch) -> list[Area]:
    """Every area with lines all around it, construction lines left out. Lines that cross between their ends are not cut there."""
    loops: list[tuple[tuple[str, ...], tuple[Point2, ...]]] = []
    open_: dict[str, list[Point2]] = {}
    for eid, ent in sketch.entities.items():
        if ent.construction:
            continue
        line = [(float(x), float(y)) for x, y in entity_polyline(sketch, eid)]
        if len(line) < 2:
            continue
        if len(line) > 3 and math.dist(line[0], line[-1]) <= _JOIN_MM:
            loops.append(((eid,), tuple(line[:-1])))
        else:
            open_[eid] = line

    def key(p: Point2) -> tuple[int, int]:
        return round(p[0] / _JOIN_MM), round(p[1] / _JOIN_MM)

    at: dict[tuple[int, int], list[str]] = defaultdict(list)
    names: dict[tuple[int, int], tuple[int, int]] = {}

    def corner(p: Point2) -> tuple[int, int]:
        x, y = key(p)
        for dx in (0, -1, 1):  # two ends a rounding error apart are the same corner
            for dy in (0, -1, 1):
                if (x + dx, y + dy) in names:
                    return names[x + dx, y + dy]
        names[x, y] = (x, y)
        return x, y

    ends = {eid: (corner(line[0]), corner(line[-1])) for eid, line in open_.items()}
    for eid, pair in ends.items():
        for c in pair:
            at[c].append(eid)
    while loose := [c for c, lines in at.items() if len(lines) == 1]:  # a line that ends nowhere belongs to no area
        for c in loose:
            for eid in at.pop(c, ()):
                for other in ends.pop(eid):
                    if eid in at.get(other, ()):
                        at[other].remove(eid)
        at = defaultdict(list, {c: lines for c, lines in at.items() if lines})
    loops += _around_corners(ends, open_)
    loops = [(ids, points if _polygon_signed_area(list(points)) > 0.0 else points[::-1]) for ids, points in loops]
    sizes = [abs(_polygon_signed_area(list(points))) for _ids, points in loops]
    around = [
        [j for j, (_other, points) in enumerate(loops) if j != i and sizes[j] > sizes[i] and _point_in_polygon(_just_inside(loops[i][1]), list(points))]
        for i in range(len(loops))
    ]
    out = []
    for i, (ids, points) in enumerate(loops):
        if sizes[i] <= 1e-9:
            continue
        inside = tuple(loops[j][1] for j in range(len(loops)) if i in around[j] and len(around[j]) == len(around[i]) + 1)
        out.append(Area(ids, points, inside))
    return out


def area_at(areas: list[Area], p: Point2) -> Area | None:
    """The area around ``p``: the innermost one."""
    return min((a for a in areas if a.holds(p)), key=lambda a: a.mm2, default=None)
