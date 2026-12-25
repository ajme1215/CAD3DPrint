"""The closed areas of a sketch, for picking: a click inside a closed outline takes the area, a click on a line the line.

Only looks at the sketch. What Extrude makes of it is decided in ``wire_builder.py``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from cad_core.sketch.editor import entity_polyline
from cad_core.sketch.solver import Sketch
from cad_core.sketch.wire_builder import _just_inside, _point_in_polygon, _polygon_signed_area

Point2 = tuple[float, float]
Corner = tuple[int, int]
_JOIN_MM = 1e-3
_SAME_WAY = 1e-3  # radians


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


def _way_out(line: list[Point2]) -> tuple[float, float]:
    """(direction, how much it bends to the left) of a line where it starts. A curve comes as short straight pieces of one length."""
    turns = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(line[:2], line[1:3])]
    if len(turns) < 2:
        return turns[0], 0.0
    bend = math.remainder(turns[1] - turns[0], 2.0 * math.pi)
    return math.remainder(turns[0] - bend / 2.0, 2.0 * math.pi), bend / max(math.dist(line[0], line[1]), 1e-12)


def _by_direction(leaving: list[tuple[tuple[float, float], str, bool]]) -> list[tuple[str, bool]]:
    """Counterclockwise; of those that leave the same way, the one that bends to the left comes later."""
    if not leaving:
        return []
    first = min(way for (way, _bend), _eid, _forward in leaving)
    turned = sorted((((way - first) % (2.0 * math.pi) if (way - first) % (2.0 * math.pi) < 2.0 * math.pi - _SAME_WAY else 0.0), bend, eid, forward) for (way, bend), eid, forward in leaving)
    groups: list[list[tuple[float, float, str, bool]]] = []
    for one in turned:
        if groups and one[0] - groups[-1][-1][0] < _SAME_WAY:
            groups[-1].append(one)
        else:
            groups.append([one])
    return [(eid, forward) for group in groups for _way, _bend, eid, forward in sorted(group, key=lambda o: o[1])]


def _same_line(a: Sequence[Point2], b: Sequence[Point2]) -> bool:
    return len(a) == len(b) and any(all(math.dist(p, q) <= _JOIN_MM for p, q in zip(a, c)) for c in (b, b[::-1]))


def _without_twins(lines: dict[str, list[Point2]], ends: dict[str, tuple[Corner, Corner]]) -> dict[str, list[str]]:
    """The lines without those that lie exactly on another one, as on the shared side of two rectangles: {one that stays: all on it}."""
    twins: dict[str, list[str]] = {}
    by_ends: dict[frozenset[Corner], list[str]] = defaultdict(list)
    for eid, pair in ends.items():
        same = next((k for k in by_ends[frozenset(pair)] if _same_line(lines[eid], lines[k])), None)
        if same is None:
            by_ends[frozenset(pair)].append(eid)
            twins[eid] = [eid]
        else:
            twins[same].append(eid)
    return twins


def _own_lines(sketch: Sketch, ids: tuple[str, ...], twins: dict[str, list[str]]) -> tuple[str, ...]:
    """Of several lines on one place, the one that hangs on the same points as the rest of the area."""

    def points(eid: str) -> set[str]:
        ent = sketch.entities[eid]
        return {p for p in (getattr(ent, "start_id", ""), getattr(ent, "end_id", "")) if p}

    sure = set().union(*(points(eid) for eid in ids if len(twins.get(eid, ())) < 2), set())
    return tuple(max(twins.get(eid, [eid]), key=lambda t: len(points(t) & sure)) for eid in ids)


def _around_corners(ends: dict[str, tuple[Corner, Corner]], lines: dict[str, list[Point2]]) -> list[tuple[tuple[str, ...], tuple[Point2, ...]]]:
    """Walk along the lines with the area on the left, at every corner into the next line to the left: the smallest closed areas."""
    out: dict[Corner, list[tuple[tuple[float, float], str, bool]]] = defaultdict(list)  # the lines that leave a corner by their direction
    for eid, (a, b) in ends.items():
        for corner, line, forward in ((a, lines[eid], True), (b, lines[eid][::-1], False)):
            out[corner].append((_way_out(line), eid, forward))
    follow: dict[tuple[str, bool], tuple[str, bool]] = {}
    for leaving in out.values():
        around = _by_direction(leaving)
        for k, (eid, forward) in enumerate(around):
            follow[eid, not forward] = around[k - 1]  # who comes in along this line goes out along the one clockwise of it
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
            if not any(_same_line(line[:-1], points) for _ids, points in loops):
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
    twins = _without_twins(open_, ends)
    ends = {eid: ends[eid] for eid in twins}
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
    loops += [(_own_lines(sketch, ids, twins), points) for ids, points in _around_corners(ends, open_)]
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
