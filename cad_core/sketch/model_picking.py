"""GUI-free picking on the displayed model: the edge near the pointer that can be seen, the face under it.

Works on a ``DisplayMesh`` and a ``CameraState`` (see ``picking.py``; display pixels, origin bottom-left), so it is
tested without an OpenGL context.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from cad_core.sketch.picking import CameraState, pixel_ray, world_to_display
from cad_core.tessellation import DisplayMesh

Vec3 = tuple[float, float, float]

#: An edge counts as seen when one of these places (pixels) next to it is not covered by a face in front of it
_LOOK_AROUND_PX = ((0.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5))
#: Edges this close together on the screen (pixels) lie on top of each other: the one nearer to the viewer counts
_SAME_PLACE_PX = 1.0
#: The mesh of a round face may lie this much (mm) in front of its exact edge
_MESH_SLACK_MM = 0.1
_NEAR_MM = 0.01


class _Screen:
    """The model as it lies on the screen from one place. Kept for the next pick: while the mouse moves over the part only a few
    triangles have to be looked at closely."""

    def __init__(self, mesh: DisplayMesh, camera: CameraState) -> None:
        self.mesh, self.camera = mesh, camera
        self._lines: tuple[np.ndarray, np.ndarray] | None = None
        fwd, right, up = camera.basis()
        rel = np.asarray(mesh.vertices, dtype=np.float64) - np.asarray(camera.position, dtype=np.float64)
        depth = rel @ fwd
        tri = mesh.triangles
        if len(tri) == 0:
            self.low = self.high = np.zeros((0, 2), dtype=np.float32)
            return
        if camera.parallel:
            px = np.full(len(rel), camera.height_px / (2.0 * camera.parallel_scale))
        else:
            half = math.tan(math.radians(camera.view_angle_deg) / 2.0)
            px = camera.height_px / (2.0 * half * np.maximum(depth, 1e-9))
        flat = (np.stack([rel @ right, rel @ up], axis=1) * px[:, None]).astype(np.float32)
        flat += np.array([camera.width_px / 2.0, camera.height_px / 2.0], dtype=np.float32)
        a, b, c = (flat[tri[:, i]] for i in range(3))
        self.low = np.minimum(np.minimum(a, b), c) - 0.05
        self.high = np.maximum(np.maximum(a, b), c) + 0.05
        if not camera.parallel:  # a triangle that reaches past the eye has no place on the screen: always look at it
            past = (depth <= _NEAR_MM)[tri].any(axis=1)
            self.low[past], self.high[past] = -np.inf, np.inf

    def lines(self) -> tuple[np.ndarray, np.ndarray]:
        """Both ends of every piece of edge on the screen; NaN for one that reaches past the eye."""
        if self._lines is None:
            camera, mesh = self.camera, self.mesh
            fwd, right, up = camera.basis()
            rel = np.asarray(mesh.edge_points, dtype=np.float64) - np.asarray(camera.position, dtype=np.float64)
            if camera.parallel:
                px = np.full(len(rel), camera.height_px / (2.0 * camera.parallel_scale))
            else:
                depth = rel @ fwd
                half = math.tan(math.radians(camera.view_angle_deg) / 2.0)
                px = np.where(depth > _NEAR_MM, camera.height_px / (2.0 * half * np.maximum(depth, _NEAR_MM)), np.nan)
            flat = np.stack([rel @ right, rel @ up], axis=1) * px[:, None] + np.array([camera.width_px / 2.0, camera.height_px / 2.0])
            self._lines = flat[mesh.edge_lines[:, 0]], flat[mesh.edge_lines[:, 1]]
        return self._lines

    def crossed(self, x: float, y: float) -> list[int]:
        """Per edge: how often a line from pixel (x, y) to the right crosses it. Odd for a closed rim means inside it."""
        a, b = self.lines()
        (x0, y0), (x1, y1) = a.T, b.T
        cut = np.flatnonzero((y0 > y) != (y1 > y))
        x0, y0, x1, y1 = x0[cut], y0[cut], x1[cut], y1[cut]
        cut = cut[x < (x1 - x0) * (y - y0) / (y1 - y0) + x0]
        ids = np.asarray(self.mesh.edge_ids)
        return np.bincount(ids[cut], minlength=int(ids.max(initial=-1)) + 1).tolist()

    def under(self, x: float, y: float) -> np.ndarray:
        low, high = self.low, self.high
        return np.flatnonzero((low[:, 0] <= x) & (high[:, 0] >= x) & (low[:, 1] <= y) & (high[:, 1] >= y))


_screen: _Screen | None = None


def _on_screen(mesh: DisplayMesh, camera: CameraState) -> _Screen:
    global _screen
    if _screen is None or _screen.mesh is not mesh or _screen.camera != camera:
        _screen = _Screen(mesh, camera)
    return _screen


def _all_hits(mesh: DisplayMesh, camera: CameraState, x: float, y: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(triangles, distances along the ray, eye, way) of all faces at pixel (x, y), the nearest to the viewer first."""
    origin, way = pixel_ray(camera, x, y)
    at = _on_screen(mesh, camera).under(x, y)
    a, b, c = (mesh.vertices[mesh.triangles[at, i]] for i in range(3))
    e1, e2 = b - a, c - a
    p = np.cross(way, e2)
    det = np.einsum("ij,ij->i", e1, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = origin - a
        u = np.einsum("ij,ij->i", s, p) / det
        q = np.cross(s, e1)
        v = q @ way / det
        t = np.einsum("ij,ij->i", e2, q) / det
        tol = 1e-9
        hit = (np.abs(det) > 1e-14) & (u >= -tol) & (v >= -tol) & (u + v <= 1.0 + tol)
        if not camera.parallel:  # a parallel camera may stand inside the model
            hit &= t > 0.0
    at, t = at[hit], t[hit]
    order = np.argsort(t, kind="stable")
    return at[order], t[order], origin, way


def _first_hit(mesh: DisplayMesh, camera: CameraState, x: float, y: float) -> tuple[int, float, np.ndarray] | None:
    """(triangle, distance along the ray, point) of the face nearest to the viewer at pixel (x, y)."""
    if len(mesh.triangles) == 0:
        return None
    at, t, origin, way = _all_hits(mesh, camera, x, y)
    if len(at) == 0:
        return None
    return int(at[0]), float(t[0]), origin + float(t[0]) * way


def pick_face(mesh: DisplayMesh, camera: CameraState, x: float, y: float) -> tuple[int, Vec3] | None:
    """(B-Rep face index, point) of the face seen at display pixel (x, y)."""
    hit = _first_hit(mesh, camera, x, y)
    if hit is None:
        return None
    return int(mesh.face_ids[hit[0]]), tuple(float(v) for v in hit[2])  # type: ignore[return-value]


def _is_seen(mesh: DisplayMesh, camera: CameraState, point: np.ndarray) -> bool:
    x, y = world_to_display(camera, point)
    for dx, dy in _LOOK_AROUND_PX:
        origin, way = pixel_ray(camera, x + dx, y + dy)
        depth = float((point - origin) @ way)
        hit = _first_hit(mesh, camera, x + dx, y + dy)
        if hit is None or hit[1] >= depth - 1e-9:
            return True
        # Something is in front of it. That is the face beside the edge, or it hides the edge, like a thin plate that lies over it
        a, b, c = mesh.vertices[mesh.triangles[hit[0]]]
        across = np.cross(b - a, c - a)
        if abs(float((point - a) @ across)) <= _MESH_SLACK_MM * max(float(np.linalg.norm(across)), 1e-30):
            return True
    return False


@dataclass(frozen=True, slots=True)
class _NearEdges:
    """All pieces of all edges, as they lie around one pixel."""

    order: np.ndarray  # nearest first
    gap: np.ndarray  # pixels from the mouse
    offset: np.ndarray  # (N, 2) from the mouse to the nearest place, pixels
    point: np.ndarray  # (N, 3) that place on the edge
    depth: np.ndarray


def _near_edges(mesh: DisplayMesh, camera: CameraState, x: float, y: float) -> _NearEdges:
    fwd, right, up = camera.basis()
    rel = np.asarray(mesh.edge_points, dtype=np.float64) - np.asarray(camera.position, dtype=np.float64)
    depth = rel @ fwd
    a, b = rel[mesh.edge_lines[:, 0]], rel[mesh.edge_lines[:, 1]]
    da, db = depth[mesh.edge_lines[:, 0]], depth[mesh.edge_lines[:, 1]]
    ahead = None
    if not camera.parallel:  # a line that runs past the eye is cut off just in front of it
        ahead = np.maximum(da, db) > _NEAR_MM
        t = np.where(ahead, (_NEAR_MM - da) / np.where(da == db, 1.0, db - da), 0.0)[:, None]
        at_near = a + t * (b - a)
        a, b = np.where((ahead & (da < _NEAR_MM))[:, None], at_near, a), np.where((ahead & (db < _NEAR_MM))[:, None], at_near, b)
        da, db = a @ fwd, b @ fwd

    def on_screen(points: np.ndarray, away: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if camera.parallel:
            px_per_mm = np.full(len(points), camera.height_px / (2.0 * camera.parallel_scale))
        else:
            half = math.tan(math.radians(camera.view_angle_deg) / 2.0)
            px_per_mm = camera.height_px / (2.0 * half * np.maximum(away, 1e-9))
        screen = np.stack([points @ right, points @ up], axis=1) * px_per_mm[:, None]
        return screen + np.array([camera.width_px / 2.0 - float(x), camera.height_px / 2.0 - float(y)]), px_per_mm

    (p, scale_a), (q, scale_b) = on_screen(a, da), on_screen(b, db)
    d = q - p
    size = np.einsum("ij,ij->i", d, d)
    f = np.clip(-np.einsum("ij,ij->i", p, d) / np.where(size > 0.0, size, 1.0), 0.0, 1.0)
    offset = p + f[:, None] * d
    gap = np.linalg.norm(offset, axis=1)
    if ahead is not None:
        gap = np.where(ahead, gap, np.inf)
    # the place on the screen back to the place on the edge (perspective)
    k = f * scale_b / (f * scale_b + (1.0 - f) * scale_a)
    point = np.asarray(camera.position, dtype=np.float64) + (1.0 - k)[:, None] * a + k[:, None] * b
    return _NearEdges(np.argsort(gap, kind="stable"), gap, offset, point, (1.0 - k) * da + k * db)


def pick_edge(
    mesh: DisplayMesh, camera: CameraState, x: float, y: float, tol_px: float, *, see_through: bool = False
) -> tuple[int, Vec3] | None:
    """(B-Rep edge index, point) of the edge nearest to display pixel (x, y), at most ``tol_px`` away. An edge behind
    the model does not count, unless ``see_through`` (wireframe)."""
    if len(mesh.edge_lines) == 0:
        return None
    return _best_edge(mesh, camera, _near_edges(mesh, camera, x, y), tol_px, see_through, lambda _edge: True)


def _best_edge(
    mesh: DisplayMesh, camera: CameraState, near: _NearEdges, tol_px: float, see_through: bool, usable: Callable[[int], bool]
) -> tuple[int, Vec3] | None:
    tried: set[int] = set()
    best: tuple[int, Vec3] | None = None
    best_depth, reach = math.inf, float(tol_px)
    for i in near.order:
        if near.gap[i] > reach:
            break
        edge = int(mesh.edge_ids[i])
        if edge in tried:
            continue
        tried.add(edge)
        if not usable(edge):
            continue
        point, away = near.point[i], near.depth[i]
        if away < best_depth - _MESH_SLACK_MM and (see_through or _is_seen(mesh, camera, point)):
            if best is None:
                reach = min(reach, float(near.gap[i]) + _SAME_PLACE_PX)
            best, best_depth = (edge, tuple(float(v) for v in point)), away  # type: ignore[assignment]
    return best


# -- everything under the mouse, in the order in which the user most likely means it ------------------------------------

#: Inside a face the edge around it is meant up to this share of the way to the other side (a small hole keeps room for itself)
_RIM_SHARE = 0.25
_RIM_LEAST_PX = 2.0
#: The same for the other end of the hole the mouse is in: it is seen through the hole, and in a small one it is under the mouse
#: everywhere, so there it has to be asked for
_FAR_RIM_SHARE = 0.12
#: Through a hole wider than this on the screen, the floor that is seen in it is meant, not the wall of the hole
_BIG_HOLE_PX = 80.0
#: How far around the mouse the other side of a face is looked for
_ACROSS_PX = 60.0


@dataclass(frozen=True, slots=True)
class Hit:
    kind: str  # "face" or "edge"
    index: int
    point: Vec3


@dataclass(frozen=True, slots=True)
class Under:
    """``hits``: what can be meant, the likeliest first. Only the first ``sure`` of them are taken by a plain click; the others are
    hidden behind something and have to be asked for."""

    hits: tuple[Hit, ...] = ()
    sure: int = 0


def _vec(v: np.ndarray) -> Vec3:
    return tuple(float(c) for c in v)  # type: ignore[return-value]


def _room_px(
    mesh: DisplayMesh, camera: CameraState, near: _NearEdges, scale: float, see_through: bool, real: Callable[[int], bool]
) -> float:
    """How far an edge reaches into the face under the mouse: less when the face is narrow there."""
    first: np.ndarray | None = None
    looked = 0
    for i in near.order:
        gap = float(near.gap[i])
        if gap > _ACROSS_PX * scale or looked > 24:
            break
        if first is not None and gap > 1e-6 and float(near.offset[i] @ first) > -0.3 * gap:
            continue  # on the same side as the nearest one
        if not real(int(mesh.edge_ids[i])):
            continue  # the seam of a round face
        looked += 1
        if not see_through and not _is_seen(mesh, camera, near.point[i]):
            continue
        if first is None:
            if gap < 1e-6:
                return math.inf
            first, first_gap = near.offset[i] / gap, gap
        else:
            return max(_RIM_LEAST_PX * scale, _RIM_SHARE * (first_gap + gap))
    return math.inf


def _rim_size(mesh: DisplayMesh, camera: CameraState, edges: np.ndarray, x: float, y: float) -> tuple[float, float] | None:
    """(size on the screen, distance from the eye to its middle) of a rim, for pixel (x, y)."""
    at = np.stack([ends[edges] for ends in _on_screen(mesh, camera).lines()])
    if not np.isfinite(at).all():
        return None
    middle = mesh.edge_points[mesh.edge_lines[edges]].reshape(-1, 3).mean(axis=0)
    origin, way = pixel_ray(camera, x, y)
    return float(np.ptp(at[..., 0]) * np.ptp(at[..., 1])), float((middle - origin) @ way)


def _far_away(mesh: DisplayMesh, camera: CameraState, edges: Sequence[int]) -> float:
    """From the eye to the middle of these edges, along the view."""
    middle = mesh.edge_points[mesh.edge_lines[np.isin(mesh.edge_ids, edges)]].reshape(-1, 3).mean(axis=0)
    return float((middle - np.asarray(camera.position, dtype=np.float64)) @ camera.basis()[0])


def things_under(
    mesh: DisplayMesh, camera: CameraState, x: float, y: float, *,
    edge_px: float, scale: float = 1.0, near_px: float = 0.0, see_through: bool = False,
    usable: Callable[[str, int], bool] = lambda _kind, _index: True,
    faces: bool = True, edges: bool = True, rims: Sequence[tuple[tuple[int, ...], tuple[int, ...], bool]] = (),
) -> Under:
    """What the user can mean at display pixel (x, y).

    ``edge_px``: an edge this near counts, less far inside a narrow face. ``near_px``: with nothing usable under the mouse, a face
    this near counts too. ``scale``: device pixels per pixel. ``usable``: what the open tool can work with. ``rims``: the ends of
    holes and rods as (edges, faces of the wall, is a hole): inside the rim of a hole its wall is meant, also when it cannot be
    seen because one looks straight into it. A tool that takes only edges gets the rim there.
    """
    behind: list[Hit] = []
    seen: Hit | None = None
    seen_depth = math.inf
    if len(mesh.triangles):
        at, t, origin, way = _all_hits(mesh, camera, x, y)
        done: set[int] = set()
        for tri, far in zip(at.tolist(), t.tolist()):
            face = int(mesh.face_ids[tri])
            if face in done:
                continue
            done.add(face)
            hit = Hit("face", face, _vec(origin + far * way))
            if seen is None:
                seen, seen_depth = hit, far
            else:
                behind.append(hit)
    near = _near_edges(mesh, camera, x, y) if edges and len(mesh.edge_lines) else None

    def edge_ok(edge: int) -> bool:
        return usable("edge", edge)

    sure: list[Hit] = []
    later: list[Hit] = []
    walls: list[tuple[float, Hit, bool]] = []
    near_end: dict[int, float] = {}  # wall face -> size of the nearest of its ends that the mouse is in
    near_depth: dict[int, float] = {}
    ends: list[tuple[float, Hit]] = []  # the rims the mouse is inside of, with their distance
    if faces or near is not None:
        crossed = _on_screen(mesh, camera).crossed(x, y) if len(mesh.edge_lines) and rims else []
        for ring, wall, inside in rims:
            if sum(crossed[e] for e in ring if e < len(crossed)) % 2 == 0:
                continue  # the mouse is not in this one
            wall_ok = faces and any(usable("face", f) for f in wall)
            ring_ok = near is not None and any(edge_ok(e) for e in ring)
            if not wall_ok and not ring_ok:
                continue
            found = _rim_size(mesh, camera, np.isin(mesh.edge_ids, ring), x, y)
            if found is None:
                continue
            size, depth = found
            px = 2.0 * camera.parallel_scale / camera.height_px if camera.parallel else 1e-3 * depth
            if seen_depth < depth - max(px, 2.0 * _MESH_SLACK_MM):
                nearer = seen is not None and seen.index in wall
                if not nearer:
                    continue  # something is in front of this end
            if ring_ok:
                e = next(e for e in ring if edge_ok(e))
                ends.append((depth, Hit("edge", e, _vec(mesh.edge_points[mesh.edge_lines[np.flatnonzero(mesh.edge_ids == e)[0], 0]]))))
            if not wall_ok:
                continue
            tris = np.flatnonzero(np.isin(mesh.face_ids, wall))
            if len(tris) == 0:
                continue
            corners = mesh.vertices[mesh.triangles[tris]].mean(axis=1)
            origin, way = pixel_ray(camera, x, y)
            off = corners - origin
            k = int(np.argmin(np.linalg.norm(off - (off @ way)[:, None] * way, axis=1)))
            face = int(mesh.face_ids[tris[k]])
            deep = max((float((mesh.edge_points[mesh.edge_lines[np.isin(mesh.edge_ids, r)]].reshape(-1, 3).mean(axis=0) - origin) @ way)
                        for r, w, _i in rims if w == wall), default=depth)
            through = inside and seen_depth > deep + max(px, 2.0 * _MESH_SLACK_MM)
            if depth < near_depth.get(face, math.inf):
                near_end[face], near_depth[face] = size, depth
            walls.append((size, Hit("face", face, _vec(corners[k])), through))
        walls.sort(key=lambda w: w[0])
    if near is not None:
        can_be_face = faces and (
            (seen is not None and usable("face", seen.index)) or any(through for _size, _hit, through in walls))
        reach, far_rims = edge_px, set()
        if can_be_face:
            reach = min(edge_px, _room_px(mesh, camera, near, scale, see_through, edge_ok))
            if walls:  # inside the rim of a hole: its own size says it best
                _size, hit, _through = walls[0]
                size = near_end[hit.index]
                reach = min(reach, max(_RIM_LEAST_PX * scale, _RIM_SHARE * math.sqrt(size)))
                if _FAR_RIM_SHARE * math.sqrt(size) < _RIM_LEAST_PX * scale:
                    # (not the one the mouse is in: beside the near rim one can still be inside the far one)
                    rings = [r for r, wall, _inside in rims if hit.index in wall]
                    near_ring = min(rings, key=lambda r: _far_away(mesh, camera, r))
                    far_rims = {e for r in rings for e in r} - set(near_ring)
        best = _best_edge(mesh, camera, near, edge_px, see_through, lambda e: edge_ok(e) and e not in far_rims)
        if best is None:
            best = _best_edge(mesh, camera, near, edge_px, see_through, edge_ok)
        if best is not None:
            gap = float(near.gap[mesh.edge_ids == best[0]].min())
            if best[0] in far_rims:
                reach = -1.0
            (sure if gap <= reach else later).append(Hit("edge", *best))
        others: list[Hit] = []
        for i in near.order:
            if near.gap[i] > edge_px or len(others) >= 4:
                break
            edge = int(mesh.edge_ids[i])
            if best is None or edge == best[0] or any(h.index == edge for h in others) or not edge_ok(edge):
                continue
            if see_through or _is_seen(mesh, camera, near.point[i]):
                others.append(Hit("edge", edge, _vec(near.point[i])))
        later += others + [hit for _depth, hit in sorted(ends, key=lambda e: e[0])]
    if faces:
        floor = [seen] if seen is not None and usable("face", seen.index) else []
        for big in (False, True):
            sure += [hit for size, hit, through in walls if through and usable("face", hit.index) and (math.sqrt(size) > _BIG_HOLE_PX * scale) is big]
            sure += [] if big else floor
    sure += later
    if faces:
        sure += [hit for _size, hit, through in walls if not through and usable("face", hit.index)]
        if not sure and near_px > 0.0:
            around = [
                hit
                for share in (0.5, 1.0)
                for k in range(8)
                if (hit := pick_face(mesh, camera, x + share * near_px * math.cos(k * math.pi / 4), y + share * near_px * math.sin(k * math.pi / 4)))
                and usable("face", hit[0])
            ]
            if around:
                sure.append(Hit("face", *around[0]))
    out: list[Hit] = []
    for hit in sure:
        if not any(h.kind == hit.kind and h.index == hit.index for h in out):
            out.append(hit)
    n = len(out)
    if faces:
        for hit in behind:
            if usable("face", hit.index) and not any(h.kind == "face" and h.index == hit.index for h in out):
                out.append(hit)
    return Under(tuple(out), n)
