"""Persistent edge references (Phase 3B run 2): a picked edge named by the faces that meet at it, not by its index.

An ``EdgeRef`` is made when the user picks an edge (``edge_ref_from_pick``) and is found again on the body at every
rebuild (``resolve_edge_refs``), so a fillet / chamfer keeps its edges when earlier features change. Lookup order:

1. Both faces meeting at the edge have a linked ``FaceRef`` (their producing feature + role, see
   ``cad_core/modeling/references.py``) and both are identified on the body: the edge(s) the two faces share.
2. One face is linked: the edges of that face with the same curve kind whose position *on the face* (the pick-time
   points in the face's pick-time plane, moved with the face by its ``FaceMatcher.resolve``) matches.
3. No face is linked: the edge with the same curve kind / radius at the same place (pick-time world points).
4. Not found (or ambiguous, see below): the reference is reported missing (the feature skips it with a warning; if
   none is found the feature fails with a plain message).

Faces are compared by (feature id, role, entity id) only (``same_face``); a ``FaceRef``'s ``fallback_plane`` is
where the face was when the edge was picked.

Details of the rules:

- A "face" of a reference may be several faces of the body (e.g. an end cap split in two by a slot): every body face
  identified with the same (feature id, role, entity id) counts.
- Moving pick-time points with a linked face (rules 1 and 2, ``_mappings``): ``FaceMatcher.resolve`` moves them
  as the content of a sketch on that face moves. A face that turned over can also have carried them another way (a
  cap that now faces the other way: straight along the sketch normal, as the extrude's own outline and earlier
  fillets / chamfers move; a revolve that changed direction: half a turn further about its axis). When the ways
  find different edges the reference is ambiguous and reported missing: filleting a different edge silently is
  worse than asking the user to pick again.
- Rule 1 only keeps shared edges of the reference's curve kind. When the two faces share several such edges (a cut
  split the rim), the pick-time points are moved with a linked face whose matcher is known, a side face first (it
  moves rigidly, never mirrored); for each way of moving them: an edge matching them exactly wins; else, for a
  straight edge, every shared piece lying on the moved pick-time segment (the rim that was picked, now in pieces);
  else the shared edge nearest to the moved pick-time midpoint. Ways that disagree: ambiguous. When the faces share
  no edge of that kind, rule 2 is tried.
- Rule 2 tries each linked face identified on the body in turn (a missing ``FaceMatcher`` skips it); the edge must
  have the same curve kind, radius (circles, within ``EDGE_MATCH_TOL_MM``) and points (within ``EDGE_MATCH_TOL_MM``,
  either orientation) as the moved pick-time edge.
  When no edge matches exactly, a hole-like circle / arc reference takes the circle of that face (full circle or
  arc like the pick-time one) centred on the moved pick-time centre, with the face's normal as axis, whatever its
  radius: a hole rim keeps its fillet when the hole's size or type changes (with a counterbore: the counterbore's
  rim, the circle on that face). Hole-like: the moved centre is off the face's material now (a suppressed hole:
  on material -> missing), and of the face's circles around it the one nearest in radius to the pick-time circle
  must have the face's material just outside it (a hole rim, not a boss's or ring's outer rim). Otherwise, or on
  a tie: reported missing.
  A circle that was the outside of its face when it was picked (``EdgeRef.outer``) is the rim of a cylinder if the
  sketch outline of that face is one circle: then the edge with the radius that circle has now is taken.
  A circle with the face around it (``outer`` false) is only looked for among such circles, and only among the corners of
  bosses or among the edges of holes, whichever it was (``EdgeRef.raised``).
- Rule 3 skips edges touching an identified face the reference does not name: such an edge is not the picked one
  (e.g. the base circle of a boss that moved to where a chamfer's edge was).
- Points are compared at the start / middle / end parameter of the edge; a full circle is compared by its centre,
  radius and plane instead (its start point depends on how the kernel parameterised it).
- Seam edges (an edge bounding a single face, e.g. the seam line of a cylinder) and degenerated edges are never
  returned; each body edge is returned at most once.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_ON
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape
from OCP.gp import gp_Pnt

from cad_core.modeling.placement import Placement, Places, Put, carry
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.references import FaceMatcher, FaceRef, _rotate, _signed_angle, find_matcher

Vec3 = tuple[float, float, float]

#: Curve kinds of an edge
EDGE_CURVES: tuple[str, ...] = ("line", "circle", "other")
#: Rule 3 (and the default for rule 2): an edge matches when its points are within this distance (mm)
EDGE_MATCH_TOL_MM = 1e-3


@dataclass(frozen=True, slots=True)
class EdgeRef:
    """A picked edge: the (linked) faces meeting at it and its geometry when it was picked (world mm).

    ``faces``: the ``FaceRef`` of each of the two faces meeting at the edge, ``None`` for a face whose producer is
    not identified (fillet / chamfer / hole faces, curved faces, ...). Sorted so that a linked face comes first.
    ``curve``: one of ``EDGE_CURVES``. ``start_mm`` / ``mid_mm`` / ``end_mm``: points of the edge at its first /
    middle / last parameter. ``radius_mm``: for a circle / arc. ``outer``: for a full circle on a linked flat face, is
    it the outside of that face (the rim of a cylinder) and not a hole in it; ``None`` when not known (older files).
    ``raised``: for such a circle, does the body go on from it, up from the face (the corner around a boss)? The edge of a
    hole has the same face around it, but nothing goes up there.
    """

    faces: tuple[FaceRef | None, FaceRef | None]
    curve: str
    start_mm: Vec3
    mid_mm: Vec3
    end_mm: Vec3
    radius_mm: float | None = None
    outer: bool | None = None
    raised: bool | None = None
    #: Where it had been moved to when it was picked (None: it was not); each of ``faces`` has its own
    put: Put | None = None

    def __post_init__(self) -> None:
        if self.curve not in EDGE_CURVES:
            raise ValueError(f"Unknown edge curve {self.curve!r} (expected one of {EDGE_CURVES})")

    def moved(self, move: Placement) -> EdgeRef:
        return replace(self, start_mm=move.point(self.start_mm), mid_mm=move.point(self.mid_mm), end_mm=move.point(self.end_mm))

    @property
    def linked_faces(self) -> list[FaceRef]:
        return [f for f in self.faces if f is not None and f.is_linked]

    def to_dict(self) -> dict[str, Any]:
        data = {
            "faces": [f.to_dict() if f is not None else None for f in self.faces],
            "curve": self.curve,
            "start_mm": list(self.start_mm),
            "mid_mm": list(self.mid_mm),
            "end_mm": list(self.end_mm),
            "radius_mm": self.radius_mm,
            "outer": self.outer,
            "raised": self.raised,
        }
        return data if self.put is None else {**data, "put": self.put.to_dict()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EdgeRef:
        faces = [FaceRef.from_dict(f) if f else None for f in (data.get("faces") or [])][:2]
        while len(faces) < 2:
            faces.append(None)
        r = data.get("radius_mm")
        return cls(
            faces=(faces[0], faces[1]),
            curve=str(data.get("curve", "other")),
            start_mm=_t3(data["start_mm"]),
            mid_mm=_t3(data["mid_mm"]),
            end_mm=_t3(data["end_mm"]),
            radius_mm=float(r) if r is not None else None,
            outer=bool(data["outer"]) if data.get("outer") is not None else None,
            raised=bool(data["raised"]) if data.get("raised") is not None else None,
            put=Put.from_dict(data.get("put")),
        )


@dataclass(slots=True)
class EdgeResolution:
    """The outcome of ``resolve_edge_refs``: the edges found (each body edge once, in reference order), which
    references were found (indices into the reference list) and which are missing.

    ``sources``: parallel to ``edges``, the index (into the reference list) of the reference that gave each edge (a
    reference may give several edges, e.g. a rim split in pieces; an edge two references name is listed once, under
    the first).
    """

    edges: list[TopoDS_Edge] = field(default_factory=list)
    found: list[int] = field(default_factory=list)
    missing: list[int] = field(default_factory=list)
    sources: list[int] = field(default_factory=list)

    @property
    def all_found(self) -> bool:
        return not self.missing


def _t3(v: Sequence[float]) -> Vec3:
    return (float(v[0]), float(v[1]), float(v[2]))


def same_face(a: FaceRef | None, b: FaceRef | None) -> bool:
    """Do two references name the same face (same producer, role and entity; the fallback plane is ignored)?"""
    if a is None or b is None or not a.is_linked or not b.is_linked:
        return False
    return (a.feature_id, a.role, a.entity_id) == (b.feature_id, b.role, b.entity_id)


def _face_key(ref: FaceRef) -> tuple[str, str, str | None]:
    """The identity ``same_face`` compares."""
    return (ref.feature_id, ref.role, ref.entity_id)


# ----------------------------------------------------------------------------------------------------------------------
# Edge geometry and the topology of a shape (indexed edges / faces, edge <-> face adjacency)
# ----------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _EdgeGeom:
    kind: str
    points: np.ndarray  # (3, 3): start, middle, end
    radius: float | None = None
    center: np.ndarray | None = None  # circles
    axis: np.ndarray | None = None  # circles (unit)

    @property
    def closed(self) -> bool:
        return float(np.linalg.norm(self.points[0] - self.points[2])) <= EDGE_MATCH_TOL_MM


def _edge_geom(edge: TopoDS_Edge) -> _EdgeGeom:
    ad = BRepAdaptor_Curve(edge)
    u0, u1 = ad.FirstParameter(), ad.LastParameter()
    pts = np.array(
        [[p.X(), p.Y(), p.Z()] for p in (ad.Value(u0), ad.Value(0.5 * (u0 + u1)), ad.Value(u1))], dtype=np.float64
    )
    ctype = ad.GetType()
    if ctype == GeomAbs_Line:
        return _EdgeGeom("line", pts)
    if ctype == GeomAbs_Circle:
        circ = ad.Circle()
        c, d = circ.Location(), circ.Axis().Direction()
        return _EdgeGeom(
            "circle",
            pts,
            float(circ.Radius()),
            np.array([c.X(), c.Y(), c.Z()]),
            np.array([d.X(), d.Y(), d.Z()]),
        )
    return _EdgeGeom("other", pts)


def _list_shapes(shapes: Any) -> list[TopoDS_Shape]:
    """The shapes of a ``TopTools_ListOfShape`` (``First`` / ``Last`` for the usual one or two faces of an edge:
    iterating the list from Python is far slower)."""
    n = shapes.Extent()
    if n == 0:
        return []
    if n == 1:
        return [shapes.First()]
    if n == 2:
        return [shapes.First(), shapes.Last()]
    return list(shapes)


class _Topology:
    """Indexed edges / faces of a shape (``get_indexed_*`` order) with their adjacency, built once (hash lookups,
    no edge x face scans) and edge geometry computed on demand."""

    def __init__(self, shape: TopoDS_Shape) -> None:
        self.shape = shape
        self.emap = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(shape, TopAbs_EDGE, self.emap)
        fmap = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
        self.face_count = fmap.Extent()
        self.faces: list[TopoDS_Face] = [TopoDS.Face_s(fmap.FindKey(i)) for i in range(1, self.face_count + 1)]
        ef_map = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ef_map)
        self.edges: list[TopoDS_Edge] = []
        self.adjacent: list[list[int]] = []
        self.usable: list[bool] = []
        self.face_edges: dict[int, list[int]] = {}
        for i in range(1, self.emap.Extent() + 1):
            edge = TopoDS.Edge_s(self.emap.FindKey(i))
            ei = i - 1
            idx: list[int] = []
            closed_on_face = False
            if ef_map.Contains(edge):
                for f in _list_shapes(ef_map.FindFromKey(edge)):
                    fi = fmap.FindIndex(f) - 1
                    if fi >= 0 and fi not in idx:
                        idx.append(fi)
                        if BRep_Tool.IsClosed_s(edge, TopoDS.Face_s(f)):
                            closed_on_face = True
            self.edges.append(edge)
            self.adjacent.append(idx)
            self.usable.append(len(idx) == 2 and not closed_on_face and not BRep_Tool.Degenerated_s(edge))
            for fi in idx:
                self.face_edges.setdefault(fi, []).append(ei)
        self._geom: dict[int, _EdgeGeom] = {}

    def geom(self, ei: int) -> _EdgeGeom:
        g = self._geom.get(ei)
        if g is None:
            g = self._geom[ei] = _edge_geom(self.edges[ei])
        return g

    def index_of(self, edge: TopoDS_Edge) -> int:
        return self.emap.FindIndex(edge) - 1


# ----------------------------------------------------------------------------------------------------------------------
# Public helpers used when picking
# ----------------------------------------------------------------------------------------------------------------------


def edge_ref_from_pick(shape: TopoDS_Shape, edge_index: int, face_refs: Mapping[int, FaceRef], put: Put | None = None) -> EdgeRef:
    """The reference of edge ``edge_index`` of ``shape`` (``get_indexed_edges`` order, as the viewport picks it).

    ``face_refs``: face index -> linked reference of the same shape (``BuildResult.face_refs``). Raises
    ``IndexError`` for an index out of range and ``FeatureError`` (a ``ValueError``, plain words) for an edge a
    fillet / chamfer cannot use (not in ``pickable_edge_indices``: a seam or a degenerated edge). ``put``: of what it
    belongs to (``moved_parts.put_at``), for an edge without a linked face.
    """
    topo = _Topology(shape)
    if not 0 <= edge_index < len(topo.edges):
        raise IndexError(f"Edge index {edge_index} out of range (shape has {len(topo.edges)} edges)")
    if not topo.usable[edge_index]:
        raise FeatureError(
            "That edge cannot be rounded or chamfered (the seam of a curved face, or a point): pick another edge"
        )
    g = topo.geom(edge_index)
    refs: list[FaceRef | None] = [face_refs.get(fi) for fi in topo.adjacent[edge_index]][:2]
    outer = raised = None
    if g.kind == "circle" and g.closed:
        flat = [fi for fi in topo.adjacent[edge_index] if face_refs.get(fi) is not None]
        if len(flat) == 1:
            outer = not _material_outside(topo.faces[flat[0]], g)
            raised = _is_raised(topo, g) if not outer else None
    while len(refs) < 2:
        refs.append(None)
    refs.sort(key=lambda r: 0 if r is not None and r.is_linked else 1)
    return EdgeRef(
        faces=(refs[0], refs[1]),
        curve=g.kind,
        start_mm=_t3(g.points[0]),
        mid_mm=_t3(g.points[1]),
        end_mm=_t3(g.points[2]),
        radius_mm=g.radius,
        outer=outer,
        raised=raised,
        put=refs[0].put if refs[0] is not None and refs[0].is_linked else put,
    )


def edge_faces(shape: TopoDS_Shape, edge_index: int) -> list[int]:
    """The faces beside edge ``edge_index``."""
    return _Topology(shape).adjacent[edge_index]


def face_edge_indices(shape: TopoDS_Shape, face_index: int) -> list[int]:
    """Indices (``get_indexed_edges`` order) of the edges bounding face ``face_index``, seam edges excluded."""
    topo = _Topology(shape)
    if not 0 <= face_index < topo.face_count:
        raise IndexError(f"Face index {face_index} out of range (shape has {topo.face_count} faces)")
    return sorted(ei for ei in topo.face_edges.get(face_index, []) if topo.usable[ei])


def pickable_edge_indices(shape: TopoDS_Shape) -> list[int]:
    """Indices (``get_indexed_edges`` order) of the edges a fillet / chamfer can use: every edge but seams (an edge
    bounding a single face, e.g. the seam line of a cylinder) and degenerated edges. A reference to any other edge
    is never found again."""
    topo = _Topology(shape)
    return [ei for ei in range(len(topo.edges)) if topo.usable[ei]]


def edge_index_of(shape: TopoDS_Shape, edge: TopoDS_Edge) -> int:
    """Index of ``edge`` in ``get_indexed_edges(shape)``, -1 if it is not an edge of ``shape``."""
    emap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, emap)
    return emap.FindIndex(edge) - 1


# ----------------------------------------------------------------------------------------------------------------------
# Resolution
# ----------------------------------------------------------------------------------------------------------------------


def _matches(g: _EdgeGeom, ref: EdgeRef, want: np.ndarray, tol: float = EDGE_MATCH_TOL_MM) -> bool:
    """Does body edge geometry ``g`` match the reference's curve kind / radius and the points ``want`` (3, 3)?"""
    if g.kind != ref.curve:
        return False
    if g.kind == "circle":
        if ref.radius_mm is not None and g.radius is not None and abs(g.radius - ref.radius_mm) > tol:
            return False
        want_closed = float(np.linalg.norm(want[0] - want[2])) <= tol
        if g.closed and want_closed and g.center is not None and g.axis is not None:
            # a full circle: same centre (start and middle points are opposite), both points on the circle's plane
            center = 0.5 * (want[0] + want[1])
            if float(np.linalg.norm(center - g.center)) > tol:
                return False
            return bool(np.max(np.abs((want[:2] - g.center[None, :]) @ g.axis)) <= tol)
    got = g.points
    return bool(
        np.max(np.linalg.norm(got - want, axis=1)) <= tol or np.max(np.linalg.norm(got[::-1] - want, axis=1)) <= tol
    )


def _move_points(points: np.ndarray, before: SketchPlane, after: SketchPlane) -> np.ndarray:
    """World ``points`` expressed in plane ``before`` (in-plane u, v and the offset along its normal), mapped to the
    same local position in plane ``after``."""
    uv = before.to_local(points)
    w = (points - np.asarray(before.origin_mm)[None, :]) @ np.asarray(before.normal)
    return after.to_world(uv) + w[:, None] * np.asarray(after.normal)[None, :]


def _mappings(
    face: FaceRef, points: np.ndarray, matchers: Mapping[str, Sequence[FaceMatcher]]
) -> list[np.ndarray] | None:
    """The pick-time ``points`` moved with linked ``face``: one array per way the face may have carried them (no
    duplicates), or None when the face's matcher is not known.

    The first way is ``FaceMatcher.resolve`` (the pick-time plane moved rigidly to where the face is now: right for
    the content of a sketch on that face, e.g. a hole). When the face turned over it is not the only candidate:

    - a cap that now faces the other way (e.g. the extrude went Normal -> Reverse): ``resolve`` turns it half a
      turn about the sketch X axis (a face-linked sketch is mirrored), while the extrude's own outline and edges made
      from it (earlier fillets / chamfers) only moved along the sketch normal: the straight projection onto the new
      cap plane is the second way (the same as the first when the cap did not turn over);
    - a revolve start / end face: ``resolve`` turns it about the axis until it faces the way the face faces now; when
      the revolve changed direction its content turned half a turn further: the second way.

    The callers treat two ways finding two different edges as ambiguous: the reference is reported missing rather
    than a guess made.
    """
    m = find_matcher(matchers.get(face.feature_id, []), face.role, face.entity_id)
    if m is None:
        return None
    move = m.since(face)
    before, points = move.plane(face.fallback_plane), move.points(points)
    try:
        now = m.resolve(before)
    except Exception:  # a degenerate plane: no move, the caller falls back to the next rule
        return None
    out = [_move_points(points, before, now)]
    want = m.face_sign * np.asarray(m.descriptor.plane.normal, dtype=np.float64)
    if m.kind == "cap":
        sn = np.asarray(m.sketch_plane.normal, dtype=np.float64)
        origin = np.asarray(m.descriptor.plane.origin_mm, dtype=np.float64)
        out.append(points - np.outer((points - origin[None, :]) @ sn, sn))
    elif m.kind == "revolve" and m.axis_origin is not None and m.axis_dir is not None:
        axis = np.asarray(m.axis_dir, dtype=np.float64)
        ang = _signed_angle(np.asarray(before.normal, dtype=np.float64), -want, axis)
        if ang is not None:
            out.append(_rotate(points, np.asarray(m.axis_origin, dtype=np.float64), axis, ang))
    unique: list[np.ndarray] = []
    for arr in out:
        if not any(np.allclose(arr, u, atol=1e-9, rtol=0.0) for u in unique):
            unique.append(arr)
    return unique


def _matcher_kind(face: FaceRef, matchers: Mapping[str, Sequence[FaceMatcher]]) -> str | None:
    m = find_matcher(matchers.get(face.feature_id, []), face.role, face.entity_id)
    return m.kind if m is not None else None


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    den = float(ab @ ab)
    t = 0.0 if den <= 1e-18 else min(1.0, max(0.0, float((p - a) @ ab) / den))
    return float(np.linalg.norm(p - (a + t * ab)))


def _select_shared(topo: _Topology, ref: EdgeRef, cands: list[int], moved: np.ndarray) -> list[int]:
    """Rule 1 tie-break among several shared edges for one way of moving the pick-time points."""
    exact = [ei for ei in cands if _matches(topo.geom(ei), ref, moved)]
    if exact:
        return exact[:1]
    if ref.curve == "line":
        on_segment = [
            ei
            for ei in cands
            if _point_segment_distance(topo.geom(ei).points[1], moved[0], moved[2]) <= EDGE_MATCH_TOL_MM
        ]
        if on_segment:
            return on_segment
    return [min(cands, key=lambda ei: float(np.linalg.norm(topo.geom(ei).points[1] - moved[1])))]


def _beside(a: np.ndarray, b: np.ndarray) -> bool:
    """Two straight pieces (start, middle, end) of one line that have no part in common."""
    way = a[2] - a[0]
    size = float(np.linalg.norm(way))
    if size <= 1e-12 or max(_line_distance(p, a[0], way / size) for p in (b[0], b[2])) > EDGE_MATCH_TOL_MM:
        return False
    s, t = sorted(float((p - a[0]) @ way) / size for p in (b[0], b[2]))
    return min(t, size) - max(s, 0.0) <= EDGE_MATCH_TOL_MM


def _line_distance(p: np.ndarray, origin: np.ndarray, way: np.ndarray) -> float:
    d = p - origin
    return float(np.linalg.norm(d - (d @ way) * way))


def _rule_shared(
    topo: _Topology,
    ref: EdgeRef,
    want: np.ndarray,
    groups: Mapping[tuple[str, str, str | None], list[int]],
    matchers: Mapping[str, Sequence[FaceMatcher]],
) -> tuple[list[int], bool]:
    """Rule 1: (the edge(s) both linked faces share, ambiguous?); see the module docstring for several shared
    edges."""
    linked = ref.linked_faces
    if len(linked) != 2:
        return [], False
    fa = groups.get(_face_key(linked[0]), [])
    fb = set(groups.get(_face_key(linked[1]), []))
    if not fa or not fb:
        return [], False
    cands: list[int] = []
    for fi in fa:
        for ei in topo.face_edges.get(fi, []):
            if ei in cands or not topo.usable[ei] or topo.geom(ei).kind != ref.curve:
                continue
            if any(other in fb for other in topo.adjacent[ei] if other != fi):
                cands.append(ei)
    cands.sort()
    if not cands:
        return [], False
    # A side face moves rigidly (never mirrored): prefer it to carry the pick-time points.
    ordered = sorted(linked, key=lambda f: 0 if _matcher_kind(f, matchers) == "side" else 1)
    maps: list[np.ndarray] = [want]
    for face in ordered:
        got = _mappings(face, want, matchers)
        if got:
            maps = got
            break
    if len(cands) == 1:
        # The only piece left may be another one: the picked piece is gone (a slot was made wider)
        along_the_sketch = any(_matcher_kind(f, matchers) == "cap" for f in linked)  # upright edges may turn round
        if ref.curve == "line" and along_the_sketch and maps[0] is not want and all(_beside(topo.geom(cands[0]).points, m) for m in maps):
            return [], False
        return cands, False
    picks = {tuple(_select_shared(topo, ref, cands, moved)) for moved in maps}
    if len(picks) > 1:
        return [], True
    return list(next(iter(picks))), False


def _circle_center(points: np.ndarray, closed: bool) -> np.ndarray | None:
    """Centre of the circle through an edge's start / middle / end points (a full circle: start and middle are
    opposite), None when the points are collinear."""
    if closed:
        return 0.5 * (points[0] + points[1])
    a, b, c = points
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = float(n @ n)
    if nn <= 1e-18:
        return None
    return a + (np.cross(n, ab) * float(ac @ ac) + np.cross(ac, n) * float(ab @ ab)) / (2.0 * nn)


def _rule_one_face(
    topo: _Topology,
    ref: EdgeRef,
    want: np.ndarray,
    groups: Mapping[tuple[str, str, str | None], list[int]],
    matchers: Mapping[str, Sequence[FaceMatcher]],
) -> tuple[list[int], bool]:
    """Rule 2: (an edge of a linked face at the pick-time position moved with that face, ambiguous?).

    First an exact match (curve kind, radius, points) on any linked face; then, for a HOLE-LIKE circle / arc rim
    only, the circle of the same face (full circle or arc like the pick-time one) whose centre is the pick-time
    centre moved with the face and whose axis is the face's normal, whatever its radius (a hole rim after the
    hole's size or type changed: with a counterbore that is the counterbore's rim, the circle on that face).
    Hole-like: the moved centre is off the face's material now, and among the circles of that face around it, the
    one nearest in radius to the pick-time circle has the face's material just outside it (a hole rim; on a
    ring-shaped face, a picked outer rim whose radius changed stays nearest to the outer rim, so it is not handed
    to the inner one). Anything else (no candidate, a tie, or moves that disagree) is missing, never a guess: e.g.
    a suppressed hole (its centre is on material again) does not hand its fillet to a concentric outer rim.
    """
    candidates: list[tuple[FaceRef, list[int], list[np.ndarray]]] = []
    for face in ref.linked_faces:
        faces = groups.get(_face_key(face), [])
        if not faces:
            continue
        maps = _mappings(face, want, matchers)
        if not maps:
            continue
        candidates.append((face, faces, maps))
        hits: set[int] = set()
        for moved in maps:
            for fi in faces:
                for ei in topo.face_edges.get(fi, []):
                    if topo.usable[ei] and _matches(topo.geom(ei), ref, moved):
                        hits.add(ei)
        if len(hits) > 1:
            return [], True
        if hits:
            return [hits.pop()], False
    if ref.curve != "circle":
        return [], False
    closed = float(np.linalg.norm(want[0] - want[2])) <= EDGE_MATCH_TOL_MM
    center = _circle_center(want, closed)
    if center is None:
        return [], False
    r_pick = ref.radius_mm if ref.radius_mm is not None else float(np.linalg.norm(want[0] - center))
    for face, faces, _maps in candidates:
        moved_centers = _mappings(face, center[None, :], matchers) or []
        m = find_matcher(matchers.get(face.feature_id, []), face.role, face.entity_id)
        normal = np.asarray(m.descriptor.plane.normal, dtype=np.float64) if m is not None else None
        hits = set()
        for moved in moved_centers:
            if ref.outer:
                hits.update(_outline_rim(topo, faces, moved[0], m))
                continue
            if any(_on_material(topo.faces[fi], moved[0]) for fi in faces):
                return [], True  # not a hole any more (e.g. the hole was suppressed): never another rim
            # every concentric circle on the face: (radius gap to the pick-time circle, edge, hole rim?)
            rings: list[tuple[float, int, bool]] = []
            for fi in faces:
                for ei in topo.face_edges.get(fi, []):
                    if not topo.usable[ei] or any(ei == r[1] for r in rings):
                        continue
                    g = topo.geom(ei)
                    if g.kind != "circle" or g.center is None or g.axis is None or g.closed != closed:
                        continue
                    if float(np.linalg.norm(g.center - moved[0])) > EDGE_MATCH_TOL_MM:
                        continue
                    if normal is not None and abs(float(g.axis @ normal)) < 1.0 - 1e-6:
                        continue
                    assert g.radius is not None
                    # hole rim: material just outside it (not e.g. the outer rim of a boss / ring)
                    rings.append((abs(g.radius - r_pick), ei, _material_outside(topo.faces[fi], g)))
            if ref.outer is False:
                # known to have the face around it: the outside of the face is never meant, however near in size
                rings = [r for r in rings if r[2] and (ref.raised is None or _is_raised(topo, topo.geom(r[1])) == ref.raised)]
            rings.sort()
            if not rings or not rings[0][2]:
                continue
            if len(rings) > 1 and rings[1][0] - rings[0][0] <= EDGE_MATCH_TOL_MM:
                return [], True  # two circles as near in size: never a guess
            hits.add(rings[0][1])
        if len(hits) > 1:
            return [], True
        if hits:
            return [hits.pop()], False
    return [], False


def _is_raised(topo: _Topology, g: _EdgeGeom) -> bool:
    """Does the body go on inside circle ``g``, up from the flat face around it (a boss), or is it the edge of a hole?"""
    assert g.center is not None and g.radius is not None and g.axis is not None
    d = g.points[1] - g.center
    way = d / max(float(np.linalg.norm(d)), 1e-12)
    step = max(1e-3, 1e-3 * g.radius)
    solid = BRepClass3d_SolidClassifier(topo.shape)

    def inside(across: float, up: float) -> bool:
        q = g.center + (g.radius + across) * way + up * g.axis
        solid.Perform(gp_Pnt(float(q[0]), float(q[1]), float(q[2])), 1e-7)
        return solid.State() == TopAbs_IN

    for up in (step, -step):
        if not inside(step, up):  # the open side of the face around the circle
            return inside(-step, up)
    return False


def _outline_rim(topo: _Topology, faces: list[int], center: np.ndarray, m: FaceMatcher | None) -> set[int]:
    """The edge that the outline of a cap makes, if that outline is nothing but one full circle around ``center``: its
    radius is known from the sketch, so no edge has to be guessed. Empty for any other outline."""
    if m is None or len(m.profile) != 1:
        return set()
    outline = _Topology(m.profile[0])
    circles = [outline.geom(ei) for ei in range(len(outline.edges))]
    if len(circles) != 1 or circles[0].kind != "circle" or not circles[0].closed:
        return set()
    found = set()
    for fi in faces:
        for ei in topo.face_edges.get(fi, []):
            g = topo.geom(ei)
            if topo.usable[ei] and g.kind == "circle" and g.closed and g.center is not None:
                same_size = abs(float(g.radius or 0.0) - float(circles[0].radius or 0.0)) <= EDGE_MATCH_TOL_MM
                if same_size and float(np.linalg.norm(g.center - center)) <= EDGE_MATCH_TOL_MM:
                    found.add(ei)
    return found


def _on_material(face: TopoDS_Face, point: np.ndarray) -> bool:
    """Is ``point`` (on the face's plane) inside the face or on its boundary?"""
    pnt = gp_Pnt(float(point[0]), float(point[1]), float(point[2]))
    return BRepClass_FaceClassifier(face, pnt, EDGE_MATCH_TOL_MM).State() in (TopAbs_IN, TopAbs_ON)


def _material_outside(face: TopoDS_Face, g: _EdgeGeom) -> bool:
    """Does ``face`` have material just outside circle ``g`` (a hole rim), toward the circle's middle point?"""
    assert g.center is not None and g.radius is not None
    d = g.points[1] - g.center
    norm = float(np.linalg.norm(d))
    if norm <= 1e-12:
        return False
    q = g.center + d / norm * (g.radius + max(1e-3, 1e-3 * g.radius))
    pnt = gp_Pnt(float(q[0]), float(q[1]), float(q[2]))
    return BRepClass_FaceClassifier(face, pnt, 1e-7).State() == TopAbs_IN


def _rule_geometry(
    topo: _Topology, ref: EdgeRef, want: np.ndarray, face_keys: Mapping[int, tuple[str, str, str | None]]
) -> list[int]:
    """Rule 3: an edge at the pick-time place (same curve kind / radius). An edge touching an identified face the
    reference does not name (``face_keys``: face index -> identity) is a different edge that moved there."""
    allowed = {_face_key(f) for f in ref.linked_faces}
    for ei in range(len(topo.edges)):
        if not topo.usable[ei]:
            continue
        if any(fi in face_keys and face_keys[fi] not in allowed for fi in topo.adjacent[ei]):
            continue
        if _matches(topo.geom(ei), ref, want):
            return [ei]
    return []


def resolve_edge_refs(
    shape: TopoDS_Shape,
    refs: Sequence[EdgeRef],
    face_refs: Mapping[int, FaceRef],
    matchers: Mapping[str, Sequence[FaceMatcher]],
    places: Places | None = None,
) -> EdgeResolution:
    """Find each reference's edge(s) on ``shape`` (see the module docstring for the rules).

    ``face_refs``: face index -> linked reference on ``shape`` (``identify_faces``); ``matchers``: feature id -> the
    face matchers of that feature as built for ``shape`` (to move pick-time positions with a linked face). A
    reference whose edge is ambiguous (two candidate edges, see ``_mappings``) is reported missing. ``places``: what was moved.
    """
    res = EdgeResolution()
    if not refs:
        return res
    topo = _Topology(shape)
    groups: dict[tuple[str, str, str | None], list[int]] = {}
    face_keys: dict[int, tuple[str, str, str | None]] = {}
    for fi in sorted(face_refs):
        fr = face_refs[fi]
        if fr is not None and fr.is_linked and 0 <= fi < topo.face_count:
            groups.setdefault(_face_key(fr), []).append(fi)
            face_keys[fi] = _face_key(fr)
    used: set[int] = set()
    for ri, ref in enumerate(refs):
        want = np.array([ref.start_mm, ref.mid_mm, ref.end_mm], dtype=np.float64)
        hits, ambiguous = _rule_shared(topo, ref, want, groups, matchers)
        if not hits and not ambiguous:
            hits, ambiguous = _rule_one_face(topo, ref, want, groups, matchers)
        if not hits and not ambiguous:
            here = carry(ref, places or {})
            now = np.array([here.start_mm, here.mid_mm, here.end_mm], dtype=np.float64)
            hits = _rule_geometry(topo, ref, now, face_keys)
        if not hits:
            res.missing.append(ri)
            continue
        res.found.append(ri)
        for ei in hits:
            if ei not in used:
                used.add(ei)
                res.edges.append(topo.edges[ei])
                res.sources.append(ri)
    return res


# ----------------------------------------------------------------------------------------------------------------------
# Edges in words
# ----------------------------------------------------------------------------------------------------------------------

#: Face role -> words in an edge label
_ROLE_WORDS: dict[str, str] = {
    "end_cap": "end cap",
    "start_cap": "start cap",
    "side": "side",
    "revolve_start": "start face",
    "revolve_end": "end face",
    "fixed": "face",
}


def _mm(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


def _face_words(face: FaceRef) -> str:
    from cad_core.sketch.commands import pretty_id  # local: keep this module light to import

    words = _ROLE_WORDS.get(face.role, face.role.replace("_", " "))
    if face.entity_id:
        words = f"{words} ({pretty_id(face.entity_id)})"
    return words


def _edge_words(ref: EdgeRef) -> str:
    """The edge by its geometry only, e.g. "Circle edge, R 2.5 mm" / "Line edge, 40 mm long"."""
    p0, p1 = np.asarray(ref.start_mm), np.asarray(ref.end_mm)
    if ref.curve == "circle":
        closed = float(np.linalg.norm(p0 - p1)) <= EDGE_MATCH_TOL_MM
        word = "Circle" if closed else "Arc"
        return f"{word} edge, R {_mm(ref.radius_mm)} mm" if ref.radius_mm is not None else f"{word} edge"
    if ref.curve == "line":
        return f"Line edge, {_mm(float(np.linalg.norm(p1 - p0)))} mm long"
    return "Curved edge"


def describe_edge_ref(ref: EdgeRef, feature_names: Mapping[str, str]) -> str:
    """The edge in words for the panel's edge list, e.g. "Extrude 1 end cap / side (Line 3)" or "Circle edge".

    ``feature_names``: feature id -> name. Two linked faces: "Extrude 1 end cap / side (Line 3)" (the feature named
    once when both faces come from it, else "Extrude 1 end cap / Extrude 2 side (Line 1)"); one linked face: "Extrude
    1 end cap / curved face" ("other face" for a straight edge); none: "Circle edge, R 2.5 mm", "Arc edge, R 1 mm",
    "Line edge, 40 mm long" or "Curved edge".
    """
    linked = ref.linked_faces

    def name(face: FaceRef) -> str:
        return feature_names.get(face.feature_id, face.feature_id) or "Face"

    if len(linked) >= 2:
        a, b = linked[0], linked[1]
        if a.feature_id == b.feature_id:
            return f"{name(a)} {_face_words(a)} / {_face_words(b)}"
        return f"{name(a)} {_face_words(a)} / {name(b)} {_face_words(b)}"
    if len(linked) == 1:
        other = "other face" if ref.curve == "line" else "curved face"
        return f"{name(linked[0])} {_face_words(linked[0])} / {other}"
    return _edge_words(ref)

