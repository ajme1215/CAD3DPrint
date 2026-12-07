"""Persistent edge references (Phase 3B run 2): a picked edge named by the faces that meet at it, not by its index.

An ``EdgeRef`` is made when the user picks an edge (``edge_ref_from_pick``) and is found again on the body at every
rebuild (``resolve_edge_refs``), so a fillet / chamfer keeps its edges when earlier features change. Lookup order:

1. Both faces meeting at the edge have a linked ``FaceRef`` (their producing feature + role, see
   ``cad_core/modeling/references.py``) and both are identified on the body: the edge(s) the two faces share.
2. One face is linked: the edges of that face with the same curve kind whose position *on the face* (the pick-time
   points in the face's pick-time plane, moved with the face by its ``FaceMatcher.resolve``) matches.
3. No face is linked: the edge with the same curve kind / radius at the same place (pick-time world points).
4. Not found: the reference is reported missing (the feature skips it with a warning; if none is found the feature
   fails with a plain message).

Faces are compared by (feature id, role, entity id) only (``same_face``); a ``FaceRef``'s ``fallback_plane`` is
where the face was when the edge was picked.

Details of the rules:

- A "face" of a reference may be several faces of the body (e.g. an end cap split in two by a slot): every body face
  identified with the same (feature id, role, entity id) counts.
- Rule 1 only keeps shared edges of the reference's curve kind. When the two faces share several such edges (a cut
  split the rim), the pick-time points are moved with the first linked face whose matcher is known (as in rule 2)
  and: an edge matching them exactly wins; else, for a straight edge, every shared piece lying on the moved
  pick-time segment (the rim that was picked, now in pieces); else the shared edge nearest to the moved pick-time
  midpoint. When the faces share no edge of that kind, rule 2 is tried.
- Rule 2 tries each linked face identified on the body in turn (a missing ``FaceMatcher`` skips it); the edge must
  have the same curve kind, radius (circles, within ``EDGE_MATCH_TOL_MM``) and points (within ``EDGE_MATCH_TOL_MM``,
  either orientation) as the moved pick-time edge.
- Rule 3 for a reference with no linked face skips edges touching an identified face: such an edge is not the
  picked one (e.g. the base circle of a boss that moved to where a chamfer's edge was).
- Points are compared at the start / middle / end parameter of the edge; a full circle is compared by its centre,
  radius and plane instead (its start point depends on how the kernel parameterised it).
- Seam edges (an edge bounding a single face, e.g. the seam line of a cylinder) and degenerated edges are never
  returned; each body edge is returned at most once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape

from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import FaceMatcher, FaceRef, find_matcher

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
    middle / last parameter. ``radius_mm``: for a circle / arc.
    """

    faces: tuple[FaceRef | None, FaceRef | None]
    curve: str
    start_mm: Vec3
    mid_mm: Vec3
    end_mm: Vec3
    radius_mm: float | None = None

    def __post_init__(self) -> None:
        if self.curve not in EDGE_CURVES:
            raise ValueError(f"Unknown edge curve {self.curve!r} (expected one of {EDGE_CURVES})")

    @property
    def linked_faces(self) -> list[FaceRef]:
        return [f for f in self.faces if f is not None and f.is_linked]

    def to_dict(self) -> dict[str, Any]:
        return {
            "faces": [f.to_dict() if f is not None else None for f in self.faces],
            "curve": self.curve,
            "start_mm": list(self.start_mm),
            "mid_mm": list(self.mid_mm),
            "end_mm": list(self.end_mm),
            "radius_mm": self.radius_mm,
        }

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


def _edge_points(edge: TopoDS_Edge) -> tuple[str, Vec3, Vec3, Vec3, float | None]:
    g = _edge_geom(edge)
    return g.kind, _t3(g.points[0]), _t3(g.points[1]), _t3(g.points[2]), g.radius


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
        self.emap = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(shape, TopAbs_EDGE, self.emap)
        fmap = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
        self.face_count = fmap.Extent()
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
            self.usable.append(len(idx) >= 2 and not closed_on_face and not BRep_Tool.Degenerated_s(edge))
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


def _edge_face_indices(shape: TopoDS_Shape) -> tuple[list[TopoDS_Edge], dict[int, list[int]]]:
    """(indexed edges, edge index -> indices of the faces containing it), in ``get_indexed_*`` order."""
    topo = _Topology(shape)
    return topo.edges, dict(enumerate(topo.adjacent))


# ----------------------------------------------------------------------------------------------------------------------
# Public helpers used when picking
# ----------------------------------------------------------------------------------------------------------------------


def edge_ref_from_pick(shape: TopoDS_Shape, edge_index: int, face_refs: Mapping[int, FaceRef]) -> EdgeRef:
    """The reference of edge ``edge_index`` of ``shape`` (``get_indexed_edges`` order, as the viewport picks it).

    ``face_refs``: face index -> linked reference of the same shape (``BuildResult.face_refs``). Raises
    ``IndexError`` for an index out of range.
    """
    topo = _Topology(shape)
    if not 0 <= edge_index < len(topo.edges):
        raise IndexError(f"Edge index {edge_index} out of range (shape has {len(topo.edges)} edges)")
    g = topo.geom(edge_index)
    refs: list[FaceRef | None] = [face_refs.get(fi) for fi in topo.adjacent[edge_index]][:2]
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
    )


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


def _moved_with(
    face: FaceRef, points: np.ndarray, matchers: Mapping[str, Sequence[FaceMatcher]]
) -> np.ndarray | None:
    """The pick-time ``points`` moved with linked ``face`` (its matcher resolves the pick-time plane to where the
    face is now), or None when the face's matcher is not known."""
    m = find_matcher(matchers.get(face.feature_id, []), face.role, face.entity_id)
    if m is None:
        return None
    try:
        now = m.resolve(face.fallback_plane)
    except Exception:  # a degenerate plane: no move, the caller falls back to the next rule
        return None
    return _move_points(points, face.fallback_plane, now)


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    den = float(ab @ ab)
    t = 0.0 if den <= 1e-18 else min(1.0, max(0.0, float((p - a) @ ab) / den))
    return float(np.linalg.norm(p - (a + t * ab)))


def _rule_shared(
    topo: _Topology,
    ref: EdgeRef,
    want: np.ndarray,
    groups: Mapping[tuple[str, str, str | None], list[int]],
    matchers: Mapping[str, Sequence[FaceMatcher]],
) -> list[int]:
    """Rule 1: the edge(s) both linked faces share (see the module docstring for several shared edges)."""
    linked = ref.linked_faces
    if len(linked) != 2:
        return []
    fa = groups.get(_face_key(linked[0]), [])
    fb = set(groups.get(_face_key(linked[1]), []))
    if not fa or not fb:
        return []
    cands: list[int] = []
    for fi in fa:
        for ei in topo.face_edges.get(fi, []):
            if ei in cands or not topo.usable[ei] or topo.geom(ei).kind != ref.curve:
                continue
            if any(other in fb for other in topo.adjacent[ei] if other != fi):
                cands.append(ei)
    cands.sort()
    if len(cands) <= 1:
        return cands
    moved = None
    for face in linked:
        moved = _moved_with(face, want, matchers)
        if moved is not None:
            break
    if moved is None:
        moved = want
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


def _rule_one_face(
    topo: _Topology,
    ref: EdgeRef,
    want: np.ndarray,
    groups: Mapping[tuple[str, str, str | None], list[int]],
    matchers: Mapping[str, Sequence[FaceMatcher]],
) -> list[int]:
    """Rule 2: an edge of a linked face at the pick-time position moved with that face."""
    for face in ref.linked_faces:
        faces = groups.get(_face_key(face), [])
        if not faces:
            continue
        moved = _moved_with(face, want, matchers)
        if moved is None:
            continue
        for fi in faces:
            for ei in topo.face_edges.get(fi, []):
                if topo.usable[ei] and _matches(topo.geom(ei), ref, moved):
                    return [ei]
    return []


def _rule_geometry(topo: _Topology, ref: EdgeRef, want: np.ndarray, identified: set[int]) -> list[int]:
    """Rule 3: an edge at the pick-time place (same curve kind / radius). For a reference with no linked face, an
    edge touching an identified face (``identified``) is a different edge that moved there, not the picked one."""
    strict = not ref.linked_faces
    for ei in range(len(topo.edges)):
        if not topo.usable[ei] or (strict and any(fi in identified for fi in topo.adjacent[ei])):
            continue
        if _matches(topo.geom(ei), ref, want):
            return [ei]
    return []


def resolve_edge_refs(
    shape: TopoDS_Shape,
    refs: Sequence[EdgeRef],
    face_refs: Mapping[int, FaceRef],
    matchers: Mapping[str, Sequence[FaceMatcher]],
) -> EdgeResolution:
    """Find each reference's edge(s) on ``shape`` (see the module docstring for the rules).

    ``face_refs``: face index -> linked reference on ``shape`` (``identify_faces``); ``matchers``: feature id -> the
    face matchers of that feature as built for ``shape`` (to move pick-time positions with a linked face).
    """
    res = EdgeResolution()
    if not refs:
        return res
    topo = _Topology(shape)
    groups: dict[tuple[str, str, str | None], list[int]] = {}
    for fi in sorted(face_refs):
        fr = face_refs[fi]
        if fr is not None and fr.is_linked and 0 <= fi < topo.face_count:
            groups.setdefault(_face_key(fr), []).append(fi)
    identified = {fi for faces in groups.values() for fi in faces}
    used: set[int] = set()
    for ri, ref in enumerate(refs):
        want = np.array([ref.start_mm, ref.mid_mm, ref.end_mm], dtype=np.float64)
        hits = _rule_shared(topo, ref, want, groups, matchers)
        if not hits:
            hits = _rule_one_face(topo, ref, want, groups, matchers)
        if not hits:
            hits = _rule_geometry(topo, ref, want, identified)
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

