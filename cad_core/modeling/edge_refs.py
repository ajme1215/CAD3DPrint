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

Step 0 (interface skeleton): ``EdgeRef`` and its JSON shape are final. ``edge_ref_from_pick``,
``face_edge_indices``, ``edge_index_of`` and ``same_face`` work; ``resolve_edge_refs`` only implements rule 3 and
``describe_edge_ref`` is minimal (slice S2 implements the full behaviour).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS_Edge, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

from cad_core.modeling.references import FaceMatcher, FaceRef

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
    references were found (indices into the reference list) and which are missing."""

    edges: list[TopoDS_Edge] = field(default_factory=list)
    found: list[int] = field(default_factory=list)
    missing: list[int] = field(default_factory=list)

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


def _edge_points(edge: TopoDS_Edge) -> tuple[str, Vec3, Vec3, Vec3, float | None]:
    ad = BRepAdaptor_Curve(edge)
    u0, u1 = ad.FirstParameter(), ad.LastParameter()
    p0, pm, p1 = ad.Value(u0), ad.Value(0.5 * (u0 + u1)), ad.Value(u1)
    kind, radius = "other", None
    if ad.GetType() == GeomAbs_Line:
        kind = "line"
    elif ad.GetType() == GeomAbs_Circle:
        kind = "circle"
        radius = float(ad.Circle().Radius())
    return (
        kind,
        (p0.X(), p0.Y(), p0.Z()),
        (pm.X(), pm.Y(), pm.Z()),
        (p1.X(), p1.Y(), p1.Z()),
        radius,
    )


def _edge_face_indices(shape: TopoDS_Shape) -> tuple[list[TopoDS_Edge], dict[int, list[int]]]:
    """(indexed edges, edge index -> indices of the faces containing it), in ``get_indexed_*`` order."""
    from cad_core.modeling.operations import get_indexed_edges, get_indexed_faces  # local: operations imports features

    edges = get_indexed_edges(shape)
    faces = get_indexed_faces(shape)
    ef_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ef_map)
    out: dict[int, list[int]] = {}
    for ei, edge in enumerate(edges):
        idx: list[int] = []
        if ef_map.Contains(edge):
            for f in ef_map.FindFromKey(edge):
                for fi, face in enumerate(faces):
                    if fi not in idx and face.IsSame(f):
                        idx.append(fi)
                        break
        out[ei] = idx
    return edges, out


def edge_ref_from_pick(shape: TopoDS_Shape, edge_index: int, face_refs: Mapping[int, FaceRef]) -> EdgeRef:
    """The reference of edge ``edge_index`` of ``shape`` (``get_indexed_edges`` order, as the viewport picks it).

    ``face_refs``: face index -> linked reference of the same shape (``BuildResult.face_refs``). Raises
    ``IndexError`` for an index out of range.
    """
    edges, adjacent = _edge_face_indices(shape)
    if not 0 <= edge_index < len(edges):
        raise IndexError(f"Edge index {edge_index} out of range (shape has {len(edges)} edges)")
    kind, p0, pm, p1, radius = _edge_points(edges[edge_index])
    refs: list[FaceRef | None] = [face_refs.get(fi) for fi in adjacent.get(edge_index, [])][:2]
    while len(refs) < 2:
        refs.append(None)
    refs.sort(key=lambda r: 0 if r is not None and r.is_linked else 1)
    return EdgeRef(faces=(refs[0], refs[1]), curve=kind, start_mm=p0, mid_mm=pm, end_mm=p1, radius_mm=radius)


def face_edge_indices(shape: TopoDS_Shape, face_index: int) -> list[int]:
    """Indices (``get_indexed_edges`` order) of the edges bounding face ``face_index``, seam edges excluded."""
    from cad_core.modeling.operations import get_indexed_faces  # local: operations imports features

    faces = get_indexed_faces(shape)
    if not 0 <= face_index < len(faces):
        raise IndexError(f"Face index {face_index} out of range (shape has {len(faces)} faces)")
    edges, adjacent = _edge_face_indices(shape)
    return [ei for ei in range(len(edges)) if face_index in adjacent[ei] and len(adjacent[ei]) >= 2]


def edge_index_of(shape: TopoDS_Shape, edge: TopoDS_Edge) -> int:
    """Index of ``edge`` in ``get_indexed_edges(shape)``, -1 if it is not an edge of ``shape``."""
    from cad_core.modeling.operations import get_indexed_edges  # local: operations imports features

    for i, e in enumerate(get_indexed_edges(shape)):
        if e.IsSame(edge):
            return i
    return -1


def resolve_edge_refs(
    shape: TopoDS_Shape,
    refs: Sequence[EdgeRef],
    face_refs: Mapping[int, FaceRef],
    matchers: Mapping[str, Sequence[FaceMatcher]],
) -> EdgeResolution:
    """Find each reference's edge(s) on ``shape`` (see the module docstring for the rules).

    ``face_refs``: face index -> linked reference on ``shape`` (``identify_faces``); ``matchers``: feature id -> the
    face matchers of that feature as built for ``shape`` (to move pick-time positions with a linked face).

    Step 0: rule 3 only (same curve kind, points within ``EDGE_MATCH_TOL_MM``).
    """
    edges, _ = _edge_face_indices(shape)
    res = EdgeResolution()
    used: set[int] = set()
    for ri, ref in enumerate(refs):
        want = np.array([ref.start_mm, ref.mid_mm, ref.end_mm])
        hit = -1
        for ei, edge in enumerate(edges):
            kind, p0, pm, p1, _ = _edge_points(edge)
            if kind != ref.curve:
                continue
            got = np.array([p0, pm, p1])
            if (
                np.max(np.linalg.norm(got - want, axis=1)) <= EDGE_MATCH_TOL_MM
                or np.max(np.linalg.norm(got[::-1] - want, axis=1)) <= EDGE_MATCH_TOL_MM
            ):
                hit = ei
                break
        if hit < 0:
            res.missing.append(ri)
            continue
        res.found.append(ri)
        if hit not in used:
            used.add(hit)
            res.edges.append(edges[hit])
    return res


def describe_edge_ref(ref: EdgeRef, feature_names: Mapping[str, str]) -> str:
    """The edge in words for the panel's edge list, e.g. "Extrude 1 end cap / side (Line 3)" or "Circle edge".

    ``feature_names``: feature id -> name. Step 0: minimal.
    """
    linked = ref.linked_faces
    if linked:
        return " / ".join(f"{feature_names.get(f.feature_id, f.feature_id)} {f.role}" for f in linked)
    return f"{ref.curve.title()} edge"
