"""Phase 3B run 2 (slice S2): picked edges survive rebuilds (``EdgeRef`` / ``resolve_edge_refs``) and fillet / chamfer
failures are plain words. GUI-free, through ``PartDocument.rebuild``."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest
from OCP.BRepAdaptor import BRepAdaptor_Curve

from cad_core.modeling.document import PartDocument
from cad_core.modeling.edge_refs import (
    EdgeRef,
    describe_edge_ref,
    edge_index_of,
    edge_ref_from_pick,
    face_edge_indices,
    pickable_edge_indices,
    resolve_edge_refs,
)
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.features import (
    ChamferFeature,
    EdgeSelector,
    ExtrudeDirection,
    ExtrudeFeature,
    FilletFeature,
    HoleFeature,
    OperationType,
    SketchFeature,
)
from cad_core.modeling.operations import (
    apply_chamfer,
    apply_fillet,
    get_indexed_edges,
    get_indexed_faces,
    inspect_face,
)
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import FaceRef
from cad_core.sketch.solver import Sketch
from cad_core.units import Length

PLATE_VOLUME_PER_MM = 40.0 * 30.0
#: Volume a fillet of radius r removes per mm of a straight 90 deg edge
FILLET_AREA = 1.0 - math.pi / 4.0


# ----------------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------------


def plate_doc(distance: float = 5.0) -> PartDocument:
    """A 40 x 30 plate on XY (sketch lines line_5 .. line_8: y=0, x=40, y=30, x=0), extruded ``distance`` up."""
    sk = Sketch(id="sk_plate", name="Plate Sketch")
    sk.add_rectangle(0.0, 0.0, 40.0, 30.0)
    doc = PartDocument(name="Plate")
    doc.add_feature(SketchFeature("sk_plate", "Plate Sketch", SketchPlane.XY(), sk))
    doc.add_feature(
        ExtrudeFeature("ex_plate", "Plate", "sk_plate", Length.from_mm(distance), operation=OperationType.NEW_BODY)
    )
    return doc


def build(doc: PartDocument):
    res = doc.rebuild()
    assert res.success, [s.message for s in res.feature_statuses if not s.success]
    assert all(not s.warning for s in res.feature_statuses), [s.warning for s in res.feature_statuses]
    assert res.metrics is not None and res.metrics.is_valid
    return res


def status(res, fid: str):
    return next(s for s in res.feature_statuses if s.feature_id == fid)


def edge_geom(shape, i: int) -> tuple[str, np.ndarray, float | None]:
    ad = BRepAdaptor_Curve(get_indexed_edges(shape)[i])
    u0, u1 = ad.FirstParameter(), ad.LastParameter()
    pts = np.array([[p.X(), p.Y(), p.Z()] for p in (ad.Value(u0), ad.Value(0.5 * (u0 + u1)), ad.Value(u1))])
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line

    if ad.GetType() == GeomAbs_Line:
        return "line", pts, None
    if ad.GetType() == GeomAbs_Circle:
        return "circle", pts, float(ad.Circle().Radius())
    return "other", pts, None


def find_edge(shape, kind: str, *, mid=None, radius=None, z=None) -> int:
    """The one edge of ``kind`` whose midpoint is ``mid`` (line) or that is a circle of ``radius`` at height ``z``."""
    hits = []
    for i in range(len(get_indexed_edges(shape))):
        k, pts, r = edge_geom(shape, i)
        if k != kind:
            continue
        if mid is not None and np.linalg.norm(pts[1] - np.asarray(mid)) > 1e-6:
            continue
        if radius is not None and (r is None or abs(r - radius) > 1e-6):
            continue
        if z is not None and np.max(np.abs(pts[:, 2] - z)) > 1e-6:
            continue
        hits.append(i)
    assert len(hits) == 1, hits
    return hits[0]


def pick(doc: PartDocument, kind: str, **where) -> EdgeRef:
    """Pick an edge on the model as the viewport would (on the document's current build)."""
    res = doc.rebuild()
    assert res.shape is not None
    return edge_ref_from_pick(res.shape, find_edge(res.shape, kind, **where), res.face_refs)


def add_fillet(doc: PartDocument, fid: str, refs: list[EdgeRef], radius: float) -> FilletFeature:
    feat = FilletFeature(fid, f"Fillet {fid}", Length.from_mm(radius), EdgeSelector.PICKED, edge_refs=list(refs))
    doc.add_feature(feat)
    return feat


def add_chamfer(doc: PartDocument, fid: str, refs: list[EdgeRef], distance: float) -> ChamferFeature:
    feat = ChamferFeature(fid, f"Chamfer {fid}", Length.from_mm(distance), EdgeSelector.PICKED, edge_refs=list(refs))
    doc.add_feature(feat)
    return feat


def set_plate(doc: PartDocument, distance: float | None = None, direction: ExtrudeDirection | None = None) -> None:
    feat = doc.get_feature("ex_plate")
    if distance is not None:
        feat.distance = Length.from_mm(distance)
    if direction is not None:
        feat.direction = direction


def faces_of(shape, surface: str, radius: float | None = None):
    out = []
    for i in range(len(get_indexed_faces(shape))):
        info = inspect_face(shape, i)
        if info.surface_type == surface and (radius is None or abs((info.radius_mm or 0.0) - radius) < 1e-6):
            out.append(info)
    return out


def top_face_ref(doc: PartDocument) -> FaceRef:
    res = build(doc)
    for i in range(len(get_indexed_faces(res.shape))):
        info = inspect_face(res.shape, i)
        if info.surface_type == "Plane" and info.normal is not None and info.normal[2] > 0.999:
            ref = res.face_ref(i)
            assert ref is not None and (ref.feature_id, ref.role) == ("ex_plate", "end_cap")
            return ref
    raise AssertionError("no top face")


def add_circle_sketch(doc: PartDocument, sid: str, ref: FaceRef, center_world, radius: float) -> None:
    plane = ref.fallback_plane
    u, v = plane.to_local([center_world])[0]
    sk = Sketch(id=sid, name=sid)
    c = sk.add_point(float(u), float(v), fixed=True)
    sk.add_circle(c, radius)
    doc.add_feature(SketchFeature(sid, sid, plane, sk, face_ref=ref))


def boss_doc(plate: float = 5.0) -> PartDocument:
    """The plate with a R5 x 4 mm boss on its top face (sketch linked to the face) centred at (20, 15)."""
    doc = plate_doc(plate)
    add_circle_sketch(doc, "sk_boss", top_face_ref(doc), (20.0, 15.0, plate), 5.0)
    doc.add_feature(ExtrudeFeature("ex_boss", "Boss", "sk_boss", Length.from_mm(4.0), operation=OperationType.ADD))
    return doc


def hole_doc(plate: float = 5.0) -> PartDocument:
    """The plate with a 6 mm x 3 mm deep hole (step-0 ``HoleFeature``) on a sketch linked to its top face."""
    doc = plate_doc(plate)
    add_circle_sketch(doc, "sk_hole", top_face_ref(doc), (20.0, 15.0, plate), 3.0)
    doc.add_feature(HoleFeature("hole_1", "Hole 1", "sk_hole", Length.from_mm(6.0), depth=Length.from_mm(3.0)))
    return doc


def volume_without(doc: PartDocument, fid: str) -> float:
    """The volume with feature ``fid`` suppressed (the document is left as it was)."""
    doc.set_suppressed(fid, True)
    try:
        return build(doc).metrics.volume_mm3
    finally:
        doc.set_suppressed(fid, False)


def round_trip(doc: PartDocument, tmp_path, name: str = "part") -> PartDocument:
    path = doc.save_json(tmp_path / f"{name}.cadproj.json")
    return PartDocument.load_json(path)


# ----------------------------------------------------------------------------------------------------------------------
# Rule 1: both faces linked
# ----------------------------------------------------------------------------------------------------------------------


def test_vertical_corner_fillet_follows_distance_direction_and_json(tmp_path):
    doc = plate_doc(5.0)
    ref = pick(doc, "line", mid=(0.0, 0.0, 2.5))
    assert ref.curve == "line" and len(ref.linked_faces) == 2
    assert {(f.feature_id, f.role, f.entity_id) for f in ref.linked_faces} == {
        ("ex_plate", "side", "line_5"),
        ("ex_plate", "side", "line_8"),
    }
    add_fillet(doc, "fil", [ref], 2.0)

    for d in (5.0, 8.0, 12.0):
        set_plate(doc, distance=d)
        res = build(doc)
        assert res.metrics.volume_mm3 == pytest.approx(PLATE_VOLUME_PER_MM * d - 4.0 * FILLET_AREA * d, rel=1e-6)
        (cyl,) = faces_of(res.shape, "Cylinder", 2.0)
        assert 0.0 < cyl.centroid_mm[0] < 2.0 and 0.0 < cyl.centroid_mm[1] < 2.0  # at the (0, 0) corner
        assert cyl.centroid_mm[2] == pytest.approx(0.5 * d, abs=1e-6)
        assert "Filleted 1 edge" in status(res, "fil").message

    set_plate(doc, direction=ExtrudeDirection.REVERSE)  # 12 mm down
    res = build(doc)
    assert res.metrics.volume_mm3 == pytest.approx(PLATE_VOLUME_PER_MM * 12.0 - 4.0 * FILLET_AREA * 12.0, rel=1e-6)
    (cyl,) = faces_of(res.shape, "Cylinder", 2.0)
    assert cyl.centroid_mm[0] < 2.0 and cyl.centroid_mm[1] < 2.0 and cyl.centroid_mm[2] == pytest.approx(-6.0)

    loaded = round_trip(doc, tmp_path)
    assert loaded.get_feature("fil").edge_refs == doc.get_feature("fil").edge_refs
    res2 = build(loaded)
    assert res2.metrics.volume_mm3 == pytest.approx(res.metrics.volume_mm3, rel=1e-9)


def test_top_rim_fillet_follows_distance_direction_and_json(tmp_path):
    doc = plate_doc(5.0)
    ref = pick(doc, "line", mid=(20.0, 0.0, 5.0))
    assert {(f.role, f.entity_id) for f in ref.linked_faces} == {("end_cap", None), ("side", "line_5")}
    assert ref.faces[0] is not None and ref.faces[1] is not None
    add_fillet(doc, "fil", [ref], 1.5)

    for d in (5.0, 8.0, 12.0):
        set_plate(doc, distance=d)
        res = build(doc)
        assert res.metrics.volume_mm3 == pytest.approx(
            PLATE_VOLUME_PER_MM * d - 1.5**2 * FILLET_AREA * 40.0, rel=1e-6
        )
        (cyl,) = faces_of(res.shape, "Cylinder", 1.5)
        assert cyl.centroid_mm[0] == pytest.approx(20.0)
        assert 0.0 < cyl.centroid_mm[1] < 1.5 and d - 1.5 < cyl.centroid_mm[2] < d  # the front top rim

    # Reverse: the end cap is now at z = -12; the rim between it and the front side follows it down
    set_plate(doc, direction=ExtrudeDirection.REVERSE)
    res = build(doc)
    assert res.metrics.volume_mm3 == pytest.approx(PLATE_VOLUME_PER_MM * 12.0 - 1.5**2 * FILLET_AREA * 40.0, rel=1e-6)
    (cyl,) = faces_of(res.shape, "Cylinder", 1.5)
    assert 0.0 < cyl.centroid_mm[1] < 1.5 and -12.0 < cyl.centroid_mm[2] < -10.5

    loaded = round_trip(doc, tmp_path)
    res2 = build(loaded)
    assert res2.metrics.volume_mm3 == pytest.approx(res.metrics.volume_mm3, rel=1e-9)
    (cyl2,) = faces_of(res2.shape, "Cylinder", 1.5)
    assert cyl2.centroid_mm == pytest.approx(cyl.centroid_mm)


def test_rim_split_by_an_earlier_cut_is_rounded_in_both_pieces():
    """Rule 1 with several shared edges: a notch inserted before the fillet splits the picked rim in two."""
    doc = plate_doc(5.0)
    ref = pick(doc, "line", mid=(20.0, 0.0, 5.0))
    add_fillet(doc, "fil", [ref], 1.0)
    sk = Sketch(id="sk_notch", name="Notch")
    sk.add_rectangle(18.0, -1.0, 4.0, 4.0)
    doc.features.insert(2, SketchFeature("sk_notch", "Notch", SketchPlane.XY(), sk))
    doc.features.insert(
        3,
        ExtrudeFeature(
            "ex_notch",
            "Notch",
            "sk_notch",
            Length.from_mm(20.0),
            operation=OperationType.CUT,
            direction=ExtrudeDirection.SYMMETRIC,
        ),
    )
    res = build(doc)
    assert "Filleted 2 edge(s)" in status(res, "fil").message
    plate = PLATE_VOLUME_PER_MM * 5.0 - 4.0 * 3.0 * 5.0
    assert res.metrics.volume_mm3 == pytest.approx(plate - FILLET_AREA * 36.0, rel=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
# Rule 2: one face linked
# ----------------------------------------------------------------------------------------------------------------------


def test_boss_top_circle_fillet_follows_a_thicker_plate(tmp_path):
    doc = boss_doc(5.0)
    ref = pick(doc, "circle", radius=5.0, z=9.0)
    assert ref.curve == "circle" and ref.radius_mm == pytest.approx(5.0)
    assert [(f.feature_id, f.role) for f in ref.linked_faces] == [("ex_boss", "end_cap")]
    assert ref.faces[1] is None
    add_fillet(doc, "fil", [ref], 1.0)
    res = build(doc)
    removed = volume_without(doc, "fil") - res.metrics.volume_mm3
    assert removed > 0.1
    (torus,) = faces_of(res.shape, "Torus")
    assert 8.0 < torus.centroid_mm[2] < 9.0

    set_plate(doc, distance=8.0)
    res = build(doc)
    assert volume_without(doc, "fil") - res.metrics.volume_mm3 == pytest.approx(removed, rel=1e-6)
    (torus,) = faces_of(res.shape, "Torus")
    assert 11.0 < torus.centroid_mm[2] < 12.0
    assert torus.centroid_mm[0] == pytest.approx(20.0, abs=1e-6) and torus.centroid_mm[1] == pytest.approx(15.0)

    loaded = round_trip(doc, tmp_path)
    assert build(loaded).metrics.volume_mm3 == pytest.approx(res.metrics.volume_mm3, rel=1e-9)


def test_hole_rim_chamfer_and_fillet_follow_a_thicker_plate():
    doc = hole_doc(5.0)
    ref = pick(doc, "circle", radius=3.0, z=5.0)
    assert [(f.feature_id, f.role) for f in ref.linked_faces] == [("ex_plate", "end_cap")]
    add_chamfer(doc, "ch", [ref], 0.5)
    # a 0.5 mm chamfer on a R3 hole rim: a triangle (area 0.125) swept around at radius 3 + 0.5 / 3
    expected = 2.0 * math.pi * (3.0 + 0.5 / 3.0) * 0.125
    for d in (5.0, 8.0):
        set_plate(doc, distance=d)
        res = build(doc)
        assert volume_without(doc, "ch") - res.metrics.volume_mm3 == pytest.approx(expected, rel=1e-6)
        (cone,) = faces_of(res.shape, "Cone")
        assert d - 0.5 < cone.centroid_mm[2] < d

    doc.remove_feature("ch")
    add_fillet(doc, "fil", [ref], 0.5)
    for d in (8.0, 12.0):
        set_plate(doc, distance=d)
        res = build(doc)
        assert volume_without(doc, "fil") > res.metrics.volume_mm3
        (torus,) = faces_of(res.shape, "Torus")
        assert d - 0.5 < torus.centroid_mm[2] < d


# ----------------------------------------------------------------------------------------------------------------------
# Rules 2 and 3 next to an earlier fillet / chamfer's faces
# ----------------------------------------------------------------------------------------------------------------------


def test_second_fillet_on_the_edge_of_a_first_fillet_face_and_the_cap():
    doc = plate_doc(5.0)
    add_fillet(doc, "fil_1", [pick(doc, "line", mid=(0.0, 0.0, 2.5))], 3.0)
    res = build(doc)
    # the quarter-circle edge between the first fillet's face and the top cap
    arc = find_edge(res.shape, "circle", radius=3.0, z=5.0)
    ref = edge_ref_from_pick(res.shape, arc, res.face_refs)
    assert [(f.feature_id, f.role) for f in ref.linked_faces] == [("ex_plate", "end_cap")]
    add_fillet(doc, "fil_2", [ref], 1.0)
    res = build(doc)
    removed = volume_without(doc, "fil_2") - res.metrics.volume_mm3
    assert removed > 0.01

    set_plate(doc, distance=8.0)
    res = build(doc)
    assert volume_without(doc, "fil_2") - res.metrics.volume_mm3 == pytest.approx(removed, rel=1e-6)


def test_rule_3_edge_between_two_unlinked_faces(tmp_path):
    """The edge between a chamfer's cone and the boss's curved face (no face linked): found by its geometry."""
    doc = boss_doc(5.0)
    add_chamfer(doc, "ch", [pick(doc, "circle", radius=5.0, z=9.0)], 1.0)
    ref = pick(doc, "circle", radius=5.0, z=8.0)
    assert ref.faces == (None, None) and not ref.linked_faces
    add_fillet(doc, "fil", [ref], 0.5)
    res = build(doc)
    removed = volume_without(doc, "fil") - res.metrics.volume_mm3
    assert 0.01 < removed < 2.0 * math.pi * 5.0 * 0.5**2  # a little of the 135 deg edge, all around the boss
    assert "Filleted 1 edge" in status(res, "fil").message
    assert res.metrics.bbox_max_mm[2] == pytest.approx(9.0, abs=1e-3)

    loaded = round_trip(doc, tmp_path)
    assert build(loaded).metrics.volume_mm3 == pytest.approx(res.metrics.volume_mm3, rel=1e-9)

    # the edge moves away (thicker plate): a geometry-only reference is lost -> plain error, not a crash
    set_plate(doc, distance=8.0)
    res = doc.rebuild()
    st = status(res, "fil")
    assert not st.success and "picked edge no longer exists" in st.message
    assert status(res, "ch").success  # the chamfer (cap + curved face, rule 2) followed


# ----------------------------------------------------------------------------------------------------------------------
# Missing edges
# ----------------------------------------------------------------------------------------------------------------------


def test_missing_edge_is_skipped_with_a_warning_and_all_missing_is_an_error():
    doc = hole_doc(5.0)
    corner = pick(doc, "line", mid=(0.0, 0.0, 2.5))
    rim = pick(doc, "circle", radius=3.0, z=5.0)
    add_fillet(doc, "fil", [corner, rim], 1.0)
    both = build(doc).metrics.volume_mm3

    doc.set_suppressed("hole_1", True)  # the rim disappears
    res = doc.rebuild()
    st = status(res, "fil")
    assert st.success and st.warning == "1 of 2 picked edges not found - skipped"
    assert "Filleted 1 edge" in st.message
    assert res.metrics.volume_mm3 == pytest.approx(PLATE_VOLUME_PER_MM * 5.0 - FILLET_AREA * 5.0, rel=1e-6)
    doc.set_suppressed("hole_1", False)
    assert build(doc).metrics.volume_mm3 == pytest.approx(both, rel=1e-9)

    only_rim = doc.get_feature("fil")
    only_rim.edge_refs = [rim]
    doc.remove_feature("hole_1")  # deleted producer of the rim
    res = doc.rebuild()
    st = status(res, "fil")
    assert not st.success and st.message.startswith("The picked edge no longer exists")
    assert "OpenCascade" not in st.message


def test_deleted_boss_loses_its_edges():
    doc = boss_doc(5.0)
    top = pick(doc, "circle", radius=5.0, z=9.0)
    base = pick(doc, "circle", radius=5.0, z=5.0)  # boss curved face / plate top cap
    add_fillet(doc, "fil", [top, base], 0.5)
    assert "Filleted 2 edge(s)" in status(build(doc), "fil").message
    doc.remove_feature("ex_boss")
    doc.remove_feature("sk_boss")
    st = status(doc.rebuild(), "fil")
    assert not st.success and st.message.startswith("None of the 2 picked edges exist anymore")


# ----------------------------------------------------------------------------------------------------------------------
# Plain errors from OpenCascade failures
# ----------------------------------------------------------------------------------------------------------------------


def test_fillet_radius_too_large_names_the_edges():
    doc = plate_doc(5.0)
    corner = pick(doc, "line", mid=(0.0, 0.0, 2.5))
    front = pick(doc, "line", mid=(20.0, 0.0, 5.0))
    back = pick(doc, "line", mid=(20.0, 30.0, 5.0))
    add_fillet(doc, "fil", [corner, front, back], 6.0)
    st = status(doc.rebuild(), "fil")
    assert not st.success
    assert st.message.startswith("Could not round 2 of the 3 edges at radius 6 mm"), st.message
    assert "try a smaller radius or fewer edges" in st.message and "OpenCascade" not in st.message

    res = build(plate_doc(5.0))
    names = ["corner", "front rim", "back rim"]
    edges = [get_indexed_edges(res.shape)[find_edge(res.shape, "line", mid=m)] for m in
             ((0.0, 0.0, 2.5), (20.0, 0.0, 5.0), (20.0, 30.0, 5.0))]
    with pytest.raises(FeatureError, match=r"^Could not round 2 of the 3 edges at radius 6 mm: front rim; back rim \(try a smaller radius or fewer"):
        apply_fillet(res.shape, edges, 6.0, edge_labels=names)
    with pytest.raises(FeatureError, match=r"^Could not round this edge at radius 10 mm \(try a smaller radius\)$"):
        apply_fillet(res.shape, edges[1:2], 10.0)
    with pytest.raises(FeatureError, match=r"^Could not round any of the 2 edges at radius 10 mm \(try a smaller radius\)$"):
        apply_fillet(res.shape, edges[1:], 10.0)
    # existing messages for bad input are kept (and are user-facing errors)
    with pytest.raises(FeatureError, match="Fillet radius must be positive"):
        apply_fillet(res.shape, edges, 0.0)
    with pytest.raises(FeatureError, match="No edges selected for fillet"):
        apply_fillet(res.shape, [], 1.0)


def test_chamfer_on_picked_edges_and_distance_too_large():
    doc = plate_doc(5.0)
    front = pick(doc, "line", mid=(20.0, 0.0, 5.0))
    corner = pick(doc, "line", mid=(40.0, 30.0, 2.5))
    add_chamfer(doc, "ch", [front, corner], 1.0)
    for d in (5.0, 8.0):
        set_plate(doc, distance=d)
        res = build(doc)
        # front rim: 0.5 * 1 * 1 * 40; the (40, 30) vertical corner (it does not touch the front rim): 0.5 * 1 * 1 * d
        removed = volume_without(doc, "ch") - res.metrics.volume_mm3
        assert removed == pytest.approx(0.5 * 40.0 + 0.5 * d, rel=1e-6)
        assert "Chamfered 2 edge(s)" in status(res, "ch").message

    doc.get_feature("ch").distance = Length.from_mm(9.0)
    st = status(doc.rebuild(), "ch")
    assert not st.success
    assert st.message.startswith("Could not chamfer 1 of the 2 edges at distance 9 mm"), st.message

    res = build(plate_doc(5.0))
    edge = get_indexed_edges(res.shape)[find_edge(res.shape, "line", mid=(20.0, 0.0, 5.0))]
    with pytest.raises(FeatureError, match=r"^Could not chamfer this edge at distance 6 mm"):
        apply_chamfer(res.shape, [edge], 6.0)
    with pytest.raises(FeatureError, match="Chamfer distance must be positive"):
        apply_chamfer(res.shape, [edge], -1.0)


# ----------------------------------------------------------------------------------------------------------------------
# Helpers for the viewport / panel
# ----------------------------------------------------------------------------------------------------------------------


def test_face_edge_indices_and_pickable_edges_exclude_seams():
    res = build(boss_doc(5.0))
    shape = res.shape
    cyl = [i for i in range(len(get_indexed_faces(shape))) if inspect_face(shape, i).surface_type == "Cylinder"]
    assert len(cyl) == 1
    on_cyl = face_edge_indices(shape, cyl[0])
    assert sorted(edge_geom(shape, i)[0] for i in on_cyl) == ["circle", "circle"]
    pickable = set(pickable_edge_indices(shape))
    seams = [i for i in range(len(get_indexed_edges(shape))) if i not in pickable]
    assert len(seams) == 1 and edge_geom(shape, seams[0])[0] == "line"  # the cylinder's seam
    assert len(pickable) == 12 + 2

    # the seam cannot be picked; a reference to it (e.g. hand-made) is never found
    with pytest.raises(ValueError, match="cannot be rounded or chamfered"):
        edge_ref_from_pick(shape, seams[0], res.face_refs)
    kind, pts, _r = edge_geom(shape, seams[0])
    seam_ref = EdgeRef((None, None), kind, tuple(pts[0]), tuple(pts[1]), tuple(pts[2]))
    found = resolve_edge_refs(shape, [seam_ref], res.face_refs, res.face_matchers)
    assert found.missing == [0] and not found.edges

    with pytest.raises(IndexError):
        face_edge_indices(shape, 999)
    with pytest.raises(IndexError):
        edge_ref_from_pick(shape, 999, res.face_refs)


def test_resolution_on_the_pick_model_maps_back_to_the_picked_indices():
    doc = hole_doc(5.0)
    res = build(doc)
    shape = res.shape
    picked = [
        find_edge(shape, "line", mid=(0.0, 0.0, 2.5)),
        find_edge(shape, "circle", radius=3.0, z=5.0),
        find_edge(shape, "line", mid=(20.0, 30.0, 5.0)),
    ]
    refs = [edge_ref_from_pick(shape, i, res.face_refs) for i in picked]
    refs.append(refs[0])  # the same edge twice: found, listed once
    out = resolve_edge_refs(shape, refs, res.face_refs, res.face_matchers)
    assert out.found == [0, 1, 2, 3] and out.missing == [] and out.all_found
    assert [edge_index_of(shape, e) for e in out.edges] == picked
    assert out.sources == [0, 1, 2]
    assert edge_index_of(shape, get_indexed_edges(build(plate_doc(7.0)).shape)[0]) == -1


def test_describe_edge_ref_labels():
    doc = boss_doc(5.0)
    names = {f.id: f.name for f in doc.features}
    rim = pick(doc, "line", mid=(20.0, 0.0, 5.0))
    corner = pick(doc, "line", mid=(0.0, 0.0, 2.5))
    top = pick(doc, "circle", radius=5.0, z=9.0)
    assert re.fullmatch(r"Plate (end cap / side \(Line 5\)|side \(Line 5\) / end cap)", describe_edge_ref(rim, names))
    assert describe_edge_ref(corner, names) in ("Plate side (Line 5) / side (Line 8)", "Plate side (Line 8) / side (Line 5)")
    assert describe_edge_ref(top, names) == "Boss end cap / curved face"
    base = pick(doc, "circle", radius=5.0, z=5.0)
    assert describe_edge_ref(base, names) == "Plate end cap / curved face"
    # two producers: both named
    mixed = EdgeRef((top.faces[0], rim.linked_faces[0]), "line", (0, 0, 0), (1, 0, 0), (2, 0, 0))
    assert describe_edge_ref(mixed, names).startswith("Boss end cap / Plate ")
    # one linked face on a straight edge
    one = EdgeRef((top.faces[0], None), "line", (0, 0, 0), (1, 0, 0), (2, 0, 0))
    assert describe_edge_ref(one, names) == "Boss end cap / other face"
    # nothing linked: the geometry
    assert describe_edge_ref(EdgeRef((None, None), "circle", (5, 0, 0), (-5, 0, 0), (5, 0, 0), 2.5), {}) == (
        "Circle edge, R 2.5 mm"
    )
    assert describe_edge_ref(EdgeRef((None, None), "circle", (1, 0, 0), (0.7071, 0.7071, 0), (0, 1, 0), 1.0), {}) == (
        "Arc edge, R 1 mm"
    )
    assert describe_edge_ref(EdgeRef((None, None), "line", (0, 0, 0), (20, 0, 0), (40, 0, 0)), {}) == (
        "Line edge, 40 mm long"
    )
    assert describe_edge_ref(EdgeRef((None, None), "other", (0, 0, 0), (1, 1, 0), (2, 0, 0)), {}) == "Curved edge"
    # a deleted producer shows its id
    assert describe_edge_ref(top, {}) == "ex_boss end cap / curved face"


def test_full_circle_matches_whatever_its_start_point():
    """A full circle is compared by centre / radius / plane, not by where the kernel starts it."""
    res = build(boss_doc(5.0))
    i = find_edge(res.shape, "circle", radius=5.0, z=9.0)
    ref = edge_ref_from_pick(res.shape, i, {})  # unlinked: rule 3
    turned = EdgeRef((None, None), "circle", (20.0, 20.0, 9.0), (20.0, 10.0, 9.0), (20.0, 20.0, 9.0), 5.0)
    out = resolve_edge_refs(res.shape, [ref, turned], {}, {})
    assert out.found == [0, 1] and [edge_index_of(res.shape, e) for e in out.edges] == [i]
    wrong_radius = EdgeRef((None, None), "circle", (20.0, 20.0, 9.0), (20.0, 10.0, 9.0), (20.0, 20.0, 9.0), 4.0)
    wrong_plane = EdgeRef((None, None), "circle", (20.0, 20.0, 9.0), (20.0, 10.0, 10.0), (20.0, 20.0, 9.0), 5.0)
    assert resolve_edge_refs(res.shape, [wrong_radius, wrong_plane], {}, {}).missing == [0, 1]


# ----------------------------------------------------------------------------------------------------------------------
# Faces that turn over (extrude Normal -> Reverse, revolve direction): never a different edge
# ----------------------------------------------------------------------------------------------------------------------


def cylinders_at(shape, radius: float) -> list[list[float]]:
    return sorted([round(v, 3) for v in c.centroid_mm] for c in faces_of(shape, "Cylinder", radius))


def test_fillet_on_a_chamfer_face_edge_is_not_moved_to_the_mirror_corner_after_reverse():
    """The top edge of the (0, 0) corner chamfer: moved like a face sketch it would land on the (0, 30) chamfer, moved
    like the extrude's outline it stays at (0, 0): ambiguous -> skipped with a warning, never the other corner."""
    doc = plate_doc(5.0)
    add_chamfer(doc, "ch", [pick(doc, "line", mid=(x, y, 2.5)) for x, y in ((0, 0), (40, 0), (40, 30), (0, 30))], 3.0)
    edge = pick(doc, "line", mid=(1.5, 1.5, 5.0))
    assert [(f.feature_id, f.role) for f in edge.linked_faces] == [("ex_plate", "end_cap")]
    corner = pick(doc, "line", mid=(20.0, 0.0, 5.0))  # front top rim: end cap / side, rule 1
    add_fillet(doc, "fil", [edge, corner], 1.0)
    res = build(doc)
    assert "Filleted 2 edge(s)" in status(res, "fil").message

    set_plate(doc, direction=ExtrudeDirection.REVERSE)
    res = doc.rebuild()
    st = status(res, "fil")
    assert st.success and st.warning == "1 of 2 picked edges not found - skipped"
    (cyl,) = faces_of(res.shape, "Cylinder", 1.0)  # only the front rim, at the bottom now
    assert cyl.centroid_mm[0] == pytest.approx(20.0) and cyl.centroid_mm[1] < 1.0 and cyl.centroid_mm[2] < -4.0


def two_boss_doc(centers) -> PartDocument:
    """One extrude (5 mm, NEW_BODY) of R3 circles on XY."""
    sk = Sketch(id="sk_pins", name="Pins")
    for x, y in centers:
        sk.add_circle(sk.add_point(x, y, fixed=True), 3.0)
    doc = PartDocument(name="Pins")
    doc.add_feature(SketchFeature("sk_pins", "Pins", SketchPlane.XY(), sk))
    doc.add_feature(ExtrudeFeature("ex_plate", "Pins", "sk_pins", Length.from_mm(5.0), operation=OperationType.NEW_BODY))
    return doc


def test_extrude_outline_rims_follow_reverse():
    doc = two_boss_doc([(10.0, 10.0), (30.0, 20.0)])
    res = build(doc)
    rims = [i for i in range(len(get_indexed_edges(res.shape))) if edge_geom(res.shape, i)[0] == "circle"
            and np.allclose(edge_geom(res.shape, i)[1][:, 2], 5.0)]
    assert len(rims) == 2
    refs = [edge_ref_from_pick(res.shape, i, res.face_refs) for i in rims]
    add_fillet(doc, "fil", refs[:1], 1.0)
    first = faces_of(build(doc).shape, "Torus")[0].centroid_mm
    doc.get_feature("fil").edge_refs = refs
    v_up = build(doc).metrics.volume_mm3

    set_plate(doc, direction=ExtrudeDirection.REVERSE)
    res = build(doc)  # both rims found again (no warning), now at the bottom
    assert "Filleted 2 edge(s)" in status(res, "fil").message
    assert res.metrics.volume_mm3 == pytest.approx(v_up, rel=1e-6)
    tori = sorted(tuple(round(v, 3) for v in t.centroid_mm[:2]) for t in faces_of(res.shape, "Torus"))
    assert tori == [(10.0, 10.0), (30.0, 20.0)]
    assert all(t.centroid_mm[2] < -4.0 for t in faces_of(res.shape, "Torus"))

    doc.get_feature("fil").edge_refs = refs[:1]
    (torus,) = faces_of(build(doc).shape, "Torus")
    assert torus.centroid_mm[:2] == pytest.approx(first[:2])


def test_extrude_outline_rim_that_would_mirror_onto_the_other_circle_is_reported_missing():
    # turned over like a face sketch (half a turn about the sketch X axis through the profile's middle, y=20), the
    # y=10 rim lands on the y=30 one
    doc = two_boss_doc([(10.0, 10.0), (10.0, 30.0), (10.0, 20.0)])
    res = build(doc)
    (rim,) = [i for i in range(len(get_indexed_edges(res.shape)))
              if edge_geom(res.shape, i)[0] == "circle" and np.allclose(edge_geom(res.shape, i)[1][:, 2], 5.0)
              and edge_geom(res.shape, i)[1][:, 1].max() <= 13.0 + 1e-6]
    add_fillet(doc, "fil", [edge_ref_from_pick(res.shape, rim, res.face_refs)], 1.0)
    build(doc)
    set_plate(doc, direction=ExtrudeDirection.REVERSE)
    st = status(doc.rebuild(), "fil")
    assert not st.success and st.message.startswith("The picked edge no longer exists")


def test_one_piece_of_a_split_rim_keeps_its_piece_after_reverse():
    for piece_y in (23.0, 7.0):
        doc = plate_doc(5.0)
        sk = Sketch(id="sk_notch", name="Notch")
        sk.add_rectangle(-1.0, 14.0, 5.0, 2.0)
        doc.add_feature(SketchFeature("sk_notch", "Notch", SketchPlane.XY(), sk))
        doc.add_feature(
            ExtrudeFeature("ex_notch", "Notch", "sk_notch", Length.from_mm(30.0), operation=OperationType.CUT,
                           direction=ExtrudeDirection.SYMMETRIC)
        )
        ref = pick(doc, "line", mid=(0.0, piece_y, 5.0))
        assert len(ref.linked_faces) == 2
        add_fillet(doc, "fil", [ref], 1.0)
        res = build(doc)
        (cyl,) = faces_of(res.shape, "Cylinder", 1.0)
        assert cyl.centroid_mm[1] == pytest.approx(piece_y)

        set_plate(doc, direction=ExtrudeDirection.REVERSE)
        res = build(doc)
        (cyl,) = faces_of(res.shape, "Cylinder", 1.0)
        assert cyl.centroid_mm[1] == pytest.approx(piece_y) and cyl.centroid_mm[0] < 1.0
        assert -5.0 < cyl.centroid_mm[2] < -4.0


def test_hole_rim_chamfer_follows_the_mirrored_hole_after_reverse():
    doc = plate_doc(5.0)
    add_circle_sketch(doc, "sk_hole", top_face_ref(doc), (10.0, 10.0, 5.0), 3.0)
    doc.add_feature(HoleFeature("hole_1", "Hole 1", "sk_hole", Length.from_mm(6.0), depth=Length.from_mm(3.0)))
    add_chamfer(doc, "ch", [pick(doc, "circle", radius=3.0, z=5.0)], 0.5)
    build(doc)
    set_plate(doc, direction=ExtrudeDirection.REVERSE)
    res = build(doc)
    (hole,) = faces_of(res.shape, "Cylinder", 3.0)
    (cone,) = faces_of(res.shape, "Cone")
    assert cone.centroid_mm[:2] == pytest.approx(hole.centroid_mm[:2], abs=1e-6)
    assert -5.0 < cone.centroid_mm[2] < -4.5


def revolve_doc(angle: float) -> PartDocument:
    """A 10 x 10 section (x 10..20, z 0..10 on XZ) revolved ``angle`` deg about the Z axis."""
    from cad_core.modeling.features import RevolveFeature
    from cad_core.units import Angle

    sk = Sketch(id="sk_rev", name="Section")
    sk.add_rectangle(10.0, 0.0, 10.0, 10.0)
    doc = PartDocument(name="Sector")
    doc.add_feature(SketchFeature("sk_rev", "Section", SketchPlane.XZ(), sk))
    doc.add_feature(
        RevolveFeature("ex_plate", "Sector", "sk_rev", (0.0, 0.0), (0.0, 1.0), Angle.from_degrees(angle),
                       operation=OperationType.NEW_BODY)
    )
    return doc


def _end_face_top_edge(shape) -> int:
    """The straight edge at z = 10 of the revolve's end face (the face not on the XZ plane)."""
    hits = [i for i in range(len(get_indexed_edges(shape)))
            if edge_geom(shape, i)[0] == "line" and np.allclose(edge_geom(shape, i)[1][:, 2], 10.0)
            and abs(edge_geom(shape, i)[1][1, 1]) > 1e-3]
    assert len(hits) == 1, hits
    return hits[0]


def test_fillet_on_a_revolve_end_face_edge_follows_the_angle():
    from cad_core.units import Angle

    doc = revolve_doc(90.0)
    res = build(doc)
    i = _end_face_top_edge(res.shape)
    ref = edge_ref_from_pick(res.shape, i, res.face_refs)
    assert [f.role for f in ref.linked_faces] == ["revolve_end"]
    add_fillet(doc, "fil", [ref], 1.0)
    for angle in (90.0, 120.0):
        doc.get_feature("ex_plate").angle = Angle.from_degrees(angle)
        res = build(doc)
        full = math.radians(angle) / 2.0 * (20.0**2 - 10.0**2) * 10.0
        assert res.metrics.volume_mm3 == pytest.approx(full - FILLET_AREA * 10.0, rel=1e-6)
        (cyl,) = faces_of(res.shape, "Cylinder", 1.0)
        assert math.degrees(math.atan2(cyl.centroid_mm[1], cyl.centroid_mm[0])) % 360.0 == pytest.approx(
            angle if SketchPlane.XZ().normal[1] < 0 else 360.0 - angle, abs=5.0
        )

    # the other direction: the end face is now on the other side; the edge is found there or reported missing,
    # never another edge
    doc.get_feature("ex_plate").direction = ExtrudeDirection.REVERSE
    res = doc.rebuild()
    st = status(res, "fil")
    if st.success and not st.warning:
        (cyl,) = faces_of(res.shape, "Cylinder", 1.0)
        assert cyl.centroid_mm[2] > 8.0
        ang = math.degrees(math.atan2(cyl.centroid_mm[1], cyl.centroid_mm[0])) % 360.0
        assert ang == pytest.approx(360.0 - 120.0 if SketchPlane.XZ().normal[1] < 0 else 120.0, abs=5.0)
    else:
        assert "no longer exists" in st.message


def test_degenerated_edge_cannot_be_picked():
    from cad_core.modeling.features import RevolveFeature

    sk = Sketch(id="sk_cone", name="Cone")
    a, b, c = sk.add_point(0.0, 0.0, fixed=True), sk.add_point(10.0, 0.0, fixed=True), sk.add_point(0.0, 10.0, fixed=True)
    sk.add_line(a, b)
    sk.add_line(b, c)
    sk.add_line(c, a)
    doc = PartDocument(name="Cone")
    doc.add_feature(SketchFeature("sk_cone", "Cone", SketchPlane.XZ(), sk))
    doc.add_feature(RevolveFeature("rv", "Cone", "sk_cone", (0.0, 0.0), (0.0, 1.0), operation=OperationType.NEW_BODY))
    res = build(doc)
    from OCP.BRep import BRep_Tool

    degenerated = [i for i, e in enumerate(get_indexed_edges(res.shape)) if BRep_Tool.Degenerated_s(e)]
    assert degenerated, "a full revolve to a point has a degenerated edge at the apex"
    assert degenerated[0] not in pickable_edge_indices(res.shape)
    with pytest.raises(ValueError, match="cannot be rounded or chamfered"):
        edge_ref_from_pick(res.shape, degenerated[0], res.face_refs)


# ----------------------------------------------------------------------------------------------------------------------
# Rule 2, circle centre: a hole rim keeps its fillet when the hole changes size or type
# ----------------------------------------------------------------------------------------------------------------------


def rim_circle(shape, radius: float, z: float) -> bool:
    """Is there a circle edge of ``radius`` at height ``z`` centred on (20, 15)?"""
    for i in range(len(get_indexed_edges(shape))):
        k, pts, r = edge_geom(shape, i)
        if k == "circle" and r is not None and abs(r - radius) < 1e-6 and np.allclose(pts[:, 2], z, atol=1e-6):
            if np.allclose(0.5 * (pts[0, :2] + pts[1, :2]), (20.0, 15.0), atol=1e-6):
                return True
    return False


def test_hole_rim_fillet_survives_a_new_hole_size_and_a_counterbore():
    from cad_core.modeling.features import HoleType

    doc = hole_doc(5.0)  # R3 hole at (20, 15)
    rim = pick(doc, "circle", radius=3.0, z=5.0)
    corner = pick(doc, "line", mid=(0.0, 0.0, 2.5))
    add_fillet(doc, "fil", [rim, corner], 0.5)
    res = build(doc)
    assert "Filleted 2 edge(s)" in status(res, "fil").message
    assert rim_circle(res.shape, 3.5, 5.0)  # the fillet meets the top face 0.5 mm outside the rim

    hole = doc.get_feature("hole_1")
    hole.diameter = Length.from_mm(4.5)  # e.g. M3 -> M4 clearance
    res = build(doc)
    assert "Filleted 2 edge(s)" in status(res, "fil").message
    assert rim_circle(res.shape, 2.75, 5.0) and not rim_circle(res.shape, 3.5, 5.0)

    hole.hole_type = HoleType.COUNTERBORE
    hole.cbore_diameter = Length.from_mm(8.0)
    hole.cbore_depth = Length.from_mm(1.5)
    res = build(doc)
    assert "Filleted 2 edge(s)" in status(res, "fil").message
    assert rim_circle(res.shape, 4.5, 5.0)  # the counterbore's rim (the circle on the top face) is rounded

    set_plate(doc, distance=8.0)  # and it still follows the face
    res = build(doc)
    assert rim_circle(res.shape, 4.5, 8.0)


def standoff_doc() -> PartDocument:
    """The R5 x 4 boss on the plate with a 3 mm x 3 mm deep hole at its centre (sketch linked to the boss top), and
    an R0.3 fillet (``fil``) on the hole rim."""
    doc = boss_doc(5.0)
    res = build(doc)
    top = next(r for r in res.face_refs.values() if (r.feature_id, r.role) == ("ex_boss", "end_cap"))
    add_circle_sketch(doc, "sk_h", top, (20.0, 15.0, 9.0), 1.5)
    doc.add_feature(HoleFeature("hole_1", "Hole 1", "sk_h", Length.from_mm(3.0), depth=Length.from_mm(3.0)))
    rim = pick(doc, "circle", radius=1.5, z=9.0)
    assert [(f.feature_id, f.role) for f in rim.linked_faces] == [("ex_boss", "end_cap")]
    add_fillet(doc, "fil", [rim], 0.3)
    res = build(doc)
    assert rim_circle(res.shape, 1.8, 9.0) and rim_circle(res.shape, 5.0, 9.0)
    return doc


def test_standoff_hole_rim_fillet_follows_a_bigger_hole():
    doc = standoff_doc()
    doc.get_feature("hole_1").diameter = Length.from_mm(4.0)
    res = build(doc)
    assert "Filleted 1 edge" in status(res, "fil").message
    assert rim_circle(res.shape, 2.3, 9.0)  # on the new R2 rim
    assert rim_circle(res.shape, 5.0, 9.0)  # the boss's outer rim stays sharp


@pytest.mark.parametrize("how", ["suppress", "delete"])
def test_standoff_without_its_hole_does_not_round_the_outer_rim(how):
    doc = standoff_doc()
    if how == "suppress":
        doc.set_suppressed("hole_1", True)
    else:
        doc.remove_feature("hole_1")
    res = doc.rebuild()
    st = status(res, "fil")
    assert not st.success and st.message.startswith("The picked edge no longer exists")
    assert rim_circle(res.shape, 5.0, 9.0) and not faces_of(res.shape, "Torus")  # the outer rim is not rounded


def test_rim_on_a_face_with_two_concentric_circles_is_reported_missing_when_its_radius_changes():
    doc = plate_doc(5.0)
    ref = top_face_ref(doc)
    plane = ref.fallback_plane
    u, v = plane.to_local([(20.0, 15.0, 5.0)])[0]
    sk = Sketch(id="sk_ring", name="Ring")
    c = sk.add_point(float(u), float(v), fixed=True)
    outer = sk.add_circle(c, 5.0)
    sk.add_circle(c, 3.0)
    doc.add_feature(SketchFeature("sk_ring", "Ring", plane, sk, face_ref=ref))
    doc.add_feature(ExtrudeFeature("ex_ring", "Ring", "sk_ring", Length.from_mm(4.0), operation=OperationType.ADD))
    rim = pick(doc, "circle", radius=5.0, z=9.0)
    assert [(f.feature_id, f.role) for f in rim.linked_faces] == [("ex_ring", "end_cap")]
    add_fillet(doc, "fil", [rim], 0.5)
    assert "Filleted 1 edge" in status(build(doc), "fil").message

    doc.get_feature("sk_ring").sketch.entities[outer.id].radius = 6.0
    res = doc.rebuild()
    assert status(res, "ex_ring").success and rim_circle(res.shape, 6.0, 9.0) and rim_circle(res.shape, 3.0, 9.0)
    st = status(res, "fil")
    assert not st.success and st.message.startswith("The picked edge no longer exists")  # R6 or R3: not guessed
