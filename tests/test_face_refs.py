"""Phase 3B face references: provenance of built faces and sketches / extrudes that follow their face (GUI-free)."""

from __future__ import annotations

import json
import math

import pytest

from cad_core.modeling import (
    ExtrudeDirection,
    ExtrudeFeature,
    FaceRef,
    OperationType,
    PartDocument,
    RevolveFeature,
    SketchFeature,
    SketchPlane,
    inspect_face,
    resolve_plane,
)
from cad_core.modeling.operations import get_indexed_faces
from cad_core.sketch.solver import Sketch
from cad_core.units import Angle, Length


def _close(a, b, tol: float = 1e-6) -> bool:
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def find_face(shape, normal, where=lambda c: True) -> int:
    """Index of the single planar face with outward ``normal`` whose centroid satisfies ``where``."""
    hits = []
    for i in range(len(get_indexed_faces(shape))):
        info = inspect_face(shape, i)
        if info.surface_type == "Plane" and info.normal is not None and _close(info.normal, normal, 1e-6):
            if where(info.centroid_mm):
                hits.append(i)
    assert len(hits) == 1, f"expected one face with normal {normal}, got {hits}"
    return hits[0]


def plate_doc(direction: ExtrudeDirection = ExtrudeDirection.NORMAL, distance: float = 5.0):
    """40 x 30 plate on XY (width dim "W", height dim "H"); returns (doc, rectangle line ids)."""
    sk = Sketch(id="sk_plate", name="Plate Sketch")
    _, lines = sk.add_rectangle(0.0, 0.0, 40.0, 30.0, width_name="W", height_name="H")
    doc = PartDocument(name="Plate")
    doc.add_feature(SketchFeature("sk_plate", "Plate Sketch", SketchPlane.XY(), sk))
    doc.add_feature(
        ExtrudeFeature(
            "ex_plate",
            "Plate",
            "sk_plate",
            Length.from_mm(distance),
            operation=OperationType.NEW_BODY,
            direction=direction,
        )
    )
    return doc, [ln.id for ln in lines]


def add_boss(doc: PartDocument, ref: FaceRef, center_world, *, radius: float = 5.0, height: float = 4.0) -> None:
    """A circle sketch on the referenced face (at a world point) extruded outward as an added boss."""
    plane = ref.fallback_plane
    u, v = plane.to_local(center_world)
    sk = Sketch(id="sk_boss", name="Boss Sketch")
    c = sk.add_point(float(u), float(v), fixed=True)
    sk.add_circle(c, radius)
    doc.add_feature(SketchFeature("sk_boss", "Boss Sketch", plane, sk, face_ref=ref))
    doc.add_feature(ExtrudeFeature("ex_boss", "Boss", "sk_boss", Length.from_mm(height)))


def status(result, feature_id: str):
    return next(s for s in result.feature_statuses if s.feature_id == feature_id)


# ----------------------------------------------------------------------------------------------------------------------
# Provenance
# ----------------------------------------------------------------------------------------------------------------------


def test_plate_caps_and_sides_are_identified():
    doc, lines = plate_doc()
    res = doc.rebuild()
    assert res.success
    top = find_face(res.shape, (0, 0, 1))
    bottom = find_face(res.shape, (0, 0, -1))
    front = find_face(res.shape, (0, -1, 0))  # y = 0, made by the bottom line of the rectangle
    back = find_face(res.shape, (0, 1, 0))  # y = 30, made by the top line

    ref = res.face_ref(top)
    assert ref is not None and (ref.feature_id, ref.role) == ("ex_plate", "end_cap") and ref.is_linked
    assert ref.fallback_plane == SketchPlane.from_shape_face(res.shape, top)
    assert res.face_ref(bottom).role == "start_cap"
    assert (res.face_ref(front).role, res.face_ref(front).entity_id) == ("side", lines[0])
    assert (res.face_ref(back).role, res.face_ref(back).entity_id) == ("side", lines[2])
    assert len(res.face_refs) == 6
    assert res.face_ref(999) is None


@pytest.mark.parametrize(
    "direction, normal, new_plane_z, extreme",
    [
        (ExtrudeDirection.NORMAL, (0, 0, 1), 8.0, ("zmax", 12.0)),
        (ExtrudeDirection.REVERSE, (0, 0, -1), -8.0, ("zmin", -12.0)),
        (ExtrudeDirection.SYMMETRIC, (0, 0, 1), 4.0, ("zmax", 8.0)),
    ],
)
def test_sketch_on_cap_follows_the_plate_distance(direction, normal, new_plane_z, extreme):
    doc, _ = plate_doc(direction)
    res = doc.rebuild()
    face = find_face(res.shape, normal)
    ref = res.face_ref(face)
    assert ref is not None and ref.feature_id == "ex_plate"
    add_boss(doc, ref, (20.0, 15.0, ref.fallback_plane.origin_mm[2]))
    res = doc.rebuild()
    assert res.success

    doc.get_feature("ex_plate").distance = Length.from_mm(8.0)
    res = doc.rebuild()
    assert res.success, [s.message for s in res.feature_statuses]
    sk = doc.get_feature("sk_boss")
    assert sk.plane.origin_mm[2] == pytest.approx(new_plane_z, abs=1e-9)
    assert _close(sk.plane.normal, normal, 1e-12)
    assert sk.face_ref.fallback_plane == ref.fallback_plane  # the pick-time plane is kept
    assert status(res, "sk_boss").warning == ""
    which, value = extreme
    bbox = res.metrics.bbox_max_mm if which == "zmax" else res.metrics.bbox_min_mm
    assert bbox[2] == pytest.approx(value, abs=1e-3)
    # the boss's own end cap is identified too
    boss_top = find_face(res.shape, normal, lambda c: abs(c[2] - value) < 1e-6)
    assert (res.face_ref(boss_top).feature_id, res.face_ref(boss_top).role) == ("ex_boss", "end_cap")
    # the plate's cap (now an annulus around the boss) still belongs to the plate, not to the boss's start cap
    plate_cap = find_face(res.shape, normal, lambda c: abs(c[2] - new_plane_z) < 1e-6)
    assert res.face_ref(plate_cap).feature_id == "ex_plate"


def test_side_face_sketch_follows_the_width_dimension():
    doc, lines = plate_doc()
    res = doc.rebuild()
    back = find_face(res.shape, (0, 1, 0))
    ref = res.face_ref(back)
    assert (ref.role, ref.entity_id) == ("side", lines[2])
    add_boss(doc, ref, (20.0, 30.0, 2.5), radius=2.0, height=3.0)
    assert doc.rebuild().success

    assert doc.update_sketch_dimension("sk_plate", "H", 45.0)
    res = doc.rebuild()
    assert res.success, [s.message for s in res.feature_statuses]
    plane = doc.get_feature("sk_boss").plane
    assert plane.origin_mm[1] == pytest.approx(45.0, abs=1e-6)
    assert _close(plane.normal, (0, 1, 0), 1e-9)
    assert res.metrics.bbox_max_mm[1] == pytest.approx(48.0, abs=1e-3)


def test_pocket_floor_and_walls_are_identified():
    doc, _ = plate_doc()
    res = doc.rebuild()
    top_ref = res.face_ref(find_face(res.shape, (0, 0, 1)))
    sk = Sketch(id="sk_pocket", name="Pocket Sketch")
    _, pocket_lines = sk.add_rectangle(5.0, 5.0, 10.0, 10.0)
    doc.add_feature(SketchFeature("sk_pocket", "Pocket Sketch", top_ref.fallback_plane, sk, face_ref=top_ref))
    doc.add_feature(
        ExtrudeFeature(
            "ex_pocket",
            "Pocket",
            "sk_pocket",
            Length.from_mm(2.0),
            operation=OperationType.CUT,
            direction=ExtrudeDirection.REVERSE,
        )
    )
    res = doc.rebuild()
    assert res.success
    floor = find_face(res.shape, (0, 0, 1), lambda c: abs(c[2] - 3.0) < 1e-6)
    assert (res.face_ref(floor).feature_id, res.face_ref(floor).role) == ("ex_pocket", "end_cap")
    top = find_face(res.shape, (0, 0, 1), lambda c: abs(c[2] - 5.0) < 1e-6)
    assert (res.face_ref(top).feature_id, res.face_ref(top).role) == ("ex_plate", "end_cap")
    # a pocket wall (inward normal of the cut's own outward side) is a side of the pocket's line
    wall = find_face(res.shape, (0, 1, 0), lambda c: abs(c[1] - 5.0) < 1e-6)
    assert (res.face_ref(wall).feature_id, res.face_ref(wall).role) == ("ex_pocket", "side")
    assert res.face_ref(wall).entity_id == pocket_lines[0].id


def test_partial_revolve_end_faces_are_identified_and_followed():
    sk = Sketch(id="sk_rev", name="Revolve Sketch")
    sk.add_rectangle(10.0, 0.0, 10.0, 10.0)
    doc = PartDocument(name="Revolve")
    doc.add_feature(SketchFeature("sk_rev", "Revolve Sketch", SketchPlane.XZ(), sk))
    doc.add_feature(
        RevolveFeature(
            "rv",
            "Quarter",
            "sk_rev",
            axis_origin_2d=(0.0, 0.0),
            axis_dir_2d=(0.0, 1.0),  # world +Z
            angle=Angle.from_degrees(90.0),
            operation=OperationType.NEW_BODY,
        )
    )
    res = doc.rebuild()
    assert res.success
    # NORMAL: from the XZ plane (y = 0, x > 0) a quarter turn about +Z to the YZ plane (x = 0, y > 0)
    start = find_face(res.shape, (0, -1, 0))
    end = find_face(res.shape, (-1, 0, 0))
    assert (res.face_ref(start).feature_id, res.face_ref(start).role) == ("rv", "revolve_start")
    assert (res.face_ref(end).feature_id, res.face_ref(end).role) == ("rv", "revolve_end")

    end_ref = res.face_ref(end)
    sk2 = Sketch(id="sk_on_end", name="On End")
    c = sk2.add_point(*end_ref.fallback_plane.to_local((0.0, 15.0, 5.0)), fixed=True)
    sk2.add_circle(c, 2.0)
    doc.add_feature(SketchFeature("sk_on_end", "On End", end_ref.fallback_plane, sk2, face_ref=end_ref))
    doc.get_feature("rv").angle = Angle.from_degrees(120.0)
    res = doc.rebuild()
    assert res.success and status(res, "sk_on_end").warning == ""
    n = doc.get_feature("sk_on_end").plane.normal
    a = math.radians(120.0)
    # the end face's outward normal turns with it: (-1, 0, 0) rotated by +30 deg about +Z
    expected = (-math.cos(math.radians(30.0)), -math.sin(math.radians(30.0)), 0.0)
    assert _close(n, expected, 1e-9), (n, a)
    # the axis lies in the resolved plane
    assert abs(doc.get_feature("sk_on_end").plane.signed_distance((0.0, 0.0, 0.0))) < 1e-9


# ----------------------------------------------------------------------------------------------------------------------
# Resolution: fallbacks and warnings
# ----------------------------------------------------------------------------------------------------------------------


def _plate_with_boss():
    doc, _ = plate_doc()
    res = doc.rebuild()
    ref = res.face_ref(find_face(res.shape, (0, 0, 1)))
    add_boss(doc, ref, (20.0, 15.0, 5.0))
    doc.get_feature("ex_plate").distance = Length.from_mm(8.0)
    res = doc.rebuild()
    assert doc.get_feature("sk_boss").plane.origin_mm[2] == pytest.approx(8.0)
    return doc, ref


def test_producer_suppressed_uses_fallback_plane_with_warning():
    doc, ref = _plate_with_boss()
    doc.set_suppressed("ex_plate", True)
    res = doc.rebuild()
    st = status(res, "sk_boss")
    assert st.success and "Plate is suppressed" in st.warning and "last known plane" in st.warning
    assert st.warning in st.message
    assert doc.get_feature("sk_boss").plane == ref.fallback_plane
    assert status(res, "ex_boss").success and res.shape is not None
    assert res.metrics.bbox_max_mm[2] == pytest.approx(9.0, abs=1e-3)  # 5 (last known) + 4

    doc.set_suppressed("ex_plate", False)
    res = doc.rebuild()
    assert status(res, "sk_boss").warning == ""
    assert doc.get_feature("sk_boss").plane.origin_mm[2] == pytest.approx(8.0)


def test_producer_deleted_or_failed_uses_fallback_plane_with_warning():
    doc, ref = _plate_with_boss()
    doc.get_feature("ex_plate").distance = Length.from_mm(-1.0)  # the plate fails
    res = doc.rebuild()
    assert not status(res, "ex_plate").success
    st = status(res, "sk_boss")
    assert st.success and "Plate failed" in st.warning
    assert doc.get_feature("sk_boss").plane == ref.fallback_plane

    assert doc.remove_feature("ex_plate")
    res = doc.rebuild()
    st = status(res, "sk_boss")
    assert st.success and "was deleted" in st.warning and "ex_plate" in st.warning
    assert res.success and status(res, "ex_boss").success


def test_reference_to_a_later_feature_is_not_followed():
    doc, _ = _plate_with_boss()
    # move the boss sketch before the plate: its producer now comes later in the history
    sk = doc.get_feature("sk_boss")
    doc.features.remove(sk)
    doc.features.insert(0, sk)
    res = doc.rebuild()
    assert "comes after it" in status(res, "sk_boss").warning


def test_fixed_reference_never_warns_and_uses_its_plane():
    doc, _ = plate_doc()
    fixed_plane = SketchPlane.XY(5.0)
    ref = FaceRef.fixed(fixed_plane)
    add_boss(doc, ref, (20.0, 15.0, 5.0))
    doc.get_feature("ex_plate").distance = Length.from_mm(8.0)
    doc.set_suppressed("ex_plate", True)
    res = doc.rebuild()
    assert status(res, "sk_boss").warning == ""
    assert doc.get_feature("sk_boss").plane == fixed_plane


def test_resolved_x_dir_keeps_the_sketch_orientation():
    doc, _ = plate_doc()
    res = doc.rebuild()
    ref = res.face_ref(find_face(res.shape, (0, 0, 1)))
    turned = SketchPlane((3.0, 4.0, 5.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), "Turned")
    ref = FaceRef(ref.feature_id, ref.role, turned, ref.entity_id)
    add_boss(doc, ref, (20.0, 15.0, 5.0))
    doc.get_feature("ex_plate").distance = Length.from_mm(8.0)
    doc.rebuild()
    plane = doc.get_feature("sk_boss").plane
    assert _close(plane.x_dir, (0.0, 1.0, 0.0), 1e-12)
    assert _close(plane.origin_mm, (3.0, 4.0, 8.0), 1e-9)
    assert plane.name == "Turned"


def test_resolve_plane_degenerate_x_dir_uses_descriptor_direction():
    fallback = SketchPlane.XY()
    target = SketchPlane((7.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), "Wall")
    out = resolve_plane(fallback, target)
    assert _close(out.normal, (-1.0, 0.0, 0.0)) or _close(out.normal, (1.0, 0.0, 0.0))
    assert _close(out.x_dir, (0.0, 1.0, 0.0), 1e-12)
    assert out.origin_mm[0] == pytest.approx(7.0)
    # orientation follows the fallback: a flipped descriptor normal is turned back
    flipped = SketchPlane((0.0, 0.0, 3.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    assert _close(resolve_plane(fallback, flipped).normal, (0.0, 0.0, 1.0))


# ----------------------------------------------------------------------------------------------------------------------
# JSON
# ----------------------------------------------------------------------------------------------------------------------


def test_face_ref_json_round_trip():
    plane = SketchPlane((1.0, 2.0, 3.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), "Face 4")
    for ref in (FaceRef("ex_plate", "side", plane, "line_3"), FaceRef("ex_plate", "end_cap", plane), FaceRef.fixed(plane)):
        again = FaceRef.from_dict(json.loads(json.dumps(ref.to_dict())))
        assert again == ref

    doc, _ = _plate_with_boss()
    data = json.loads(json.dumps(doc.to_dict()))
    loaded = PartDocument.from_dict(data)
    assert loaded.get_feature("sk_boss").face_ref == doc.get_feature("sk_boss").face_ref
    res = loaded.rebuild()
    assert res.success and loaded.get_feature("sk_boss").plane.origin_mm[2] == pytest.approx(8.0)
    assert res.metrics.bbox_max_mm[2] == pytest.approx(12.0, abs=1e-3)
