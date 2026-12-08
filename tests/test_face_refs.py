"""Phase 3B face references: provenance of built faces and sketches / extrudes that follow their face (GUI-free)."""

from __future__ import annotations

import json
import math

import numpy as np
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
from cad_core.sketch.constraints import HorizontalDistanceConstraint, VerticalDistanceConstraint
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


def test_producer_suppressed_keeps_the_last_resolved_plane_with_warning():
    doc, ref = _plate_with_boss()
    doc.set_suppressed("ex_plate", True)
    res = doc.rebuild()
    st = status(res, "sk_boss")
    assert st.success and "Plate is suppressed" in st.warning and "last known plane" in st.warning
    assert st.warning in st.message
    # Deliberate behaviour (review fix): an unresolvable link keeps the LAST RESOLVED plane (feat.plane, here the
    # plate top at Z=8 after the 5 -> 8 change), not the pick-time fallback_plane (Z=5); so the boss stays at 8 + 4.
    plane = doc.get_feature("sk_boss").plane
    assert plane.origin_mm[2] == pytest.approx(8.0) and plane.normal == ref.fallback_plane.normal
    assert doc.get_feature("sk_boss").face_ref.fallback_plane == ref.fallback_plane  # the link itself is unchanged
    assert status(res, "ex_boss").success and res.shape is not None
    assert res.metrics.bbox_max_mm[2] == pytest.approx(12.0, abs=1e-3)  # 8 (last resolved) + 4

    doc.set_suppressed("ex_plate", False)
    res = doc.rebuild()
    assert status(res, "sk_boss").warning == ""
    assert doc.get_feature("sk_boss").plane.origin_mm[2] == pytest.approx(8.0)


def test_producer_deleted_or_failed_keeps_the_last_resolved_plane_with_warning():
    doc, ref = _plate_with_boss()
    doc.get_feature("ex_plate").distance = Length.from_mm(-1.0)  # the plate fails
    res = doc.rebuild()
    assert not status(res, "ex_plate").success
    st = status(res, "sk_boss")
    assert st.success and "Plate failed" in st.warning
    assert doc.get_feature("sk_boss").plane.origin_mm[2] == pytest.approx(8.0)  # last resolved, see above

    assert doc.remove_feature("ex_plate")
    res = doc.rebuild()
    st = status(res, "sk_boss")
    assert st.success and "was deleted" in st.warning and "ex_plate" in st.warning
    assert res.success and status(res, "ex_boss").success
    assert doc.get_feature("sk_boss").plane.origin_mm[2] == pytest.approx(8.0)


def test_never_resolved_link_uses_the_pick_time_plane():
    doc, _ = plate_doc()
    res = doc.rebuild()
    ref = res.face_ref(find_face(res.shape, (0, 0, 1)))
    add_boss(doc, ref, (20.0, 15.0, 5.0))  # feat.plane = fallback_plane, as a fresh pick / a file saves it
    doc.remove_feature("ex_plate")
    res = doc.rebuild()
    assert "was deleted" in status(res, "sk_boss").warning
    assert doc.get_feature("sk_boss").plane == ref.fallback_plane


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


# ----------------------------------------------------------------------------------------------------------------------
# Review fixes: rigid following, orientation, laziness, side descriptors
# ----------------------------------------------------------------------------------------------------------------------


def _rotz(p, deg, center=(0.0, 0.0, 0.0)):
    a = math.radians(deg)
    x, y = p[0] - center[0], p[1] - center[1]
    return (math.cos(a) * x - math.sin(a) * y + center[0], math.sin(a) * x + math.cos(a) * y + center[1], p[2])


@pytest.mark.parametrize(
    "axis_x, start_angle, new_angle",
    [(0.0, 90.0, 200.0), (0.0, 90.0, 270.0), (50.0, 90.0, 120.0), (50.0, 60.0, 200.0)],
)
def test_sketch_on_revolve_end_turns_with_the_face(axis_x, start_angle, new_angle):
    """Content on a revolve end face keeps its place on the face (rigid turn about the axis), also past 90 degrees
    and with the axis away from the sketch origin."""
    sk = Sketch(id="sk_rev", name="Revolve Sketch")
    sk.add_rectangle(axis_x + 10.0, 0.0, 10.0, 10.0)
    doc = PartDocument(name="Revolve")
    doc.add_feature(SketchFeature("sk_rev", "Revolve Sketch", SketchPlane.XZ(), sk))
    doc.add_feature(
        RevolveFeature(
            "rv",
            "Part Turn",
            "sk_rev",
            axis_origin_2d=(axis_x, 0.0),
            axis_dir_2d=(0.0, 1.0),
            angle=Angle.from_degrees(start_angle),
            operation=OperationType.NEW_BODY,
        )
    )
    res = doc.rebuild()
    end = next(i for i, r in res.face_refs.items() if r.role == "revolve_end")
    ref = res.face_ref(end)
    center = (axis_x, 0.0, 0.0)
    world = _rotz((axis_x + 15.0, 0.0, 5.0), start_angle, center)  # middle of the end face
    u, v = (float(t) for t in ref.fallback_plane.to_local(world))
    sk2 = Sketch(id="sk_on_end", name="On End")
    c = sk2.add_point(u, v, fixed=True)
    sk2.add_circle(c, 2.0)
    doc.add_feature(SketchFeature("sk_on_end", "On End", ref.fallback_plane, sk2, face_ref=ref))
    doc.add_feature(ExtrudeFeature("ex_pin", "Pin", "sk_on_end", Length.from_mm(3.0)))
    vol_before = doc.rebuild().metrics.volume_mm3

    doc.get_feature("rv").angle = Angle.from_degrees(new_angle)
    res = doc.rebuild()
    assert res.success and status(res, "sk_on_end").warning == ""
    plane = doc.get_feature("sk_on_end").plane
    expected = _rotz(world, new_angle - start_angle, center)
    assert _close(plane.to_3d_tuple(u, v), expected, 1e-6)
    expected_normal = _rotz(ref.fallback_plane.normal, new_angle - start_angle)
    assert _close(plane.normal, expected_normal, 1e-9)  # still out of the solid
    # the pin still sticks out of the moved face: the volume grew by exactly the extra sweep of the revolve
    extra_sweep = math.radians(new_angle - start_angle) * 15.0 * 100.0
    assert res.metrics.volume_mm3 == pytest.approx(vol_before + extra_sweep, rel=1e-6)


def test_side_face_sketch_turns_with_its_line():
    """A sketch on the side face of a line that turns (its end point moves) turns with it about the line start."""
    sk = Sketch(id="sk_plate", name="Plate Sketch")
    p0 = sk.add_point(0.0, 0.0, fixed=True)
    p1 = sk.add_point(40.0, 0.0, fixed=True)
    p2 = sk.add_point(40.0, 30.0)
    p3 = sk.add_point(0.0, 30.0, fixed=True)
    for a, b in ((p0, p1), (p1, p2), (p2, p3), (p3, p0)):
        sk.add_line(a, b)
    right = [e for e in sk.entities.values() if e.start_id == p1.id][0]
    sk.add_constraint(HorizontalDistanceConstraint("c_x2", p0.id, p2.id, Length.from_mm(40.0), name="X2"))
    sk.add_constraint(VerticalDistanceConstraint("c_y2", p0.id, p2.id, Length.from_mm(30.0), name="Y2"))
    doc = PartDocument(name="Quad")
    doc.add_feature(SketchFeature("sk_plate", "Plate Sketch", SketchPlane.XY(), sk))
    doc.add_feature(
        ExtrudeFeature("ex_plate", "Plate", "sk_plate", Length.from_mm(5.0), operation=OperationType.NEW_BODY)
    )
    res = doc.rebuild()
    face = find_face(res.shape, (1, 0, 0))
    ref = res.face_ref(face)
    assert (ref.role, ref.entity_id) == ("side", right.id)
    world = (40.0, 15.0, 2.5)  # 15 mm along the right line from its start (40, 0)
    u, v = (float(t) for t in ref.fallback_plane.to_local(world))
    sk2 = Sketch(id="sk_side", name="Side")
    c = sk2.add_point(u, v, fixed=True)
    sk2.add_circle(c, 1.0)
    doc.add_feature(SketchFeature("sk_side", "Side", ref.fallback_plane, sk2, face_ref=ref))

    assert doc.update_sketch_dimension("sk_plate", "X2", 50.0)  # the right line now runs (40, 0) -> (50, 30)
    res = doc.rebuild()
    assert res.success and status(res, "sk_side").warning == ""
    plane = doc.get_feature("sk_side").plane
    d = (10.0 / math.hypot(10.0, 30.0), 30.0 / math.hypot(10.0, 30.0))
    assert _close(plane.to_3d_tuple(u, v), (40.0 + 15.0 * d[0], 15.0 * d[1], 2.5), 1e-6)
    assert _close(plane.normal, (d[1], -d[0], 0.0), 1e-9)  # outward of the plate


def test_flipped_plate_keeps_the_boss_outside():
    """Plate Normal -> Reverse: the sketch on its end cap moves to the new end cap (Z=-5) and faces out of it."""
    doc, _ = plate_doc()
    res = doc.rebuild()
    ref = res.face_ref(find_face(res.shape, (0, 0, 1)))
    add_boss(doc, ref, (20.0, 15.0, 5.0))
    vol = doc.rebuild().metrics.volume_mm3
    assert vol == pytest.approx(40 * 30 * 5 + math.pi * 25 * 4, rel=1e-3)

    doc.get_feature("ex_plate").direction = ExtrudeDirection.REVERSE
    res = doc.rebuild()
    plane = doc.get_feature("sk_boss").plane
    assert _close(plane.normal, (0.0, 0.0, -1.0), 1e-12) and plane.origin_mm[2] == pytest.approx(-5.0)
    assert res.metrics.volume_mm3 == pytest.approx(vol, rel=1e-9)  # the boss was not swallowed
    assert res.metrics.bbox_min_mm[2] == pytest.approx(-9.0, abs=1e-3)
    # the half turn is about the profile centroid: a boss at the plate's centre stays there
    centre = next(iter(doc.get_feature("sk_boss").sketch.points.values()))
    cx, cy = centre.x, centre.y
    assert _close(plane.to_3d_tuple(cx, cy), (20.0, 15.0, -5.0), 1e-9)


def test_pocket_floor_sketch_faces_out_of_the_pocket():
    doc, _ = plate_doc()
    res = doc.rebuild()
    top_ref = res.face_ref(find_face(res.shape, (0, 0, 1)))
    sk = Sketch(id="sk_pocket", name="Pocket Sketch")
    sk.add_rectangle(5.0, 5.0, 20.0, 20.0)
    doc.add_feature(SketchFeature("sk_pocket", "Pocket Sketch", top_ref.fallback_plane, sk, face_ref=top_ref))
    doc.add_feature(
        ExtrudeFeature(
            "ex_pocket", "Pocket", "sk_pocket", Length.from_mm(2.0),
            operation=OperationType.CUT, direction=ExtrudeDirection.REVERSE,
        )
    )
    res = doc.rebuild()
    floor_ref = res.face_ref(find_face(res.shape, (0, 0, 1), lambda c: abs(c[2] - 3.0) < 1e-6))
    assert floor_ref.feature_id == "ex_pocket"
    sk2 = Sketch(id="sk_floor", name="Floor")
    c = sk2.add_point(15.0, 15.0, fixed=True)
    sk2.add_circle(c, 2.0)
    doc.add_feature(SketchFeature("sk_floor", "Floor", floor_ref.fallback_plane, sk2, face_ref=floor_ref))
    doc.add_feature(ExtrudeFeature("ex_stud", "Stud", "sk_floor", Length.from_mm(1.0)))
    doc.get_feature("ex_pocket").distance = Length.from_mm(3.0)
    res = doc.rebuild()
    plane = doc.get_feature("sk_floor").plane
    assert _close(plane.normal, (0.0, 0.0, 1.0), 1e-12) and plane.origin_mm[2] == pytest.approx(2.0)
    expected = 40 * 30 * 5 - 20 * 20 * 3 + math.pi * 4 * 1
    assert res.metrics.volume_mm3 == pytest.approx(expected, rel=1e-6)


def test_face_refs_are_computed_lazily():
    doc, _ = plate_doc()
    res = doc.rebuild()
    assert res._face_refs is None  # nothing computed yet
    top = find_face(res.shape, (0, 0, 1))
    assert res.face_ref(top).role == "end_cap"
    assert res._face_refs is not None and len(res.face_refs) == 6


def test_side_descriptors_only_for_profile_boundary_lines_with_outward_normals():
    from cad_core.modeling import ExtrudeExtent, extrude_face_matchers
    from cad_core.sketch.wire_builder import sketch_to_faces

    # clockwise rectangle (traversed (0,0) -> (0,30) -> (40,30) -> (40,0)) plus a stray line outside it
    sk = Sketch(id="sk", name="CW")
    pts = [sk.add_point(x, y, fixed=True) for x, y in ((0, 0), (0, 30), (40, 30), (40, 0))]
    lines = [sk.add_line(pts[i], pts[(i + 1) % 4]) for i in range(4)]
    profile = sketch_to_faces(sk, SketchPlane.XY())
    s0, s1 = sk.add_point(60, 0, fixed=True), sk.add_point(60, 30, fixed=True)
    stray = sk.add_line(s0, s1)
    ms = extrude_face_matchers(
        "ex", sk, SketchPlane.XY(), profile, distance_mm=5.0, direction="normal", extent="blind"
    )
    sides = {m.descriptor.entity_id: m.descriptor.plane.normal for m in ms if m.descriptor.role == "side"}
    assert stray.id not in sides and len(sides) == 4
    assert _close(sides[lines[0].id], (-1.0, 0.0, 0.0), 1e-12)  # x = 0 line: outward is -X
    assert _close(sides[lines[3].id], (0.0, -1.0, 0.0), 1e-12)  # y = 0 line: outward is -Y

    up = extrude_face_matchers(
        "ex", sk, SketchPlane.XY(), profile, distance_mm=1.0, direction="normal",
        extent=ExtrudeExtent.UP_TO_FACE, up_to_plane=SketchPlane.XY(8.0),
    )
    assert {m.axial_range for m in up if m.kind == "side"} == {(0.0, 8.0)}
    tilted = SketchPlane((0.0, 0.0, 8.0), (0.0, 0.6, 0.8), (1.0, 0.0, 0.0))
    up = extrude_face_matchers(
        "ex", sk, SketchPlane.XY(), profile, distance_mm=1.0, direction="normal",
        extent=ExtrudeExtent.UP_TO_FACE, up_to_plane=tilted,
    )
    assert {m.axial_range for m in up if m.kind == "side"} == {None}


@pytest.mark.parametrize(
    "direction, expected_normal",
    [(ExtrudeDirection.NORMAL, (0.0, 0.0, -1.0)), (ExtrudeDirection.REVERSE, (0.0, 0.0, 1.0)), (ExtrudeDirection.SYMMETRIC, None)],
)
def test_through_all_has_only_a_start_cap(direction, expected_normal):
    """Through All NORMAL / REVERSE: a start cap on the sketch plane (outward = away from the extrusion), no end cap
    (it depends on the body); SYMMETRIC: no caps. (Unit test of the matchers: slice S1 builds Through All.)"""
    from cad_core.modeling import ExtrudeExtent, extrude_face_matchers
    from cad_core.sketch.wire_builder import sketch_to_faces

    sk = Sketch(id="sk", name="Square")
    sk.add_rectangle(0.0, 0.0, 10.0, 10.0)
    plane = SketchPlane.XY(3.0)
    ms = extrude_face_matchers(
        "ex", sk, plane, sketch_to_faces(sk, plane), distance_mm=5.0, direction=direction,
        extent=ExtrudeExtent.THROUGH_ALL,
    )
    caps = [m for m in ms if m.kind == "cap"]
    assert {m.descriptor.role for m in ms} <= {"start_cap", "side"}
    assert sum(m.descriptor.role == "side" for m in ms) == 4
    assert all(m.axial_range is None for m in ms if m.kind == "side")
    if expected_normal is None:
        assert caps == []
        return
    (cap,) = caps
    assert cap.descriptor.role == "start_cap"
    assert cap.descriptor.plane.origin_mm[2] == pytest.approx(3.0)
    assert _close(cap.descriptor.plane.normal, expected_normal, 1e-12)
    # a face on the sketch plane inside the profile matches; one outside it, or off the plane, does not
    pts = np.array([[5.0, 5.0, 3.0], [2.0, 8.0, 3.0]])
    assert cap.matches((0.0, 0.0, 1.0), pts)
    assert not cap.matches((0.0, 0.0, 1.0), pts + np.array([20.0, 0.0, 0.0]))
    assert not cap.matches((0.0, 0.0, 1.0), pts + np.array([0.0, 0.0, 1.0]))


def test_profile_center_is_the_area_centroid_of_all_loops():
    """Regression: a profile of several separate loops gives the area-weighted centroid of all of them (not only the
    last loop's, which ``BRepGProp.SurfaceProperties_s`` overwriting its accumulator used to give)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    from cad_core.modeling.references import _profile_center

    pln = gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    a = BRepBuilderAPI_MakeFace(pln, 0, 10, 0, 10).Face()  # area 100, centroid (5, 5)
    b = BRepBuilderAPI_MakeFace(pln, 30, 40, 0, 10).Face()  # area 100, centroid (35, 5)
    c = BRepBuilderAPI_MakeFace(pln, 0, 10, 20, 50).Face()  # area 300, centroid (5, 35)
    assert _profile_center([a]) == pytest.approx((5.0, 5.0, 0.0))
    assert _profile_center([a, b]) == pytest.approx((20.0, 5.0, 0.0))
    assert _profile_center([a, b, c]) == pytest.approx((11.0, 23.0, 0.0))
    assert _profile_center([]) is None
