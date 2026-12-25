"""Phase 3B run 2, slice S1: hole wizard geometry (``hole_ops``) and presets (``hole_standards``). GUI-free."""

from __future__ import annotations

import json
import math

import pytest

from cad_core.modeling import (
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    FeatureError,
    OperationType,
    PartDocument,
    SketchFeature,
    SketchPlane,
    inspect_face,
)
from cad_core.modeling.features import HoleFeature, HoleType
from cad_core.modeling.hole_ops import (
    DRILL_POINT_DEG,
    build_hole,
    countersink_depth_mm,
    default_direction,
    describe_hole,
    drill_point_depth_mm,
    hole_centers,
    validate_hole,
)
from cad_core.modeling.hole_standards import (
    FITS,
    INSERT_EXTRA_DEPTH_MM,
    SIZES,
    US_FITS,
    US_SIZES,
    all_presets,
    fits_of,
    fit_label,
    hole_preset,
    preset_fields,
    preset_matches,
    size_label,
)
from cad_core.modeling.operations import analyze_shape, boolean_cut, get_indexed_faces
from cad_core.sketch.solver import Sketch
from cad_core.tessellation import tessellate_shape
from cad_core.units import Angle, DocumentUnits, Length, Unit
from print_export.validator import validate_mesh

PLATE_W, PLATE_H = 40.0, 30.0


def status(result, feature_id: str):
    return next(s for s in result.feature_statuses if s.feature_id == feature_id)


def plate_doc(thickness: float = 10.0) -> PartDocument:
    """A 40 x 30 plate on XY, z = 0 .. ``thickness`` (extrude ``ex_plate``)."""
    sk = Sketch(id="sk_plate", name="Plate Sketch")
    sk.add_rectangle(0.0, 0.0, PLATE_W, PLATE_H)
    doc = PartDocument(name="Plate")
    doc.add_feature(SketchFeature("sk_plate", "Plate Sketch", SketchPlane.XY(), sk))
    doc.add_feature(
        ExtrudeFeature("ex_plate", "Plate", "sk_plate", Length.from_mm(thickness), operation=OperationType.NEW_BODY)
    )
    return doc


def plate_volume(thickness: float = 10.0) -> float:
    return PLATE_W * PLATE_H * thickness


def centers_sketch(
    centers, plane: SketchPlane, *, sid: str = "sk_holes", points: bool = False, face_ref=None
) -> SketchFeature:
    """A sketch with a construction circle (or, with ``points``, a standalone point) at each centre."""
    sk = Sketch(id=sid, name="Hole Positions")
    for x, y in centers:
        p = sk.add_point(x, y, fixed=True)
        if not points:
            sk.add_circle(p, 1.0, construction=True)
    return SketchFeature(sid, "Hole Positions", plane, sk, face_ref=face_ref)


def hole(**kwargs) -> HoleFeature:
    kwargs.setdefault("diameter", Length.from_mm(3.4))
    data = {k: (Length.from_mm(v) if k in _LENGTHS and isinstance(v, (int, float)) else v) for k, v in kwargs.items()}
    if isinstance(data.get("csk_angle"), (int, float)):
        data["csk_angle"] = Angle.from_degrees(data["csk_angle"])
    return HoleFeature(id="hole_1", name="Hole 1", sketch_id="sk_holes", **data)


_LENGTHS = ("diameter", "depth", "cbore_diameter", "cbore_depth", "csk_diameter")


def add_hole(doc: PartDocument, centers, feat: HoleFeature, plane: SketchPlane | None = None, **sk_kwargs):
    doc.add_feature(centers_sketch(centers, plane or SketchPlane.XY(10.0), **sk_kwargs))
    doc.add_feature(feat)
    return doc


def removed_volume(doc: PartDocument, thickness: float = 10.0) -> float:
    res = doc.rebuild()
    st = status(res, "hole_1")
    assert st.success, st.message
    assert res.metrics.is_valid
    return plate_volume(thickness) - res.metrics.volume_mm3


def cyl(d: float, h: float) -> float:
    return math.pi * (0.5 * d) ** 2 * h


def cone(r0: float, r1: float, h: float) -> float:
    """Frustum volume."""
    return math.pi * h * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0


def watertight(shape) -> None:
    _, mesh = tessellate_shape(shape)
    rep = validate_mesh(mesh)
    assert rep.is_watertight and rep.is_manifold, rep.issues


def face_types(shape) -> list[str]:
    return [inspect_face(shape, i).surface_type for i in range(len(get_indexed_faces(shape)))]


# ----------------------------------------------------------------------------------------------------------------------
# Analytic volumes
# ----------------------------------------------------------------------------------------------------------------------


def test_blind_simple_hole_volume_and_one_wall():
    doc = add_hole(plate_doc(), [(20.0, 15.0)], hole(depth=6.0))
    assert removed_volume(doc) == pytest.approx(cyl(3.4, 6.0), rel=1e-6)
    shape = doc.rebuild().shape
    types = face_types(shape)
    assert types.count("Cylinder") == 1  # one cylindrical wall, no slivers
    assert len(types) == 6 + 2  # plate + wall + flat floor
    st = status(doc.rebuild(), "hole_1")
    assert st.message.startswith("Cut 1 hole(s)") and st.warning == ""


def test_counterbore_volume():
    feat = hole(depth=8.0, hole_type=HoleType.COUNTERBORE, cbore_diameter=6.5, cbore_depth=3.3)
    doc = add_hole(plate_doc(), [(20.0, 15.0)], feat)
    assert removed_volume(doc) == pytest.approx(cyl(6.5, 3.3) + cyl(3.4, 8.0 - 3.3), rel=1e-6)
    types = face_types(doc.rebuild().shape)
    assert types.count("Cylinder") == 2 and len(types) == 6 + 4  # two walls, cbore floor, hole floor


def test_countersink_cone_frustum_volume():
    feat = hole(depth=8.0, hole_type=HoleType.COUNTERSINK, csk_diameter=6.92, csk_angle=90.0)
    h = (6.92 - 3.4) / 2.0  # 90 deg: depth = radial step
    assert countersink_depth_mm(feat) == pytest.approx(h)
    doc = add_hole(plate_doc(), [(20.0, 15.0)], feat)
    assert removed_volume(doc) == pytest.approx(cone(3.46, 1.7, h) + cyl(3.4, 8.0 - h), rel=1e-6)
    types = face_types(doc.rebuild().shape)
    assert types.count("Cone") == 1 and types.count("Cylinder") == 1


def test_countersink_other_angle():
    feat = hole(depth=8.0, hole_type=HoleType.COUNTERSINK, csk_diameter=6.0, csk_angle=120.0)
    h = (3.0 - 1.7) / math.tan(math.radians(60.0))
    doc = add_hole(plate_doc(), [(20.0, 15.0)], feat)
    assert removed_volume(doc) == pytest.approx(cone(3.0, 1.7, h) + cyl(3.4, 8.0 - h), rel=1e-6)


def test_drill_point_volume():
    feat = hole(diameter=5.0, depth=6.0, drill_point=True)
    tip = 2.5 / math.tan(math.radians(DRILL_POINT_DEG / 2.0))
    assert drill_point_depth_mm(5.0) == pytest.approx(tip)
    doc = add_hole(plate_doc(), [(20.0, 15.0)], feat)
    assert removed_volume(doc) == pytest.approx(cyl(5.0, 6.0) + cone(2.5, 0.0, tip), rel=1e-6)
    types = face_types(doc.rebuild().shape)
    assert types.count("Cone") == 1 and types.count("Cylinder") == 1


def test_several_holes_and_points_and_overlapping_holes():
    centers = [(8.0, 8.0), (32.0, 8.0), (32.0, 22.0), (8.0, 22.0)]
    doc = add_hole(plate_doc(), centers, hole(depth=5.0), points=True)
    assert removed_volume(doc) == pytest.approx(4 * cyl(3.4, 5.0), rel=1e-6)
    assert status(doc.rebuild(), "hole_1").message.startswith("Cut 4 hole(s)")

    # Two overlapping holes (centres 2 mm apart, diameter 3.4) are fused: lens counted once
    doc = add_hole(plate_doc(), [(20.0, 15.0), (22.0, 15.0)], hole(depth=5.0))
    d, r = 2.0, 1.7
    lens = 2 * r * r * math.acos(d / (2 * r)) - 0.5 * d * math.sqrt(4 * r * r - d * d)
    assert removed_volume(doc) == pytest.approx((2 * math.pi * r * r - lens) * 5.0, rel=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
# Through All, both directions
# ----------------------------------------------------------------------------------------------------------------------


def test_through_all_reverse_from_the_top():
    feat = hole(extent=ExtrudeExtent.THROUGH_ALL, hole_type=HoleType.COUNTERBORE, cbore_diameter=6.5, cbore_depth=3.3)
    doc = add_hole(plate_doc(), [(20.0, 15.0)], feat)
    assert removed_volume(doc) == pytest.approx(cyl(6.5, 3.3) + cyl(3.4, 10.0 - 3.3), rel=1e-6)
    res = doc.rebuild()
    assert res.metrics.bbox_min_mm[2] == pytest.approx(0.0, abs=1e-6)  # nothing below the plate
    types = face_types(res.shape)
    assert types.count("Cylinder") == 2 and len(types) == 6 + 3


def test_through_all_normal_from_the_bottom():
    feat = hole(extent=ExtrudeExtent.THROUGH_ALL, direction=ExtrudeDirection.NORMAL)
    doc = add_hole(plate_doc(), [(20.0, 15.0)], feat, plane=SketchPlane.XY(0.0))
    assert removed_volume(doc) == pytest.approx(cyl(3.4, 10.0), rel=1e-6)


def test_through_all_from_a_datum_plane_inside_the_body_cuts_one_side_only():
    for direction, kept_half in ((ExtrudeDirection.NORMAL, 4.0), (ExtrudeDirection.REVERSE, 6.0)):
        feat = hole(extent=ExtrudeExtent.THROUGH_ALL, direction=direction)
        doc = add_hole(plate_doc(), [(20.0, 15.0)], feat, plane=SketchPlane.XY(4.0))
        # NORMAL cuts z = 4 .. 10, REVERSE z = 0 .. 4
        assert removed_volume(doc) == pytest.approx(cyl(3.4, 10.0 - kept_half), rel=1e-6)


def test_through_all_countersink_deeper_than_a_thin_plate():
    feat = hole(extent=ExtrudeExtent.THROUGH_ALL, hole_type=HoleType.COUNTERSINK, csk_diameter=10.0, csk_angle=90.0)
    doc = add_hole(plate_doc(2.0), [(20.0, 15.0)], feat, plane=SketchPlane.XY(2.0))
    # cone 3.3 mm deep, plate 2 mm: the frustum from r = 5 to r = 3 only
    assert removed_volume(doc, 2.0) == pytest.approx(cone(5.0, 3.0, 2.0), rel=1e-6)


def test_drill_point_is_ignored_for_through_all():
    feat = hole(extent=ExtrudeExtent.THROUGH_ALL, drill_point=True)
    validate_hole(feat)  # no error
    doc = add_hole(plate_doc(), [(20.0, 15.0)], feat)
    assert removed_volume(doc) == pytest.approx(cyl(3.4, 10.0), rel=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
# Face sketch follows its face
# ----------------------------------------------------------------------------------------------------------------------


def top_face_ref(doc: PartDocument):
    res = doc.rebuild()
    for i in range(len(get_indexed_faces(res.shape))):
        info = inspect_face(res.shape, i)
        if info.normal is not None and info.surface_type == "Plane" and info.normal[2] > 0.999:
            ref = res.face_ref(i)
            assert ref is not None and ref.role == "end_cap"
            return ref
    raise AssertionError("no top face")


def test_hole_on_a_face_sketch_follows_the_plate_thickness():
    doc = plate_doc(5.0)
    ref = top_face_ref(doc)
    doc.add_feature(centers_sketch([(20.0, 15.0)], ref.fallback_plane, face_ref=ref))
    sk_feat = doc.get_feature("sk_holes")
    target = doc.rebuild().bodies["Main"]
    assert default_direction(sk_feat, target) == ExtrudeDirection.REVERSE  # face sketch: into the body
    doc.add_feature(hole(depth=3.0, drill_point=True))
    tip = drill_point_depth_mm(3.4)
    assert removed_volume(doc, 5.0) == pytest.approx(cyl(3.4, 3.0) + cone(1.7, 0.0, tip), rel=1e-6)

    doc.get_feature("ex_plate").distance = Length.from_mm(8.0)
    res = doc.rebuild()
    assert status(res, "hole_1").success
    assert res.metrics.bbox_max_mm[2] == pytest.approx(8.0)
    assert plate_volume(8.0) - res.metrics.volume_mm3 == pytest.approx(cyl(3.4, 3.0) + cone(1.7, 0.0, tip), rel=1e-6)
    assert face_types(res.shape).count("Cylinder") == 1

    doc.get_feature("hole_1").extent = ExtrudeExtent.THROUGH_ALL
    assert removed_volume(doc, 8.0) == pytest.approx(cyl(3.4, 8.0), rel=1e-6)


def test_hole_floor_position_follows_the_face():
    from cad_core.modeling.solid_ops import _linear_range

    doc = plate_doc(5.0)
    ref = top_face_ref(doc)
    doc.add_feature(centers_sketch([(20.0, 15.0)], ref.fallback_plane, face_ref=ref))
    doc.add_feature(hole(depth=3.0))
    doc.get_feature("ex_plate").distance = Length.from_mm(8.0)
    doc.get_feature("hole_1").suppressed = True  # the body before the hole; the rebuild moves the sketch's plane
    res = doc.rebuild()
    sk_feat = doc.get_feature("sk_holes")
    assert sk_feat.plane.origin_mm[2] == pytest.approx(8.0)
    hb = build_hole(sk_feat, doc.get_feature("hole_1"), res.bodies["Main"])
    zmin, zmax = _linear_range(hb.tool, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert zmin == pytest.approx(5.0, abs=1e-6) and zmax == pytest.approx(8.0, abs=1e-6)


# ----------------------------------------------------------------------------------------------------------------------
# Misses
# ----------------------------------------------------------------------------------------------------------------------


def test_some_holes_miss_the_body_is_a_warning():
    centers = [(10.0, 10.0), (30.0, 10.0), (60.0, 10.0), (-20.0, 50.0)]
    doc = add_hole(plate_doc(), centers, hole(depth=5.0))
    res = doc.rebuild()
    st = status(res, "hole_1")
    assert st.success and "2 of 4 holes miss the body" in st.warning
    assert st.message.startswith("Cut 2 hole(s)")
    assert plate_volume() - res.metrics.volume_mm3 == pytest.approx(2 * cyl(3.4, 5.0), rel=1e-6)


def test_all_holes_miss_is_an_error():
    doc = add_hole(plate_doc(), [(60.0, 10.0), (-20.0, 50.0)], hole(depth=5.0))
    st = status(doc.rebuild(), "hole_1")
    assert not st.success and "None of the holes touch the body" in st.message


def test_wrong_direction_misses():
    # on the top face, going up (NORMAL): the tool only touches the plate
    for extent in (ExtrudeExtent.BLIND, ExtrudeExtent.THROUGH_ALL):
        feat = hole(depth=5.0, extent=extent, direction=ExtrudeDirection.NORMAL)
        doc = add_hole(plate_doc(), [(20.0, 15.0)], feat)
        st = status(doc.rebuild(), "hole_1")
        assert not st.success and "hole direction" in st.message


def test_no_body_and_no_centres_are_errors():
    sk = centers_sketch([(1.0, 1.0)], SketchPlane.XY())
    with pytest.raises(FeatureError, match="needs a body"):
        build_hole(sk, hole(), None)
    empty = SketchFeature("sk_holes", "Empty", SketchPlane.XY(), Sketch(id="sk_holes"))
    target = plate_doc().rebuild().bodies["Main"]
    with pytest.raises(FeatureError, match="no hole positions"):
        build_hole(empty, hole(), target)
    doc = PartDocument(name="Nothing")
    add_hole(doc, [(1.0, 1.0)], hole())
    st = status(doc.rebuild(), "hole_1")
    assert not st.success and "needs a body" in st.message


# ----------------------------------------------------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(diameter=0.0), "hole diameter must be greater than zero"),
        (dict(depth=0.0), "hole depth must be greater than zero"),
        (dict(extent=ExtrudeExtent.UP_TO_FACE), "either Blind"),
        (dict(direction=ExtrudeDirection.SYMMETRIC), "goes one way"),
        (dict(hole_type=HoleType.COUNTERBORE), "needs the counterbore diameter and depth"),
        (dict(hole_type=HoleType.COUNTERBORE, cbore_diameter=6.0), "needs the counterbore diameter and depth"),
        (dict(hole_type=HoleType.COUNTERBORE, cbore_depth=2.0), "needs the counterbore diameter and depth"),
        (dict(hole_type=HoleType.COUNTERBORE, cbore_diameter=3.4, cbore_depth=2.0), "counterbore diameter"),
        (dict(hole_type=HoleType.COUNTERBORE, cbore_diameter=6.0, cbore_depth=0.0), "counterbore depth must be"),
        (dict(hole_type=HoleType.COUNTERBORE, cbore_diameter=6.0, cbore_depth=-1.0), "counterbore depth must be"),
        (dict(hole_type=HoleType.COUNTERBORE, cbore_diameter=6.0, cbore_depth=10.0), "less than the hole depth"),
        (dict(hole_type=HoleType.COUNTERBORE, cbore_diameter=6.0, cbore_depth=12.0), "less than the hole depth"),
        (dict(hole_type=HoleType.COUNTERSINK), "needs the countersink diameter"),
        (dict(hole_type=HoleType.COUNTERSINK, csk_diameter=3.0), "countersink diameter"),
        (dict(hole_type=HoleType.COUNTERSINK, csk_diameter=6.0, csk_angle=0.0), "between 0 and 180"),
        (dict(hole_type=HoleType.COUNTERSINK, csk_diameter=6.0, csk_angle=180.0), "between 0 and 180"),
        (dict(hole_type=HoleType.COUNTERSINK, csk_diameter=6.0, csk_angle=-30.0), "between 0 and 180"),
        (dict(hole_type=HoleType.COUNTERSINK, csk_diameter=30.0, csk_angle=90.0), "deeper than the hole"),
        (dict(hole_type=HoleType.COUNTERSINK, csk_diameter=6.0, csk_angle=10.0), "deeper than the hole"),
    ],
)
def test_validation_errors(kwargs, match):
    kwargs.setdefault("depth", 10.0)
    feat = hole(**kwargs)
    with pytest.raises(FeatureError, match=match):
        validate_hole(feat)
    # the rebuild reports the same plain message
    doc = add_hole(plate_doc(), [(20.0, 15.0)], feat)
    st = status(doc.rebuild(), "hole_1")
    assert not st.success and FeatureError.__name__ not in st.message


def test_validation_accepts_through_all_with_deep_counterbore_and_ignores_unused_values():
    validate_hole(hole(extent=ExtrudeExtent.THROUGH_ALL, hole_type=HoleType.COUNTERBORE,
                       cbore_diameter=6.0, cbore_depth=50.0))
    validate_hole(hole(extent=ExtrudeExtent.THROUGH_ALL, hole_type=HoleType.COUNTERSINK,
                       csk_diameter=30.0, csk_angle=10.0))
    # counterbore values on a simple hole / countersink hole are ignored
    validate_hole(hole(cbore_diameter=1.0, cbore_depth=-1.0, csk_diameter=1.0))
    validate_hole(hole(hole_type=HoleType.COUNTERSINK, csk_diameter=6.0, cbore_diameter=1.0))


# ----------------------------------------------------------------------------------------------------------------------
# Presets
# ----------------------------------------------------------------------------------------------------------------------


def test_every_preset_exists_and_fields_match():
    assert len(all_presets()) == len(SIZES) * len(FITS) + len(US_SIZES) * len(US_FITS)
    for size in SIZES:
        clear = [hole_preset(size, f).diameter_mm for f in ("close", "normal", "loose")]
        assert clear == sorted(clear) and len(set(clear)) == 3
        assert hole_preset(size, "tap").diameter_mm < clear[0]
        for fit in FITS:
            p = hole_preset(size, fit)
            assert (p.size, p.fit) == (size, fit)
            assert p.cbore_diameter_mm > p.diameter_mm and p.cbore_depth_mm > 0
            assert p.csk_diameter_mm > p.diameter_mm and p.csk_angle_deg == 90.0
            assert (p.depth_mm is not None) == (fit == "insert")
            for ht in HoleType:
                fields = preset_fields(size, fit, ht)
                assert fields["standard"] == "iso_metric" and fields["size"] == size and fields["fit"] == fit
                assert ("cbore_diameter" in fields) == ("cbore_depth" in fields) == (ht == HoleType.COUNTERBORE)
                assert ("csk_diameter" in fields) == ("csk_angle" in fields) == (ht == HoleType.COUNTERSINK)
                assert ("depth" in fields) == (fit == "insert")
                feat = hole(hole_type=ht, depth=10.0)
                for k, v in fields.items():
                    if k in _LENGTHS:
                        v = Length.from_mm(v)
                    elif k == "csk_angle":
                        v = Angle.from_degrees(v)
                    setattr(feat, k, v)
                assert preset_matches(feat), (size, fit, ht)
                validate_hole(feat)  # every preset makes a valid hole (blind, 10 mm or the insert depth)
                feat.diameter = Length.from_mm(feat.diameter.mm + 0.01)
                assert not preset_matches(feat)


def test_preset_values_and_labels():
    assert hole_preset("M3", "normal").diameter_mm == 3.4
    assert hole_preset("M8", "loose").diameter_mm == 10.0
    assert hole_preset("M2.5", "tap").diameter_mm == 2.05
    p = hole_preset("M3", "insert")
    assert p.diameter_mm == 4.0 and p.depth_mm == pytest.approx(5.7 + INSERT_EXTRA_DEPTH_MM)
    assert hole_preset("M6", "close").cbore_diameter_mm == 11.0 and hole_preset("M6", "tap").cbore_depth_mm == 6.5
    assert hole_preset("M3", "close").csk_diameter_mm == pytest.approx(6.92)
    assert hole_preset("M2", "close").csk_diameter_mm == pytest.approx(4.0)
    assert size_label("M3", "normal") == "M3 clearance (normal)"
    assert size_label("M4", "tap") == "M4 tap drill"
    assert size_label("M5", "insert") == "M5 heat-set insert"
    assert fit_label("loose") == "clearance (loose)"
    with pytest.raises(KeyError):
        hole_preset("M7", "normal")
    with pytest.raises(KeyError):
        size_label("M3", "snug")
    assert not preset_matches(hole(standard="custom", size="M3", fit="normal"))
    assert not preset_matches(hole(standard="iso_metric", size="M7", fit="normal"))


def test_us_screw_sizes():
    """Published values: clearance drills, ASME B18.3 socket heads and flat heads (see ``hole_standards``)."""
    inch = 25.4
    assert US_SIZES == ("#2", "#4", "#6", "#8", "#10", "#12", '1/4"')
    assert [hole_preset("#10", f).diameter_mm for f in US_FITS] == pytest.approx([0.1960 * inch, 0.2055 * inch, 0.2210 * inch], abs=1e-3)
    assert [hole_preset("#12", f).diameter_mm for f in US_FITS] == pytest.approx([0.2210 * inch, 0.2344 * inch, 0.2500 * inch], abs=1e-3)
    ten = hole_preset("#10", "normal")
    assert ten.cbore_diameter_mm == pytest.approx(3 / 8 * inch) and ten.cbore_depth_mm > 0.190 * inch  # the head is 0.312 x 0.190
    assert ten.csk_diameter_mm > 0.411 * inch and ten.csk_angle_deg == 82.0
    assert hole_preset("#12", "normal").cbore_diameter_mm is None  # no #12 socket head screw is standard: its recess is not guessed
    assert hole_preset("#12", "normal").csk_diameter_mm > 0.412 * inch
    for size in US_SIZES:
        clear = [hole_preset(size, f).diameter_mm for f in US_FITS]
        assert clear == sorted(clear) and len(set(clear)) == 3 and fits_of(size) == US_FITS
        for fit in US_FITS:
            for ht in HoleType:
                fields = preset_fields(size, fit, ht)
                assert fields["standard"] == "us_inch"
                if ht == HoleType.COUNTERBORE and size == "#12":
                    assert "cbore_diameter" not in fields
                    continue
                feat = hole(hole_type=ht, depth=12.0)
                for k, v in fields.items():
                    setattr(feat, k, Length.from_mm(v) if k in _LENGTHS else Angle.from_degrees(v) if k == "csk_angle" else v)
                validate_hole(feat)
                assert preset_matches(feat)
    assert fits_of("M3") == tuple(FITS) and size_label("#10", "normal") == "#10 clearance (normal)"
    with pytest.raises(KeyError):
        hole_preset("#10", "tap")  # coarse or fine thread: not known


def test_every_preset_builds_on_a_plate():
    target = plate_doc(20.0).rebuild().bodies["Main"]
    sk = centers_sketch([(20.0, 15.0)], SketchPlane.XY(20.0))
    for size in SIZES:
        for fit in FITS:
            for ht in HoleType:
                feat = hole(hole_type=ht, depth=10.0)
                for k, v in preset_fields(size, fit, ht).items():
                    setattr(feat, k, Length.from_mm(v) if k in _LENGTHS else Angle.from_degrees(v)
                            if k == "csk_angle" else v)
                hb = build_hole(sk, feat, target)
                assert len(hb.centers_2d) == 1 and not hb.warning


# ----------------------------------------------------------------------------------------------------------------------
# JSON round trip, watertight result, description
# ----------------------------------------------------------------------------------------------------------------------


def test_json_round_trip_keeps_the_hole():
    feat = hole(
        depth=7.0, hole_type=HoleType.COUNTERBORE, cbore_diameter=6.5, cbore_depth=3.3, drill_point=True,
        standard="iso_metric", size="M3", fit="normal",
    )
    doc = add_hole(plate_doc(), [(10.0, 10.0), (30.0, 20.0)], feat)
    before = removed_volume(doc)
    doc2 = PartDocument.from_dict(json.loads(json.dumps(doc.to_dict())))
    again = doc2.get_feature("hole_1")
    assert isinstance(again, HoleFeature) and again.to_dict() == feat.to_dict()
    assert removed_volume(doc2) == pytest.approx(before, rel=1e-9)


def test_counterbored_and_countersunk_part_is_watertight():
    doc = plate_doc()
    doc.add_feature(centers_sketch([(8.0, 8.0), (32.0, 8.0)], SketchPlane.XY(10.0), sid="sk_a"))
    doc.add_feature(
        HoleFeature("hole_a", "Hole A", "sk_a", Length.from_mm(3.4), extent=ExtrudeExtent.THROUGH_ALL,
                    hole_type=HoleType.COUNTERBORE, cbore_diameter=Length.from_mm(6.5),
                    cbore_depth=Length.from_mm(3.3))
    )
    doc.add_feature(centers_sketch([(8.0, 22.0), (32.0, 22.0)], SketchPlane.XY(10.0), sid="sk_b"))
    doc.add_feature(
        HoleFeature("hole_b", "Hole B", "sk_b", Length.from_mm(3.4), depth=Length.from_mm(6.0),
                    hole_type=HoleType.COUNTERSINK, csk_diameter=Length.from_mm(6.92), drill_point=True)
    )
    res = doc.rebuild()
    assert all(s.success for s in res.feature_statuses), [s.message for s in res.feature_statuses]
    assert res.metrics.is_valid
    watertight(res.shape)
    types = face_types(res.shape)
    assert types.count("Cylinder") == 2 * 2 + 2 and types.count("Cone") == 2 + 2


def test_hole_on_a_tilted_face_is_clean():
    """A hole on a non-axis-aligned datum plane (through a rotated block): exact volume, watertight."""
    n = (0.0, -math.sqrt(0.5), math.sqrt(0.5))
    plane = SketchPlane(origin_mm=(0.0, 0.0, 0.0), normal=n, x_dir=(1.0, 0.0, 0.0), name="Tilted")
    sk = Sketch(id="sk_block", name="Block")
    sk.add_rectangle(-10.0, -10.0, 20.0, 20.0)
    doc = PartDocument(name="Tilted")
    doc.add_feature(SketchFeature("sk_block", "Block", plane, sk))
    doc.add_feature(ExtrudeFeature("ex_block", "Block", "sk_block", Length.from_mm(10.0),
                                   operation=OperationType.NEW_BODY))
    doc.add_feature(centers_sketch([(2.0, 3.0)], plane.offset(10.0)))
    doc.add_feature(hole(depth=6.0, hole_type=HoleType.COUNTERSINK, csk_diameter=6.0))
    res = doc.rebuild()
    assert status(res, "hole_1").success
    h = 1.3
    assert 4000.0 - res.metrics.volume_mm3 == pytest.approx(cone(3.0, 1.7, h) + cyl(3.4, 6.0 - h), rel=1e-6)
    watertight(res.shape)


def test_describe_hole():
    feat = hole(extent=ExtrudeExtent.THROUGH_ALL, hole_type=HoleType.COUNTERBORE, cbore_diameter=6.5,
                cbore_depth=3.3, standard="iso_metric", size="M3", fit="normal")
    assert describe_hole(feat, 4) == "4 x M3 clearance (normal), 3.4 mm, counterbore 6.5 mm x 3.3 mm, through all"
    inch = DocumentUnits(Unit.INCH)
    assert describe_hole(feat, 4, inch) == (
        "4 x M3 clearance (normal), 0.1339 in, counterbore 0.2559 in x 0.1299 in, through all"
    )
    feat.cbore_depth = Length.from_mm(3.0)  # no longer the preset
    assert describe_hole(feat).startswith("custom, 3.4 mm, counterbore 6.5 mm x 3 mm")
    feat = hole(diameter=5.0, depth=8.0, drill_point=True)
    assert describe_hole(feat, units=DocumentUnits()) == "custom, 5 mm, 8 mm deep, drill point"
    feat = hole(hole_type=HoleType.COUNTERSINK, csk_diameter=6.92, depth=6.0)
    assert describe_hole(feat, 1) == "1 x custom, 3.4 mm, countersink 6.92 mm x 90 deg, 6 mm deep"


# ----------------------------------------------------------------------------------------------------------------------
# Default direction, hole centres
# ----------------------------------------------------------------------------------------------------------------------


def test_default_direction_for_datum_sketches():
    target = plate_doc().rebuild().bodies["Main"]  # z = 0 .. 10
    above = centers_sketch([(20.0, 15.0)], SketchPlane.XY(15.0))
    below = centers_sketch([(20.0, 15.0)], SketchPlane.XY(-5.0))
    inside = centers_sketch([(20.0, 15.0)], SketchPlane.XY(4.0))
    on_bottom = centers_sketch([(20.0, 15.0)], SketchPlane.XY(0.0))
    on_top = centers_sketch([(20.0, 15.0)], SketchPlane.XY(10.0))
    assert default_direction(above, target) == ExtrudeDirection.REVERSE
    assert default_direction(below, target) == ExtrudeDirection.NORMAL
    assert default_direction(inside, target) == ExtrudeDirection.REVERSE
    assert default_direction(on_bottom, target) == ExtrudeDirection.NORMAL
    assert default_direction(on_top, target) == ExtrudeDirection.REVERSE
    assert default_direction(below, None) == ExtrudeDirection.REVERSE
    # a centre off the body: falls back to where the body is along the normal
    off = centers_sketch([(100.0, 100.0)], SketchPlane.XY(-5.0))
    assert default_direction(off, target) == ExtrudeDirection.NORMAL
    # no centres at all: same fallback
    assert default_direction(SketchFeature("e", "E", SketchPlane.XY(-5.0), Sketch(id="e")), target) == (
        ExtrudeDirection.NORMAL
    )
    # a flipped datum plane (normal -Z) below the body: the body is on its - side
    flipped = SketchPlane(origin_mm=(0.0, 0.0, -5.0), normal=(0.0, 0.0, -1.0), x_dir=(1.0, 0.0, 0.0))
    assert default_direction(centers_sketch([(20.0, -15.0)], flipped), target) == ExtrudeDirection.REVERSE


def test_default_direction_hole_goes_into_the_body():
    """The direction default_direction picks makes a hole that cuts (from below and from above)."""
    for z in (-5.0, 15.0):
        doc = plate_doc()
        sk = centers_sketch([(20.0, 15.0)], SketchPlane.XY(z))
        direction = default_direction(sk, doc.rebuild().bodies["Main"])
        doc.add_feature(sk)
        doc.add_feature(hole(extent=ExtrudeExtent.THROUGH_ALL, direction=direction))
        assert removed_volume(doc) == pytest.approx(cyl(3.4, 10.0), rel=1e-6)


def test_hole_centers_contract():
    sk = Sketch(id="s", name="S")
    a = sk.add_point(1.0, 2.0, fixed=True)
    sk.add_circle(a, 1.0)
    b = sk.add_point(5.0, 5.0)
    sk.add_circle(b, 2.0, construction=True)
    sk.add_point(7.0, 8.0)  # standalone
    sk.add_point(1.0, 2.0)  # duplicate of a circle centre
    p, q = sk.add_point(0.0, 10.0), sk.add_point(10.0, 10.0)
    sk.add_line(p, q)  # line ends are not centres
    feat = SketchFeature("s", "S", SketchPlane.XY(), sk)
    assert hole_centers(feat) == [(1.0, 2.0), (5.0, 5.0), (7.0, 8.0)]


def test_build_hole_direct_matches_rebuild_cut():
    doc = plate_doc()
    target = doc.rebuild().bodies["Main"]
    sk = centers_sketch([(20.0, 15.0)], SketchPlane.XY(10.0))
    hb = build_hole(sk, hole(depth=4.0), target)
    out = analyze_shape(boolean_cut(target, hb.tool))
    assert plate_volume() - out.volume_mm3 == pytest.approx(cyl(3.4, 4.0), rel=1e-6)
    assert hb.centers_2d == [(20.0, 15.0)] and hb.warning == ""


# ----------------------------------------------------------------------------------------------------------------------
# Inclined face sketches (fix round)
# ----------------------------------------------------------------------------------------------------------------------

WEDGE_N = (10.0 / math.hypot(10.0, 40.0), 0.0, 40.0 / math.hypot(10.0, 40.0))  # ~(0.243, 0, 0.970)


def wedge_doc(width: float = 30.0) -> PartDocument:
    """A wedge: on XZ the profile (0,0)-(40,0)-(40,5)-(0,15), extruded ``width`` along -Y (``ex_wedge``). Its sloped
    top face has the outward normal ``WEDGE_N``."""
    sk = Sketch(id="sk_wedge", name="Wedge Sketch")
    pts = [sk.add_point(x, z, fixed=True) for x, z in ((0.0, 0.0), (40.0, 0.0), (40.0, 5.0), (0.0, 15.0))]
    for i in range(4):
        sk.add_line(pts[i], pts[(i + 1) % 4])
    doc = PartDocument(name="Wedge")
    doc.add_feature(SketchFeature("sk_wedge", "Wedge Sketch", SketchPlane.XZ(), sk))
    doc.add_feature(
        ExtrudeFeature("ex_wedge", "Wedge", "sk_wedge", Length.from_mm(width), operation=OperationType.NEW_BODY)
    )
    return doc


def tilted_block_doc(height: float = 10.0) -> PartDocument:
    """A 20 x 20 block on a plane tilted to the normal ``WEDGE_N`` through the origin, extruded ``height`` along it
    (``ex_block``): its top end cap is an inclined face that moves when ``height`` changes."""
    plane = SketchPlane(origin_mm=(0.0, 0.0, 0.0), normal=WEDGE_N, x_dir=(1.0, 0.0, 0.0), name="Tilted")
    sk = Sketch(id="sk_block", name="Block")
    sk.add_rectangle(-10.0, -10.0, 20.0, 20.0)
    doc = PartDocument(name="Tilted Block")
    doc.add_feature(SketchFeature("sk_block", "Block", plane, sk))
    doc.add_feature(
        ExtrudeFeature("ex_block", "Block", "sk_block", Length.from_mm(height), operation=OperationType.NEW_BODY)
    )
    return doc


def face_ref_with_normal(doc: PartDocument, normal):
    res = doc.rebuild()
    for i in range(len(get_indexed_faces(res.shape))):
        info = inspect_face(res.shape, i)
        if info.surface_type == "Plane" and info.normal is not None and math.dist(info.normal, normal) < 1e-6:
            ref = res.face_ref(i)
            assert ref is not None and ref.is_linked
            return ref
    raise AssertionError(f"no face with normal {normal}")


def sketch_on_face(doc: PartDocument, ref, world_points) -> SketchFeature:
    """A face-linked hole sketch (as Sketch on Face makes it) with a construction circle at each world point."""
    plane = ref.fallback_plane
    centers = [tuple(map(float, plane.to_local([p])[0][:2])) for p in world_points]
    sk_feat = centers_sketch(centers, plane, face_ref=ref)
    doc.add_feature(sk_feat)
    return sk_feat


def inclined_cases():
    r, rc, hc, rk = 1.7, 3.25, 3.3, 3.46
    hk = rk - r
    tip = drill_point_depth_mm(3.4)
    return {
        "simple": (dict(depth=4.0), lambda length: cyl(3.4, 4.0)),
        "drill_point": (dict(depth=4.0, drill_point=True), lambda length: cyl(3.4, 4.0) + cone(r, 0.0, tip)),
        "cbore_through": (
            dict(extent=ExtrudeExtent.THROUGH_ALL, hole_type=HoleType.COUNTERBORE, cbore_diameter=6.5,
                 cbore_depth=hc),
            lambda length: cyl(2 * rc, hc) + cyl(3.4, length - hc),
        ),
        "csk_through": (
            dict(extent=ExtrudeExtent.THROUGH_ALL, hole_type=HoleType.COUNTERSINK, csk_diameter=2 * rk,
                 csk_angle=90.0),
            lambda length: cone(rk, r, hk) + cyl(3.4, length - hk),
        ),
    }


@pytest.mark.parametrize("case", ["simple", "drill_point", "cbore_through", "csk_through"])
def test_hole_on_an_inclined_wedge_face(case):
    """Sketch on the sloped top face of a wedge; Through All exits through the flat (oblique to the axis) bottom:
    an obliquely cut cylinder has the volume of a straight one of its axis length."""
    kwargs, expected = inclined_cases()[case]
    for width in (30.0, 40.0):  # the producing extrude's distance changes: the hole stays right
        doc = wedge_doc(30.0)
        ref = face_ref_with_normal(doc, WEDGE_N)
        top = (20.0, -15.0, 10.0)  # on the sloped face (z = 15 - x / 4)
        sk_feat = sketch_on_face(doc, ref, [top])
        assert default_direction(sk_feat, doc.rebuild().bodies["Main"]) == ExtrudeDirection.REVERSE
        doc.add_feature(hole(**kwargs))
        doc.get_feature("ex_wedge").distance = Length.from_mm(width)
        res = doc.rebuild()
        st = status(res, "hole_1")
        assert st.success and not st.warning, st.message
        assert res.metrics.is_valid
        wedge_volume = 0.5 * (15.0 + 5.0) * 40.0 * width
        axis_length = 10.0 / WEDGE_N[2]  # from the face down to z = 0 along the axis
        assert wedge_volume - res.metrics.volume_mm3 == pytest.approx(expected(axis_length), rel=1e-6)
        watertight(res.shape)


@pytest.mark.parametrize("case", ["simple", "drill_point", "cbore_through", "csk_through"])
def test_hole_on_an_inclined_end_cap_follows_the_extrude(case):
    kwargs, expected = inclined_cases()[case]
    doc = tilted_block_doc(10.0)
    ref = face_ref_with_normal(doc, WEDGE_N)
    assert ref.role == "end_cap"
    top = tuple(10.0 * c for c in WEDGE_N)  # the cap's centre
    sketch_on_face(doc, ref, [top])
    doc.add_feature(hole(**kwargs))
    for height in (10.0, 14.0):
        doc.get_feature("ex_block").distance = Length.from_mm(height)
        res = doc.rebuild()
        st = status(res, "hole_1")
        assert st.success and not st.warning, st.message
        assert res.metrics.is_valid
        assert 400.0 * height - res.metrics.volume_mm3 == pytest.approx(expected(height), rel=1e-6)
        watertight(res.shape)
        # the hole starts on the moved face: the deepest point of the hole tool is measured from it
        sk_feat = doc.get_feature("sk_holes")
        assert sk_feat.plane.signed_distance((0.0, 0.0, 0.0)) == pytest.approx(-height)


# ----------------------------------------------------------------------------------------------------------------------
# Hit test, grouping, performance (fix round)
# ----------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def common_calls(monkeypatch):
    """Count the boolean commons the hit test runs (the fast point test should make most unnecessary)."""
    import cad_core.modeling.hole_ops as hole_ops

    calls: list[int] = []
    real = hole_ops.BRepAlgoAPI_Common

    def counting(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(hole_ops, "BRepAlgoAPI_Common", counting)
    return calls


def test_holes_inside_the_body_need_no_boolean_common(common_calls):
    centers = [(5.0 + 5.0 * i, 5.0 + 5.0 * j) for i in range(7) for j in range(5)]
    doc = add_hole(plate_doc(), centers, hole(diameter=1.0, depth=3.0))
    assert removed_volume(doc) == pytest.approx(35 * cyl(1.0, 3.0), rel=1e-6)
    assert common_calls == []


def test_hole_whose_axis_is_in_a_void_still_hits(common_calls):
    """A big hole around an existing smaller through hole: its axis is in the void, the common decides."""
    doc = add_hole(plate_doc(), [(20.0, 15.0)], hole(diameter=2.0, extent=ExtrudeExtent.THROUGH_ALL))
    doc.add_feature(centers_sketch([(20.0, 15.0)], SketchPlane.XY(10.0), sid="sk_big"))
    doc.add_feature(HoleFeature("hole_big", "Big", "sk_big", Length.from_mm(6.0), depth=Length.from_mm(4.0)))
    res = doc.rebuild()
    assert status(res, "hole_big").success and not status(res, "hole_big").warning
    assert plate_volume() - res.metrics.volume_mm3 == pytest.approx(cyl(2.0, 6.0) + cyl(6.0, 4.0), rel=1e-6)
    assert len(common_calls) == 1


def test_a_failed_common_counts_as_a_hit(monkeypatch):
    import cad_core.modeling.hole_ops as hole_ops

    class Broken:
        def __init__(self, *args):
            pass

        def SetFuzzyValue(self, v):
            pass

        def Build(self):
            pass

        def IsDone(self):
            return False

    monkeypatch.setattr(hole_ops, "BRepAlgoAPI_Common", Broken)
    doc = add_hole(plate_doc(), [(20.0, 15.0)], hole(diameter=2.0, extent=ExtrudeExtent.THROUGH_ALL))
    doc.add_feature(centers_sketch([(20.0, 15.0)], SketchPlane.XY(10.0), sid="sk_big"))
    doc.add_feature(HoleFeature("hole_big", "Big", "sk_big", Length.from_mm(6.0), depth=Length.from_mm(4.0)))
    res = doc.rebuild()
    st = status(res, "hole_big")
    assert st.success and not st.warning  # kept: the real cut decides
    assert plate_volume() - res.metrics.volume_mm3 == pytest.approx(cyl(2.0, 6.0) + cyl(6.0, 4.0), rel=1e-6)

    def raising(*args):
        raise RuntimeError("kernel failure")

    monkeypatch.setattr(hole_ops, "BRepAlgoAPI_Common", raising)
    st = status(doc.rebuild(), "hole_big")
    assert st.success and not st.warning


def test_overlapping_holes_are_fused_per_group():
    from cad_core.modeling.hole_ops import _groups

    pts = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (1.0, 0.0, 0.0), (11.0, 0.0, 0.0), (5.5, 0.0, 0.0), (30.0, 0.0, 0.0)]
    assert _groups(pts, 1.5) == [[0, 2], [1, 3], [4], [5]]
    assert _groups(pts, 4.6) == [[0, 1, 2, 3, 4], [5]]  # transitive: 2 - 4 - 1

    # a chain of 3 overlapping holes, an overlapping pair and a single hole
    d, r = 2.0, 1.7
    lens = 2 * r * r * math.acos(d / (2 * r)) - 0.5 * d * math.sqrt(4 * r * r - d * d)
    centers = [(5.0, 5.0), (7.0, 5.0), (9.0, 5.0), (5.0, 20.0), (7.0, 20.0), (30.0, 15.0)]
    doc = add_hole(plate_doc(), centers, hole(depth=5.0))
    one = math.pi * r * r
    expected = (3 * one - 2 * lens) + (2 * one - lens) + one  # the chain's end holes are 4 mm apart: no overlap
    assert removed_volume(doc) == pytest.approx(expected * 5.0, rel=1e-6)
    watertight(doc.rebuild().shape)


def bossed_plate_doc() -> PartDocument:
    """A 200 x 200 x 10 plate with 100 square bosses on top (506 faces)."""
    sk = Sketch(id="sk_plate", name="Plate")
    sk.add_rectangle(0.0, 0.0, 200.0, 200.0)
    doc = PartDocument(name="Bossed")
    doc.add_feature(SketchFeature("sk_plate", "Plate", SketchPlane.XY(), sk))
    doc.add_feature(ExtrudeFeature("ex_plate", "Plate", "sk_plate", Length.from_mm(10.0),
                                   operation=OperationType.NEW_BODY))
    sk2 = Sketch(id="sk_boss", name="Bosses")
    for i in range(10):
        for j in range(10):
            sk2.add_rectangle(5.0 + 20.0 * i, 5.0 + 20.0 * j, 4.0, 4.0)
    doc.add_feature(SketchFeature("sk_boss", "Bosses", SketchPlane.XY(10.0), sk2))
    doc.add_feature(ExtrudeFeature("ex_boss", "Bosses", "sk_boss", Length.from_mm(3.0), operation=OperationType.ADD))
    return doc


@pytest.mark.slow
def test_many_holes_build_fast(common_calls):
    import time

    target = bossed_plate_doc().rebuild().bodies["Main"]
    assert len(get_indexed_faces(target)) > 400

    sk = centers_sketch([(15.0 + 20.0 * i, 15.0 + 20.0 * j) for i in range(10) for j in range(10)],
                        SketchPlane.XY(10.0))
    t0 = time.perf_counter()
    hb = build_hole(sk, hole(diameter=1.0, depth=3.0), target)
    separate = time.perf_counter() - t0
    assert len(hb.centers_2d) == 100 and common_calls == []

    row = centers_sketch([(2.0 + 1.9 * i, 1.5) for i in range(100)], SketchPlane.XY(10.0))
    t0 = time.perf_counter()
    hb = build_hole(row, hole(diameter=2.0, depth=3.0), target)
    overlapping = time.perf_counter() - t0
    assert len(hb.centers_2d) == 100 and common_calls == []
    # measured ~0.08 s and ~0.35 s (before the fix round: ~5.7 s and ~13 s); generous bounds for slow machines
    assert separate < 3.0 and overlapping < 5.0, (separate, overlapping)
