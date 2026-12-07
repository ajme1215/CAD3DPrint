"""Phase 3B solid operations (slice S1): extrude extents, draft and revolve directions, checked analytically."""

from __future__ import annotations

import math

import pytest

from cad_core import Sketch, SketchPlane
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.features import ExtrudeDirection, ExtrudeExtent
from cad_core.modeling.operations import analyze_shape, boolean_cut, extrude_faces
from cad_core.modeling.solid_ops import extrude_profile, revolve_profile
from cad_core.sketch.wire_builder import sketch_to_faces

REL = 1e-6
D = ExtrudeDirection
E = ExtrudeExtent


# ----------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------


def _rect_sketch(cx: float, cy: float, w: float, h: float, hole_r: float | None = None) -> Sketch:
    sk = Sketch(id="sk", name="Rect")
    sk.add_rectangle(cx - 0.5 * w, cy - 0.5 * h, w, h)
    if hole_r is not None:
        c = sk.add_point(cx, cy, fixed=True)
        sk.add_circle(c, hole_r)
    return sk


def _circle_sketch(cx: float, cy: float, r: float) -> Sketch:
    sk = Sketch(id="sk", name="Circle")
    c = sk.add_point(cx, cy, fixed=True)
    sk.add_circle(c, r)
    return sk


def _faces(sk: Sketch, plane: SketchPlane):
    return sketch_to_faces(sk, plane)


def _check(shape):
    m = analyze_shape(shape)
    assert m.is_valid
    assert m.volume_mm3 > 0.0
    return m


def _frustum(h: float, a1: float, a2: float) -> float:
    return h / 3.0 * (a1 + a2 + math.sqrt(a1 * a2))


def _square_frustum(h: float, side: float, draft_deg: float) -> float:
    top = side - 2.0 * h * math.tan(math.radians(draft_deg))
    return _frustum(h, side * side, top * top)


def _inclined_plane(origin, tilt_deg: float) -> SketchPlane:
    """A plane through ``origin`` tilted about world Y: z rises with x at tan(tilt)."""
    t = math.radians(tilt_deg)
    return SketchPlane(origin_mm=origin, normal=(-math.sin(t), 0.0, math.cos(t)), x_dir=(1.0, 0.0, 0.0))


def _box_40x40x30():
    xy = SketchPlane.XY()
    return extrude_faces(_faces(_rect_sketch(20.0, 20.0, 40.0, 40.0), xy), xy, 30.0)


BOTTOM_PLANE = SketchPlane(origin_mm=(0.0, 0.0, 0.0), normal=(0.0, 0.0, -1.0), x_dir=(1.0, 0.0, 0.0), name="Bottom")


# ----------------------------------------------------------------------------------------------------------------
# Blind
# ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("direction", "z_range"),
    [(D.NORMAL, (0.0, 5.0)), (D.REVERSE, (-5.0, 0.0)), (D.SYMMETRIC, (-2.5, 2.5))],
)
def test_blind_extrude_directions(direction, z_range):
    xy = SketchPlane.XY()
    shape = extrude_profile(_faces(_rect_sketch(0.0, 0.0, 20.0, 10.0), xy), xy, distance_mm=5.0, direction=direction)
    m = _check(shape)
    assert m.volume_mm3 == pytest.approx(20.0 * 10.0 * 5.0, rel=REL)
    assert m.bbox_min_mm[2] == pytest.approx(z_range[0], abs=1e-6)
    assert m.bbox_max_mm[2] == pytest.approx(z_range[1], abs=1e-6)


@pytest.mark.parametrize("distance", [0.0, -3.0])
def test_blind_non_positive_distance_is_feature_error(distance):
    xy = SketchPlane.XY()
    with pytest.raises(FeatureError, match="distance"):
        extrude_profile(_faces(_rect_sketch(0.0, 0.0, 20.0, 10.0), xy), xy, distance_mm=distance)


def test_empty_face_list_is_feature_error():
    with pytest.raises(FeatureError):
        extrude_profile([], SketchPlane.XY(), distance_mm=5.0)


# ----------------------------------------------------------------------------------------------------------------
# Draft
# ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("direction", "sign"), [(D.NORMAL, 1.0), (D.REVERSE, -1.0)])
def test_positive_draft_square_frustum(direction, sign):
    xy = SketchPlane.XY()
    shape = extrude_profile(
        _faces(_rect_sketch(0.0, 0.0, 20.0, 20.0), xy), xy, distance_mm=10.0, direction=direction, draft_deg=5.0
    )
    m = _check(shape)
    assert m.volume_mm3 == pytest.approx(_square_frustum(10.0, 20.0, 5.0), rel=REL)
    # Widest at the sketch plane: the footprint stays 20 x 20.
    assert m.bbox_min_mm[0] == pytest.approx(-10.0, abs=1e-6)
    assert m.bbox_max_mm[0] == pytest.approx(10.0, abs=1e-6)
    assert m.bbox_min_mm[2] == pytest.approx(min(0.0, sign * 10.0), abs=1e-6)
    assert m.bbox_max_mm[2] == pytest.approx(max(0.0, sign * 10.0), abs=1e-6)


def test_negative_draft_widens():
    xy = SketchPlane.XY()
    shape = extrude_profile(_faces(_rect_sketch(0.0, 0.0, 20.0, 20.0), xy), xy, distance_mm=10.0, draft_deg=-5.0)
    m = _check(shape)
    assert m.volume_mm3 == pytest.approx(_square_frustum(10.0, 20.0, -5.0), rel=REL)
    grow = 10.0 * math.tan(math.radians(5.0))
    assert m.bbox_max_mm[0] == pytest.approx(10.0 + grow, abs=1e-6)


def test_draft_symmetric_tapers_both_halves_away_from_sketch():
    xy = SketchPlane.XY()
    shape = extrude_profile(
        _faces(_rect_sketch(0.0, 0.0, 20.0, 20.0), xy), xy, distance_mm=10.0, direction=D.SYMMETRIC, draft_deg=5.0
    )
    m = _check(shape)
    assert m.volume_mm3 == pytest.approx(2.0 * _square_frustum(5.0, 20.0, 5.0), rel=REL)
    assert m.bbox_min_mm[2] == pytest.approx(-5.0, abs=1e-6)
    assert m.bbox_max_mm[2] == pytest.approx(5.0, abs=1e-6)
    assert m.bbox_max_mm[0] == pytest.approx(10.0, abs=1e-6)  # widest at the sketch plane


def test_draft_circle_is_cone_frustum():
    xy = SketchPlane.XY()
    shape = extrude_profile(_faces(_circle_sketch(0.0, 0.0, 5.0), xy), xy, distance_mm=10.0, draft_deg=10.0)
    m = _check(shape)
    r2 = 5.0 - 10.0 * math.tan(math.radians(10.0))
    assert m.volume_mm3 == pytest.approx(math.pi * 10.0 / 3.0 * (25.0 + r2 * r2 + 5.0 * r2), rel=REL)


def test_draft_hole_widens_with_positive_draft():
    xy = SketchPlane.XY()
    h, a = 10.0, 5.0
    faces = _faces(_rect_sketch(0.0, 0.0, 20.0, 20.0, hole_r=4.0), xy)
    m = _check(extrude_profile(faces, xy, distance_mm=h, draft_deg=a))
    r_top = 4.0 + h * math.tan(math.radians(a))  # the hole gets wider away from the sketch
    hole = math.pi * h / 3.0 * (16.0 + r_top * r_top + 4.0 * r_top)
    assert m.volume_mm3 == pytest.approx(_square_frustum(h, 20.0, a) - hole, rel=REL)
    # Negative draft: outer widens, hole narrows.
    m_neg = _check(extrude_profile(faces, xy, distance_mm=h, draft_deg=-a))
    r_top_neg = 4.0 - h * math.tan(math.radians(a))
    hole_neg = math.pi * h / 3.0 * (16.0 + r_top_neg * r_top_neg + 4.0 * r_top_neg)
    assert m_neg.volume_mm3 == pytest.approx(_square_frustum(h, 20.0, -a) - hole_neg, rel=REL)


def test_draft_on_non_xy_plane_and_concave_profile():
    sk = Sketch(id="sk", name="L")
    pts = [sk.add_point(x, y, fixed=True) for x, y in [(0, 0), (20, 0), (20, 5), (5, 5), (5, 15), (0, 15)]]
    for i, p in enumerate(pts):
        sk.add_line(p, pts[(i + 1) % len(pts)])
    for plane in (SketchPlane.XZ(), SketchPlane.YZ(3.0)):
        faces = _faces(sk, plane)
        straight = analyze_shape(extrude_faces(faces, plane, 8.0)).volume_mm3
        narrow = _check(extrude_profile(faces, plane, distance_mm=8.0, draft_deg=5.0)).volume_mm3
        wide = _check(extrude_profile(faces, plane, distance_mm=8.0, draft_deg=-5.0)).volume_mm3
        assert narrow < straight < wide


def test_draft_collapse_and_limits_are_feature_errors():
    xy = SketchPlane.XY()
    faces = _faces(_rect_sketch(0.0, 0.0, 20.0, 20.0), xy)
    with pytest.raises(FeatureError, match="draft angle too large"):
        extrude_profile(faces, xy, distance_mm=10.0, draft_deg=60.0)
    with pytest.raises(FeatureError, match="draft angle"):
        extrude_profile(faces, xy, distance_mm=10.0, draft_deg=89.0)
    with pytest.raises(FeatureError, match="draft angle"):
        extrude_profile(faces, xy, distance_mm=10.0, draft_deg=-95.0)


def test_drafted_extrude_does_not_alter_input_faces():
    xy = SketchPlane.XY()
    faces = _faces(_rect_sketch(0.0, 0.0, 20.0, 20.0, hole_r=4.0), xy)
    first = _check(extrude_profile(faces, xy, distance_mm=10.0, direction=D.SYMMETRIC, draft_deg=5.0))
    # The same faces still build every other variant (a shared-edge update would break the next offset).
    _check(extrude_profile(faces, xy, distance_mm=10.0, draft_deg=-5.0))
    again = _check(extrude_profile(faces, xy, distance_mm=10.0, direction=D.SYMMETRIC, draft_deg=5.0))
    assert again.volume_mm3 == pytest.approx(first.volume_mm3, rel=1e-12)
    assert analyze_shape(extrude_faces(faces, xy, 10.0)).volume_mm3 == pytest.approx(
        (400.0 - math.pi * 16.0) * 10.0, rel=REL
    )


# ----------------------------------------------------------------------------------------------------------------
# Through All
# ----------------------------------------------------------------------------------------------------------------


def test_through_all_cut_from_top_face():
    box = _box_40x40x30()
    top = SketchPlane.XY(30.0)
    tool = extrude_profile(
        _faces(_rect_sketch(20.0, 20.0, 10.0, 10.0), top), top,
        distance_mm=1.0, direction=D.REVERSE, extent=E.THROUGH_ALL, target=box,
    )
    m_tool = _check(tool)
    assert m_tool.bbox_min_mm[2] < 0.0 and m_tool.bbox_max_mm[2] == pytest.approx(30.0, abs=1e-6)
    m = _check(boolean_cut(box, tool))
    assert m.volume_mm3 == pytest.approx(40.0 * 40.0 * 30.0 - 10.0 * 10.0 * 30.0, rel=REL)


def test_through_all_cut_from_bottom_and_from_z0():
    box = _box_40x40x30()
    # Sketch on the bottom face (normal -Z, local y = world -Y): Reverse goes up through the body.
    bottom_tool = extrude_profile(
        _faces(_rect_sketch(20.0, -20.0, 10.0, 10.0), BOTTOM_PLANE), BOTTOM_PLANE,
        distance_mm=1.0, direction=D.REVERSE, extent=E.THROUGH_ALL, target=box,
    )
    xy = SketchPlane.XY()
    z0_tool = extrude_profile(
        _faces(_rect_sketch(20.0, 20.0, 10.0, 10.0), xy), xy,
        distance_mm=1.0, direction=D.NORMAL, extent=E.THROUGH_ALL, target=box,
    )
    for tool in (bottom_tool, z0_tool):
        m = _check(boolean_cut(box, tool))
        assert m.volume_mm3 == pytest.approx(40.0 * 40.0 * 30.0 - 10.0 * 10.0 * 30.0, rel=REL)


def test_through_all_symmetric_from_mid_plane():
    box = _box_40x40x30()
    mid = SketchPlane.XY(15.0)
    tool = extrude_profile(
        _faces(_circle_sketch(20.0, 20.0, 5.0), mid), mid,
        distance_mm=1.0, direction=D.SYMMETRIC, extent=E.THROUGH_ALL, target=box,
    )
    m = _check(boolean_cut(box, tool))
    assert m.volume_mm3 == pytest.approx(40.0 * 40.0 * 30.0 - math.pi * 25.0 * 30.0, rel=REL)


def test_through_all_with_draft_cuts_tapered_pocket():
    box = _box_40x40x30()
    top = SketchPlane.XY(30.0)
    tool = extrude_profile(
        _faces(_rect_sketch(20.0, 20.0, 10.0, 10.0), top), top,
        distance_mm=1.0, direction=D.REVERSE, extent=E.THROUGH_ALL, target=box, draft_deg=5.0,
    )
    m = _check(boolean_cut(box, tool))
    # The tapered hole narrows going down from the top face over the whole 30 mm.
    assert m.volume_mm3 == pytest.approx(40.0 * 40.0 * 30.0 - _square_frustum(30.0, 10.0, 5.0), rel=REL)


def test_through_all_errors():
    box = _box_40x40x30()
    xy = SketchPlane.XY()
    faces = _faces(_rect_sketch(20.0, 20.0, 10.0, 10.0), xy)
    with pytest.raises(FeatureError, match="Through All needs an existing body"):
        extrude_profile(faces, xy, distance_mm=1.0, extent=E.THROUGH_ALL, target=None)
    with pytest.raises(FeatureError, match="not on this side"):
        extrude_profile(faces, xy, distance_mm=1.0, direction=D.REVERSE, extent=E.THROUGH_ALL, target=box)
    top = SketchPlane.XY(30.0)
    with pytest.raises(FeatureError, match="draft angle too large"):
        extrude_profile(
            _faces(_rect_sketch(20.0, 20.0, 10.0, 10.0), top), top,
            distance_mm=1.0, direction=D.REVERSE, extent=E.THROUGH_ALL, target=box, draft_deg=30.0,
        )


# ----------------------------------------------------------------------------------------------------------------
# Up To Face
# ----------------------------------------------------------------------------------------------------------------


def test_up_to_parallel_plane():
    xy = SketchPlane.XY()
    faces = _faces(_rect_sketch(0.0, 0.0, 20.0, 10.0), xy)
    m = _check(extrude_profile(faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=SketchPlane.XY(7.0)))
    assert m.volume_mm3 == pytest.approx(200.0 * 7.0, rel=REL)
    assert m.bbox_max_mm[2] == pytest.approx(7.0, abs=1e-6)


@pytest.mark.parametrize("direction", [D.NORMAL, D.REVERSE])
def test_up_to_plane_below_picks_the_side_automatically(direction):
    xy = SketchPlane.XY()
    faces = _faces(_rect_sketch(0.0, 0.0, 20.0, 10.0), xy)
    m = _check(
        extrude_profile(
            faces, xy, distance_mm=1.0, direction=direction, extent=E.UP_TO_FACE, up_to_plane=SketchPlane.XY(-7.0)
        )
    )
    assert m.volume_mm3 == pytest.approx(200.0 * 7.0, rel=REL)
    assert m.bbox_min_mm[2] == pytest.approx(-7.0, abs=1e-6)
    assert m.bbox_max_mm[2] == pytest.approx(0.0, abs=1e-6)


def test_up_to_inclined_plane_gives_wedge():
    xy = SketchPlane.XY()
    faces = _faces(_rect_sketch(0.0, 0.0, 20.0, 20.0), xy)
    plane = _inclined_plane((0.0, 0.0, 10.0), 20.0)
    m = _check(extrude_profile(faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=plane))
    # z = 10 + x tan20 over x in [-10, 10]: mean height 10.
    assert m.volume_mm3 == pytest.approx(400.0 * 10.0, rel=REL)
    assert m.bbox_max_mm[2] == pytest.approx(10.0 + 10.0 * math.tan(math.radians(20.0)), abs=1e-5)


def test_up_to_plane_touching_profile_edge_gives_wedge():
    xy = SketchPlane.XY()
    faces = _faces(_rect_sketch(0.0, 0.0, 20.0, 20.0), xy)
    plane = _inclined_plane((-10.0, 0.0, 0.0), 20.0)  # through the profile's left edge
    m = _check(extrude_profile(faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=plane))
    # Height (x + 10) tan20 over a 20 x 20 square: mean height 10 tan20.
    assert m.volume_mm3 == pytest.approx(400.0 * 10.0 * math.tan(math.radians(20.0)), rel=REL)


def test_up_to_with_draft():
    xy = SketchPlane.XY()
    faces = _faces(_rect_sketch(0.0, 0.0, 20.0, 20.0), xy)
    m = _check(
        extrude_profile(
            faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=SketchPlane.XY(10.0), draft_deg=5.0
        )
    )
    assert m.volume_mm3 == pytest.approx(_square_frustum(10.0, 20.0, 5.0), rel=REL)
    plane = _inclined_plane((0.0, 0.0, 10.0), 20.0)
    straight = analyze_shape(
        extrude_profile(faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=plane)
    ).volume_mm3
    narrow = _check(
        extrude_profile(faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=plane, draft_deg=3.0)
    )
    wide = _check(
        extrude_profile(faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=plane, draft_deg=-3.0)
    )
    assert narrow.volume_mm3 < straight < wide.volume_mm3
    # Both still reach the plane: the top lies on it (max z at the high side of the profile).
    assert narrow.bbox_max_mm[2] > 10.0 and wide.bbox_max_mm[2] > 10.0 + 10.0 * math.tan(math.radians(20.0))


def test_up_to_errors():
    xy = SketchPlane.XY()
    faces = _faces(_rect_sketch(0.0, 0.0, 20.0, 20.0), xy)
    with pytest.raises(FeatureError, match="needs a face"):
        extrude_profile(faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=None)
    with pytest.raises(FeatureError, match="symmetric"):
        extrude_profile(
            faces, xy, distance_mm=1.0, direction=D.SYMMETRIC, extent=E.UP_TO_FACE, up_to_plane=SketchPlane.XY(5.0)
        )
    with pytest.raises(FeatureError, match="parallel to the extrude direction"):
        extrude_profile(faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=SketchPlane.XZ(50.0))
    with pytest.raises(FeatureError, match="passes through the sketch profile"):
        extrude_profile(
            faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=_inclined_plane((0, 0, 0), 20.0)
        )
    with pytest.raises(FeatureError, match="on the sketch plane"):
        extrude_profile(faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=SketchPlane.XY(0.0))


# ----------------------------------------------------------------------------------------------------------------
# Revolve
# ----------------------------------------------------------------------------------------------------------------


def _ring_section():
    # On XZ: x in [10, 15], z in [0, 20]; revolved about the world Z axis (local (0,0) dir (0,1)).
    return _faces(_rect_sketch(12.5, 10.0, 5.0, 20.0), SketchPlane.XZ())


QUARTER = 5.0 * 20.0 * 2.0 * math.pi * 12.5 / 4.0  # Pappus


def test_revolve_90_normal_reverse_symmetric():
    xz = SketchPlane.XZ()
    normal = _check(revolve_profile(_ring_section(), xz, (0.0, 0.0), (0.0, 1.0), 90.0, D.NORMAL))
    reverse = _check(revolve_profile(_ring_section(), xz, (0.0, 0.0), (0.0, 1.0), 90.0, D.REVERSE))
    sym = _check(revolve_profile(_ring_section(), xz, (0.0, 0.0), (0.0, 1.0), 90.0, D.SYMMETRIC))
    for m in (normal, reverse, sym):
        assert m.volume_mm3 == pytest.approx(QUARTER, rel=REL)
    # Normal and reverse occupy opposite quadrants (x >= 0, y on either side); symmetric straddles y = 0.
    assert normal.bbox_min_mm[1] == pytest.approx(0.0, abs=1e-6)
    assert normal.bbox_max_mm[1] == pytest.approx(15.0, abs=1e-6)
    assert reverse.bbox_max_mm[1] == pytest.approx(0.0, abs=1e-6)
    assert reverse.bbox_min_mm[1] == pytest.approx(-15.0, abs=1e-6)
    s45 = 15.0 * math.sin(math.radians(45.0))
    assert sym.bbox_min_mm[1] == pytest.approx(-s45, abs=1e-5) and sym.bbox_max_mm[1] == pytest.approx(s45, abs=1e-5)
    assert sym.bbox_min_mm[0] == pytest.approx(10.0 * math.cos(math.radians(45.0)), abs=1e-5)


@pytest.mark.parametrize("direction", list(D))
def test_revolve_360_is_full_for_any_direction(direction):
    m = _check(revolve_profile(_ring_section(), SketchPlane.XZ(), (0.0, 0.0), (0.0, 1.0), 360.0, direction))
    assert m.volume_mm3 == pytest.approx(math.pi * (15.0**2 - 10.0**2) * 20.0, rel=REL)


def test_revolve_profile_touching_axis_is_ok():
    faces = _faces(_rect_sketch(5.0, 10.0, 10.0, 20.0), SketchPlane.XZ())  # x in [0, 10]: an edge on the axis
    m = _check(revolve_profile(faces, SketchPlane.XZ(), (0.0, 0.0), (0.0, 1.0), 360.0))
    assert m.volume_mm3 == pytest.approx(math.pi * 100.0 * 20.0, rel=REL)


def test_revolve_errors():
    xz = SketchPlane.XZ()
    crossing = _faces(_rect_sketch(0.0, 10.0, 10.0, 20.0), xz)  # x in [-5, 5]
    with pytest.raises(FeatureError, match="the profile crosses the revolve axis"):
        revolve_profile(crossing, xz, (0.0, 0.0), (0.0, 1.0), 90.0)
    with pytest.raises(FeatureError, match="axis"):
        revolve_profile(_ring_section(), xz, (0.0, 0.0), (0.0, 0.0), 90.0)
    for bad_angle in (0.0, -10.0, 400.0):
        with pytest.raises(FeatureError, match="angle"):
            revolve_profile(_ring_section(), xz, (0.0, 0.0), (0.0, 1.0), bad_angle)
    with pytest.raises(FeatureError):
        revolve_profile([], xz, (0.0, 0.0), (0.0, 1.0), 90.0)


# ----------------------------------------------------------------------------------------------------------------
# Determinism
# ----------------------------------------------------------------------------------------------------------------


def test_solid_ops_are_deterministic():
    xy = SketchPlane.XY()

    def build():
        faces = _faces(_rect_sketch(0.0, 0.0, 20.0, 20.0, hole_r=4.0), xy)
        drafted = extrude_profile(faces, xy, distance_mm=10.0, direction=D.SYMMETRIC, draft_deg=4.0)
        wedge = extrude_profile(
            faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=_inclined_plane((0, 0, 10), 15.0)
        )
        rev = revolve_profile(_ring_section(), SketchPlane.XZ(), (0.0, 0.0), (0.0, 1.0), 120.0, D.SYMMETRIC)
        return [analyze_shape(s) for s in (drafted, wedge, rev)]

    first, second = build(), build()
    for a, b in zip(first, second):
        assert a.volume_mm3 == b.volume_mm3
        assert a.face_count == b.face_count
        assert a.edge_count == b.edge_count
        assert a.bbox_min_mm == b.bbox_min_mm and a.bbox_max_mm == b.bbox_max_mm
