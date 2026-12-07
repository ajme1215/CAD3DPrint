"""Phase 3B solid operations (slice S1): extrude extents, draft and revolve directions, checked analytically."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cad_core import Sketch, SketchPlane
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.features import ExtrudeDirection, ExtrudeExtent
from cad_core.modeling.operations import analyze_shape, boolean_cut, boolean_fuse, extrude_faces
from cad_core.modeling.solid_ops import _linear_range, extrude_profile, revolve_profile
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


def _drafted_square_under_plane(half: float, draft_deg: float, c: float, tilt_deg: float, n: int = 2000) -> float:
    """Volume of a square (side 2 ``half``, centred at the origin on XY) extruded up with ``draft_deg`` and cut
    by the plane z = c + x tan(tilt), by the midpoint rule over columns."""
    ta, tt = math.tan(math.radians(draft_deg)), math.tan(math.radians(tilt_deg))
    reach = half + (abs(ta) * (c + 3.0 * half * tt) if ta < 0.0 else 0.0)
    xs = np.linspace(-reach, reach, n + 1)
    mid = 0.5 * (xs[:-1] + xs[1:])
    x, y = np.meshgrid(mid, mid, indexing="ij")
    m = np.maximum(np.abs(x), np.abs(y))
    top = c + x * tt
    if ta > 0.0:
        height = np.where(m <= half, np.minimum(top, (half - m) / ta), 0.0)
    else:
        start = np.maximum(0.0, (m - half) / abs(ta))
        height = np.maximum(0.0, top - start)
    return float(height.sum() * (xs[1] - xs[0]) ** 2)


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
        # Mitred offset of a rectilinear polygon: A(d) = A0 + P d + (convex - reflex corners) d^2, d = -z tan(a).
        for angle, vol in ((5.0, narrow), (-5.0, wide)):
            t = math.tan(math.radians(angle))
            exact = 150.0 * 8.0 - 70.0 * t * 8.0**2 / 2.0 + 4.0 * t * t * 8.0**3 / 3.0
            assert vol == pytest.approx(exact, rel=REL)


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
    # Exact shapes: the drafted frustum cut by the plane (integrated numerically).
    assert narrow.volume_mm3 == pytest.approx(_drafted_square_under_plane(10.0, 3.0, 10.0, 20.0), rel=1e-4)
    assert wide.volume_mm3 == pytest.approx(_drafted_square_under_plane(10.0, -3.0, 10.0, 20.0), rel=1e-4)
    # The narrow top reaches the plane at the high corner: z = c + x tan(tilt) with x = 10 - z tan(draft).
    # (Tight extent along Z: the world bounding box of the B-spline walls is loose.)
    tt, ta = math.tan(math.radians(20.0)), math.tan(math.radians(3.0))
    narrow_shape = extrude_profile(faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=plane, draft_deg=3.0)
    z_top = _linear_range(narrow_shape, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))[1]
    assert z_top == pytest.approx((10.0 + 10.0 * tt) / (1.0 + ta * tt), abs=1e-4)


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


# ----------------------------------------------------------------------------------------------------------------
# Review fixes: small circles, closed splines, margins, other planes
# ----------------------------------------------------------------------------------------------------------------

_SMALL_CIRCLE_SCRIPT = """
import math, sys
from cad_core import Sketch, SketchPlane
from cad_core.modeling.operations import analyze_shape
from cad_core.modeling.solid_ops import extrude_profile
from cad_core.sketch.wire_builder import sketch_to_faces
kind, r, a = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
sk = Sketch(id="s", name="s")
if kind == "hole":
    sk.add_rectangle(-5.0, -5.0, 10.0, 10.0)
c = sk.add_point(0.0, 0.0, fixed=True)
sk.add_circle(c, r)
xy = SketchPlane.XY()
m = analyze_shape(extrude_profile(sketch_to_faces(sk, xy), xy, distance_mm=3.0, draft_deg=a))
print(m.is_valid, repr(m.volume_mm3))
"""


def _cone_frustum(h: float, r0: float, r1: float) -> float:
    return math.pi * h / 3.0 * (r0 * r0 + r1 * r1 + r0 * r1)


def _small_circle_expected(kind: str, r: float, a: float) -> float:
    t = math.tan(math.radians(a))
    if kind == "outer":
        return _cone_frustum(3.0, r, r - 3.0 * t)
    return _square_frustum(3.0, 10.0, a) - _cone_frustum(3.0, r, r + 3.0 * t)


SMALL_CIRCLES = [("outer", 1.0, 5.0), ("hole", 0.8, -5.0), ("outer", 0.5, 5.0), ("hole", 0.5, -5.0)]


@pytest.mark.parametrize(("kind", "r", "a"), SMALL_CIRCLES)
def test_small_circle_draft_does_not_crash_the_process(kind, r, a):
    # OCCT 7.9.3 MakeOffset crashes (access violation) on an inward offset of a full circle with r <= 1 mm; run it
    # in a child process so a regression fails this test instead of killing pytest.
    repo = Path(__file__).resolve().parent.parent
    code = f"import sys; sys.path.insert(0, {str(repo)!r})\n" + _SMALL_CIRCLE_SCRIPT
    proc = subprocess.run(
        [sys.executable, "-c", code, kind, str(r), str(a)],
        cwd=repo, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    valid, vol = proc.stdout.split()
    assert valid == "True"
    assert float(vol) == pytest.approx(_small_circle_expected(kind, r, a), rel=REL)


@pytest.mark.parametrize(("kind", "r", "a"), SMALL_CIRCLES)
def test_small_circle_draft_exact_volume(kind, r, a):
    sk = _circle_sketch(0.0, 0.0, r) if kind == "outer" else _rect_sketch(0.0, 0.0, 10.0, 10.0, hole_r=r)
    xy = SketchPlane.XY()
    m = _check(extrude_profile(_faces(sk, xy), xy, distance_mm=3.0, draft_deg=a))
    assert m.volume_mm3 == pytest.approx(_small_circle_expected(kind, r, a), rel=REL)


def _spline_loop(sk: Sketch, cx: float = 0.0, cy: float = 0.0) -> None:
    pts = [
        sk.add_point(cx + 5.0 * math.cos(2.0 * math.pi * k / 6), cy + 3.0 * math.sin(2.0 * math.pi * k / 6), fixed=True)
        for k in range(6)
    ]
    sk.add_spline(pts + [pts[0]], closed=True)


def _area_perimeter(face) -> tuple[float, float]:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    a, p = GProp_GProps(), GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, a)
    BRepGProp.LinearProperties_s(face, p)
    return abs(a.Mass()), p.Mass()


def test_closed_spline_with_draft():
    xy = SketchPlane.XY()
    h = 3.0
    sk = Sketch(id="sk", name="Spline")
    _spline_loop(sk)
    faces = _faces(sk, xy)
    area, perim = _area_perimeter(faces[0])
    for a in (5.0, -5.0):
        m = _check(extrude_profile(faces, xy, distance_mm=h, draft_deg=a))
        t = -math.tan(math.radians(a))  # outward offset per unit height
        # Offset of a smooth convex loop: A(d) = A0 + P d + pi d^2.
        expected = area * h + perim * t * h * h / 2.0 + math.pi * t * t * h**3 / 3.0
        assert m.volume_mm3 == pytest.approx(expected, rel=2e-3)
    # A spline hole with a positive draft widens.
    sk_h = _rect_sketch(0.0, 0.0, 30.0, 20.0)
    _spline_loop(sk_h)
    m = _check(extrude_profile(_faces(sk_h, xy), xy, distance_mm=h, draft_deg=5.0))
    t = math.tan(math.radians(5.0))
    hole = area * h + perim * t * h * h / 2.0 + math.pi * t * t * h**3 / 3.0
    outer = _frustum(h, 600.0, (30.0 - 2 * h * t) * (20.0 - 2 * h * t))
    assert m.volume_mm3 == pytest.approx(outer - hole, abs=2e-3 * hole)


def test_through_all_add_is_flush_with_body():
    plate = extrude_faces(_faces(_rect_sketch(20.0, 15.0, 40.0, 30.0), SketchPlane.XY()), SketchPlane.XY(), 5.0)
    xy = SketchPlane.XY()
    tool = extrude_profile(
        _faces(_rect_sketch(10.0, 10.0, 5.0, 5.0), xy), xy, distance_mm=1.0, extent=E.THROUGH_ALL, target=plate
    )
    m_tool = _check(tool)
    assert m_tool.bbox_min_mm[2] == pytest.approx(0.0, abs=1e-6)
    assert m_tool.bbox_max_mm[2] == pytest.approx(5.0, abs=1e-6)
    assert m_tool.volume_mm3 == pytest.approx(125.0, rel=REL)
    fused = _check(boolean_fuse(plate, tool))
    assert fused.volume_mm3 == pytest.approx(6000.0, rel=REL)
    assert fused.bbox_max_mm[2] == pytest.approx(5.0, abs=1e-6)


def test_through_all_cut_across_cylinder_axis_leaves_no_skin():
    from cad_core.modeling.solid_ops import _count_solids

    yz = SketchPlane.YZ()
    cyl = extrude_faces(_faces(_circle_sketch(0.0, 10.0, 10.0), yz), yz, 40.0)  # axis X, z in [0, 20]
    xy = SketchPlane.XY()
    tool = extrude_profile(
        _faces(_rect_sketch(20.0, 0.0, 10.0, 30.0), xy), xy, distance_mm=1.0, extent=E.THROUGH_ALL, target=cyl
    )
    assert analyze_shape(tool).bbox_max_mm[2] == pytest.approx(20.0, abs=1e-6)  # tangent to the far side
    cut = boolean_cut(cyl, tool)
    m = _check(cut)
    assert m.volume_mm3 == pytest.approx(math.pi * 100.0 * 30.0, rel=REL)
    assert _count_solids(cut) == 2


def test_through_all_cut_with_inclined_far_face():
    xz = SketchPlane.XZ()
    sk = Sketch(id="sk", name="Trapezoid")
    pts = [sk.add_point(x, z, fixed=True) for x, z in [(0, 0), (40, 0), (40, 20), (0, 30)]]
    for i, p in enumerate(pts):
        sk.add_line(p, pts[(i + 1) % 4])
    body = extrude_faces(_faces(sk, xz), xz, 40.0)  # y in [-40, 0], top z = 30 - x / 4
    xy = SketchPlane.XY()
    tool = extrude_profile(
        _faces(_rect_sketch(20.0, -20.0, 10.0, 10.0), xy), xy, distance_mm=1.0, extent=E.THROUGH_ALL, target=body
    )
    m = _check(boolean_cut(body, tool))
    assert m.volume_mm3 == pytest.approx(40000.0 - 100.0 * 25.0, rel=REL)


def test_through_all_draft_fits_the_real_depth():
    # 10 mm square through a 30 mm body at 9.3 deg: the top is 0.17 mm wide at 30 mm (it would collapse at 31).
    box = _box_40x40x30()
    top = SketchPlane.XY(30.0)
    tool = extrude_profile(
        _faces(_rect_sketch(20.0, 20.0, 10.0, 10.0), top), top,
        distance_mm=1.0, direction=D.REVERSE, extent=E.THROUGH_ALL, target=box, draft_deg=9.3,
    )
    m = _check(boolean_cut(box, tool))
    assert m.volume_mm3 == pytest.approx(48000.0 - _square_frustum(30.0, 10.0, 9.3), rel=REL)


def test_up_to_inclined_draft_fits_the_real_depth():
    # The far corner of the plane is 13.64 mm up; a 35.8 deg draft leaves 0.32 mm there (collapses at 14.14).
    xy = SketchPlane.XY()
    faces = _faces(_rect_sketch(0.0, 0.0, 20.0, 20.0), xy)
    plane = _inclined_plane((0.0, 0.0, 10.0), 20.0)
    m = _check(extrude_profile(faces, xy, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=plane, draft_deg=35.8))
    assert m.volume_mm3 == pytest.approx(_drafted_square_under_plane(10.0, 35.8, 10.0, 20.0), rel=1e-3)


def _tilted(plane: SketchPlane, distance: float, tilt_deg: float) -> SketchPlane:
    """A plane through ``plane``'s origin + distance * normal, tilted by ``tilt_deg`` about the plane's X axis."""
    t = math.radians(tilt_deg)
    n, yd = plane.normal, plane.y_dir
    m = tuple(math.cos(t) * n[i] - math.sin(t) * yd[i] for i in range(3))
    org = tuple(plane.origin_mm[i] + distance * n[i] for i in range(3))
    return SketchPlane(origin_mm=org, normal=m, x_dir=plane.x_dir)


ROTATED = SketchPlane(origin_mm=(3.0, 4.0, 5.0), normal=(1.0, 2.0, 3.0), x_dir=(0.0, 0.0, 1.0), name="Rotated")


def test_up_to_on_planes_not_facing_z():
    xz = SketchPlane.XZ()  # normal -Y
    m = _check(
        extrude_profile(
            _faces(_rect_sketch(0.0, 0.0, 20.0, 10.0), xz), xz,
            distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=SketchPlane.XZ(-7.0),
        )
    )
    assert m.volume_mm3 == pytest.approx(200.0 * 7.0, rel=REL)
    assert m.bbox_min_mm[1] == pytest.approx(-7.0, abs=1e-6) and m.bbox_max_mm[1] == pytest.approx(0.0, abs=1e-6)
    faces = _faces(_rect_sketch(0.0, 0.0, 20.0, 20.0), ROTATED)
    parallel = _check(
        extrude_profile(faces, ROTATED, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=ROTATED.offset(-6.0))
    )
    assert parallel.volume_mm3 == pytest.approx(400.0 * 6.0, rel=REL)
    # Inclined by 20 deg about the sketch X axis through a point 8 mm up: mean height 8 over the centred square.
    wedge = _check(
        extrude_profile(faces, ROTATED, distance_mm=1.0, extent=E.UP_TO_FACE, up_to_plane=_tilted(ROTATED, 8.0, 20.0))
    )
    assert wedge.volume_mm3 == pytest.approx(400.0 * 8.0, rel=REL)


def test_through_all_on_rotated_plane():
    box = extrude_faces(_faces(_rect_sketch(0.0, 0.0, 40.0, 40.0), ROTATED), ROTATED, 30.0)
    top = ROTATED.offset(30.0)
    tool = extrude_profile(
        _faces(_rect_sketch(0.0, 0.0, 10.0, 10.0), top), top,
        distance_mm=1.0, direction=D.REVERSE, extent=E.THROUGH_ALL, target=box,
    )
    m = _check(boolean_cut(box, tool))
    assert m.volume_mm3 == pytest.approx(48000.0 - 3000.0, rel=REL)


def test_revolve_review_edge_cases():
    xz = SketchPlane.XZ()
    # Reaching 1e-6 mm past the axis is a crossing (OpenCascade refuses it), reported in plain words.
    tiny = _faces(_rect_sketch(5.0 - 0.5e-6, 10.0, 10.0 + 1e-6, 20.0), xz)
    with pytest.raises(FeatureError, match="the profile crosses the revolve axis"):
        revolve_profile(tiny, xz, (0.0, 0.0), (0.0, 1.0), 90.0)
    with pytest.raises(FeatureError, match="angle"):
        revolve_profile(_ring_section(), xz, (0.0, 0.0), (0.0, 1.0), 1e-7)
    with pytest.raises(FeatureError, match="not a valid number"):
        revolve_profile(_ring_section(), xz, (0.0, 0.0), (float("nan"), 1.0), 90.0)
