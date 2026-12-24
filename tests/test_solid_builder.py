"""The parts built from the form have exactly the sizes that were given, a closed STL, and sizes that can be changed."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from cad_core.modeling.document import PartDocument
from cad_core.modeling.features import ExtrudeFeature, HoleFeature
from cad_core.units import Length, Unit
from print_export.exporters import export_stl
from sketch_ingest.solid_builder import build_solid_part
from sketch_ingest.solid_parts import (
    BENT_BRACKET,
    BLIND,
    BLIND_FROM_RIM,
    BOX,
    CONE,
    CYLINDER,
    FLAT_PART,
    HEX_CORNERS,
    HEX_FLATS,
    NO_HOLE,
    PYRAMID,
    RIM_OR_HEAD,
    ROUND_RIM,
    THROUGH,
    WITH_RIM,
    WITHOUT_RIM,
    SolidPart,
    fit_problems,
    missing_sizes_of,
    pointed_height,
    reasons_not_to_build_solid,
    whole_length,
)


def size_and_volume(doc: PartDocument) -> tuple[list[float], float]:
    m = doc.last_build.metrics
    return [m.bbox_max_mm[i] - m.bbox_min_mm[i] for i in range(3)], m.volume_mm3


def check_stl(doc: PartDocument, path, size, volume, rel=0.004) -> None:
    """The exported file is closed, has the right size and nearly the right volume (round faces are many small ones)."""
    export_stl(doc.last_build.shape, path)
    raw = path.read_bytes()
    n = struct.unpack("<I", raw[80:84])[0]
    assert len(raw) == 84 + 50 * n
    tris = np.frombuffer(raw[84:], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n)["v"].astype(float)
    pts = tris.reshape(-1, 3)
    assert list(pts.max(0) - pts.min(0)) == pytest.approx(size, abs=0.03)
    assert float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6.0) == pytest.approx(volume, rel=rel)
    edges: dict[tuple, int] = {}
    for tri in np.round(tris, 5):
        k = [tuple(p) for p in tri]
        for i in range(3):
            edges[(k[i], k[(i + 1) % 3])] = edges.get((k[i], k[(i + 1) % 3]), 0) + 1
    assert all(edges.get((b, a)) == count for (a, b), count in edges.items())


def cylinder(hole=NO_HOLE, **sizes) -> SolidPart:
    return SolidPart(CYLINDER, {"outer_diameter": 28.0, "length": 20.0, **sizes}, {"hole": hole})


def box(hole=NO_HOLE, **sizes) -> SolidPart:
    return SolidPart(BOX, {"width": 60.0, "depth": 45.0, "height": 25.0, **sizes}, {"hole": hole})


def bracket(radius=0.0, lying=(), standing=(), **sizes) -> SolidPart:
    """Legs 50 and 45 mm outside, strip 30 x 3 mm; ``lying`` / ``standing``: (from the corner, from the side) per hole."""
    given = {"lying_leg": 50.0, "standing_leg": 45.0, "strip_width": 30.0, "thickness": 3.0, "bend_radius": radius}
    for leg, places in (("lying", lying), ("standing", standing)):
        if places:
            given[f"{leg}_hole_diameter"] = 8.0 if leg == "lying" else 6.0
        for n, (along, aside) in enumerate(places, start=1):
            given |= {f"{leg}_{n}_from_corner": along, f"{leg}_{n}_from_side": aside}
    choices = {"lying_holes": str(len(lying)), "standing_holes": str(len(standing))}
    return SolidPart(BENT_BRACKET, given | sizes, choices)


def cone(slope: str, mm: float, across=50.0) -> SolidPart:
    return SolidPart(CONE, {"base_diameter": across, slope: mm}, {"slope": slope})


def pyramid(slope: str, mm: float, width=60.0, depth=18.0) -> SolidPart:
    return SolidPart(PYRAMID, {"base_width": width, "base_depth": depth, slope: mm}, {"slope": slope})


def rimmed(shape=ROUND_RIM, measured=WITH_RIM, hole=NO_HOLE, **sizes) -> SolidPart:
    """A round part of 22 mm, 40 mm long, with a rim or head of 36 x 5 mm."""
    given = {"outer_diameter": 22.0, "rim_diameter": 36.0, "rim_thickness": 5.0, "length": 40.0, **sizes}
    return SolidPart(RIM_OR_HEAD, given, {"rim_shape": shape, "length_is": measured, "hole": hole})


HEX = math.sqrt(3) / 2.0  # area of a hexagon = HEX * (size from flat to flat) squared
SHARP = (50 * 3 + 42 * 3) * 30.0  # the L from the side, times the strip width
ROUNDED = SHARP - (1 - math.pi / 4) * (7**2 - 4**2) * 30  # outside radius 4 + 3, inside radius 4
BOX_HOLE = {"hole_diameter": 12.0, "hole_from_left": 20.0, "hole_from_front": 15.0}
ROUND = math.pi / 4.0

PARTS = {
    "cylinder": (cylinder(), (28, 28, 20), ROUND * 28**2 * 20),
    "bushing": (cylinder(THROUGH, hole_diameter=12.0), (28, 28, 20), ROUND * (28**2 - 12**2) * 20),
    "cup": (cylinder(BLIND, hole_diameter=12.0, hole_depth=8.0), (28, 28, 20), ROUND * (28**2 * 20 - 12**2 * 8)),
    "box": (box(), (60, 45, 25), 60 * 45 * 25),
    "box, hole through": (box(THROUGH, **BOX_HOLE), (60, 45, 25), (60 * 45 - ROUND * 144) * 25),
    "bracket, sharp": (bracket(), (50, 30, 45), SHARP),
    "bracket, rounded": (bracket(4.0), (50, 30, 45), ROUNDED),
    "bracket, one hole in each leg": (
        bracket(4.0, [(35.0, 15.0)], [(30.0, 15.0)]), (50, 30, 45), ROUNDED - math.pi * (4**2 + 3**2) * 3
    ),
    "bracket, more holes": (
        bracket(0.0, [(15.0, 10.0), (40.0, 20.0)], [(20.0, 15.0), (30.0, 15.0), (40.0, 15.0)]),
        (50, 30, 45),
        SHARP - math.pi * (2 * 4**2 + 3 * 3**2) * 3,
    ),
    "cone, from its height": (cone("height", 60.0), (50, 50, 60), math.pi * 25**2 * 60 / 3),
    "cone, from its side": (cone("slant", 65.0), (50, 50, 60), math.pi * 25**2 * 60 / 3),
    "pyramid, from its height": (pyramid("height", 40.0), (60, 18, 40), 60 * 18 * 40 / 3),
    "pyramid, from a corner edge": (pyramid("corner_edge", math.sqrt(30**2 + 9**2 + 40**2)), (60, 18, 40), 60 * 18 * 40 / 3),
    "pyramid, from the front face": (pyramid("face_front", 41.0), (60, 18, 40), 60 * 18 * 40 / 3),
    "pyramid, from a side face": (pyramid("face_side", 50.0), (60, 18, 40), 60 * 18 * 40 / 3),
    "rim, length with it": (rimmed(), (36, 36, 40), ROUND * (36**2 * 5 + 22**2 * 35)),
    "rim, length without it": (rimmed(measured=WITHOUT_RIM), (36, 36, 45), ROUND * (36**2 * 5 + 22**2 * 40)),
    "bushing with a rim": (
        rimmed(hole=THROUGH, hole_diameter=12.0), (36, 36, 40), ROUND * (36**2 * 5 + 22**2 * 35 - 12**2 * 40)
    ),
    "bushing with a rim, length without it": (
        rimmed(measured=WITHOUT_RIM, hole=THROUGH, hole_diameter=12.0),
        (36, 36, 45), ROUND * (36**2 * 5 + 22**2 * 40 - 12**2 * 45),
    ),
    "hex head, from flat to flat": (
        rimmed(HEX_FLATS), (36 / math.cos(math.pi / 6), 36, 40), HEX * 36**2 * 5 + ROUND * 22**2 * 35
    ),
    "hex head, from corner to corner": (
        rimmed(HEX_CORNERS, WITHOUT_RIM),
        (36, 36 * math.cos(math.pi / 6), 45), HEX * (36 * math.cos(math.pi / 6)) ** 2 * 5 + ROUND * 22**2 * 40,
    ),
    "hex head, hole from the head": (
        rimmed(HEX_FLATS, hole=BLIND_FROM_RIM, hole_diameter=8.0, hole_depth=15.0),
        (36 / math.cos(math.pi / 6), 36, 40), HEX * 36**2 * 5 + ROUND * (22**2 * 35 - 8**2 * 15),
    ),
    "rim, hole from the other end": (
        rimmed(measured=WITHOUT_RIM, hole=BLIND, hole_diameter=8.0, hole_depth=42.0),
        (36, 36, 45), ROUND * (36**2 * 5 + 22**2 * 40 - 8**2 * 42),
    ),
    "box, hole to a depth": (box(BLIND, hole_depth=10.0, **BOX_HOLE), (60, 45, 25), 60 * 45 * 25 - ROUND * 144 * 10),
}


@pytest.mark.parametrize("name", PARTS)
def test_the_part_has_the_given_sizes_and_a_closed_stl(name, tmp_path):
    part, size, volume = PARTS[name]
    doc = build_solid_part(part, name)
    assert size_and_volume(doc)[0] == pytest.approx(size, abs=1e-3)
    assert size_and_volume(doc)[1] == pytest.approx(volume, rel=1e-6)
    check_stl(doc, tmp_path / "part.stl", size, volume)


def test_the_hole_of_a_box_is_where_the_form_says():
    from cad_core.modeling.hole_ops import hole_centers

    doc = build_solid_part(box(THROUGH, **BOX_HOLE))
    sketch = doc.get_feature("sk_hole")
    assert hole_centers(sketch) == [pytest.approx((20.0, 15.0))]
    assert sketch.plane.to_3d_tuple(0.0, 0.0) == pytest.approx((0.0, 0.0, 25.0))  # the corner at the left front


def test_every_size_can_be_changed_later_and_the_hole_follows(tmp_path):
    doc = build_solid_part(box(BLIND, hole_depth=10.0, **BOX_HOLE))
    for sketch, name, mm in (("sk_base", "width", 80.0), ("sk_base", "depth", 50.0), ("sk_hole", "hole_from_left", 40.0), ("sk_hole", "hole_from_front", 25.0)):
        assert doc.update_sketch_dimension(sketch, name, mm), name
    ext, hole = doc.get_feature("ext_base"), doc.get_feature("hole_1")
    assert isinstance(ext, ExtrudeFeature) and isinstance(hole, HoleFeature)
    ext.distance, hole.depth, hole.diameter = Length.from_mm(40.0), Length.from_mm(5.0), Length.from_mm(10.0)
    doc.rebuild()
    volume = 80 * 50 * 40 - ROUND * 100 * 5
    assert size_and_volume(doc) == (pytest.approx([80, 50, 40], abs=1e-3), pytest.approx(volume, rel=1e-6))
    doc.save_json(tmp_path / "part.cadproj.json")
    again = PartDocument.load_json(tmp_path / "part.cadproj.json")
    again.rebuild()
    assert size_and_volume(again)[1] == pytest.approx(volume, rel=1e-6)


def test_thirty_millimeter_edges_on_a_thirty_millimeter_base_are_21_millimeters_high():
    part = pyramid("corner_edge", 30.0, 30.0, 30.0)
    assert pointed_height(part) == pytest.approx(21.2132, abs=1e-4)
    size, volume = size_and_volume(build_solid_part(part))
    assert size == pytest.approx([30, 30, 21.2132], abs=1e-3) and volume == pytest.approx(900 * 21.2132 / 3, rel=1e-5)
    # The same 30 mm on another line is another pyramid
    assert pointed_height(pyramid("face_front", 30.0, 30.0, 30.0)) == pytest.approx(25.9808, abs=1e-4)
    assert pointed_height(pyramid("height", 30.0, 30.0, 30.0)) == 30.0


def test_the_base_and_the_height_of_a_pyramid_can_be_changed_later():
    doc = build_solid_part(pyramid("height", 40.0))
    assert doc.update_sketch_dimension("sk_base", "base_width", 30.0)
    doc.get_feature("ext_base").distance = Length.from_mm(20.0)
    assert doc.rebuild().success
    assert size_and_volume(doc) == (pytest.approx([30, 18, 20], abs=1e-3), pytest.approx(30 * 18 * 20 / 3, rel=1e-6))


def _is_solid(doc: PartDocument, x: float, y: float, z: float) -> bool:
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN

    return BRepClass3d_SolidClassifier(doc.last_build.shape, gp_Pnt(x, y, z), 1e-6).State() == TopAbs_IN


def test_the_holes_of_a_bracket_are_where_the_form_says():
    doc = build_solid_part(bracket(0.0, [(35.0, 10.0)], [(30.0, 20.0)]))
    assert not _is_solid(doc, 35.0, 10.0, 1.5) and _is_solid(doc, 35.0, 20.0, 1.5)  # lying leg: along X, side along Y
    assert not _is_solid(doc, 1.5, 20.0, 30.0) and _is_solid(doc, 1.5, 10.0, 30.0)  # standing leg: up along Z


@pytest.mark.parametrize("radius", [0.0, 4.0])
def test_the_sizes_of_a_bracket_can_be_changed_later(radius):
    doc = build_solid_part(bracket(radius, [(35.0, 15.0)], [(30.0, 15.0)]))
    sketch = doc.get_feature("sk_base").sketch
    assert sketch.solve().dof == 0
    for sketch_id, name, mm in (
        ("sk_base", "lying_leg", 60.0), ("sk_base", "standing_leg", 55.0), ("sk_base", "thickness", 5.0),
        ("sk_lying_holes", "lying_1_from_corner", 45.0), ("sk_standing_holes", "standing_1_from_side", 12.0),
    ):
        assert doc.update_sketch_dimension(sketch_id, name, mm), name
    if radius:
        assert doc.update_sketch_dimension("sk_base", "bend_radius", 6.0)
    doc.get_feature("ext_base").distance = Length.from_mm(25.0)
    assert doc.rebuild().success
    sharp = (60 * 5 + 50 * 5) * 25 - math.pi * (4**2 + 3**2) * 5
    volume = sharp - ((1 - math.pi / 4) * (11**2 - 6**2) * 25 if radius else 0.0)
    assert size_and_volume(doc) == (pytest.approx([60, 25, 55], abs=1e-3), pytest.approx(volume, rel=1e-6))
    assert not _is_solid(doc, 45.0, 15.0, 2.5) and not _is_solid(doc, 2.5, 12.0, 30.0)  # the holes stayed on their legs


def test_a_hole_to_a_depth_starts_at_the_end_that_was_chosen():
    sizes = {"hole_diameter": 8.0, "hole_depth": 15.0}
    from_rim, from_end = (build_solid_part(rimmed(hole=end, **sizes)) for end in (BLIND_FROM_RIM, BLIND))
    assert not _is_solid(from_rim, 0, 0, 14) and _is_solid(from_rim, 0, 0, 16) and _is_solid(from_rim, 0, 0, 39)
    assert not _is_solid(from_end, 0, 0, 26) and _is_solid(from_end, 0, 0, 24) and _is_solid(from_end, 0, 0, 1)


@pytest.mark.parametrize("measured, whole", [(WITH_RIM, 50.0), (WITHOUT_RIM, 58.0)])
@pytest.mark.parametrize("shape", [ROUND_RIM, HEX_FLATS, HEX_CORNERS])
@pytest.mark.parametrize("hole", [THROUGH, BLIND, BLIND_FROM_RIM])
def test_the_sizes_of_a_part_with_a_rim_can_be_changed_later(shape, measured, whole, hole, tmp_path):
    sizes = {"hole_diameter": 8.0} | ({} if hole == THROUGH else {"hole_depth": 15.0})
    doc = build_solid_part(rimmed(shape, measured, hole, **sizes))
    assert all(doc.get_feature(s).sketch.solve().dof == 0 for s in ("sk_rim", "sk_body"))
    assert doc.update_sketch_dimension("sk_rim", "rim_diameter", 48.0)
    assert doc.update_sketch_dimension("sk_body", "outer_diameter", 26.0)
    doc.get_feature("ext_rim").distance = Length.from_mm(8.0)
    doc.get_feature("ext_body").distance = Length.from_mm(50.0)
    assert doc.rebuild().success
    flats = 48.0 * (math.cos(math.pi / 6) if shape == HEX_CORNERS else 1.0)
    rim = (ROUND if shape == ROUND_RIM else HEX) * flats**2 * 8
    volume = rim + ROUND * (26**2 * (whole - 8) - 8**2 * (whole if hole == THROUGH else 15))
    wide = 48.0 if shape != HEX_FLATS else 48.0 / math.cos(math.pi / 6)
    size = [wide, flats, whole]
    assert size_and_volume(doc) == (pytest.approx(size, abs=1e-3), pytest.approx(volume, rel=1e-6))
    doc.save_json(tmp_path / "part.cadproj.json")
    again = PartDocument.load_json(tmp_path / "part.cadproj.json")
    assert again.rebuild().success
    assert size_and_volume(again)[1] == pytest.approx(volume, rel=1e-6)
    check_stl(again, tmp_path / "part.stl", size, volume)


def test_the_whole_length_is_only_known_when_it_is_said_what_the_length_is():
    part = rimmed()
    assert whole_length(part) == 40.0
    part.choices["length_is"] = WITHOUT_RIM
    assert whole_length(part) == 45.0
    del part.choices["length_is"]
    assert whole_length(part) is None and "The length is measured" in missing_sizes_of(part)


def test_a_part_in_inches_is_shown_in_inches():
    part = SolidPart(CYLINDER, {"outer_diameter": 25.4, "length": 50.8}, {"hole": NO_HOLE}, unit="in")
    doc = build_solid_part(part, "Peg")
    assert doc.units.display_unit == Unit.INCH and doc.name == "Peg"
    assert size_and_volume(doc)[0] == pytest.approx([25.4, 25.4, 50.8], abs=1e-3)


# ---- Nothing is assumed ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", PARTS)
def test_without_any_one_of_its_sizes_there_is_no_part(name):
    part = PARTS[name][0]
    assert reasons_not_to_build_solid(part) == []
    for key in part.sizes:
        less = SolidPart(part.kind, {**part.sizes, key: None}, part.choices)
        assert len(missing_sizes_of(less)) == 1
        with pytest.raises(ValueError, match="Still empty"):
            build_solid_part(less)


def test_an_unanswered_hole_question_is_not_taken_as_no_hole():
    part = SolidPart(CYLINDER, {"outer_diameter": 28.0, "length": 20.0})
    assert missing_sizes_of(part) == ["Hole along the middle"]
    with pytest.raises(ValueError):
        build_solid_part(part)


@pytest.mark.parametrize(
    "part, words",
    [
        (cylinder(THROUGH, hole_diameter=28.0), "as wide as the part"),
        (cylinder(BLIND, hole_diameter=10.0, hole_depth=20.0), "All the way through"),
        (cylinder(outer_diameter=0.0), "more than 0"),
        (rimmed(rim_diameter=22.0), "must be wider"),
        (rimmed(HEX_FLATS, rim_diameter=20.0), "must be wider"),
        (rimmed(HEX_CORNERS, rim_diameter=24.0), "20.8 mm from flat side to flat side"),
        (rimmed(rim_thickness=40.0), "as thick as the whole part"),
        (rimmed(hole=THROUGH, hole_diameter=22.0), "as wide as the part"),
        (rimmed(hole=BLIND, hole_diameter=9.0, hole_depth=40.0), "All the way through"),
        (rimmed(measured=WITHOUT_RIM, hole=BLIND_FROM_RIM, hole_diameter=9.0, hole_depth=45.0), "All the way through"),
        (cylinder(length=5000.0), "Check the units"),
        (pyramid("corner_edge", 21.0, 30.0, 30.0), "too short to reach a tip"),
        (pyramid("face_front", 9.0), "must be more than 9 mm"),
        (cone("slant", 25.0), "too short to reach a tip"),
        (cone("height", 0.0), "more than 0"),
        (bracket(thickness=45.0), "standing leg is too short"),
        (bracket(43.0), "standing leg is too short"),
        (bracket(0.0, [(6.0, 15.0)]), "runs into the bend"),
        (bracket(4.0, [], [(9.0, 15.0)]), "runs into the bend"),
        (bracket(0.0, [(47.0, 15.0)]), "over the end"),
        (bracket(0.0, [], [(30.0, 28.0)]), "over the side"),
        (bracket(0.0, [(20.0, 15.0), (25.0, 15.0)]), "into each other"),
        (bracket(0.0, [(30.0, 15.0)], lying_hole_diameter=196.85), "over the side"),
        (box(THROUGH, hole_diameter=12.0, hole_from_left=5.0, hole_from_front=15.0), "left or right"),
        (box(THROUGH, hole_diameter=12.0, hole_from_left=20.0, hole_from_front=40.0), "front or back"),
        (box(THROUGH, hole_diameter=50.0, hole_from_left=30.0, hole_from_front=22.5), "front or back"),
    ],
)
def test_sizes_that_do_not_fit_together_are_refused(part, words):
    assert any(words in p for p in fit_problems(part)), fit_problems(part)
    with pytest.raises(ValueError):
        build_solid_part(part)


def test_a_flat_part_is_not_built_here():
    with pytest.raises(ValueError):
        build_solid_part(SolidPart(FLAT_PART))
