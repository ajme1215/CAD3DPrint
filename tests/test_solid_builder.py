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
    BLIND,
    BOX,
    CYLINDER,
    FLAT_PART,
    NO_HOLE,
    THROUGH,
    SolidPart,
    fit_problems,
    missing_sizes_of,
    reasons_not_to_build_solid,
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


BOX_HOLE = {"hole_diameter": 12.0, "hole_from_left": 20.0, "hole_from_front": 15.0}
ROUND = math.pi / 4.0

PARTS = {
    "cylinder": (cylinder(), (28, 28, 20), ROUND * 28**2 * 20),
    "bushing": (cylinder(THROUGH, hole_diameter=12.0), (28, 28, 20), ROUND * (28**2 - 12**2) * 20),
    "cup": (cylinder(BLIND, hole_diameter=12.0, hole_depth=8.0), (28, 28, 20), ROUND * (28**2 * 20 - 12**2 * 8)),
    "box": (box(), (60, 45, 25), 60 * 45 * 25),
    "box, hole through": (box(THROUGH, **BOX_HOLE), (60, 45, 25), (60 * 45 - ROUND * 144) * 25),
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
        (cylinder(length=5000.0), "Check the units"),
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
