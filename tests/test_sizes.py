"""Every length of a part in one list, and changing one of them safely (made-up sizes)."""

from __future__ import annotations

import pytest

from cad_core.modeling.document import PartDocument
from cad_core.modeling.features import ExtrudeExtent, HoleType, PlaneFeature
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import FaceRef
from cad_core.modeling.sizes import DIM, SizeRef, change_sizes, get_size, list_sizes, set_size, size_name, try_sizes
from cad_core.sketch.constraints import HorizontalDistanceConstraint
from cad_core.units import Length
from sketch_ingest.solid_builder import build_solid_part
from sketch_ingest.solid_parts import BLIND, THROUGH
from test_solid_builder import box, bracket, cylinder, rimmed


BOX_HOLE = {"hole_diameter": 8.0, "hole_from_left": 20.0, "hole_from_front": 15.0}


def ref_of(doc: PartDocument, where: str, label: str) -> SizeRef:
    found = [r.ref for r in list_sizes(doc) if (doc.get_feature(r.ref.feature_id).id, r.label) == (where, label)]
    assert len(found) == 1, [(r.ref.feature_id, r.label) for r in list_sizes(doc)]
    return found[0]


def test_the_list_has_every_size_of_a_box_with_a_hole():
    doc = build_solid_part(box(BLIND, hole_depth=9.0, **BOX_HOLE))
    rows = {(r.ref.feature_id, r.label): r.mm for r in list_sizes(doc)}
    assert rows[("ext_base", "Distance")] == 25.0
    assert rows[("hole_1", "Depth")] == 9.0 and ("hole_1", "Diameter") in rows
    assert ("sk_base", "width") in rows and ("sk_base", "depth") in rows
    order = [f.id for f in doc.features]
    seen = [r.ref.feature_id for r in list_sizes(doc)]
    assert seen == sorted(seen, key=order.index)


def test_sizes_that_do_nothing_are_left_out():
    doc = build_solid_part(box(THROUGH, **BOX_HOLE))
    assert ("hole_1", "Depth") not in {(r.ref.feature_id, r.label) for r in list_sizes(doc)}
    hole = doc.get_feature("hole_1")
    hole.hole_type, hole.cbore_diameter, hole.cbore_depth = HoleType.COUNTERBORE, Length.from_mm(20.0), Length.from_mm(3.0)
    labels = [r.label for r in list_sizes(doc) if r.ref.feature_id == "hole_1"]
    assert labels == ["Diameter", "Counterbore diameter", "Counterbore depth"]
    doc.get_feature("ext_base").extent = ExtrudeExtent.UP_TO_FACE
    assert not [r for r in list_sizes(doc) if r.ref.feature_id == "ext_base"]


@pytest.mark.parametrize("part", [box(THROUGH, **BOX_HOLE), cylinder(THROUGH, hole_diameter=12.0), rimmed(), bracket(4.0, [(30.0, 15.0)], [(30.0, 15.0)])])
def test_every_size_can_be_changed_and_is_what_the_part_has_afterwards(part):
    doc = build_solid_part(part)
    for row in list_sizes(doc):
        trial = change_sizes(doc, {row.ref: row.mm * 1.01})
        assert trial.ok, (row, trial.message)
        doc.rebuild()
        assert get_size(doc, row.ref) == pytest.approx(row.mm * 1.01)
        again = PartDocument.from_dict(doc.to_dict())
        assert again.rebuild().metrics.volume_mm3 == pytest.approx(doc.last_build.metrics.volume_mm3)


def test_a_refused_change_leaves_the_part_exactly_as_it_was():
    doc = build_solid_part(cylinder(THROUGH, hole_diameter=12.0))
    before = doc.to_dict()
    for value, words in ((0.0, "more than 0"), (-4.0, "more than 0"), (float("nan"), "not a number"), (1e9, "meters")):
        trial = change_sizes(doc, {ref_of(doc, "hole_1", "Diameter"): value})
        assert not trial.ok and words in trial.message, trial.message
    trial = change_sizes(doc, {ref_of(doc, "hole_1", "Diameter"): 90.0})  # wider than the part
    assert not trial.ok and "would not work any more" in trial.message
    assert doc.to_dict() == before
    assert not change_sizes(doc, {SizeRef("gone", "distance"): 5.0}).ok
    assert not change_sizes(doc, {SizeRef("hole_1", "name"): 5.0}).ok


def test_a_conflict_in_a_sketch_is_refused_and_moves_no_point():
    doc = build_solid_part(box())
    sketch = doc.get_feature("sk_base").sketch
    ids = {r.label: r.ref for r in list_sizes(doc) if r.ref.feature_id == "sk_base"}
    line = next(c for c in sketch.constraints if DIM + c.id == ids["width"].key)
    import dataclasses

    sketch.constraints.append(dataclasses.replace(line, id="twin", name="twin"))
    doc.rebuild()
    before = doc.to_dict()
    trial = change_sizes(doc, {ids["width"]: 70.0})
    assert not trial.ok and "would not work any more" in trial.message
    assert doc.to_dict() == before
    assert change_sizes(doc, {ids["width"]: 70.0, SizeRef("sk_base", DIM + "twin"): 70.0}).ok


def test_something_that_was_broken_before_does_not_block_other_sizes():
    doc = build_solid_part(cylinder(THROUGH, hole_diameter=12.0))
    doc.get_feature("hole_1").diameter = Length.from_mm(90.0)
    assert not doc.rebuild().feature_statuses[-1].success
    assert change_sizes(doc, {ref_of(doc, "ext_base", "Distance"): 33.0}).ok


def test_a_new_warning_is_said_but_the_change_is_made():
    doc = build_solid_part(bracket(0.0, [(40.0, 15.0)]))
    trial = change_sizes(doc, {ref_of(doc, "sk_base", "lying_leg"): 42.0})
    assert trial.ok and any("crosses an edge" in w for w in trial.warnings), trial


def test_a_distance_to_the_left_stays_to_the_left():
    doc = build_solid_part(box())
    sketch = doc.get_feature("sk_base").sketch
    a, b = sketch.add_point(0.0, 60.0), sketch.add_point(-12.0, 60.0)
    sketch.constraints.append(HorizontalDistanceConstraint("left", getattr(a, "id", a), getattr(b, "id", b), Length.from_mm(-12.0), "left"))
    ref = SizeRef("sk_base", DIM + "left")
    assert get_size(doc, ref) == 12.0
    set_size(doc, ref, 15.0)
    assert sketch.get_dimension_value("left").mm == -15.0 and get_size(doc, ref) == 15.0


def test_a_dimension_named_like_the_id_of_another_is_not_mixed_up():
    doc = build_solid_part(box())
    dims = [c for c in doc.get_feature("sk_base").sketch.constraints if getattr(c, "name", None) in ("width", "depth")]
    first, second = dims
    first.name = second.id
    old = get_size(doc, SizeRef("sk_base", DIM + first.id))
    set_size(doc, SizeRef("sk_base", DIM + second.id), 47.0)
    assert get_size(doc, SizeRef("sk_base", DIM + second.id)) == 47.0
    assert get_size(doc, SizeRef("sk_base", DIM + first.id)) == old


def test_a_plane_may_go_to_either_side():
    doc = build_solid_part(box())
    base = FaceRef.from_dict({**doc.last_build.face_ref(0).to_dict()}) if doc.last_build else None
    if base is None:
        base = doc.rebuild().face_ref(0)
    doc.add_feature(PlaneFeature("plane_1", "Plane 1", base, Length.from_mm(5.0)))
    ref = ref_of(doc, "plane_1", "Offset")
    assert change_sizes(doc, {ref: -7.0}).ok and get_size(doc, ref) == -7.0
    assert isinstance(base.fallback_plane, SketchPlane)


def test_a_suppressed_feature_gets_its_size_and_that_is_said():
    doc = build_solid_part(cylinder(THROUGH, hole_diameter=12.0))
    doc.set_suppressed("hole_1", True)
    ref = ref_of(doc, "hole_1", "Diameter")
    assert [r.suppressed for r in list_sizes(doc) if r.ref == ref] == [True]
    trial = change_sizes(doc, {ref: 10.0})
    assert trial.ok and "not tried out" in trial.warnings[-1] and get_size(doc, ref) == 10.0
    assert size_name(doc, ref).endswith(", Diameter")


def test_trying_changes_nothing():
    doc = build_solid_part(box(THROUGH, **BOX_HOLE))
    before = doc.to_dict()
    assert try_sizes(doc, {ref_of(doc, "ext_base", "Distance"): 31.0}).ok
    assert doc.to_dict() == before
