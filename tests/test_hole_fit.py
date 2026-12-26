"""A hole that no longer fits is said on its row: it touches or crosses an edge, breaks out at the side, or misses the part.

From the owner's click test: a bracket leg was made shorter, its outer hole cut a notch in the end, and every row said OK.
The hole itself is never moved.
"""

from __future__ import annotations

import pytest

from cad_core.modeling.document import PartDocument
from cad_core.units import Length
from sketch_ingest.solid_builder import build_solid_part
from sketch_ingest.solid_parts import BLIND, BLIND_FROM_RIM, THROUGH, fit_problems, reasons_not_to_build_solid
from test_solid_builder import BOX_HOLE, PARTS, box, bracket, cylinder, rimmed

IN = 25.4


def status(doc: PartDocument, feature_id: str):
    return next(s for s in doc.last_build.feature_statuses if s.feature_id == feature_id)


def change(doc: PartDocument, sketch: str, name: str, mm: float):
    assert doc.update_sketch_dimension(sketch, name, mm)
    doc.rebuild()


def inch_bracket(measured="corner", at=8.0, lying=11.0):
    part = bracket(
        0.0, [(at * IN, 1.0 * IN)], [(6.0 * IN, 1.0 * IN)], lying_leg=lying * IN, standing_leg=9.0 * IN,
        strip_width=2.0 * IN, thickness=0.25 * IN, lying_hole_diameter=0.75 * IN, standing_hole_diameter=0.75 * IN,
    )
    part.unit = "in"
    if measured == "end":
        part.sizes["lying_1_from_end"] = part.sizes.pop("lying_1_from_corner")
        part.choices["lying_1_measured"] = "end"
    return part


@pytest.mark.parametrize("name", PARTS)
def test_a_part_as_it_was_built_has_no_warning(name):
    assert [s.warning for s in build_solid_part(PARTS[name][0]).last_build.feature_statuses if s.warning] == []


def test_a_leg_made_shorter_than_its_hole_allows_is_said_with_the_largest_distance():
    doc = build_solid_part(inch_bracket())
    change(doc, "sk_base", "lying_leg", 8.0 * IN)
    st = status(doc, "hole_lying")
    assert st.success and "crosses an edge" in st.warning
    assert "lying_1_from_corner" in st.warning and "just under 7.625 in" in st.warning, st.warning
    assert doc.get_feature("sk_lying_holes").sketch.get_dimension_value("lying_1_from_corner").mm == 8.0 * IN  # not moved
    assert status(doc, "hole_standing").warning == ""
    change(doc, "sk_base", "lying_leg", 11.0 * IN)
    assert status(doc, "hole_lying").warning == ""


def test_a_hole_that_just_touches_the_edge_is_said_too():
    doc = build_solid_part(inch_bracket())
    change(doc, "sk_base", "lying_leg", 8.375 * IN)
    assert "touches an edge" in status(doc, "hole_lying").warning
    change(doc, "sk_base", "lying_leg", 8.40 * IN)
    assert status(doc, "hole_lying").warning == ""


def test_a_hole_that_misses_the_part_is_named_with_the_largest_distance():
    doc = build_solid_part(inch_bracket())
    change(doc, "sk_base", "lying_leg", 5.0 * IN)
    st = status(doc, "hole_lying")
    text = st.message + st.warning
    assert not st.success and "lying_1_from_corner" in text and "just under 4.625 in" in text, text


def test_one_of_several_holes_is_named():
    doc = build_solid_part(bracket(0.0, [(15.0, 10.0), (40.0, 20.0)], [(20.0, 15.0)]))
    change(doc, "sk_base", "lying_leg", 41.0)
    st = status(doc, "hole_lying")
    assert "Hole 2 crosses" in st.warning and "Hole 1" not in st.warning and "just under 37 mm" in st.warning, st.warning
    change(doc, "sk_base", "lying_leg", 30.0)
    st = status(doc, "hole_lying")
    assert "1 of 2 holes miss the body" in st.warning and "Hole 2 misses" in st.warning and "just under 26 mm" in st.warning


def test_a_hole_near_the_low_side_gets_the_smallest_distance():
    doc = build_solid_part(bracket(0.0, [(35.0, 15.0)]))
    change(doc, "sk_lying_holes", "lying_1_from_side", 2.0)
    warning = status(doc, "hole_lying").warning
    assert "lying_1_from_side" in warning and "just over 4 mm" in warning, warning
    change(doc, "sk_lying_holes", "lying_1_from_side", 15.0)
    change(doc, "sk_lying_holes", "lying_1_from_corner", 5.0)  # into the corner
    warning = status(doc, "hole_lying").warning
    assert "lying_1_from_corner" in warning and "just over 7 mm" in warning, warning


def test_a_box_made_smaller_than_its_hole_allows():
    doc = build_solid_part(box(BLIND, hole_depth=10.0, **BOX_HOLE))
    change(doc, "sk_base", "width", 24.0)
    assert "just under 18 mm" in status(doc, "hole_1").warning and "hole_from_left" in status(doc, "hole_1").warning
    change(doc, "sk_base", "width", 60.0)
    change(doc, "sk_base", "depth", 18.0)
    assert "just under 12 mm" in status(doc, "hole_1").warning and "hole_from_front" in status(doc, "hole_1").warning
    change(doc, "sk_base", "depth", 45.0)
    assert status(doc, "hole_1").warning == ""
    doc.get_feature("ext_base").distance = Length.from_mm(10.0)
    doc.rebuild()
    warning = status(doc, "hole_1").warning
    assert "all the way through" in warning and "just under 10 mm" in warning, warning


@pytest.mark.parametrize("hole", [THROUGH, BLIND])
def test_a_cylinder_made_thinner_than_its_hole(hole):
    more = {"hole_depth": 8.0} if hole == BLIND else {}
    doc = build_solid_part(cylinder(hole, hole_diameter=12.0, **more))
    change(doc, "sk_base", "outer_diameter", 12.0)
    st = status(doc, "hole_1")
    assert "just under 12 mm" in st.message + st.warning, st


@pytest.mark.parametrize("hole", [THROUGH, BLIND, BLIND_FROM_RIM])
def test_a_part_with_a_rim_made_thinner_than_its_hole(hole):
    """Drilled from the rim, the hole starts on a wide face and only breaks out further up."""
    more = {} if hole == THROUGH else {"hole_depth": 20.0}
    doc = build_solid_part(rimmed(hole=hole, hole_diameter=12.0, **more))
    change(doc, "sk_body", "outer_diameter", 10.0)
    st = status(doc, "hole_1")
    assert "just under 10 mm" in st.message + st.warning, st


def test_making_a_hole_wider_or_deeper_is_not_called_an_edge():
    from cad_core.modeling.features import HoleFeature

    doc = build_solid_part(box(BLIND, hole_depth=10.0, **BOX_HOLE))
    for i, (diameter, depth) in enumerate(((16.0, 5.0), (12.0, 15.0))):  # a wider step on top, and the same hole deeper
        doc.add_feature(
            HoleFeature(f"more_{i}", "More", "sk_hole", diameter=Length.from_mm(diameter), depth=Length.from_mm(depth))
        )
        doc.rebuild()
        assert status(doc, f"more_{i}").success and status(doc, f"more_{i}").warning == ""


# ---- Holes measured from the end of the leg ---------------------------------------------------------------


def hole_is_at(doc: PartDocument, x: float, y: float, z: float) -> bool:
    from test_solid_builder import _is_solid

    return not _is_solid(doc, x, y, z)


def test_a_hole_measured_from_the_end_follows_when_the_leg_changes(tmp_path):
    doc = build_solid_part(inch_bracket("end", at=2.0))
    assert hole_is_at(doc, 9.0 * IN, IN, 3.0) and not hole_is_at(doc, 2.0 * IN, IN, 3.0)
    for lying in (8.0, 14.0):
        change(doc, "sk_base", "lying_leg", lying * IN)
        assert all(s.success and not s.warning for s in doc.last_build.feature_statuses)
        assert hole_is_at(doc, (lying - 2.0) * IN, IN, 3.0) and not hole_is_at(doc, (lying - 4.0) * IN, IN, 3.0)
    doc.save_json(tmp_path / "part.cadproj.json")
    again = PartDocument.load_json(tmp_path / "part.cadproj.json")
    change(again, "sk_base", "lying_leg", 10.0 * IN)
    assert hole_is_at(again, 8.0 * IN, IN, 3.0)
    change(again, "sk_lying_end_holes", "lying_1_from_end", 3.0 * IN)
    assert hole_is_at(again, 7.0 * IN, IN, 3.0)
    change(again, "sk_lying_end_holes", "lying_1_from_end", 0.25 * IN)
    warning = status(again, "hole_lying_end").warning
    assert "lying_1_from_end" in warning and "just over 0.375 in" in warning, warning


def test_corner_and_end_can_be_mixed_on_both_legs():
    part = bracket(4.0, [(15.0, 15.0), (10.0, 15.0)], [(12.0, 15.0), (9.0, 15.0)])
    for leg in ("lying", "standing"):
        part.sizes[f"{leg}_2_from_end"] = part.sizes.pop(f"{leg}_2_from_corner")
        part.choices[f"{leg}_2_measured"] = "end"
    doc = build_solid_part(part)
    assert hole_is_at(doc, 15.0, 15.0, 1.5) and hole_is_at(doc, 40.0, 15.0, 1.5)
    assert hole_is_at(doc, 1.5, 15.0, 12.0) and hole_is_at(doc, 1.5, 15.0, 36.0)
    change(doc, "sk_base", "standing_leg", 65.0)
    assert hole_is_at(doc, 1.5, 15.0, 12.0) and hole_is_at(doc, 1.5, 15.0, 56.0) and not hole_is_at(doc, 1.5, 15.0, 36.0)
    change(doc, "sk_base", "standing_leg", 27.0)  # now the hole from the end reaches the hole from the corner
    assert "edge" in status(doc, "hole_standing_end").warning


@pytest.mark.parametrize("at, words", [(3.0, "over the end"), (44.0, "into the bend")])
def test_the_form_refuses_a_hole_from_the_end_that_does_not_fit(at, words):
    part = bracket(0.0, [(at, 15.0)])
    part.sizes["lying_1_from_end"] = part.sizes.pop("lying_1_from_corner")
    part.choices["lying_1_measured"] = "end"
    assert any(words in p for p in fit_problems(part)), fit_problems(part)


def test_the_form_names_the_limits_before_building():
    assert "less than 46 mm" in " ".join(fit_problems(bracket(0.0, [(47.0, 15.0)])))
    assert "more than 7 mm" in " ".join(fit_problems(bracket(0.0, [(6.0, 15.0)])))
    assert "less than 26 mm" in " ".join(fit_problems(bracket(0.0, [(30.0, 28.0)])))
    assert "less than 54 mm" in " ".join(fit_problems(box(THROUGH, hole_diameter=12.0, hole_from_left=55.0, hole_from_front=15.0)))


def test_a_hole_over_the_end_is_refused_while_the_thickness_is_still_missing():
    part = bracket(0.0, [(47.0, 15.0)], thickness=None)
    assert any("over the end" in r for r in reasons_not_to_build_solid(part))
