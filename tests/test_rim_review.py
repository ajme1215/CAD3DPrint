"""Found by the review of parts with a rim or a head (made-up sizes)."""

from __future__ import annotations

import pytest

from cad_core.modeling.document import PartDocument
from cad_core.modeling.feature_edit import SolidFeatureSession
from cad_core.units import Length
from sketch_ingest.solid_builder import build_solid_part
from sketch_ingest.solid_parts import BLIND_FROM_RIM, CYLINDER, NO_HOLE, RIM_OR_HEAD, THROUGH, WITHOUT_RIM, prefill
from test_solid_builder import cylinder, rimmed
from test_solid_history_review import _rim
from test_solid_reading_checks import fill


def status(doc: PartDocument, feature_id: str):
    return next(s for s in doc.last_build.feature_statuses if s.feature_id == feature_id)


def with_edge(part, radius: float, z: float, kind="fillet") -> tuple[PartDocument, str]:
    doc = build_solid_part(part)
    session = SolidFeatureSession(doc, kind)
    session.toggle_edge(_rim(doc, radius, z))
    size = {"radius": 1.0} if kind == "fillet" else {"distance": 1.0}
    assert session.update(**size).ok
    fid = session.commit(doc)[0]
    assert doc.rebuild().success
    return doc, fid


@pytest.mark.parametrize("kind", ["fillet", "chamfer"])
@pytest.mark.parametrize("hole", [NO_HOLE, THROUGH])
def test_the_corner_between_rim_and_body_follows_a_much_thinner_body(kind, hole, tmp_path):
    sizes = {"hole_diameter": 6.0} if hole == THROUGH else {}
    doc, fid = with_edge(rimmed(hole=hole, outer_diameter=20.0, rim_diameter=24.0, **sizes), 10.0, 5.0, kind)
    doc.save_json(tmp_path / "p.cadproj.json")
    for doc in (doc, PartDocument.load_json(tmp_path / "p.cadproj.json")):
        plain = doc.rebuild()
        for body in (15.0, 9.0, 20.0):
            doc.update_sketch_dimension("sk_body", "outer_diameter", body)
            doc.rebuild()
            assert status(doc, fid).success, status(doc, fid).message
        assert doc.last_build.metrics.volume_mm3 == pytest.approx(plain.metrics.volume_mm3)


def test_the_edge_of_a_hole_follows_a_much_smaller_hole():
    doc, fid = with_edge(cylinder(THROUGH, hole_diameter=16.0, outer_diameter=20.0), 8.0, 20.0, "chamfer")
    doc.get_feature("hole_1").diameter = Length.from_mm(11.0)
    doc.rebuild()
    assert status(doc, fid).success, status(doc, fid).message


@pytest.mark.parametrize("hole", [THROUGH, BLIND_FROM_RIM])
def test_the_corner_of_a_body_that_is_gone_does_not_move_to_the_hole(hole):
    sizes = {"hole_diameter": 8.0} | ({"hole_depth": 15.0} if hole == BLIND_FROM_RIM else {})
    doc, fid = with_edge(rimmed(hole=hole, outer_diameter=20.0, rim_diameter=40.0, rim_thickness=6.0, **sizes), 10.0, 6.0)
    doc.set_suppressed("ext_body", True)
    doc.rebuild()
    assert not status(doc, fid).success and "no longer exists" in status(doc, fid).message
    doc.set_suppressed("ext_body", False)
    doc.rebuild()
    assert status(doc, fid).success


@pytest.mark.parametrize("hole", [NO_HOLE, BLIND_FROM_RIM])
def test_a_rim_as_thick_as_the_part_is_long_is_said(hole):
    sizes = {"hole_diameter": 8.0, "hole_depth": 15.0} if hole == BLIND_FROM_RIM else {}
    doc = build_solid_part(rimmed(hole=hole, **sizes))
    assert not status(doc, "ext_body").warning
    doc.get_feature("ext_rim").distance = Length.from_mm(45.0)
    doc.rebuild()
    assert "adds nothing" in status(doc, "ext_body").warning


def test_a_hole_wider_than_the_round_part_is_said():
    doc = build_solid_part(rimmed(hole=THROUGH, outer_diameter=20.0, hole_diameter=16.0))
    doc.update_sketch_dimension("sk_body", "outer_diameter", 15.0)
    doc.rebuild()
    assert "just under 15 mm" in status(doc, "hole_1").warning


# ---- The form -----------------------------------------------------------------------------------------------


def test_a_head_thicker_than_the_length_beside_it_is_no_contradiction():
    from sketch_ingest.solid_parts import reasons_not_to_build_solid

    got = fill(
        RIM_OR_HEAD, ("30", 30, "rim_diameter"), ("17", 17, "rim_thickness"), ("13", 13, "outer_diameter"), ("11", 11, "length"),
        unit="mm",
    )
    assert "Only possible if the length is without the rim" in got.notes["rim_thickness"]
    assert "length" not in got.doubtful
    part = rimmed(measured=WITHOUT_RIM, rim_diameter=30.0, rim_thickness=17.0, outer_diameter=13.0, length=11.0)
    assert reasons_not_to_build_solid(part) == []


def test_holes_that_cannot_fit_a_rim_are_left_empty_too():
    deep = fill(RIM_OR_HEAD, ("90", 90, "hole_depth"), ("10", 10, "length"), ("4", 4, "rim_thickness"), unit="mm")
    assert "hole_depth" not in deep.part.sizes and "Not used" in deep.notes["hole_depth"]
    fits = fill(RIM_OR_HEAD, ("12", 12, "hole_depth"), ("10", 10, "length"), ("4", 4, "rim_thickness"), unit="mm")
    assert fits.part.sizes["hole_depth"] == 12  # possible if the length is without the rim
    wide = fill(RIM_OR_HEAD, ("916", 916, "hole_diameter"), ("30", 30, "rim_diameter"), unit="mm")
    assert "hole_diameter" not in wide.part.sizes and "Not used" in wide.notes["hole_diameter"]


def test_the_diameter_of_a_plain_cylinder_may_be_the_rim():
    from sketch_ingest.solid_parts import ReadSize, SolidReading

    reading = SolidReading(CYLINDER, sizes=[ReadSize("36 mm", 36, "mm", "outer_diameter")])
    got = prefill(reading, RIM_OR_HEAD)
    assert "outer_diameter" in got.doubtful and "may be the rim" in got.notes["outer_diameter"]
    assert not prefill(reading).doubtful


def test_the_whole_length_is_shown_exactly():
    from ui_desktop.app import create_application
    from ui_desktop.solid_form import SolidPartDialog

    create_application([])
    dlg = SolidPartDialog(part=rimmed(length=44.25))
    assert "44.25 mm" in dlg.lbl_height.text()
    dlg.deleteLater()
