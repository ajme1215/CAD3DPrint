"""Names of sizes and lengths that follow formulas: changing, saving, loading, and what ends a link (made-up sizes)."""

from __future__ import annotations

import json

import pytest

from cad_core.modeling.document import PartDocument
from cad_core.modeling.features import ExtrudeFeature, HoleType
from cad_core.modeling.size_links import SizeRef
from cad_core.modeling.sizes import (
    check_opened, delete_name, get_size, link_again, list_sizes, name_size, reconcile, rename_size, set_size, type_name_value, type_size,
    unlink_size, users_of,
)
from cad_core.units import Length
from sketch_ingest.solid_builder import build_solid_part
from sketch_ingest.solid_parts import THROUGH
from test_sizes import ref_of
from test_solid_builder import cylinder, rimmed


def linked() -> tuple[PartDocument, SizeRef, SizeRef]:
    """A bushing with ``wall`` = its hole, 12 mm, and a length of ``wall * 2 + 1``."""
    doc = build_solid_part(cylinder(THROUGH, hole_diameter=12.0))
    hole, length = ref_of(doc, "hole_1", "Diameter"), ref_of(doc, "ext_base", "Distance")
    assert name_size(doc, hole, "wall").ok
    assert type_size(doc, length, "wall * 2 + 1", "mm").ok
    return doc, hole, length


def test_changing_one_name_changes_everything_that_uses_it():
    doc, hole, length = linked()
    assert (get_size(doc, hole), get_size(doc, length)) == (12.0, 25.0)
    assert type_name_value(doc, "wall", "10", "mm").ok
    assert (get_size(doc, hole), get_size(doc, length)) == (10.0, 21.0)
    assert doc.rebuild().metrics.bbox_max_mm[2] == pytest.approx(21.0)
    assert users_of(doc, "wall") and len(users_of(doc, "wall")) == 2


def test_names_can_use_names():
    doc, hole, length = linked()
    assert name_size(doc, length, "total").ok
    assert doc.size_links.names["total"].text == "wall * 2 + 1 mm" and doc.size_links.links[length].formula.text == "total"
    assert type_name_value(doc, "wall", "9", "mm").ok and get_size(doc, length) == 19.0


@pytest.mark.parametrize("text, words", [
    ("wall", "wall cannot use itself"), ("total + 1", "wall uses total, total uses wall"), ("gap", "no size with the name gap"),
    ("0", "more than 0"), ("3 - 9", "more than 0"), ("90", "would not work any more"), ("1 / 0", "divided by 0"), ("wall wall", "is missing"),
])
def test_a_refused_change_leaves_part_names_and_links_as_they_were(text, words):
    doc, _hole, length = linked()
    name_size(doc, length, "total")
    doc.rebuild()
    before = json.dumps(doc.to_dict())
    trial = type_name_value(doc, "wall", text, "mm")
    assert not trial.ok and words in trial.message, trial.message
    assert json.dumps(doc.to_dict()) == before
    trial = type_size(doc, length, "nothing * 2", "mm")
    assert not trial.ok and json.dumps(doc.to_dict()) == before


def test_names_and_links_survive_saving_and_opening(tmp_path):
    doc, hole, length = linked()
    name_size(doc, length, "total")
    set_size(doc, hole, 11.0)
    assert reconcile(doc)
    again = PartDocument.load_json(doc.save_json(tmp_path / "p.cadproj.json"))
    assert again.to_dict() == doc.to_dict() and check_opened(again) == []
    assert again.size_links == doc.size_links and again.size_links.names.keys() == {"wall", "total"}
    assert again.size_links.dropped[hole].text == "wall"
    assert type_name_value(again, "wall", "9", "mm").ok
    assert (get_size(again, length), get_size(again, hole)) == (19.0, 11.0)


def test_a_part_without_names_is_saved_as_before_and_old_files_open():
    doc = build_solid_part(cylinder(THROUGH, hole_diameter=12.0))
    data = doc.to_dict()
    assert set(data) == {"schema", "name", "units", "features"}
    old = PartDocument.from_dict(data)
    assert not old.size_links and check_opened(old) == [] and old.to_dict() == data


@pytest.mark.parametrize("sizes", [
    5, "x", [], [1], {"names": 3}, {"names": [4], "links": [None], "dropped": ["x"]}, {"links": [{"feature": "ext_base"}]},
    {"names": [{"name": "a", "formula": "b"}, {"name": "b", "formula": "a"}, {"name": "c", "formula": "a + 1"}, {"name": "ok", "formula": "3 mm"}]},
    {"names": [{"name": "in", "formula": "3 mm"}, {"name": "x", "formula": "__import__('os')"}, {"name": "ok", "formula": "3 mm"}, {"name": "OK", "formula": "4 mm"}]},
    {"links": [{"feature": "ext_base", "size": "distance", "formula": "gone * 2", "mm": 20.0}, {"feature": "no", "size": "distance", "formula": "2 mm", "mm": 2.0}]},
    {"links": [{"feature": "ext_base", "size": "name", "formula": "2 mm", "mm": 2.0}, {"feature": "ext_base", "size": "distance", "formula": "2", "mm": "x"}]},
])
def test_a_damaged_file_opens_with_its_lengths_as_they_are(sizes):
    plain = build_solid_part(cylinder(THROUGH, hole_diameter=12.0)).to_dict()
    doc = PartDocument.from_dict({**plain, "sizes": sizes})
    notes = check_opened(doc)
    assert doc.to_dict()["features"] == plain["features"] and doc.rebuild().success
    if '"ok"' in json.dumps(sizes):
        assert list(doc.size_links.names) == ["ok"] and notes
        assert type_name_value(doc, "ok", "4", "mm").ok
    assert not doc.size_links.links
    PartDocument.from_dict(doc.to_dict())


def test_a_file_whose_lengths_were_changed_elsewhere_keeps_the_lengths():
    doc, _hole, length = linked()
    data = doc.to_dict()
    ext = next(f for f in data["features"] if f["id"] == "ext_base")
    ext["distance"] = {"mm": 30.0}
    again = PartDocument.from_dict(data)
    notes = check_opened(again)
    assert len(notes) == 1 and "wall * 2 + 1 mm" in notes[0]
    assert get_size(again, length) == 30.0 and again.size_links.dropped[length].text == "wall * 2 + 1 mm"
    data = doc.to_dict()
    data["sizes"]["names"][0]["formula"] = "7 mm"  # the name was changed, the lengths were not
    again = PartDocument.from_dict(data)
    assert len(check_opened(again)) == 2 and get_size(again, length) == 25.0


def test_a_number_typed_elsewhere_wins_and_ends_only_that_link():
    doc, hole, length = linked()
    doc.get_feature("ext_base").distance = Length.from_mm(31.0)
    ended = reconcile(doc)
    assert len(ended) == 1 and "It was wall * 2 + 1 mm" in ended[0]
    assert type_name_value(doc, "wall", "10", "mm").ok
    assert (get_size(doc, hole), get_size(doc, length)) == (10.0, 31.0)
    assert link_again(doc, length).ok and get_size(doc, length) == 21.0 and not doc.size_links.dropped


def test_rounding_on_the_way_through_inches_does_not_end_a_link():
    doc, _hole, length = linked()
    doc.get_feature("ext_base").distance = Length.from_inch(Length.from_mm(25.0).inch + 1e-9)
    assert reconcile(doc) == [] and length in doc.size_links.links


def test_a_deleted_feature_takes_its_links_with_it_because_ids_are_used_again():
    doc, _hole, length = linked()
    ext = doc.get_feature("ext_base")
    doc.remove_feature("ext_base")
    assert length not in doc.size_links.links
    doc.features.insert(1, ExtrudeFeature("ext_base", "Another", ext.sketch_id, Length.from_mm(25.0)))
    assert reconcile(doc) == [] and type_name_value(doc, "wall", "10", "mm").ok
    assert get_size(doc, length) == 25.0


def test_a_length_that_is_gone_ends_its_link_and_that_is_said():
    doc, *_ = linked()
    hole = doc.get_feature("hole_1")
    hole.hole_type, hole.cbore_diameter, hole.cbore_depth = HoleType.COUNTERBORE, Length.from_mm(16.0), Length.from_mm(3.0)
    ref = ref_of(doc, "hole_1", "Counterbore diameter")
    assert type_size(doc, ref, "wall + 4", "mm").ok
    hole.hole_type, hole.cbore_diameter = HoleType.SIMPLE, None
    assert reconcile(doc) == ["Hole, Counterbore diameter is not used now, so it no longer follows wall + 4 mm."]
    assert ref not in doc.size_links.links and type_name_value(doc, "wall", "10", "mm").ok


def test_a_length_that_does_nothing_now_cannot_get_a_formula_or_a_name():
    doc, _hole, _length = linked()
    ref, before = SizeRef("hole_1", "depth"), doc.to_dict()
    assert ref not in [r.ref for r in list_sizes(doc)]
    assert not type_size(doc, ref, "wall / 2", "mm").ok and not name_size(doc, ref, "deep").ok
    assert doc.to_dict() == before


def test_a_plain_number_in_the_panel_and_unlinking_end_a_link_for_good():
    doc, hole, length = linked()
    trial = type_size(doc, length, "25", "mm")  # the same number as before, but typed
    assert trial.ok and "It was wall * 2 + 1 mm" in trial.warnings[0]
    assert length not in doc.size_links.links and doc.size_links.dropped[length].text == "wall * 2 + 1 mm"
    assert unlink_size(doc, length) and not doc.size_links.dropped  # the reminder can go too
    assert unlink_size(doc, hole) and not unlink_size(doc, hole)
    assert get_size(doc, hole) == 12.0 and users_of(doc, "wall") == []
    assert delete_name(doc, "wall").ok and not doc.size_links


def test_a_name_in_use_stays_and_a_new_name_goes_everywhere():
    doc, hole, length = linked()
    trial = delete_name(doc, "wall")
    assert not trial.ok and "still used by" in trial.message and "Diameter" in trial.message
    set_size(doc, length, 26.0)
    reconcile(doc)
    assert rename_size(doc, "wall", "bore").ok
    assert doc.size_links.links[hole].formula.text == "bore" and doc.size_links.dropped[length].text == "bore * 2 + 1 mm"
    assert not rename_size(doc, "bore", "in").ok and not rename_size(doc, "gone", "x").ok
    assert rename_size(doc, "bore", "Bore").ok and link_again(doc, length).ok


def test_a_name_that_is_taken_or_no_name():
    doc, _hole, length = linked()
    for name in ("wall", "WALL", "mm", "d1", "2x", ""):
        assert not name_size(doc, length, name).ok
    assert not name_size(doc, SizeRef("ext_base", "nothing"), "x").ok


def test_suppressed_features_follow_too():
    doc, hole, _length = linked()
    doc.set_suppressed("hole_1", True)
    trial = type_name_value(doc, "wall", "10", "mm")
    assert trial.ok and "not tried out" in trial.warnings[-1]
    doc.set_suppressed("hole_1", False)
    assert doc.rebuild().success and get_size(doc, hole) == 10.0


def test_inches_keep_their_meaning():
    doc = build_solid_part(rimmed())
    ref = ref_of(doc, "ext_rim", "Distance")
    assert name_size(doc, ref, "lip").ok and type_name_value(doc, "lip", "1/4", "in").ok
    assert doc.size_links.names["lip"].text == "1/4 in" and get_size(doc, ref) == pytest.approx(6.35)


def test_a_rebuild_never_writes_a_length():
    doc, _hole, length = linked()
    doc.get_feature("ext_base").distance = Length.from_mm(31.0)
    doc.rebuild()
    assert get_size(doc, length) == 31.0
