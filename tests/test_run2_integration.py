"""Phase 3B run 2 integration tests (cross-slice): hole wizard + picked-edge fillet / chamfer end to end.

Drives the GUI-free ``SolidFeatureSession`` exactly as the Feature panel does (S3), on the hole geometry (S1) and the
edge references (S2), through the step-0 rebuild in ``PartDocument``; then save / load, STL export and a model change
upstream (distance, direction) that the picked edges and the click-placed holes must follow.
"""

from __future__ import annotations

import math

import pytest

from cad_core import tessellate_shape
from cad_core.modeling.document import PartDocument
from cad_core.modeling.edge_refs import EdgeRef
from cad_core.modeling.feature_edit import SolidFeatureSession
from cad_core.modeling.features import (
    ChamferFeature,
    EdgeSelector,
    ExtrudeDirection,
    ExtrudeFeature,
    FilletFeature,
    HoleFeature,
    HoleType,
    SketchFeature,
)
from cad_core.modeling.operations import inspect_edge, inspect_face
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.solver import Sketch
from cad_core.units import Length
from print_export import export_stl, validate_mesh

XY = SketchPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), "XY")
W, H, T = 60.0, 40.0, 8.0


def _plate(thickness: float = T) -> PartDocument:
    doc = PartDocument(name="Run 2 plate")
    sk = Sketch(id="sk_1", name="Sketch 1")
    pts = [sk.add_point(x, y) for x, y in [(0, 0), (W, 0), (W, H), (0, H)]]
    for a, b in zip(pts, pts[1:] + pts[:1]):
        sk.add_line(a, b)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", XY, sk))
    doc.add_feature(ExtrudeFeature("ext_1", "Extrude 1", "sk_1", Length.from_mm(thickness)))
    assert doc.rebuild().success
    return doc


def _top_face(shape, z: float) -> int:
    for i in range(1_000):
        info = inspect_face(shape, i)
        if info.normal is not None and info.normal[2] > 0.999 and abs(info.centroid_mm[2] - z) < 1e-6:
            if info.area_mm2 > 0.5 * W * H:
                return i
    raise AssertionError("no top face")


def _edge(shape, pred) -> int:
    from cad_core.modeling.operations import get_indexed_edges

    hits = [i for i in range(len(get_indexed_edges(shape))) if pred(inspect_edge(shape, i))]
    assert len(hits) == 1, hits
    return hits[0]


def _vertical_corner(x: float, y: float):
    def pred(e) -> bool:
        return (
            e.curve_type == "Line"
            and abs(e.start_mm[0] - x) < 1e-6 and abs(e.start_mm[1] - y) < 1e-6
            and abs(e.end_mm[0] - x) < 1e-6 and abs(e.end_mm[1] - y) < 1e-6
        )
    return pred


def _circle_at(cx: float, cy: float, z: float, r: float):
    def pred(e) -> bool:
        return (
            e.curve_type == "Circle/Arc"
            and e.radius_mm is not None and abs(e.radius_mm - r) < 1e-6
            and abs(e.start_mm[2] - z) < 1e-6
            and abs(math.hypot(e.start_mm[0] - cx, e.start_mm[1] - cy) - r) < 1e-6
        )
    return pred


def _build_part() -> PartDocument:
    """Plate 60 x 40 x 8; two M3 counterbored through holes placed by clicking on the top face; R2 fillet on the
    (60, 40) vertical corner; 0.5 mm chamfer on the rim of the hole at (15, 20)."""
    doc = _plate()
    s = SolidFeatureSession(doc, "hole")
    top = _top_face(s.pick_shape(), T)
    s.set_placement_face(top)
    s.add_center_world((15.0, 20.0, T))
    s.add_center_world((45.0, 20.0, T))
    s.update(hole_type=HoleType.COUNTERBORE.value)
    s.apply_preset("M3", "normal")
    res = s.update(extent="through_all")
    assert res.ok, res.message
    s.commit(doc)
    assert doc.rebuild().success

    f = SolidFeatureSession(doc, "fillet")
    f.toggle_edge(_edge(f.pick_shape(), _vertical_corner(W, H)))
    res = f.update(radius=2.0)
    assert res.ok, res.message
    f.commit(doc)
    assert doc.rebuild().success

    c = SolidFeatureSession(doc, "chamfer")
    cb_r = 0.5 * doc.get_feature("hole_1").cbore_diameter.mm
    c.toggle_edge(_edge(c.pick_shape(), _circle_at(15.0, 20.0, T, cb_r)))
    res = c.update(distance=0.5)
    assert res.ok, res.message
    c.commit(doc)
    build = doc.rebuild()
    assert build.success, [st.message for st in build.feature_statuses]
    return doc


def _no_warnings(build) -> None:
    assert build.success, [st.message for st in build.feature_statuses if not st.success]
    assert [st.warning for st in build.feature_statuses if st.warning] == []


def test_click_placed_holes_fillet_and_chamfer_end_to_end():
    doc = _build_part()
    ids = [f.id for f in doc.features]
    assert ids == ["sk_1", "ext_1", "sk_2", "hole_1", "fil_1", "cha_1"]
    hole = doc.get_feature("hole_1")
    assert isinstance(hole, HoleFeature) and hole.sketch_id == "sk_2"
    assert (hole.size, hole.fit, hole.hole_type) == ("M3", "normal", HoleType.COUNTERBORE)
    assert doc.get_feature("sk_2").face_ref is not None and doc.get_feature("sk_2").face_ref.is_linked
    for fid in ("fil_1", "cha_1"):
        feat = doc.get_feature(fid)
        assert feat.edge_selector == EdgeSelector.PICKED and len(feat.edge_refs) == 1
    build = doc.rebuild()
    _no_warnings(build)
    m = build.metrics
    assert m.is_valid
    assert m.bbox_min_mm == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
    assert m.bbox_max_mm == pytest.approx((W, H, T), abs=1e-6)
    # Removed material: 2 counterbored through holes + the R2 corner fillet + a little chamfer
    d, cd, cdep = hole.diameter.mm, hole.cbore_diameter.mm, hole.cbore_depth.mm
    holes = 2 * (math.pi * (d / 2) ** 2 * (T - cdep) + math.pi * (cd / 2) ** 2 * cdep)
    fillet = (4.0 - math.pi) * T  # (r^2 - pi r^2 / 4) * height, r = 2
    removed = W * H * T - m.volume_mm3
    assert removed > holes + fillet
    assert removed < holes + fillet + 2 * math.pi * (cd / 2) * 0.5 * 0.5  # chamfer ring bound


@pytest.mark.parametrize("thickness", [5.0, 12.0])
def test_holes_fillet_and_chamfer_follow_a_thickness_change(thickness):
    doc = _build_part()
    doc.get_feature("ext_1").distance = Length.from_mm(thickness)
    build = doc.rebuild()
    _no_warnings(build)
    m = build.metrics
    assert m.bbox_max_mm == pytest.approx((W, H, thickness), abs=1e-6)
    shape = build.shape
    # the hole sketch rode up with the top face: the counterbore rim is at the new top
    hole = doc.get_feature("hole_1")
    cb_r = 0.5 * hole.cbore_diameter.mm
    _edge(shape, _circle_at(45.0, 20.0, thickness, cb_r))  # the un-chamfered hole: its rim is still a sharp circle
    # the fillet still rounds the (60, 40) corner: no sharp vertical edge there any more, the (0, 0) one is still sharp
    from cad_core.modeling.operations import get_indexed_edges

    sharp = [i for i in range(len(get_indexed_edges(shape))) if _vertical_corner(W, H)(inspect_edge(shape, i))]
    assert sharp == []
    _edge(shape, _vertical_corner(0.0, 0.0))


def test_direction_flip_never_rounds_a_different_edge():
    """Reverse: the plate goes down from z = 0. Each picked edge is found again or reported missing (a warning),
    never moved to another edge."""
    doc = _build_part()
    doc.get_feature("ext_1").direction = ExtrudeDirection.REVERSE
    build = doc.rebuild()
    statuses = {st.feature_id: st for st in build.feature_statuses}
    assert statuses["ext_1"].success and statuses["hole_1"].success
    assert build.metrics.bbox_min_mm[2] == pytest.approx(-T, abs=1e-6)
    shape = build.shape
    from cad_core.modeling.operations import get_indexed_edges

    edges = [inspect_edge(shape, i) for i in range(len(get_indexed_edges(shape)))]
    if statuses["fil_1"].success and not statuses["fil_1"].warning:
        # rounded corner = the picked (60, 40) one; the three others are still sharp
        assert not any(_vertical_corner(W, H)(e) for e in edges)
        for x, y in ((0.0, 0.0), (W, 0.0), (0.0, H)):
            assert sum(1 for e in edges if _vertical_corner(x, y)(e)) == 1


def test_save_load_round_trip_rebuilds_the_same_part(tmp_path):
    doc = _build_part()
    vol = doc.rebuild().metrics.volume_mm3
    path = doc.save_json(tmp_path / "run2.cadproj.json")
    loaded = PartDocument.load_json(path)
    assert loaded.to_dict() == doc.to_dict()
    for fid in ("fil_1", "cha_1"):
        refs = loaded.get_feature(fid).edge_refs
        assert refs and all(isinstance(r, EdgeRef) for r in refs)
    build = loaded.rebuild()
    _no_warnings(build)
    assert build.metrics.volume_mm3 == pytest.approx(vol, rel=1e-9)


def test_part_with_holes_and_blends_exports_a_watertight_stl(tmp_path):
    doc = _build_part()
    shape = doc.rebuild().shape
    _, print_mesh = tessellate_shape(shape)
    report = validate_mesh(print_mesh)
    assert report.boundary_edge_count == 0 and report.non_manifold_edge_count == 0, report.issues
    assert report.signed_volume_mm3 > 0
    out = export_stl(shape, tmp_path / "run2.stl")
    assert out.path.exists() and out.path.stat().st_size > 84


def test_editing_the_fillet_keeps_its_edge_and_no_change_ok_adds_nothing():
    doc = _build_part()
    before = doc.to_dict()
    s = SolidFeatureSession(doc, "fillet", feature_id="fil_1")
    assert s.edge_count() == 1 and len(s.picked_edge_indices()) == 1
    assert "not found" not in " ".join(s.edge_labels())
    res = s.update()
    assert res.ok and not s.dirty
    s.cancel()
    assert doc.to_dict() == before
    s = SolidFeatureSession(doc, "fillet", feature_id="fil_1")
    res = s.update(radius=3.0)
    assert res.ok and s.dirty
    s.commit(doc)
    _no_warnings(doc.rebuild())
    assert isinstance(doc.get_feature("fil_1"), FilletFeature)
    assert doc.get_feature("fil_1").radius.mm == pytest.approx(3.0)


def test_legacy_index_fillets_still_build_next_to_picked_ones():
    """A pre-run-2 style fillet (edge indices) and a picked chamfer live in one document and round-trip."""
    doc = _plate()
    shape = doc.last_build.shape
    idx = _edge(shape, _vertical_corner(0.0, 0.0))
    doc.add_feature(
        FilletFeature("fillet_edge_1", "Fillet Edge #0", Length.from_mm(1.0), EdgeSelector.EXPLICIT, [idx])
    )
    assert doc.rebuild().success
    c = SolidFeatureSession(doc, "chamfer")
    c.toggle_edge(_edge(c.pick_shape(), _vertical_corner(W, 0.0)))
    assert c.update(distance=1.0).ok
    c.commit(doc)
    data = doc.to_dict()
    assert "edge_refs" not in data["features"][2]  # legacy feature: no new key written
    assert data["features"][3]["edge_selector"] == "picked"
    again = PartDocument.from_dict(data)
    _no_warnings(again.rebuild())
    assert isinstance(again.get_feature("cha_1"), ChamferFeature)


def test_a_refused_fillet_names_the_picked_edges_in_words():
    """The rebuild passes each picked edge's description to the fillet, so a radius OpenCascade refuses says which
    edges (by the features and sketch lines they came from), not edge numbers."""
    doc = _plate()
    f = SolidFeatureSession(doc, "fillet")
    f.toggle_edge(_edge(f.pick_shape(), _vertical_corner(W, H)))
    f.toggle_edge(_edge(f.pick_shape(), _vertical_corner(0.0, 0.0)))
    assert f.update(radius=2.0).ok
    f.commit(doc)
    doc.get_feature("fil_1").radius = Length.from_mm(45.0)  # wider than the 40 mm side
    status = next(st for st in doc.rebuild().feature_statuses if st.feature_id == "fil_1")
    assert not status.success
    assert status.message.count("Extrude 1 side") == 2, status.message
    assert "smaller radius" in status.message
