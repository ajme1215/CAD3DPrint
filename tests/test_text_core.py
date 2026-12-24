"""Raised and cut text without the window. Expected volumes: the area of the letters times the depth."""

import json
import time

import numpy as np
import pytest
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.TopAbs import TopAbs_OUT
from OCP.gp import gp_Pnt

from cad_core import (
    Length, PartDocument, Sketch, SketchFeature, SketchPlane, create_flanged_pulley_document, create_mounting_bracket_document,
    inspect_face,
)
from cad_core.modeling import text_ops
from cad_core.modeling.feature_edit import SolidFeatureSession
from cad_core.modeling.features import ExtrudeFeature, TextFeature
from cad_core.modeling.operations import _area, get_indexed_faces
from cad_core.modeling.references import FaceRef, _face_sample_points
from cad_core.modeling.sizes import change_sizes, list_sizes, try_sizes
from cad_core.modeling.size_links import SizeRef
from cad_core.modeling.text_ops import _face, text_letters
from cad_core.modeling.tool_edit import ToolSession
from cad_core.tessellation import _weld_vertices, tessellate_shape
from cad_core.units import Angle
from print_export.exporters import export_stl
from print_export.print_checks import Limits, thin_walls
from print_export.validator import validate_mesh
from tests.test_tools_core import edge_at, face_at, plate, reloaded

mm = Length.from_mm


def letters_area(text: str, height: float) -> float:
    plane = SketchPlane.XY()
    return sum(_area(_face(s, lambda p: plane.to_3d(*p))) for letter in text_letters(text, height) for s in letter.shapes)


def add_text(doc: PartDocument, text="Ab8", *, face=None, fields=None, **where):
    """Text through the tool, as the window does it. ``where``: x= / y= / z= of the face. Returns (feature id, preview)."""
    s = ToolSession(doc, "text")
    s.click_face(face_at(s.pick_shape(), **(where or {"z": 10})) if face is None else face)
    res = s.update(text=text, **({"height": 6.0} | (fields or {})))
    assert res.ok, res.message
    fid, label = s.commit(doc)
    assert label == "Add Text 1" and doc.rebuild().success
    return fid, res


def read_stl(path):
    """The mesh a slicer gets from the file: separate triangles in short numbers, equal corners joined."""
    raw = path.read_bytes()
    count = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    tris = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count, 84)["v"]
    return _weld_vertices(tris.reshape(-1, 3).astype(float), np.arange(3 * count).reshape(-1, 3))


def volume(doc) -> float:
    return doc.last_build.metrics.volume_mm3


@pytest.mark.parametrize("where", [{"z": 10}, {"z": 0}, {"y": 0}, {"x": 40}], ids=["top", "bottom", "front", "side"])
@pytest.mark.parametrize("cut", [False, True], ids=["raised", "cut"])
def test_text_adds_or_takes_its_area_times_the_depth(where, cut):
    doc = plate(holes=())
    before, (lo, hi) = volume(doc), (doc.last_build.metrics.bbox_min_mm, doc.last_build.metrics.bbox_max_mm)
    fid, res = add_text(doc, "Ab8", fields={"cut": cut, "depth": 0.6}, **where)
    want = 0.6 * letters_area("Ab8", 6.0)
    assert volume(doc) - before == pytest.approx(-want if cut else want, rel=2e-3) and not res.warnings
    m = doc.last_build.metrics
    out = [abs(a - b) for a, b in zip((*lo, *hi), (*m.bbox_min_mm, *m.bbox_max_mm))]
    assert max(out) == pytest.approx(0.0 if cut else 0.6, abs=1e-4) and sum(out) == pytest.approx(max(out), abs=1e-3)
    report = validate_mesh(tessellate_shape(doc.last_build.shape)[1])
    assert report.is_print_ready and report.shell_count == 1, report.issues


def test_save_reload_and_a_clean_stl(tmp_path):
    doc = plate(holes=())
    fid, _ = add_text(doc, "Größe 5 & Ø", fields={"height": 4.0, "angle": 10.0})
    doc.save_json(tmp_path / "part.cadproj.json")
    again = PartDocument.load_json(tmp_path / "part.cadproj.json")
    assert again.to_dict() == doc.to_dict() and again.get_feature(fid).text == "Größe 5 & Ø"
    assert again.rebuild().success and volume(again) == pytest.approx(volume(doc))
    export_stl(again.last_build.shape, tmp_path / "part.stl")
    report = validate_mesh(read_stl(tmp_path / "part.stl"))
    assert report.is_print_ready and report.shell_count == 1, report.issues
    assert report.signed_volume_mm3 == pytest.approx(volume(doc), rel=1e-4)


def test_text_follows_its_face_and_stays_when_the_face_is_not_linked():
    doc = plate(holes=())
    fid, _ = add_text(doc, "Ab")
    raised = volume(doc) - 8000.0
    doc.get_feature("ext_1").distance = mm(25.0)
    assert doc.rebuild().success and volume(doc) == pytest.approx(20000.0 + raised, rel=1e-6)
    assert doc.last_build.metrics.bbox_max_mm[2] == pytest.approx(25.8, abs=1e-3)
    feat = doc.get_feature(fid)
    feat.face = FaceRef.fixed(SketchPlane.XY(10.0))  # inside the part now: never a silent hole or lump in there
    status = doc.rebuild().feature_statuses[-1]
    assert not status.success and "no flat face" in status.message


def test_letters_over_the_edge_are_named_and_a_text_beside_the_face_is_refused():
    doc = plate(holes=())
    _, res = add_text(doc, "ABCD", fields={"x": 0.0, "y": 10.0})
    assert res.warnings == ["2 letters do not lie fully on the face (A B); the part is 3 separate pieces now"]
    s = ToolSession(plate(holes=()), "text")
    s.click_face(face_at(s.pick_shape(), z=10))
    res = s.update(text="Hi", x=100.0)
    assert not res.ok and "not on the face" in res.message


def test_text_over_a_hole_says_so():
    s = ToolSession(plate(), "text")  # holes at 10, 10 and 30, 10
    s.click_face(face_at(s.pick_shape(), z=10))
    res = s.update(text="M", x=10.0, y=10.0, height=6.0)
    assert res.ok and res.warnings == ["1 letter does not lie fully on the face (M)"]


def test_a_cut_through_the_part_warns_about_the_loose_middle_of_an_o():
    doc = plate(holes=())
    _, res = add_text(doc, "O", fields={"cut": True, "depth": 12.0, "height": 10.0})
    assert res.ok and res.warnings == ["the letters go all the way through, or into a hollow; the part is 2 separate pieces now"]


@pytest.mark.parametrize("fields, words", [
    ({"text": "漢"}, "cannot write: 漢"),
    ({"text": "x" * 101}, "too long"),
    ({"text": "a", "height": 0.5}, "1 to 500 mm"),
    ({"text": "a", "depth": 0.0}, "more than 0"),
])
def test_what_cannot_be_made_is_said(fields, words):
    s = ToolSession(plate(), "text")
    s.click_face(face_at(s.pick_shape(), z=10))
    res = s.update(**fields)
    assert not res.ok and words in res.message


def test_missing_input_and_where_clicks_put_the_text():
    s = ToolSession(plate(), "text")
    assert "Click the flat face" in s.missing_input()
    top = face_at(s.pick_shape(), z=10)
    s.click_face(top, (35.0, 3.0, 10.0))
    assert s.missing_input() == "Type the text"
    f = s.feature
    assert (f.x.mm, f.y.mm) == pytest.approx((20.0, 10.0))  # the first click: the middle of the face
    s.click_face(top, (25.04, 7.0, 10.0))
    assert (f.x.mm, f.y.mm) == pytest.approx((25.0, 7.0))
    assert s.update(text="a").ok
    s.center_text()
    assert (f.x.mm, f.y.mm) == pytest.approx((20.0, 10.0))
    s.click_face(face_at(s.pick_shape(), y=0), (3.0, 0.0, 3.0))
    assert (f.x.mm, f.y.mm) == pytest.approx((20.0, 5.0))
    with pytest.raises(ValueError, match="not flat"):
        s.click_face(next(i for i in range(20) if _is_round(s.pick_shape(), i)))


def _is_round(shape, i) -> bool:
    return inspect_face(shape, i).surface_type == "Cylinder"


def test_text_can_be_patterned_and_mirrored():
    doc = plate(holes=())
    fid, _ = add_text(doc, "A", fields={"x": 8.0, "height": 5.0})
    one = volume(doc) - 8000.0
    s = ToolSession(doc, "linear_pattern", source_ids=[fid])
    assert s.feature.sources == [fid] and s.update(count=3, spacing=11.0).ok
    s.commit(doc)
    assert doc.rebuild().success and volume(doc) == pytest.approx(8000.0 + 3 * one, rel=1e-6)


def test_sizes_of_a_text_can_be_changed_and_its_place_may_be_negative():
    doc = plate(holes=())
    fid, _ = add_text(doc, "A")
    rows = {r.ref.key: (r.label, r.mm) for r in list_sizes(doc) if r.ref.feature_id == fid}
    assert rows == {"height": ("Letter height", 6.0), "depth": ("Stands out", 0.8), "x": ("Position X", 20.0), "y": ("Position Y", 10.0)}
    assert change_sizes(doc, {SizeRef(fid, "height"): 9.0}).ok and doc.get_feature(fid).height.mm == 9.0
    assert "not on the face" in try_sizes(doc, {SizeRef(fid, "x"): -50.0}).message


def test_the_print_checks_find_strokes_that_are_too_thin():
    doc = plate(holes=())
    fid, _ = add_text(doc, "Wall", fields={"height": 2.0, "depth": 1.0})
    assert thin_walls(tessellate_shape(doc.last_build.shape)[1], Limits())
    doc.get_feature(fid).height = mm(8.0)
    assert doc.rebuild().success
    assert not thin_walls(tessellate_shape(doc.last_build.shape)[1], Limits())


def test_an_older_file_without_text_is_unchanged_and_the_feature_survives_json():
    f = TextFeature("txt_1", "Text 1", "é漢", mm(5), mm(1), True, mm(-3), mm(2), Angle.from_degrees(-30), FaceRef.fixed(SketchPlane.XZ()))
    assert TextFeature.from_dict(json.loads(json.dumps(f.to_dict()))) == f
    doc = plate()
    assert reloaded(doc).to_dict() == doc.to_dict()


# ---- what the review found --------------------------------------------------------------------------------------------


def _outward(shape) -> list[bool]:
    """For every flat face: does its plane look away from the material?"""
    out = []
    for i, face in enumerate(get_indexed_faces(shape)):
        if inspect_face(shape, i).surface_type != "Plane":
            continue
        plane = SketchPlane.from_shape_face(shape, i)
        assert plane.normal == pytest.approx(inspect_face(shape, i).normal)
        p = _face_sample_points(face)[0] + 1e-3 * np.asarray(plane.normal)
        out.append(BRepClass3d_SolidClassifier(shape, gp_Pnt(*map(float, p)), 1e-7).State() == TopAbs_OUT)
    return out


def _chamfered() -> PartDocument:
    doc = plate(holes=())
    s = SolidFeatureSession(doc, "chamfer")
    s.toggle_edge(edge_at(s.pick_shape(), 20, 0, 10))
    assert s.update(distance=6.0).ok
    s.commit(doc)
    assert doc.rebuild().success
    return doc


def test_a_flat_face_always_looks_away_from_the_part():
    mirrored = plate(holes=())
    s = ToolSession(mirrored, "mirror")
    s.click_face(face_at(s.pick_shape(), x=40))
    s.commit(mirrored)
    for doc in (_chamfered(), mirrored, create_flanged_pulley_document(), create_mounting_bracket_document()):
        sides = _outward(doc.rebuild().shape)
        assert sides and all(sides), doc.name


@pytest.mark.parametrize("cut", [False, True], ids=["raised", "cut"])
def test_text_on_a_chamfer_and_under_a_turned_part(cut):
    want = 0.5 * letters_area("M3", 4.0)
    chamfer = _chamfered()
    index = next(i for i in range(9) if abs(inspect_face(chamfer.last_build.shape, i).normal[1] * inspect_face(chamfer.last_build.shape, i).normal[2]) > 0.1)
    turned = create_flanged_pulley_document()
    turned.rebuild()
    for doc, face in ((chamfer, index), (turned, face_at(turned.last_build.shape, z=turned.last_build.metrics.bbox_min_mm[2]))):
        before = volume(doc)
        s = ToolSession(doc, "text")
        s.click_face(face)
        x = {} if doc is chamfer else {"x": 0.0, "y": 0.5 * (turned.last_build.metrics.bbox_max_mm[1]) + 3.0}
        res = s.update(text="M3", height=4.0, depth=0.5, cut=cut, **x)
        assert res.ok and not res.warnings, (res.message, res.warnings)
        s.commit(doc)
        assert doc.rebuild().success and volume(doc) - before == pytest.approx(-want if cut else want, rel=3e-3)


@pytest.mark.parametrize("text", ["WAAXKVVY", "vyyvkARXWWÄA", "AVAWA__||"])
def test_words_whose_letters_touch_in_the_font_can_be_exported(text, tmp_path):
    doc = plate(holes=())
    add_text(doc, text, fields={"height": 3.0})
    export_stl(doc.last_build.shape, tmp_path / "part.stl")
    assert validate_mesh(read_stl(tmp_path / "part.stl")).is_print_ready


def test_a_letter_that_touches_the_edge_in_one_line_is_refused():
    s = ToolSession(plate(holes=()), "text")
    s.click_face(face_at(s.pick_shape(), z=10))
    xs = [p[0] for letter in text_letters("O", 6.0) for shape in letter.shapes for o in shape for seg in o for p in seg]
    res = s.update(text="O", height=6.0, cut=True, x=-min(xs))
    assert not res.ok and "move the text a little" in res.message


def test_a_text_that_removes_the_whole_part_or_changes_nothing_is_refused():
    doc = PartDocument()
    sk = Sketch(id="sk_1", name="Sketch 1")
    sk.add_rectangle(0.0, 0.0, 2.0, 2.0)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.XY(), sk))
    doc.add_feature(ExtrudeFeature("ext_1", "Extrude 1", "sk_1", mm(3.0)))
    assert doc.rebuild().success
    s = ToolSession(doc, "text")
    s.click_face(face_at(s.pick_shape(), z=3))
    res = s.update(text="I", height=20.0, depth=3.0, cut=True)
    assert not res.ok and "nothing would be left" in res.message


def test_shell_after_text_says_at_once_what_to_do():
    doc = plate(holes=())
    add_text(doc, "A")
    s = ToolSession(doc, "shell")
    s.click_face(face_at(s.pick_shape(), z=0))
    start = time.perf_counter()
    res = s.update(thickness=2.0)
    assert not res.ok and 'delete "Text 1"' in res.message and time.perf_counter() - start < 3.0


def test_the_same_text_is_worked_out_once():
    doc = plate(holes=())
    add_text(doc, "The quick brown fox", fields={"height": 2.0})
    known = set(text_ops._REMEMBERED.known)
    first = doc.last_build.shape
    assert doc.rebuild().success and set(text_ops._REMEMBERED.known) == known
    assert not doc.last_build.shape.IsSame(first)


def test_middle_of_the_face_before_the_text_is_typed():
    s = ToolSession(plate(holes=()), "text")
    top = face_at(s.pick_shape(), z=10)
    s.click_face(top)
    s.click_face(top, (5.0, 5.0, 10.0))
    s.center_text()
    assert (s.feature.x.mm, s.feature.y.mm) == pytest.approx((20.0, 10.0))


def test_a_click_moves_the_text_also_when_the_face_has_another_number_now():
    s = ToolSession(plate(holes=()), "text")
    top = face_at(s.pick_shape(), z=10)
    s.click_face(top)
    plane = s.feature.face.fallback_plane
    s.feature.face = FaceRef.fixed(SketchPlane(plane.origin_mm, plane.normal, plane.x_dir, "Face 77"))
    s.pick_face_refs = lambda: {}  # a face without a link to its feature
    s.click_face(top, (5.0, 5.0, 10.0))
    assert (s.feature.x.mm, s.feature.y.mm) == pytest.approx((5.0, 5.0))
