"""Printable threads without the window. Volumes are worked out here from the thread form, not taken from the program."""

import json
import math
import time

import numpy as np
import pytest
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.Bnd import Bnd_Box
from OCP.gp import gp_Trsf, gp_Vec
from scipy.spatial import cKDTree

from cad_core import Length, PartDocument, Sketch, SketchFeature, SketchPlane, inspect_face
from cad_core.modeling.feature_edit import SolidFeatureSession
from cad_core.modeling.features import ExtrudeExtent, ExtrudeFeature, HoleFeature, HoleType, OperationType, RevolveFeature, ThreadFeature
from cad_core.modeling import operations
from cad_core.modeling.operations import _volume, add_exact_box, boolean_common, get_indexed_edges, get_indexed_faces, inspect_edge
from cad_core.modeling.size_links import SizeRef
from cad_core.modeling.sizes import change_sizes, list_sizes
from cad_core.modeling.thread_ops import THREADS, Form, hold, thread_body, thread_form, thread_volume
from cad_core.modeling.tool_edit import ToolSession
from cad_core.tessellation import tessellate_shape
from print_export.exporters import export_stl
from print_export.print_checks import Limits, check_part, problem_text
from print_export.validator import validate_mesh
from tests.test_text_core import read_stl, volume
from tests.test_tools_core import rim_at

mm = Length.from_mm


def bolt(width: float = 8.0, length: float = 25.0, head: float = 6.0) -> PartDocument:
    """A square head with a rod on it, along Z from 0; no head: only the rod."""
    doc = PartDocument(name="Bolt")
    if head:
        sk = Sketch(id="sk_1", name="Sketch 1")
        sk.add_rectangle(-width, -width, 2 * width, 2 * width)
        doc.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.XY(), sk))
        doc.add_feature(ExtrudeFeature("ext_1", "Head", "sk_1", mm(head)))
    sk2 = Sketch(id="sk_2", name="Sketch 2")
    sk2.add_circle(sk2.add_point(0.0, 0.0), width / 2)
    doc.add_feature(SketchFeature("sk_2", "Sketch 2", SketchPlane.XY(head), sk2))
    doc.add_feature(ExtrudeFeature("ext_2", "Rod", "sk_2", mm(length), operation=OperationType.ADD if head else OperationType.NEW_BODY))
    assert doc.rebuild().success
    return doc


def nut(hole: float = 8.0, height: float = 8.0, size: float = 16.0, depth: float | None = None) -> PartDocument:
    doc = PartDocument(name="Nut")
    sk = Sketch(id="sk_1", name="Sketch 1")
    sk.add_rectangle(-size / 2, -size / 2, size, size)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.XY(), sk))
    doc.add_feature(ExtrudeFeature("ext_1", "Block", "sk_1", mm(height)))
    sk2 = Sketch(id="sk_2", name="Sketch 2")
    sk2.add_circle(sk2.add_point(0.0, 0.0), 1.0)
    doc.add_feature(SketchFeature("sk_2", "Sketch 2", SketchPlane.XY(height), sk2))
    extent = ExtrudeExtent.THROUGH_ALL if depth is None else ExtrudeExtent.BLIND
    doc.add_feature(HoleFeature("hole_1", "Hole 1", "sk_2", mm(hole), extent=extent, depth=mm(depth or 1.0)))
    assert doc.rebuild().success
    return doc


def round_at(shape, radius: float) -> int:
    return next(
        i for i in range(len(get_indexed_faces(shape)))
        if (info := inspect_face(shape, i)).surface_type == "Cylinder" and abs(info.radius_mm - radius) < 1e-6
    )


def add_thread(doc: PartDocument, radius: float, **fields):
    s = ToolSession(doc, "thread")
    s.click_face(round_at(s.pick_shape(), radius))
    res = s.update(**fields)
    assert res.ok, res.message
    fid, label = s.commit(doc)
    assert label == "Add Thread 1" and doc.rebuild().success
    return fid, res


def by_hand(form: Form, length: float, inside: bool) -> float:
    """The volume of a threaded stretch: thin slices, the circle of each cut in 4000 pieces."""
    z = np.linspace(0.0, length, 4001)
    full = np.clip(np.minimum(z, length - z) / min(form.pitch, length / 2), 0, 1)[:, None]
    off = np.abs(np.linspace(-0.5, 0.5, 4001)) * form.pitch
    tooth = np.interp(off, [form.crest_half, form.root_half], [1.0, 0.0])
    r = form.crest - (form.crest - form.root) * (1 - tooth) * full if inside else form.root + (form.crest - form.root) * tooth * full
    return float(np.trapezoid(math.pi * np.trapezoid(r * r, off / form.pitch * 0 + np.linspace(0, 1, 4001), axis=1), z))


def _screw_line(doc: PartDocument, size: str, inside: bool) -> float:
    """Where the middle of the crest passes the X axis, in turns."""
    p, crest = tessellate_shape(doc.last_build.shape)[1].vertices, thread_form(size, 0.2, inside).crest
    p = p[np.abs(np.hypot(p[:, 0], p[:, 1]) - crest) < 1e-4]
    low, high = p[:, 2].min(), p[:, 2].max()
    p = p[(p[:, 2] > low + 0.3 * (high - low)) & (p[:, 2] < high - 0.3 * (high - low))]
    turns = np.exp(2j * math.pi * (p[:, 2] / THREADS[size][1] - np.arctan2(p[:, 1], p[:, 0]) / (2 * math.pi)))
    middle = np.angle(turns.mean())
    off = np.angle(turns * np.exp(-1j * middle))
    return float((middle + (off.min() + off.max()) / 2) / (2 * math.pi))


def ready(shape) -> None:
    report = validate_mesh(tessellate_shape(shape)[1])
    assert report.is_print_ready and report.shell_count == 1, report.issues


def test_the_form_is_the_iso_one_without_a_gap():
    """Basic ISO sizes of a screw thread (ISO 724): diameter in the root of the nut thread."""
    for size, core in {"M4": 3.242, "M6": 4.917, "M8": 6.647, "M10": 8.376, "M12": 10.106, "M20": 17.294, "M30": 26.211}.items():
        form = thread_form(size, 0.0, False)
        assert (2 * form.root, 2 * form.crest) == pytest.approx((core, THREADS[size][0]), abs=1e-3)
        assert (form.crest_half, form.root_half) == pytest.approx((form.pitch / 16, form.pitch * 3 / 8))


@pytest.mark.parametrize("size", list(THREADS))
def test_every_size_is_closed_and_has_its_volume(size):
    for gap in (0.0, 0.2, 0.4 if hold(size, 0.4) > 0 else 0.1):
        for inside in (False, True):
            form, length = thread_form(size, gap, inside), 3.7 * THREADS[size][1]
            body, want = thread_body(form, length, inside), by_hand(form, length, inside)
            assert thread_volume(form, length, inside) == pytest.approx(want, rel=1e-5)
            assert _volume(body) == pytest.approx(want, rel=1e-4)
            ready(body)


@pytest.mark.parametrize("size", list(THREADS))
def test_every_gap_and_length_gives_a_closed_body(size):
    for i in range(13):
        gap, length = 0.05 * i, (2.0 + 0.37 * i) * THREADS[size][1]
        if hold(size, gap) > 0:
            for inside in (False, True):
                form = thread_form(size, gap, inside)
                assert _volume(thread_body(form, length, inside)) == pytest.approx(thread_volume(form, length, inside), rel=1e-4)


@pytest.mark.parametrize("size", ["M4", "M5", "M8", "M16", "M30"])
@pytest.mark.parametrize("gap", [0.1, 0.2])
def test_the_gap_is_the_distance_between_screw_and_nut(size, gap):
    def side(form: Form) -> np.ndarray:
        z = np.linspace(0, 3 * form.pitch, 30001)
        off = np.abs((z / form.pitch + 0.5) % 1.0 - 0.5) * form.pitch
        return np.c_[np.interp(off, [form.crest_half, form.root_half], [form.crest, form.root]), z]

    screw, wall = side(thread_form(size, gap, False)), side(thread_form(size, gap, True))
    pitch = THREADS[size][1]
    middle = screw[(screw[:, 1] > pitch) & (screw[:, 1] < 2 * pitch)]
    assert cKDTree(wall).query(middle)[0].min() == pytest.approx(gap, abs=2e-3)


@pytest.mark.parametrize("size", ["M4", "M8", "M12", "M20", "M30"])
def test_a_bolt_and_a_nut_have_the_right_volume_and_fit(size):
    width, pitch = THREADS[size]
    b, n = bolt(width, 5 * pitch + width), nut(width - pitch, 0.8 * width, 2 * width)
    before = volume(b), volume(n)
    _, res = add_thread(b, width / 2)
    assert b.get_feature("thr_1").size == size and "on a rod" in res.feature_status.message
    add_thread(n, (width - pitch) / 2)
    assert n.get_feature("thr_1").size == size
    length = 5 * pitch + width
    stretch = math.pi * width**2 / 4 * length
    assert volume(b) == pytest.approx(before[0] - stretch + by_hand(thread_form(size, 0.2, False), length, False), rel=1e-4)
    stretch = math.pi * (width - pitch) ** 2 / 4 * 0.8 * width
    assert volume(n) == pytest.approx(before[1] + stretch - by_hand(thread_form(size, 0.2, True), 0.8 * width, True), rel=1e-4)
    ready(b.last_build.shape)
    ready(n.last_build.shape)
    if size not in ("M4", "M8", "M30"):
        return
    # screwed on: the nut about two turns above the head, turned until both screw lines are in step
    on = 6.0 + 2 * pitch + (_screw_line(b, size, False) - _screw_line(n, size, True) - 6.0 / pitch) % 1.0 * pitch
    up = gp_Trsf()
    up.SetTranslation(gp_Vec(0, 0, on))
    there = BRepBuilderAPI_Transform(n.last_build.shape, up, True).Shape()
    assert _volume(boolean_common(there, b.last_build.shape)) == pytest.approx(0.0, abs=1e-6)
    if size != "M8":
        return
    up.SetTranslation(gp_Vec(0, 0, on + pitch / 2))  # half a turn off: now they do meet, so the check above means something
    there = BRepBuilderAPI_Transform(n.last_build.shape, up, True).Shape()
    assert _volume(boolean_common(there, b.last_build.shape)) > 0.01


def test_the_thread_is_right_handed():
    form = thread_form("M8", 0.0, False)
    mesh = tessellate_shape(thread_body(form, 10.0, False))[1]
    p = mesh.vertices[(np.hypot(*mesh.vertices[:, :2].T) > form.crest - 1e-3) & (abs(mesh.vertices[:, 2] - 5) < 3)]
    turn = (p[:, 2] / form.pitch - np.arctan2(p[:, 1], p[:, 0]) / (2 * math.pi) + 0.5) % 1.0 - 0.5
    assert len(p) > 100 and np.abs(turn).max() <= form.crest_half / form.pitch + 1e-3


@pytest.mark.parametrize("drawn", [6.4, 6.8, 7.3, 8.0, 8.4, 9.0])
def test_a_hole_of_another_width_gives_the_same_nut(drawn):
    doc = nut(drawn)
    add_thread(doc, drawn / 2, size="M8")
    assert volume(doc) == pytest.approx(16 * 16 * 8 - by_hand(thread_form("M8", 0.2, True), 8.0, True), rel=1e-4)
    ready(doc.last_build.shape)


def test_part_of_the_length_starts_at_the_open_end():
    doc = bolt()
    add_thread(doc, 4.0, whole=False, length=10.0)
    faces = [inspect_face(doc.last_build.shape, i) for i in range(len(get_indexed_faces(doc.last_build.shape)))]
    (plain,) = [f for f in faces if f.surface_type == "Cylinder"]
    assert plain.centroid_mm[2] == pytest.approx(6.0 + 7.5)  # the 15 mm next to the head stay plain
    s = ToolSession(doc, "thread", feature_id="thr_1")
    assert s.update(other_end=True).ok
    s.commit(doc)
    assert doc.rebuild().success
    faces = [inspect_face(doc.last_build.shape, i) for i in range(len(get_indexed_faces(doc.last_build.shape)))]
    (plain,) = [f for f in faces if f.surface_type == "Cylinder"]
    assert plain.centroid_mm[2] == pytest.approx(6.0 + 17.5)
    ready(doc.last_build.shape)


def _with_chamfer(doc: PartDocument, edge: int, size: float) -> None:
    s = SolidFeatureSession(doc, "chamfer")
    s.toggle_edge(edge)
    assert s.update(distance=size).ok
    s.commit(doc)
    assert doc.rebuild().success


def test_a_chamfered_rod_and_a_countersunk_hole_let_the_other_part_in():
    b, n = bolt(), nut(7.0)
    _with_chamfer(b, rim_at(b.last_build.shape, 0, 0, 31.0), 0.5)
    _with_chamfer(n, rim_at(n.last_build.shape, 0, 0, 8.0), 0.4)
    add_thread(b, 4.0)
    add_thread(n, 3.5)
    for doc in (b, n):
        ready(doc.last_build.shape)
    tip = tessellate_shape(b.last_build.shape)[1].vertices
    tip = tip[tip[:, 2] > 30.4]
    assert np.hypot(tip[:, 0], tip[:, 1]).max() <= thread_form("M8", 0.2, True).root  # goes into the nut
    mouth = tessellate_shape(n.last_build.shape)[1].vertices
    mouth = mouth[mouth[:, 2] > 7.599]
    assert np.hypot(mouth[:, 0], mouth[:, 1]).min() >= thread_form("M8", 0.2, True).crest - 1e-3


def test_blind_hole_rod_alone_and_a_thread_along_x():
    blind = nut(7.0, height=14.0, depth=10.0)
    add_thread(blind, 3.5)
    ready(blind.last_build.shape)
    alone = bolt(head=0.0, length=20.0)
    add_thread(alone, 4.0)
    assert volume(alone) == pytest.approx(by_hand(thread_form("M8", 0.2, False), 20.0, False), rel=1e-4)
    doc = PartDocument()
    sk = Sketch(id="sk_1", name="Sketch 1")
    sk.add_circle(sk.add_point(5.0, -3.0), 5.0)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.YZ(4.0), sk))
    doc.add_feature(ExtrudeFeature("ext_1", "Rod", "sk_1", mm(20.0)))
    assert doc.rebuild().success
    add_thread(doc, 5.0)
    assert doc.get_feature("thr_1").size == "M10"
    ready(doc.last_build.shape)
    m = doc.last_build.metrics
    assert (m.bbox_min_mm[0], m.bbox_max_mm[0]) == pytest.approx((4.0, 24.0), abs=1e-3)


def test_save_reload_and_a_clean_stl(tmp_path):
    doc = bolt()
    fid, _ = add_thread(doc, 4.0, gap=0.3, whole=False, length=12.5)
    doc.save_json(tmp_path / "part.cadproj.json")
    again = PartDocument.load_json(tmp_path / "part.cadproj.json")
    assert again.to_dict() == doc.to_dict() and again.rebuild().success and volume(again) == pytest.approx(volume(doc))
    export_stl(again.last_build.shape, tmp_path / "part.stl")
    report = validate_mesh(read_stl(tmp_path / "part.stl"))
    assert report.is_print_ready and report.shell_count == 1, report.issues
    f = doc.get_feature(fid)
    assert ThreadFeature.from_dict(json.loads(json.dumps(f.to_dict()))) == f


def test_the_thread_follows_changes_of_the_rod():
    doc = bolt()
    fid, _ = add_thread(doc, 4.0)
    doc.get_feature("ext_2").distance = mm(9.0)
    doc.get_feature("ext_1").distance = mm(20.0)
    doc.get_feature("sk_2").plane = SketchPlane.XY(20.0)
    assert doc.rebuild().success
    assert volume(doc) == pytest.approx(16 * 16 * 20 + by_hand(thread_form("M8", 0.2, False), 9.0, False), rel=1e-4)
    doc.get_feature("ext_2").suppressed = True
    status = {s.feature_id: s for s in doc.rebuild().feature_statuses}[fid]
    assert not status.success and "not there any more" in status.message


def test_other_steps_after_the_thread():
    doc = bolt()
    add_thread(doc, 4.0)
    before = volume(doc)
    sk = Sketch(id="sk_9", name="Sketch 9")
    sk.add_circle(sk.add_point(6.0, 6.0), 1.0)
    doc.add_feature(SketchFeature("sk_9", "Sketch 9", SketchPlane.XY(6.0), sk))
    doc.add_feature(HoleFeature("hole_9", "Hole 9", "sk_9", mm(2.0), extent=ExtrudeExtent.THROUGH_ALL))
    assert doc.rebuild().success and volume(doc) == pytest.approx(before - math.pi * 6.0, rel=1e-6)
    ready(doc.last_build.shape)
    s = ToolSession(doc, "shell")
    s.click_face(next(i for i in range(20) if inspect_face(s.pick_shape(), i).surface_type == "Plane"))
    res = s.update(thickness=1.0)
    assert not res.ok and 'delete "Thread 1"' in res.message


def test_a_pattern_of_threads_is_right_and_a_mirrored_one_is_said_to_be_left_handed():
    doc = bolt(head=0.0, length=12.0)
    fid, _ = add_thread(doc, 4.0)
    one = volume(doc)
    s = ToolSession(doc, "linear_pattern", source_ids=["ext_2", fid])
    assert s.update(count=3, spacing=15.0).ok
    s.commit(doc)
    assert doc.rebuild().success and volume(doc) == pytest.approx(3 * one, rel=1e-4)
    m = ToolSession(doc, "mirror")
    m.feature.sources = []
    m.click_face(next(i for i in range(200) if (f := inspect_face(m.pick_shape(), i)).surface_type == "Plane" and f.normal[2] < -0.9))
    res = m.update()
    assert res.ok and "left-handed" in " ".join(res.warnings)


@pytest.mark.parametrize("make, radius, fields, words", [
    (lambda: bolt(3.0), 1.5, {}, "smallest printed thread is M4"),
    (lambda: nut(2.5), 1.25, {}, "heat-set inserts"),
    (lambda: bolt(50.0, head=0.0), 25.0, {}, "the largest thread is M30"),
    (bolt, 4.0, {"size": "M12"}, "M12 needs a rod about 12 mm wide"),
    (bolt, 4.0, {"gap": 2.0}, "0 to 1 mm"),
    (bolt, 4.0, {"gap": 0.6}, "slide through"),
    (bolt, 4.0, {"whole": False, "length": 1.0}, "at least 2.5 mm"),
    (lambda: nut(8.0, size=8.1), 4.0, {}, "not enough material"),
    (lambda: bolt(4.0, 200.0), 2.0, {}, "too long"),
])
def test_what_cannot_be_made_is_said(make, radius, fields, words):
    s = ToolSession(make(), "thread")
    assert "Click the side of a rod" in s.missing_input()
    s.click_face(round_at(s.pick_shape(), radius))
    res = s.update(**fields)
    assert not res.ok and words in res.message, res.message


def test_a_flat_face_and_a_rod_with_a_hole_across_are_refused():
    doc = bolt()
    s = ToolSession(doc, "thread")
    with pytest.raises(ValueError, match="not round"):
        s.click_face(next(i for i in range(9) if inspect_face(s.pick_shape(), i).surface_type == "Plane"))
    sk = Sketch(id="sk_9", name="Sketch 9")
    sk.add_circle(sk.add_point(0.0, 20.0), 1.0)
    doc.add_feature(SketchFeature("sk_9", "Sketch 9", SketchPlane.XZ(-8.0), sk))
    doc.add_feature(HoleFeature("hole_9", "Hole 9", "sk_9", mm(2.0), extent=ExtrudeExtent.THROUGH_ALL))
    assert doc.rebuild().success
    s = ToolSession(doc, "thread")
    s.click_face(round_at(s.pick_shape(), 4.0))
    res = s.update()
    assert not res.ok and "before that step" in res.message


def test_a_threaded_part_is_measured_exactly_and_quickly():
    doc = bolt(4.0)
    add_thread(doc, 2.0)
    shape, box = doc.last_build.shape, Bnd_Box()
    start = time.perf_counter()
    BRepBndLib.AddOptimal_s(shape, box, False, True)
    slow, ours = time.perf_counter() - start, Bnd_Box()
    start = time.perf_counter()
    add_exact_box(shape, ours, True)
    assert time.perf_counter() - start < slow / 2
    m = doc.last_build.metrics
    assert (*m.bbox_min_mm, *m.bbox_max_mm) == pytest.approx(box.Get(), abs=1e-3)


def test_the_sizes_panel_has_the_gap_and_the_length():
    doc = bolt()
    fid, _ = add_thread(doc, 4.0, whole=False, length=10.0)
    assert {r.ref.key: r.mm for r in list_sizes(doc) if r.ref.feature_id == fid} == {"gap": 0.2, "length": 10.0}
    assert change_sizes(doc, {SizeRef(fid, "gap"): 0.3}).ok and doc.get_feature(fid).gap.mm == 0.3


def test_a_small_thread_with_a_wide_gap_warns():
    _, res = add_thread(bolt(4.0), 2.0)
    assert "only a little" in " ".join(res.warnings)
    _, res = add_thread(bolt(4.0), 2.0, gap=0.1)
    assert not res.warnings


def _checked(doc: PartDocument, radius: float, **fields) -> list:
    add_thread(doc, radius, **fields)
    shape = doc.last_build.shape
    display, mesh = tessellate_shape(shape)
    return check_part(shape, display, mesh, Limits())


@pytest.mark.parametrize("size", ["M4", "M5", "M6", "M8", "M16", "M20", "M30"])
def test_a_standing_thread_gives_no_false_alarm_in_the_print_checks(size):
    width, pitch = THREADS[size]
    for length in (12.0, 17.0, 20.3):
        assert _checked(bolt(width, length), width / 2, gap=0.1) == []
        assert _checked(nut(width - pitch, length / 1.5, 2 * width), (width - pitch) / 2, size=size, gap=0.1) == []


def test_a_thread_that_lies_down_is_one_row():
    doc = PartDocument()
    sk = Sketch(id="sk_1", name="Sketch 1")
    sk.add_circle(sk.add_point(0.0, 0.0), 4.0)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.YZ(), sk))
    doc.add_feature(ExtrudeFeature("ext_1", "Rod", "sk_1", mm(20.0)))
    assert doc.rebuild().success
    found = [p for p in _checked(doc, 4.0) if p.kind == "air"]
    assert len(found) == 1 and found[0].count > 5
    assert "thread prints best standing" in problem_text(found[0], str)


# ---- what the review found --------------------------------------------------------------------------------------------


def turned(points) -> PartDocument:
    """A part turned around Z, from its (radius, height) outline."""
    doc = PartDocument()
    sk = Sketch(id="sk_1", name="Sketch 1")
    ids = [sk.add_point(*p) for p in points]
    for a, b in zip(ids, ids[1:] + ids[:1]):
        sk.add_line(a, b)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.XZ(), sk))
    doc.add_feature(RevolveFeature("rev_1", "Turned", "sk_1"))
    assert doc.rebuild().success
    return doc


def drill(doc: PartDocument, top: float, dia: float, depth: float | None = None, name: str = "bore") -> None:
    sk = Sketch(id=f"sk_{name}", name=f"Sketch {name}")
    sk.add_point(0.0, 0.0)
    sk.add_circle(sk.add_point(0.0, 0.0), 1.0)
    doc.add_feature(SketchFeature(sk.id, sk.name, SketchPlane.XY(top), sk))
    extent = ExtrudeExtent.THROUGH_ALL if depth is None else ExtrudeExtent.BLIND
    doc.add_feature(HoleFeature(name, name, sk.id, mm(dia), extent=extent, depth=mm(depth or 1.0)))
    assert doc.rebuild().success


def widest(doc: PartDocument, low: float, high: float) -> float:
    v = tessellate_shape(doc.last_build.shape)[1].vertices
    v = v[(v[:, 2] >= low) & (v[:, 2] <= high)]
    return float(np.hypot(v[:, 0], v[:, 1]).max())


@pytest.mark.parametrize("chamfer", [0.0, 2.0])
@pytest.mark.parametrize("depth", [None, 3.0], ids=["bore", "socket"])
def test_what_is_inside_a_rod_stays(chamfer, depth):
    doc = bolt(20.0, 20.0, 0.0)
    if chamfer:
        _with_chamfer(doc, rim_at(doc.last_build.shape, 0, 0, 20.0), chamfer)
    drill(doc, 20.0, 8.0, depth)
    add_thread(doc, 10.0)
    v = tessellate_shape(doc.last_build.shape)[1].vertices
    inner = v[np.hypot(v[:, 0], v[:, 1]) < 4.001]
    assert inner[:, 2].min() == pytest.approx(0.0 if depth is None else 17.0) and inner[:, 2].max() == pytest.approx(20.0)
    form, long = thread_form("M20", 0.2, False), 20.0 - chamfer
    want = by_hand(form, long, False) + math.pi * form.root**2 * chamfer - math.pi * 16.0 * (depth or 20.0)
    assert volume(doc) == pytest.approx(want, rel=2e-2 if chamfer else 1e-4)
    ready(doc.last_build.shape)


def test_a_letter_cut_into_the_tip_of_a_long_rod_stays():
    doc = bolt(20.0, 100.0, 0.0)
    plain = volume(doc)
    s = ToolSession(doc, "text")
    s.click_face(next(i for i in range(3) if inspect_face(s.pick_shape(), i).centroid_mm[2] > 99))
    assert s.update(text="A", height=5.0, depth=0.3, cut=True).ok
    s.commit(doc)
    assert doc.rebuild().success
    letter = plain - volume(doc)
    add_thread(doc, 10.0)
    assert volume(doc) + letter == pytest.approx(by_hand(thread_form("M20", 0.2, False), 100.0, False), rel=2e-5)


def test_a_bore_too_close_to_the_thread_is_refused_with_the_width_that_fits():
    doc = bolt(20.0, 20.0, 0.0)
    drill(doc, 20.0, 16.9)
    s = ToolSession(doc, "thread")
    s.click_face(round_at(s.pick_shape(), 10.0))
    res = s.update()
    assert not res.ok and "within 16.3 mm" in res.message, res.message


def test_a_pin_in_the_middle_of_a_hole_stays():
    doc = turned([(1.0, 0.0), (12.0, 0.0), (12.0, 15.0), (6.0, 15.0), (6.0, 3.0), (1.0, 3.0)])
    pin = Sketch(id="sk_2", name="Sketch 2")
    pin.add_circle(pin.add_point(0.0, 0.0), 2.0)
    doc.add_feature(SketchFeature("sk_2", "Sketch 2", SketchPlane.XY(0.0), pin))
    doc.add_feature(ExtrudeFeature("ext_2", "Pin", "sk_2", mm(15.0), operation=OperationType.ADD))
    assert doc.rebuild().success
    before = volume(doc)
    add_thread(doc, 6.0)
    form = thread_form("M12", 0.2, True)
    assert volume(doc) == pytest.approx(before + math.pi * 36 * 12 - by_hand(form, 12.0, True), rel=1e-4)
    ready(doc.last_build.shape)


@pytest.mark.parametrize("points", [
    [(0, 0), (4, 0), (4, 20), (0, 24)],
    [(0, 0), (4, 0), (4, 20), (3, 21), (3, 24), (0, 24)],
    [(0, 0), (4, 0), (4, 20), (1, 23), (0, 23)],
], ids=["pointed", "pilot", "long chamfer"])
def test_the_tip_of_a_rod_keeps_its_form_and_lets_the_nut_on(points):
    doc = turned(points)
    _, res = add_thread(doc, 4.0)
    assert not res.warnings and widest(doc, 20.0, 30.0) <= thread_form("M8", 0.2, True).root
    top = max(p[1] for p in points)
    assert doc.last_build.metrics.bbox_max_mm[2] == pytest.approx(top)
    form = thread_form("M8", 0.2, False)
    outline = np.array([p for p in points if p[1] >= 20], dtype=float)
    z = np.linspace(20, top, 20001)
    tip = np.trapezoid(math.pi * np.minimum(np.interp(z, outline[:, 1], outline[:, 0]), form.root) ** 2, z)
    assert volume(doc) == pytest.approx(by_hand(form, 20.0, False) + tip, rel=1e-4)
    ready(doc.last_build.shape)


@pytest.mark.parametrize("points, radius, words", [
    ([(0, -5), (9, -5), (9, 0), (4, 0), (4, 20), (3.7, 20), (3.7, 30), (0, 30)], 4.0, "the rod in front of it is 7.4 mm wide and must be less than 6.8"),
    ([(0, 0), (9, 0), (9, 5), (4, 5), (4, 20), (9, 20), (9, 25), (0, 25)], 4.0, "neither end of it is open"),
    ([(3.4, 0), (9, 0), (9, 24), (3.75, 24), (3.75, 20), (3.4, 20)], 3.4, ""),
    ([(3.0, 0), (9, 0), (9, 20), (3.75, 20), (3.75, 15), (3.4, 15), (3.4, 5), (3.0, 5)], 3.4, "must be more than 7.7"),
], ids=["thick pilot", "between shoulders", "open at one end", "narrow counterbore"])
def test_a_thread_nothing_can_get_to_is_said(points, radius, words):
    size = {} if radius == 4.0 else {"size": "M8"}
    _, res = add_thread(turned(points), radius, **size)
    assert (words in " ".join(res.warnings)) if words else not res.warnings, res.warnings


def _two_plates(low: float, high: float) -> PartDocument:
    """Two plates over each other, held together at the back, with one hole through both."""
    doc = PartDocument()
    for i, (z, h) in enumerate(((0.0, low), (high, 30.0 - high))):
        sk = Sketch(id=f"sk_{i}", name=f"Sketch {i}")
        sk.add_rectangle(-10, -10, 20, 30)
        doc.add_feature(SketchFeature(sk.id, sk.name, SketchPlane.XY(z), sk))
        doc.add_feature(ExtrudeFeature(f"ext_{i}", f"Plate {i}", sk.id, mm(h), operation=OperationType.ADD if i else OperationType.NEW_BODY))
    sk = Sketch(id="sk_9", name="Sketch 9")
    sk.add_rectangle(-10, 12, 20, 8)
    doc.add_feature(SketchFeature("sk_9", "Sketch 9", SketchPlane.XY(0.0), sk))
    doc.add_feature(ExtrudeFeature("ext_9", "Back", "sk_9", mm(30.0), operation=OperationType.ADD))
    doc.rebuild()
    drill(doc, 30.0, 6.8)
    return doc


def test_the_thread_stays_in_its_own_hole_of_two():
    doc = _two_plates(10.0, 20.0)
    s = ToolSession(doc, "thread")
    shape = s.pick_shape()
    walls = [i for i in range(len(get_indexed_faces(shape))) if inspect_face(shape, i).surface_type == "Cylinder"]
    s.click_face(min(walls, key=lambda i: inspect_face(shape, i).centroid_mm[2]))
    assert s.update(size="M8", whole=False, length=2.5).ok
    s.commit(doc)
    doc.get_feature("ext_0").distance = mm(3.0)
    doc.get_feature("sk_1").plane = SketchPlane.XY(4.0)
    doc.get_feature("ext_1").distance = mm(26.0)
    assert doc.rebuild().success
    plain = [inspect_face(doc.last_build.shape, i) for i in range(len(get_indexed_faces(doc.last_build.shape)))]
    assert any(f.surface_type == "Cylinder" and f.centroid_mm[2] == pytest.approx(17.0) for f in plain)  # the upper one


def test_the_thread_moves_with_the_sketch_of_its_rod_or_hole():
    for doc, radius, sketch in ((bolt(), 4.0, "sk_2"), (nut(7.0), 3.5, "sk_2")):
        fid, _ = add_thread(doc, radius, size="M8")
        before = volume(doc)
        for p in doc.get_feature(sketch).sketch.points.values():
            p.x += 1.5
        assert doc.rebuild().success, [s.message for s in doc.last_build.feature_statuses]
        assert volume(doc) == pytest.approx(before, rel=1e-5)
        again = PartDocument.from_dict(json.loads(json.dumps(doc.to_dict())))
        assert again.rebuild().success and volume(again) == pytest.approx(before, rel=1e-5)


def test_a_copied_countersunk_hole_lets_the_screw_in_too():
    doc = nut(6.8, 12.0, 20.0)
    f = doc.get_feature("hole_1")
    f.hole_type, f.csk_diameter = HoleType.COUNTERSINK, mm(7.6)
    sk = Sketch(id="sk_5", name="Sketch 5")
    sk.add_rectangle(10, -10, 20, 20)
    doc.features.insert(2, SketchFeature("sk_5", "Sketch 5", SketchPlane.XY(), sk))
    doc.features.insert(3, ExtrudeFeature("ext_5", "More", "sk_5", mm(12.0), operation=OperationType.ADD))
    assert doc.rebuild().success
    whole = 40 * 20 * 12
    fid, _ = add_thread(doc, 3.4, size="M8")
    one = whole - volume(doc)
    s = ToolSession(doc, "linear_pattern", source_ids=["hole_1", fid])
    assert s.update(count=2, spacing=20.0).ok
    s.commit(doc)
    assert doc.rebuild().success and whole - volume(doc) == pytest.approx(2 * one, rel=1e-4)


@pytest.mark.parametrize("hole, size", [(5.0, "M6"), (6.8, "M8"), (4.2, "M5"), (3.3, "M4"), (8.0, "M8"), (12.0, "M12"), (14.0, "M14")])
def test_the_size_that_is_suggested_for_a_hole(hole, size):
    s = ToolSession(nut(hole, 10.0, 30.0), "thread")
    s.click_face(round_at(s.pick_shape(), hole / 2))
    assert s.feature.size == size


def test_a_metal_partner_leaves_the_whole_gap_to_this_part():
    a, b = bolt(8.0), bolt(8.0)
    _, res = add_thread(a, 4.0, gap=0.2, metal=True)
    assert not res.warnings
    add_thread(b, 4.0, gap=0.4, metal=False)
    assert volume(a) == pytest.approx(volume(b), rel=1e-6)


def test_a_mirrored_pattern_of_threads_is_said_to_be_left_handed():
    doc = bolt(head=0.0, length=12.0)
    fid, _ = add_thread(doc, 4.0)
    s = ToolSession(doc, "linear_pattern", source_ids=["ext_2", fid])
    assert s.update(count=2, spacing=15.0).ok
    pattern, _ = s.commit(doc)
    assert doc.rebuild().success
    m = ToolSession(doc, "mirror", source_ids=[pattern])
    m.click_face(next(i for i in range(200) if (f := inspect_face(m.pick_shape(), i)).surface_type == "Plane" and f.normal[2] < -0.9))
    assert "left-handed" in " ".join(m.update().warnings)


def test_a_chamfer_on_the_rim_of_a_thread_says_what_to_do():
    doc = bolt(head=0.0, length=12.0)
    add_thread(doc, 4.0)
    shape = doc.last_build.shape
    s = SolidFeatureSession(doc, "chamfer")
    s.toggle_edge(next(
        i for i in range(len(get_indexed_edges(shape))) if (e := inspect_edge(shape, i)).start_mm[2] == e.end_mm[2] == pytest.approx(12.0)
    ))
    res = s.update(distance=0.5)
    assert not res.ok and "add this step, then add the thread again" in res.message


def test_a_rod_drawn_as_two_arcs_gets_a_thread():
    doc = PartDocument()
    sk = Sketch(id="sk_1", name="Sketch 1")
    c, a, b = sk.add_point(0.0, 0.0), sk.add_point(4.0, 0.0), sk.add_point(-4.0, 0.0)
    sk.add_arc(c, a, b)
    sk.add_arc(c, b, a)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.XY(), sk))
    doc.add_feature(ExtrudeFeature("ext_1", "Rod", "sk_1", mm(12.0)))
    assert doc.rebuild().success
    add_thread(doc, 4.0)
    assert volume(doc) == pytest.approx(by_hand(thread_form("M8", 0.2, False), 12.0, False), rel=1e-4)


def test_small_messages():
    _, res = add_thread(bolt(length=12.0), 4.0, whole=False, length=50.0)
    assert "only 12 mm long" in " ".join(res.warnings)
    _, res = add_thread(nut(8.0, size=8.8), 4.0)
    assert "wall around the thread is thinner than 0.8 mm" in " ".join(res.warnings)
    s = ToolSession(bolt(60.0, 40.0, 0.0), "thread")
    s.click_face(round_at(s.pick_shape(), 30.0))
    assert "the largest thread is M30" in s.update().message
    doc = bolt(length=12.0)
    fid, _ = add_thread(doc, 4.0)
    assert change_sizes(doc, {SizeRef(fid, "gap"): 0.0}).ok


def test_a_long_thread_is_measured_once():
    doc = bolt(8.0, 140.0)
    add_thread(doc, 4.0)
    known = set(operations._MEASURED.known)
    assert doc.rebuild().success
    assert set(operations._MEASURED.known) == known  # measuring takes 3 s, at every later change of the part
