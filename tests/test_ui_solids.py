"""Offscreen Qt tests of the Phase 3B Extrude / Revolve panel inside CadMainWindow (slice S3).

Only blind extrudes without draft and normal revolves around ``axis_origin_2d / axis_dir_2d`` are relied on to
build here; for the other modes the tests check that the UI sets the right fields and reports the build cleanly.
"""

import math
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cad_core import Length, PartDocument, Sketch, SketchFeature, SketchPlane, create_mounting_bracket_document
from cad_core.modeling.document import BuildResult
from cad_core.modeling.feature_edit import describe_face_ref
from cad_core.modeling.features import (
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    OperationType,
    RevolveFeature,
)
from cad_core.modeling.operations import get_indexed_faces
from cad_core.modeling.references import FaceRef
from cad_core.sketch.picking import world_to_display
from ui_desktop.app import create_application
from ui_desktop.main_window import EXTRUDE_KEY, SKETCH_COMMAND_KEYS, SKETCH_TOOL_KEYS, CadMainWindow
from ui_desktop.viewport import SelectionInfo


def _window(doc: PartDocument | None = None, *, show: bool = False) -> CadMainWindow:
    create_application([])
    win = CadMainWindow(init_vtk=False)
    win.resize(1400, 900)
    win.viewport.vtk_widget.resize(1000, 700)
    if show:
        win.show()
        QApplication.processEvents()
    if doc is not None:
        win.load_document(doc)
    return win


def _rect_doc(*, extrude_mm: float | None = None, x0: float = 0.0, w: float = 40.0, h: float = 20.0, plane=None) -> PartDocument:
    doc = PartDocument(name="Solids")
    sk = Sketch(id="sk_1", name="Sketch 1")
    sk.add_rectangle(x0, 0.0, w, h)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", plane or SketchPlane.XY(), sk))
    if extrude_mm is not None:
        doc.add_feature(ExtrudeFeature("ext_1", "Extrude 1", "sk_1", Length.from_mm(extrude_mm)))
    return doc


def _click(win: CadMainWindow, u: float, v: float) -> None:
    x, y = win.display_point_for_uv(u, v)
    win.sketch_click_display(x, y, False, False)


def _volume(win: CadMainWindow) -> float:
    res = win.last_feature_preview
    assert res is not None and res.build is not None and res.build.metrics is not None
    return res.build.metrics.volume_mm3


def _type_value(spin, text: str) -> None:
    spin.selectAll()
    QTest.keyClicks(spin, text)


def test_sketch_extrude_typed_distance_preview_enter_ok_and_one_undo_step():
    win = _window(PartDocument(name="Plate"), show=True)
    # a sketch drawn in sketch mode
    win.start_sketch_on_plane("XY")
    win.sketch_tool_actions["rectangle"].trigger()
    _click(win, 0.0, 0.0)
    _click(win, 40.0, 20.0)
    assert win.finish_sketch() == "sk_1"
    depth = win.doc_history.undo_depth

    win.act_extrude.trigger()
    assert win.sketch_state == "feature" and win.in_feature_mode
    panel = win.feature_panel
    assert win.feature_dock.isVisible() and panel.kind == "extrude"
    assert panel.cmb_extent.currentText() == "Blind" and panel.cmb_operation.currentText() == "Add"
    assert QApplication.focusWidget() is panel.spin_distance  # typed value: the distance field has the focus
    assert win.viewport.preview_active and win.viewport.preview_operation == "add"
    assert win.viewport.arrow_visible
    assert _volume(win) == pytest.approx(40 * 20 * 10, rel=1e-6)
    assert "Extrude:" in win.command_line.text

    _type_value(panel.spin_distance, "25")
    assert panel.preview_pending  # debounced
    panel.request_preview_now()
    assert _volume(win) == pytest.approx(40 * 20 * 25, rel=1e-6)
    assert np.allclose(win.viewport.arrow_end, (20.0, 10.0, 25.0))
    assert win.document.get_feature("ext_1") is None  # nothing written yet

    _type_value(panel.spin_distance, "30")
    QTest.keyClick(panel.spin_distance, Qt.Key.Key_Return)  # Enter reads the typed value first
    assert win.sketch_state == "idle" and not win.feature_dock.isVisible()
    assert not win.viewport.preview_active and not win.viewport.arrow_visible
    feat = win.document.get_feature("ext_1")
    assert isinstance(feat, ExtrudeFeature) and feat.name == "Extrude 1" and feat.distance.mm == pytest.approx(30.0)
    assert win._last_build.metrics.volume_mm3 == pytest.approx(24000.0, rel=1e-6)
    assert win.feature_tree.item_for_feature("ext_1") is not None
    assert win.doc_history.undo_depth == depth + 1 and win.doc_history.undo_label == "Add Extrude 1"

    assert win.undo() and win.document.get_feature("ext_1") is None
    assert win.redo() and win.document.get_feature("ext_1").distance.mm == pytest.approx(30.0)
    win.close()


def test_cancel_and_escape_leave_the_document_and_history_unchanged():
    win = _window(_rect_doc(extrude_mm=10.0))
    before = win.document.to_dict()
    depth = win.doc_history.undo_depth
    assert win.start_solid_feature("extrude")
    win.feature_panel.spin_distance.setValue(44.0)
    win.feature_panel.cmb_operation.setCurrentIndex(win.feature_panel.cmb_operation.findData("cut"))
    win.feature_panel.request_preview_now()
    assert win.feature_session.feature.operation == OperationType.CUT  # (cuts the whole plate away)
    win.feature_panel.btn_cancel.click()
    assert win.sketch_state == "idle" and not win.viewport.preview_active
    assert win.document.to_dict() == before and win.doc_history.undo_depth == depth
    assert "cancelled" in win._status_label.text()

    assert win.start_solid_feature("revolve")
    win.act_sketch_escape.trigger()  # Esc = Cancel
    assert win.sketch_state == "idle" and win.document.to_dict() == before
    assert win.doc_history.undo_depth == depth
    win.close()


def test_tree_double_click_and_edit_feature_open_the_panel_on_the_feature():
    win = _window(_rect_doc(extrude_mm=10.0))
    depth = win.doc_history.undo_depth
    item = win.feature_tree.item_for_feature("ext_1")
    win.feature_tree.tree.itemDoubleClicked.emit(item, 0)
    assert win.sketch_state == "feature" and not win.feature_session.is_new
    assert "Editing Extrude 1" in win.feature_panel.title_label.text()
    assert win.feature_panel.distance_mm() == pytest.approx(10.0)
    win.feature_panel.spin_distance.setValue(15.0)
    assert win.commit_solid_feature() == "ext_1"
    assert [f.id for f in win.document.features] == ["sk_1", "ext_1"]
    assert win.document.get_feature("ext_1").distance.mm == pytest.approx(15.0)
    assert win.doc_history.undo_depth == depth + 1 and win.doc_history.undo_label == "Edit Extrude 1"

    # unchanged edit: OK adds no undo step
    win.edit_solid_feature("ext_1")
    assert win.commit_solid_feature() == "ext_1" and win.doc_history.undo_depth == depth + 1

    # context menu: Edit Feature... on solids only; sketch double-click still opens the sketch
    menu = win.feature_tree.context_menu_for(win.feature_tree.item_for_feature("ext_1"))
    edit = next(a for a in menu.actions() if a.text() == "Edit Feature...")
    edit.trigger()
    assert win.sketch_state == "feature" and win.feature_session.feature_id == "ext_1"
    win.cancel_solid_feature()
    sk_menu = win.feature_tree.context_menu_for(win.feature_tree.item_for_feature("sk_1"))
    assert "Edit Feature..." not in [a.text() for a in sk_menu.actions()]
    win.feature_tree.tree.itemDoubleClicked.emit(win.feature_tree.item_for_feature("sk_1"), 0)
    assert win.sketch_state == "editing"
    win.cancel_sketch(confirm=False)
    win.close()


def test_revolve_with_axis_choice():
    doc = _rect_doc(x0=10.0, w=10.0, h=30.0, plane=SketchPlane.XZ())
    sk = doc.get_feature("sk_1").sketch
    a, b = sk.add_point(0.0, -5.0), sk.add_point(0.0, 40.0)
    axis_line = sk.add_line(a, b, construction=True)
    win = _window(doc)
    win.act_revolve.trigger()
    panel = win.feature_panel
    assert win.sketch_state == "feature" and panel.kind == "revolve"
    labels = [panel.cmb_axis.itemText(i) for i in range(panel.cmb_axis.count())]
    assert labels[:2] == ["Sketch X axis", "Sketch Y axis"] and labels[2].endswith("(construction)")
    assert panel.cmb_axis.currentIndex() == 2  # the construction line is the default axis
    assert not panel.form.isRowVisible(panel.spin_distance) and panel.form.isRowVisible(panel.cmb_axis)
    assert not win.viewport.arrow_visible
    assert _volume(win) == pytest.approx(2 * math.pi * 15.0 * 300.0, rel=1e-4)  # Pappus (axis_2d of the line)
    assert win.feature_session.feature.axis_ref == axis_line.id

    panel.cmb_axis.setCurrentIndex(1)  # Sketch Y axis
    _type_value(panel.spin_angle, "180")
    panel.request_preview_now()
    f = win.feature_session.feature
    assert f.axis_ref is None and f.axis_dir_2d == (0.0, 1.0) and f.angle.degrees == pytest.approx(180.0)
    assert _volume(win) == pytest.approx(math.pi * 15.0 * 300.0, rel=1e-4)
    fid = win.commit_solid_feature()
    assert fid == "rev_1"
    rev = win.document.get_feature("rev_1")
    assert isinstance(rev, RevolveFeature) and rev.angle.degrees == pytest.approx(180.0) and rev.axis_ref is None
    assert win.doc_history.undo_label == "Add Revolve 1"

    # editing it shows its axis; reverse direction is stored and reported cleanly (built by slice S1)
    win.edit_solid_feature("rev_1")
    assert panel.cmb_axis.currentIndex() == 1
    panel.cmb_direction.setCurrentIndex(panel.cmb_direction.findData("reverse"))
    res = win.update_feature_preview()
    assert win.feature_session.feature.direction == ExtrudeDirection.REVERSE
    assert res.ok or res.message
    assert panel.btn_ok.isEnabled() == res.ok
    win.cancel_solid_feature()
    win.close()


def test_pick_face_for_up_to_face_sets_the_reference():
    doc = _rect_doc(extrude_mm=10.0)
    sk2 = Sketch(id="sk_2", name="Sketch 2")
    sk2.add_rectangle(5.0, 5.0, 10.0, 10.0)
    doc.add_feature(SketchFeature("sk_2", "Sketch 2", SketchPlane.XY(-20.0), sk2))
    win = _window(doc)
    assert win.start_solid_feature("extrude")
    assert win.feature_session.sketch_id == "sk_2"  # the most recent sketch
    panel = win.feature_panel
    panel.cmb_extent.setCurrentIndex(panel.cmb_extent.findData("up_to_face"))
    assert not panel.spin_distance.isEnabled() and panel.form.isRowVisible(panel.face_row)
    panel.request_preview_now()
    assert not win.viewport.arrow_visible  # the arrow is for blind extrudes

    panel.btn_pick_face.click()
    assert win.feature_picking_face and win.viewport._selection_mode == "face"
    assert not win.viewport.preview_active  # the document's model is shown for picking
    assert "Up to Face" in win.command_line.text
    # Esc stops picking but keeps the panel open
    win.act_sketch_escape.trigger()
    assert not win.feature_picking_face and win.sketch_state == "feature"
    assert win.viewport._selection_mode == "auto"

    shape = win._last_build.shape
    planar = {i: SketchPlane.from_shape_face(shape, i) for i in range(len(get_indexed_faces(shape)))}
    top = next(i for i, p in planar.items() if p.normal[2] > 0.99 and abs(p.origin_mm[2] - 10.0) < 1e-6)
    panel.btn_pick_face.click()
    win._on_entity_selected(SelectionInfo(kind="none", entity_id=-1))
    assert win.feature_picking_face  # still waiting
    win._on_entity_selected(SelectionInfo(kind="face", entity_id=top))
    assert not win.feature_picking_face and win.sketch_state == "feature"
    expected = win._last_build.face_ref(top) or FaceRef.fixed(planar[top])
    f = win.feature_session.feature
    assert f.extent == ExtrudeExtent.UP_TO_FACE and f.up_to_face == expected
    assert panel.face_label.text() == describe_face_ref(win.document, expected)
    if not expected.is_linked:
        assert panel.face_label.text() == "fixed plane (not linked)"
    res = win.last_feature_preview
    assert res is not None and (res.ok or res.message)
    assert panel.btn_ok.isEnabled() == res.ok
    if not res.ok:  # OK refuses a feature that does not build; the panel stays open
        assert win.commit_solid_feature() is None and win.sketch_state == "feature"
    win.cancel_solid_feature()
    win.close()


def test_up_to_face_refuses_a_curved_face():
    win = _window(create_mounting_bracket_document())
    shape = win._last_build.shape
    curved = []
    for i in range(len(get_indexed_faces(shape))):
        try:
            SketchPlane.from_shape_face(shape, i)
        except ValueError:
            curved.append(i)
    assert win.start_solid_feature("extrude")
    assert win.start_up_to_face_pick()
    win._on_entity_selected(SelectionInfo(kind="face", entity_id=curved[0]))
    assert win.feature_picking_face and "not planar" in win._status_label.text()
    assert win.feature_session.feature.up_to_face is None
    win.feature_escape()
    win.feature_escape()
    assert win.sketch_state == "idle"
    win.close()


def test_arrow_drag_updates_the_distance():
    win = _window(_rect_doc())
    win.viewport.set_view_preset("iso")
    assert win.start_solid_feature("extrude")
    vp = win.viewport
    cam = vp.camera_state()
    start, end = np.asarray(vp.arrow_start), np.asarray(vp.arrow_end)
    assert np.allclose(start, (20.0, 10.0, 0.0)) and np.allclose(end, (20.0, 10.0, 10.0))

    # grab the arrow a little below its tip: the press offset keeps the value from jumping
    grab = world_to_display(cam, start + (end - start) * 0.8)
    assert vp.arrow_hit_display(*grab)
    assert not vp.arrow_hit_display(grab[0] + 80.0, grab[1])
    vp.arrow_pressed.emit(*grab)
    assert win._arrow_drag is not None
    vp.arrow_dragged.emit(*grab)
    assert win.feature_session.feature.distance.mm == pytest.approx(10.0)
    to = world_to_display(cam, (20.0, 10.0, 8.0 + 20.0))  # the grabbed point moved up 20 mm
    vp.arrow_dragged.emit(*to)
    assert win.feature_panel.distance_mm() == pytest.approx(30.0, abs=0.051)
    assert win.feature_panel.preview_pending
    vp.arrow_released.emit(*to)
    assert win._arrow_drag is None and not win.feature_panel.preview_pending
    assert _volume(win) == pytest.approx(800.0 * win.feature_session.feature.distance.mm, rel=1e-6)

    # dragging through the sketch plane flips to Reverse
    tip = world_to_display(cam, vp.arrow_end)
    vp.arrow_pressed.emit(*tip)
    below = world_to_display(cam, (20.0, 10.0, -12.0))
    vp.arrow_released.emit(*below)
    f = win.feature_session.feature
    assert f.direction == ExtrudeDirection.REVERSE and f.distance.mm == pytest.approx(12.0, abs=0.051)
    assert win.feature_panel.cmb_direction.currentData() == "reverse"
    assert vp.arrow_end[2] < 0.0

    # the interactor style routes a press on the arrow to the arrow (no orbit)
    style = vp._style
    inter = style.GetInteractor()
    tip = world_to_display(cam, vp.arrow_end)
    seen: list[tuple[str, float, float]] = []
    vp.arrow_pressed.connect(lambda x, y: seen.append(("press", x, y)))
    vp.arrow_released.connect(lambda x, y: seen.append(("release", x, y)))
    inter.SetEventInformation(int(round(tip[0])), int(round(tip[1])), 0, 0)
    style._on_left_down(None, "LeftButtonPressEvent")
    assert style._arrow_drag and seen[0][0] == "press"
    style._on_left_up(None, "LeftButtonReleaseEvent")
    assert not style._arrow_drag and seen[-1][0] == "release"
    assert win.commit_solid_feature() == "ext_1"
    assert win.document.get_feature("ext_1").direction == ExtrudeDirection.REVERSE
    win.close()


def test_sketch_on_face_records_the_face_and_reediting_keeps_it():
    win = _window(_rect_doc(extrude_mm=10.0))
    shape = win._last_build.shape
    planar = {}
    for i in range(len(get_indexed_faces(shape))):
        planar[i] = SketchPlane.from_shape_face(shape, i)
    top = next(i for i, p in planar.items() if p.normal[2] > 0.99)
    expected = win._last_build.face_ref(top) or FaceRef.fixed(planar[top])
    assert win.start_sketch_on_face()
    win._on_entity_selected(SelectionInfo(kind="face", entity_id=top))
    win.sketch_tool_actions["circle"].trigger()
    _click(win, 20.0, 10.0)
    _click(win, 24.0, 10.0)
    fid = win.finish_sketch()
    feat = win.document.get_feature(fid)
    assert isinstance(feat, SketchFeature) and feat.face_ref == expected
    win.inspector.set_feature(win.document, feat)
    texts = _inspector_texts(win)
    assert ("not linked (fixed plane)" in texts) or any(t.startswith("linked to ") for t in texts)

    # re-editing the face sketch keeps its face link
    assert win.edit_sketch(fid)
    win.sketch_tool_actions["circle"].trigger()
    _click(win, 10.0, 10.0)
    _click(win, 12.0, 10.0)
    assert win.finish_sketch() == fid
    assert win.document.get_feature(fid).face_ref == expected
    assert len(win.document.get_feature(fid).sketch.entities) == 2
    # JSON round trip keeps it
    assert PartDocument.from_dict(win.document.to_dict()).get_feature(fid).face_ref == expected

    # datum-plane sketches stay unlinked
    win.start_sketch_on_plane("XZ")
    win.sketch_tool_actions["circle"].trigger()
    _click(win, 0.0, 30.0)
    _click(win, 3.0, 30.0)
    assert win.document.get_feature(win.finish_sketch()).face_ref is None
    win.close()


def _inspector_texts(win: CadMainWindow) -> list[str]:
    form = win.inspector._form_layout
    out = []
    for r in range(form.rowCount()):
        for role in (form.ItemRole.LabelRole, form.ItemRole.FieldRole):
            it = form.itemAt(r, role)
            w = it.widget() if it is not None else None
            if w is not None and hasattr(w, "text") and callable(w.text):
                out.append(w.text())
    return out


def test_document_actions_are_locked_while_the_panel_is_open():
    win = _window(_rect_doc(extrude_mm=10.0))
    sk = win.document.get_feature("sk_1")
    win.document.features.append(SketchFeature("sk_9", "Sketch 9", SketchPlane.XY(30.0), Sketch.from_dict(sk.sketch.to_dict())))
    win.rebuild_document()
    win._commit_document("Add Sketch 9")
    assert win.doc_history.can_undo
    win.feature_tree.tree.setCurrentItem(win.feature_tree.item_for_feature("sk_1"))
    assert win.start_solid_feature("extrude")
    assert win.feature_session.sketch_id == "sk_1"  # the sketch selected in Feature History
    assert not win.feature_tree.isEnabled()
    assert all(not obj.isEnabled() for obj in win._sketch_locked)
    assert not win.act_extrude.isEnabled() and not win.act_revolve.isEnabled()
    assert not win.act_undo.isEnabled() and not win.undo() and not win.redo()
    assert not win.start_sketch_on_plane("XY") and not win.start_sketch_on_face()
    assert not win.start_solid_feature("revolve") and not win.edit_solid_feature("ext_1")
    assert not win.cancel_sketch(confirm=False) and not win.act_cancel_sketch.isEnabled()
    assert win.sketch_state == "feature"
    win.cancel_solid_feature()
    assert win.feature_tree.isEnabled() and win.act_extrude.isEnabled() and win.act_undo.isEnabled()
    win.close()


def test_extrude_needs_a_sketch_and_the_e_key_does_not_clash_with_sketch_keys():
    win = _window(PartDocument(name="Empty"))
    win.act_extrude.trigger()
    assert win.sketch_state == "idle" and win._status_label.text() == "Select a sketch in Feature History first"
    assert not win.start_solid_feature("revolve")
    assert EXTRUDE_KEY == "E" and win.act_extrude.shortcut().toString() == "E"
    assert EXTRUDE_KEY not in SKETCH_TOOL_KEYS and EXTRUDE_KEY not in SKETCH_COMMAND_KEYS
    win.start_sketch_on_plane("XY")
    assert not win.act_extrude.isEnabled()  # sketch keys only while sketching; Extrude only outside
    win.cancel_sketch(confirm=False)
    assert win.act_extrude.isEnabled()
    win.close()


def test_new_extrude_modes_set_fields_and_report_cleanly():
    doc = _rect_doc(extrude_mm=10.0)
    sk2 = Sketch(id="sk_2", name="Sketch 2")
    sk2.add_rectangle(5.0, 5.0, 10.0, 10.0)
    doc.add_feature(SketchFeature("sk_2", "Sketch 2", SketchPlane.XY(10.0), sk2))
    win = _window(doc)
    assert win.start_solid_feature("extrude", "sk_2")
    p = win.feature_panel
    p.cmb_extent.setCurrentIndex(p.cmb_extent.findData("through_all"))
    p.cmb_operation.setCurrentIndex(p.cmb_operation.findData("cut"))
    p.cmb_direction.setCurrentIndex(p.cmb_direction.findData("reverse"))
    p.spin_draft.setValue(2.5)
    res = win.update_feature_preview()
    f = win.feature_session.feature
    assert f.extent == ExtrudeExtent.THROUGH_ALL and f.operation == OperationType.CUT
    assert f.direction == ExtrudeDirection.REVERSE and f.draft.degrees == pytest.approx(2.5)
    assert not p.spin_distance.isEnabled() and not win.viewport.arrow_visible
    assert res.ok or res.message
    assert p.btn_ok.isEnabled() == res.ok
    assert (p.error_label.text() != "") == bool(res.message)
    if not res.ok:
        assert win.commit_solid_feature() is None and win.sketch_state == "feature"
        assert win.document.get_feature("ext_2") is None
    # back to blind, no draft: a 4 mm cut down from the top builds here
    p.cmb_extent.setCurrentIndex(p.cmb_extent.findData("blind"))
    p.spin_draft.setValue(0.0)
    p.spin_distance.setValue(4.0)
    res = win.update_feature_preview()
    assert res.ok and p.btn_ok.isEnabled() and p.error_label.text() == ""
    assert win.viewport.preview_operation == "cut"
    assert _volume(win) == pytest.approx(8000 - 400, rel=1e-6)
    assert win.commit_solid_feature() == "ext_2"
    assert win.feature_tree.item_for_feature("ext_2").text(0).startswith("[Cut]")
    win.close()


def test_tree_warning_badge_and_inspector_fields():
    win = _window(_rect_doc(extrude_mm=10.0))
    st = SimpleNamespace(feature_id="ext_1", success=True, skipped=False, message="Extruded", elapsed_ms=0.0, warning="draft too steep")
    ok = SimpleNamespace(feature_id="sk_1", success=True, skipped=False, message="Solved", elapsed_ms=0.0)
    fake = BuildResult(shape=None, bodies={}, metrics=None, feature_statuses=[ok, st], total_elapsed_ms=0.0)
    win.feature_tree.refresh(win.document, fake)
    item = win.feature_tree.item_for_feature("ext_1")
    assert item.text(1) == "Warning" and item.toolTip(1) == "draft too steep"
    assert win.feature_tree.item_for_feature("sk_1").text(1) == "OK"

    win.document.last_build = fake
    win.inspector.set_feature(win.document, win.document.get_feature("ext_1"))
    texts = _inspector_texts(win)
    assert "Warning: draft too steep" in texts
    for lbl in ("Extent:", "Draft:", "Direction:", "Distance:"):
        assert lbl in texts
    win.rebuild_document()

    # revolve: axis label and direction in the inspector
    doc = _rect_doc(x0=10.0, w=10.0, h=30.0, plane=SketchPlane.XZ())
    doc.add_feature(RevolveFeature("rev_1", "Revolve 1", "sk_1", (0.0, 0.0), (0.0, 1.0)))
    win.load_document(doc)
    win.inspector.set_feature(win.document, win.document.get_feature("rev_1"))
    texts = _inspector_texts(win)
    assert "Sketch Y axis" in texts and "Direction:" in texts
    win.close()


# ---------------------------------------------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------------------------------------------


def _unchanged_ok(win: CadMainWindow, fid: str) -> None:
    before = win.document.to_dict()
    depth = win.doc_history.undo_depth
    assert win.edit_solid_feature(fid)
    assert win.commit_solid_feature() == fid
    assert win.document.to_dict() == before, fid
    assert win.doc_history.undo_depth == depth


def test_ok_without_a_change_changes_nothing_in_inch_odd_mm_and_revolves():
    from cad_core.units import Angle

    # inch display: 10 mm shows as 0.394 in
    win = _window(_rect_doc(extrude_mm=10.0))
    win._cmb_units.setCurrentIndex(win._cmb_units.findData("in"))
    win.document.get_feature("ext_1").draft = Angle.from_degrees(1.23456)
    win.rebuild_document()
    win._commit_document("draft")
    _unchanged_ok(win, "ext_1")
    # an odd mm value
    win.load_document(_rect_doc(extrude_mm=12.34567))
    _unchanged_ok(win, "ext_1")
    # a typed value that rounds back to the shown one is still the user's value
    win.edit_solid_feature("ext_1")
    win.feature_panel.spin_distance.setValue(20.0)
    win.feature_panel.spin_distance.setValue(12.346)  # back to what was shown: the exact stored value is kept
    assert win.commit_solid_feature() == "ext_1"
    assert win.document.get_feature("ext_1").distance.mm == pytest.approx(12.34567, abs=1e-12)

    # a partial revolve around the reversed sketch Y axis, and one on a line whose stored 2D axis is stale
    doc = _rect_doc(x0=10.0, w=5.0, h=10.0, plane=SketchPlane.XZ())
    sk = doc.get_feature("sk_1").sketch
    line = next(iter(sk.entities))
    doc.add_feature(RevolveFeature("rev_1", "Revolve 1", "sk_1", (0.0, 0.0), (0.0, -1.0), Angle.from_degrees(90.123456)))
    doc.add_feature(RevolveFeature("rev_2", "Revolve 2", "sk_1", (1.0, 2.0), (0.6, 0.8), Angle.from_degrees(45.0), axis_ref=line))
    win.load_document(doc)
    _unchanged_ok(win, "rev_1")
    win.edit_solid_feature("rev_1")
    p = win.feature_panel
    assert p.cmb_axis.currentText() == "(current: Sketch Y axis (reversed))"
    win.cancel_solid_feature()
    _unchanged_ok(win, "rev_2")
    win.close()


def test_inspector_is_locked_while_the_panel_or_a_sketch_is_open():
    win = _window(_rect_doc(extrude_mm=10.0))
    win._on_entity_selected(SelectionInfo(kind="edge", entity_id=0))
    assert win.inspector._edge_action_box.isVisibleTo(win.inspector)
    assert win.start_solid_feature("extrude")
    assert not win.inspector.isEnabled()
    assert not win.inspector._edge_action_box.isVisibleTo(win.inspector)  # geometry selection cleared
    before = win.document.to_dict()
    win.inspector.feature_modified.emit()
    win.inspector.add_fillet_on_edge_requested.emit(0, 1.0)
    win.feature_tree.feature_suppressed_toggled.emit("ext_1", True)
    win.feature_tree.feature_deleted.emit("ext_1")
    assert win.document.to_dict() == before and win.sketch_state == "feature"
    win.cancel_solid_feature()
    assert win.inspector.isEnabled()
    win.start_sketch_on_plane("XY")
    assert not win.inspector.isEnabled()
    win.cancel_sketch(confirm=False)
    win.close()


def test_enter_commits_only_from_the_panel_or_the_view():
    win = _window(_rect_doc(extrude_mm=10.0), show=True)
    assert win.start_solid_feature("extrude")
    p = win.feature_panel
    p.btn_cancel.setFocus()
    QApplication.processEvents()
    QTest.keyClick(p.btn_cancel, Qt.Key.Key_Return)  # a focused Cancel button is not OK
    assert win.sketch_state == "feature" and win.document.get_feature("ext_2") is None
    assert not win._enter_means_ok(win.feature_tree.tree)
    assert win._enter_means_ok(p.spin_distance) and win._enter_means_ok(win.viewport.vtk_widget)
    p.spin_distance.setFocus()
    QApplication.processEvents()
    QTest.keyClick(p.spin_distance, Qt.Key.Key_Enter)
    assert win.sketch_state == "idle" and win.document.get_feature("ext_2") is not None
    win.close()


def test_clicking_the_arrow_without_dragging_changes_nothing():
    win = _window(_rect_doc(extrude_mm=12.34567))
    win.viewport.set_view_preset("iso")
    depth = win.doc_history.undo_depth
    assert win.edit_solid_feature("ext_1")
    vp = win.viewport
    cam = vp.camera_state()
    mid = world_to_display(cam, np.add(vp.arrow_start, vp.arrow_end) / 2.0)
    vp.arrow_pressed.emit(*mid)
    vp.arrow_dragged.emit(mid[0] + 2.0, mid[1] + 1.0)  # under the 4 px drag threshold
    vp.arrow_released.emit(mid[0] + 2.0, mid[1] + 1.0)
    assert win.feature_session.feature.distance.mm == 12.34567 and not win.feature_session.dirty
    assert win.commit_solid_feature() == "ext_1"
    assert win.document.get_feature("ext_1").distance.mm == 12.34567 and win.doc_history.undo_depth == depth

    # a release that never arrives (left the view) still ends the drag
    win.edit_solid_feature("ext_1")
    style = vp._style
    tip = world_to_display(cam, vp.arrow_end)
    style.GetInteractor().SetEventInformation(int(round(tip[0])), int(round(tip[1])), 0, 0)
    style._on_left_down(None, "LeftButtonPressEvent")
    assert style._arrow_drag and win._arrow_drag is not None
    style._on_leave(None, "LeaveEvent")
    assert not style._arrow_drag and win._arrow_drag is None
    win.cancel_solid_feature()
    win.close()


def test_suppressed_feature_edits_in_the_panel_and_stays_suppressed():
    doc = _rect_doc(extrude_mm=10.0)
    doc.get_feature("ext_1").suppressed = True
    win = _window(doc)
    assert win.edit_solid_feature("ext_1")
    p = win.feature_panel
    assert win.last_feature_preview.ok and p.btn_ok.isEnabled()
    assert p.note_label.isVisibleTo(p) and "kept suppressed" in p.note_label.text()
    p.spin_distance.setValue(20.0)
    assert win.commit_solid_feature() == "ext_1"
    f = win.document.get_feature("ext_1")
    assert f.suppressed and f.distance.mm == pytest.approx(20.0)
    win.close()


def test_target_sketch_prefers_an_unused_one_and_close_ends_the_session():
    doc = _rect_doc(extrude_mm=10.0)
    sk2 = Sketch(id="sk_2", name="Sketch 2")
    sk2.add_rectangle(5.0, 5.0, 10.0, 10.0)
    doc.add_feature(SketchFeature("sk_2", "Sketch 2", SketchPlane.XY(10.0), sk2))
    doc.add_feature(SketchFeature("sk_3", "Sketch 3", SketchPlane.XY(10.0), Sketch.from_dict(sk2.to_dict())))
    doc.add_feature(ExtrudeFeature("ext_3", "Extrude 3", "sk_3", Length.from_mm(2.0)))
    win = _window(doc)
    win.feature_tree.tree.setCurrentItem(win.feature_tree.item_for_feature("ext_1"))  # a solid: not a sketch
    assert win.target_sketch_id() == "sk_2"  # the latest sketch nothing uses yet
    win.feature_tree.tree.setCurrentItem(win.feature_tree.item_for_feature("sk_1"))
    assert win.target_sketch_id() == "sk_1"
    assert win.start_solid_feature("extrude")
    win.feature_panel.spin_distance.setValue(33.0)
    assert win.feature_panel.preview_pending
    win.close()
    assert win.feature_session is None and win.sketch_state == "idle" and not win.feature_panel.preview_pending


def test_inch_minimum_up_to_face_rules_and_stale_face_cleared():
    # Merge note (lead): after the 3B merge every face of ext_1 is linked to ext_1 itself, and a feature may not
    # extrude up to its own face, so the up-to-face part edits a second extrude (ext_2, on top of ext_1) and picks
    # ext_1's top face; picking ext_2's own face is checked to be refused.
    doc = _rect_doc(extrude_mm=10.0)
    sk2 = Sketch(id="sk_2", name="Sketch 2")
    sk2.add_rectangle(5.0, 5.0, 10.0, 10.0)
    doc.add_feature(SketchFeature("sk_2", "Sketch 2", SketchPlane.XY(10.0), sk2))
    doc.add_feature(ExtrudeFeature("ext_2", "Extrude 2", "sk_2", Length.from_mm(2.0)))
    win = _window(doc)
    win._cmb_units.setCurrentIndex(win._cmb_units.findData("in"))
    assert win.start_solid_feature("extrude", "sk_1")
    p = win.feature_panel
    assert p.spin_distance.minimum() == pytest.approx(0.001)
    p.spin_distance.setValue(0.0)
    assert p.spin_distance.value() > 0.0
    win.cancel_solid_feature()

    win.edit_solid_feature("ext_2")
    model = p.cmb_operation.model()
    p.cmb_extent.setCurrentIndex(p.cmb_extent.findData("through_all"))
    assert not model.item(p.cmb_operation.findData("new_body")).isEnabled()  # Through All needs a body
    p.cmb_extent.setCurrentIndex(p.cmb_extent.findData("up_to_face"))
    assert model.item(p.cmb_operation.findData("new_body")).isEnabled()
    assert not p.cmb_direction.isEnabled()  # the side is automatic
    shape = win._last_build.shape

    def _top_at(z: float) -> int:
        return next(i for i in range(len(get_indexed_faces(shape)))
                    if (lambda pl: pl.normal[2] > 0.99 and abs(pl.origin_mm[2] - z) < 1e-6)(
                        SketchPlane.from_shape_face(shape, i)))

    win.start_up_to_face_pick()
    win._on_entity_selected(SelectionInfo(kind="face", entity_id=_top_at(12.0)))  # ext_2's own top: refused
    assert win.feature_session.feature.up_to_face is None and "Pick a face made before it" in win._status_label.text()
    win._on_entity_selected(SelectionInfo(kind="face", entity_id=_top_at(10.0)))  # ext_1's top: an earlier feature
    assert win.feature_session.feature.up_to_face is not None
    assert win.feature_session.feature.up_to_face.feature_id == "ext_1"
    p.cmb_extent.setCurrentIndex(p.cmb_extent.findData("blind"))
    p.spin_distance.setValue(1.0)
    assert win.commit_solid_feature() == "ext_2"
    f = win.document.get_feature("ext_2")
    assert f.extent == ExtrudeExtent.BLIND and f.up_to_face is None
    win.close()


def test_preview_respects_a_hidden_body_and_error_tooltips_carry_the_warning():
    win = _window(_rect_doc(extrude_mm=10.0))
    win.set_body_visible("Main", False)
    assert win.start_solid_feature("extrude", "sk_1")
    vp = win.viewport
    assert vp.preview_active and not vp._pv_face_actor.GetVisibility() and not vp._face_actor.GetVisibility()
    win.cancel_solid_feature()
    win.set_body_visible("Main", True)

    st = SimpleNamespace(feature_id="ext_1", success=False, skipped=False, message="Up to Face failed", elapsed_ms=0.0,
                         warning="Not following its face")
    fake = BuildResult(shape=None, bodies={}, metrics=None, feature_statuses=[st], total_elapsed_ms=0.0)
    win.feature_tree.refresh(win.document, fake)
    assert win.feature_tree.item_for_feature("ext_1").toolTip(1) == "Up to Face failed\nNot following its face"
    win.document.last_build = fake
    win.inspector.set_feature(win.document, win.document.get_feature("ext_1"))
    assert "Up to Face failed (Not following its face)" in _inspector_texts(win)
    # readable extents; Up to Face needs a face picked in the panel
    cmb = next(w for w in win.inspector._form_widget.findChildren(type(win.feature_panel.cmb_extent))
               if w.findData("through_all") >= 0)
    assert [cmb.itemText(i) for i in range(cmb.count())] == ["Blind", "Through All", "Up to Face", "To a Point"]
    assert not cmb.model().item(cmb.findData("up_to_face")).isEnabled()
    win.close()
