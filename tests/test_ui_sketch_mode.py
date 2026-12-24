"""Offscreen Qt tests of the Phase 3A interactive sketch mode inside CadMainWindow.

Clicks go through the real input path: sketch-plane point -> display pixel (``display_point_for_uv``) ->
``sketch_click_display`` -> camera ray -> plane intersection -> tool state machine -> edit session.
"""

import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from cad_core import PartDocument, create_mounting_bracket_document
from cad_core.modeling.features import ExtrudeFeature, OperationType, SketchFeature
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.constraints import DiameterConstraint, LineLengthConstraint
from cad_core.sketch.entities import SketchCircle, SketchLine
from cad_core.units import Length
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.viewport import SelectionInfo


def _window(doc: PartDocument | None = None) -> CadMainWindow:
    create_application([])
    win = CadMainWindow(init_vtk=False)
    # Not shown offscreen, so give the viewport a realistic size (pick tolerance is in screen pixels)
    win.resize(1400, 900)
    win.viewport.vtk_widget.resize(1000, 700)
    if doc is not None:
        win.load_document(doc)
    return win


def _click(win: CadMainWindow, u: float, v: float, *, shift: bool = False, ctrl: bool = False) -> None:
    x, y = win.display_point_for_uv(u, v)
    win.sketch_click_display(x, y, shift, ctrl)


def _tool(win: CadMainWindow, tool: str) -> None:
    win.sketch_tool_actions[tool].trigger()
    assert win.sketch_tools.tool == tool


def test_new_sketch_on_xy_rectangle_circle_dimension_finish_and_json_round_trip(tmp_path):
    win = _window(PartDocument(name="Plate"))
    assert win.doc_history.undo_depth == 0

    # 1. New Sketch on XY: camera normal to the plane (parallel projection), sketch tools shown, doc locked
    win._act_new_sketch["XY"].trigger()
    assert win.sketch_state == "editing" and win.sketch_session is not None
    cam = win.viewport.camera_state()
    assert cam.parallel
    view_dir = np.subtract(cam.focal_point, cam.position)
    assert np.allclose(view_dir / np.linalg.norm(view_dir), (0, 0, -1))
    assert np.allclose(cam.view_up, (0, 1, 0))
    assert win.sketch_toolbar.isVisibleTo(win)
    assert not win.feature_tree.isEnabled() and not win._cmb_units.isEnabled()
    assert win.sketch_overlay.grid.line_count > 0
    assert win.sketch_panel.dof_label.text() == "Fully set: nothing can move"

    # 2. Rectangle from the origin (snaps -> coincident) to (80.3, 50.2) (grid -> 80 x 50)
    _tool(win, "rectangle")
    _click(win, 0.2, -0.1)
    _click(win, 80.3, 50.2)
    # The real viewport signal path works too: hover then click for the circle (center, rim)
    _tool(win, "circle")
    x, y = win.display_point_for_uv(20.0, 25.0)
    win.viewport.sketch_hovered.emit(x, y, False)
    win.viewport.sketch_clicked.emit(x, y, False, False)
    _click(win, 25.4, 25.0)
    sk = win.sketch_session.sketch
    lines = [e for e in sk.entities.values() if isinstance(e, SketchLine)]
    circles = [e for e in sk.entities.values() if isinstance(e, SketchCircle)]
    assert len(lines) == 4 and len(circles) == 1
    assert circles[0].radius == pytest.approx(5.0)
    assert win.sketch_panel.dof_label.text() == "Still free: 5 sizes or positions"  # width, height, circle x/y/r
    assert win.sketch_overlay.entity_counts == (0, 5, 0)  # nothing fully constrained yet

    # 3. Dimension tool: bottom edge length, left edge length, circle diameter (values typed by the "user")
    typed = iter([80.0, 50.0, 10.0])
    asked: list[tuple[str, float]] = []

    def provider(request, current_mm):
        asked.append((request.kind, current_mm))
        return next(typed)

    win.sketch_value_provider = provider
    _tool(win, "dimension")
    _click(win, 40.0, 0.0)
    _click(win, 0.0, 25.0)
    _click(win, 20.0, 30.0)
    assert [k for k, _ in asked] == ["line_length", "line_length", "diameter"]
    assert asked[0][1] == pytest.approx(80.0) and asked[2][1] == pytest.approx(10.0)
    assert win.sketch_panel.dof_label.text() == "Still free: 2 sizes or positions"  # only the circle position is free
    assert win.sketch_overlay.entity_counts == (4, 1, 0)  # rectangle green, circle blue
    assert win.sketch_panel.table.rowCount() == 3
    assert win.sketch_overlay.label_texts[0] == "d1: 80.00 mm"

    # Driving a dimension from the panel table moves the geometry
    win.sketch_panel.table.item(0, 2).setText("90")
    xy = sorted((round(p.x, 6) + 0.0, round(p.y, 6) + 0.0) for p in win.sketch_session.sketch.points.values())
    assert (90.0, 0.0) in xy and (90.0, 50.0) in xy
    win.sketch_panel.table.item(0, 2).setText("80")

    # 4. Finish: a SketchFeature in the tree, the document rebuilds, one document undo step
    win.act_finish_sketch.trigger()
    assert win.sketch_state == "idle" and not win.sketch_toolbar.isVisibleTo(win)
    assert win.feature_tree.isEnabled()
    feat = win.document.get_feature("sk_1")
    assert isinstance(feat, SketchFeature) and feat.name == "Sketch 1" and feat.plane == SketchPlane.XY()
    ent_types = sorted(type(e).__name__ for e in feat.sketch.entities.values())
    assert ent_types == ["SketchCircle"] + ["SketchLine"] * 4
    dims = {c.name: c for c in feat.sketch.get_named_dimensions()}
    assert set(dims) == {"d1", "d2", "d3"}
    assert isinstance(dims["d1"], LineLengthConstraint) and dims["d1"].length.mm == pytest.approx(80.0)
    assert isinstance(dims["d2"], LineLengthConstraint) and dims["d2"].length.mm == pytest.approx(50.0)
    assert isinstance(dims["d3"], DiameterConstraint) and dims["d3"].diameter.mm == pytest.approx(10.0)
    types = [c.to_dict()["type"] for c in feat.sketch.constraints]
    assert types.count("coincident") == 1 and types.count("horizontal") == 2 and types.count("vertical") == 2
    assert win._last_build is not None and all(s.success for s in win._last_build.feature_statuses)
    assert win.feature_tree.item_for_feature("sk_1") is not None
    assert win.doc_history.undo_depth == 1 and win.doc_history.undo_label == "Add Sketch 1"

    # 5. Save / load JSON round trip preserves the sketch exactly
    path = win.document.save_json(tmp_path / "plate.cadproj.json")
    loaded = PartDocument.load_json(path)
    lf = loaded.get_feature("sk_1")
    assert isinstance(lf, SketchFeature)
    assert lf.to_dict() == feat.to_dict()
    assert lf.plane == feat.plane
    assert {c.name: c.length.mm if hasattr(c, "length") else c.diameter.mm for c in lf.sketch.get_named_dimensions()} == {
        "d1": pytest.approx(80.0),
        "d2": pytest.approx(50.0),
        "d3": pytest.approx(10.0),
    }

    # ...and the profile is a real plate-with-hole: extrude it 5 mm
    loaded.add_feature(ExtrudeFeature(id="ex", name="Plate", sketch_id="sk_1", distance=Length.from_mm(5.0), operation=OperationType.NEW_BODY))
    build = loaded.rebuild()
    assert build.success
    assert build.metrics.volume_mm3 == pytest.approx(80 * 50 * 5 - math.pi * 25 * 5, rel=1e-4)
    win.close()


def test_document_undo_with_sketch_mode_switches_and_editing_existing_sketch():
    win = _window(create_mounting_bracket_document())  # mounting bracket sample
    doc = win.document
    n_feats = len(doc.features)
    assert not win.doc_history.can_undo

    # Enter a sketch, draw, undo/redo inside sketch mode: the document history is untouched
    assert win.start_sketch_on_plane("XZ")
    assert win.sketch_session.plane.name == "XZ"
    _tool(win, "line")
    _click(win, 0.0, 70.0)
    _click(win, 30.0, 70.0)
    assert len(win.sketch_session.sketch.entities) == 1
    assert win.act_undo.isEnabled() and "Sketch" in win.act_undo.text()
    win.act_undo.trigger()
    assert len(win.sketch_session.sketch.entities) == 0
    win.act_redo.trigger()
    assert len(win.sketch_session.sketch.entities) == 1
    assert len(doc.features) == n_feats and not win.doc_history.can_undo

    # Cancel (declining the confirmation keeps sketching; accepting discards)
    win.sketch_cancel_confirm = lambda: False
    assert not win.cancel_sketch() and win.sketch_state == "editing"
    win.sketch_cancel_confirm = lambda: True
    win.act_cancel_sketch.trigger()
    assert win.sketch_state == "idle" and len(doc.features) == n_feats
    assert not win.doc_history.can_undo and not win.act_undo.isEnabled()

    # A document edit, then entering/leaving sketch mode does not disturb its undo state
    sup_id = next(f.id for f in doc.features if f.name.lower().startswith("chamfer") or f.id.startswith("chamfer"))
    win._on_feature_suppressed(sup_id, True)
    assert win.doc_history.undo_depth == 1
    assert win.start_sketch_on_plane("XY")
    assert not win.undo()  # nothing to undo in the fresh sketch; must not fall through to the document
    win.cancel_sketch()
    assert win.doc_history.undo_depth == 1 and doc.get_feature(sup_id).suppressed

    # Edit the existing base sketch via double-click in the tree; change base_width from the panel
    win.feature_tree.feature_edit_requested.emit("sk_base")
    assert win.sketch_state == "editing" and win.sketch_session.feature_id == "sk_base"
    names = [win.sketch_panel.table.item(r, 0).text() for r in range(win.sketch_panel.table.rowCount())]
    row = names.index("base_width")
    win.sketch_panel.table.item(row, 2).setText("100")
    assert win.sketch_session.sketch.get_dimension_value("base_width").mm == pytest.approx(100.0)
    assert doc.get_feature("sk_base").sketch.get_dimension_value("base_width").mm == pytest.approx(80.0)
    idx_before = [f.id for f in doc.features].index("sk_base")
    assert win.finish_sketch() == "sk_base"
    assert [f.id for f in doc.features].index("sk_base") == idx_before and len(doc.features) == n_feats
    assert doc.get_feature("sk_base").sketch.get_dimension_value("base_width").mm == pytest.approx(100.0)
    assert win._last_build.metrics.bbox_max_mm[0] == pytest.approx(100.0, abs=1e-2)
    assert win.doc_history.undo_depth == 2 and win.doc_history.undo_label == "Edit Base Plate Sketch"

    # Ctrl+Z outside sketch mode undoes document steps in order; redo re-applies
    win.act_undo.trigger()
    assert win.document.get_feature("sk_base").sketch.get_dimension_value("base_width").mm == pytest.approx(80.0)
    assert win._last_build.metrics.bbox_max_mm[0] == pytest.approx(80.0, abs=1e-2)
    win.act_undo.trigger()
    assert not win.document.get_feature(sup_id).suppressed
    assert not win.undo()
    win.act_redo.trigger()
    win.act_redo.trigger()
    assert win.document.get_feature(sup_id).suppressed
    assert win.document.get_feature("sk_base").sketch.get_dimension_value("base_width").mm == pytest.approx(100.0)

    # Re-entering and finishing without changes is not an undo step
    win.edit_sketch("sk_base")
    win.finish_sketch()
    assert win.doc_history.undo_depth == 2 and not win.doc_history.can_redo

    # Loading another document resets the document history
    win.load_document(PartDocument(name="Empty"))
    assert not win.doc_history.can_undo and not win.doc_history.can_redo
    win.close()


def test_sketch_on_face_rejects_nonplanar_and_uses_outward_face_plane(tmp_path):
    win = _window(create_mounting_bracket_document())
    shape = win._last_build.shape
    planar, curved = [], []
    from cad_core.modeling.operations import get_indexed_faces

    for idx in range(len(get_indexed_faces(shape))):
        try:
            planar.append((idx, SketchPlane.from_shape_face(shape, idx)))
        except ValueError:
            curved.append(idx)
    assert curved and planar

    # Esc cancels the face pick
    assert win.start_sketch_on_face() and win.sketch_state == "pick_face"
    assert win.viewport._selection_mode == "face"
    win.act_sketch_escape.trigger()
    assert win.sketch_state == "idle" and win.viewport._selection_mode == "auto"

    # A curved face (hole wall / fillet) is rejected with a status-bar message; picking continues
    assert win.start_sketch_on_face()
    win._on_entity_selected(SelectionInfo(kind="face", entity_id=curved[0]))
    assert win.sketch_state == "pick_face"
    assert "not planar" in win._status_label.text()
    win._on_entity_selected(SelectionInfo(kind="none", entity_id=-1))
    assert win.sketch_state == "pick_face"

    # A planar top face (+Z) starts the sketch on that face
    top_idx, top_plane = max((p for p in planar if p[1].normal[2] > 0.99), key=lambda p: p[1].origin_mm[2])
    win._on_entity_selected(SelectionInfo(kind="face", entity_id=top_idx))
    assert win.sketch_state == "editing"
    plane = win.sketch_session.plane
    assert plane == top_plane and np.allclose(plane.normal, (0, 0, 1))
    cam = win.viewport.camera_state()
    assert np.allclose(np.subtract(cam.focal_point, cam.position) / np.linalg.norm(np.subtract(cam.focal_point, cam.position)), (0, 0, -1))
    z_top = plane.origin_mm[2]

    _tool(win, "circle")
    _click(win, 40.0, 30.0)
    _click(win, 44.0, 30.0)
    fid = win.finish_sketch()
    feat = win.document.get_feature(fid)
    assert isinstance(feat, SketchFeature) and feat.plane == top_plane
    ctr = feat.sketch.points[next(iter(feat.sketch.entities.values())).center_id]
    assert np.allclose(feat.plane.to_world((ctr.x, ctr.y)), (40.0, 30.0, z_top))

    # Round trip keeps the face plane
    loaded = PartDocument.load_json(win.document.save_json(tmp_path / "face.cadproj.json"))
    assert loaded.get_feature(fid).plane == top_plane

    # Planes double-clicked in the tree start a sketch too
    win.feature_tree.plane_sketch_requested.emit("YZ")
    assert win.sketch_state == "editing" and win.sketch_session.plane.name == "YZ"
    win.cancel_sketch(confirm=False)
    win.close()


def test_sketch_mode_rollback_message_escape_delete_and_empty_finish():
    win = _window(PartDocument(name="T"))
    win.start_sketch_on_plane("XY")
    _tool(win, "rectangle")
    _click(win, 10.0, 10.0)
    _click(win, 40.0, 30.0)

    # Esc mid-shape clears it; a second Esc returns to Select; sketch mode stays active
    _tool(win, "line")
    _click(win, 60.0, 60.0)
    assert win.sketch_tools.busy
    win.act_sketch_escape.trigger()
    assert not win.sketch_tools.busy and win.sketch_tools.tool == "line"
    win.act_sketch_escape.trigger()
    assert win.sketch_tools.tool == "select" and win.sketch_tool_actions["select"].isChecked()
    win.act_sketch_escape.trigger()
    assert win.sketch_state == "editing"

    # Dimensions: bottom 30, then a contradictory top 20 -> rolled back with a message
    values = iter([30.0, 20.0])
    win.sketch_value_provider = lambda req, cur: next(values)
    _tool(win, "dimension")
    _click(win, 25.0, 10.0)
    before = win.sketch_session.snapshot()
    _click(win, 25.0, 30.0)
    assert win.last_sketch_outcome is not None and not win.last_sketch_outcome.ok
    assert "rolled back" in win._status_label.text() and "rolled back" in win.sketch_panel.status_label.text()
    assert win.sketch_session.snapshot() == before
    # Cancelling the value prompt adds nothing
    win.sketch_value_provider = lambda req, cur: None
    _click(win, 10.0, 20.0)
    assert win.sketch_session.snapshot() == before

    # Select + Delete removes a side and its constraints; Ctrl+Z brings it back
    _tool(win, "select")
    _click(win, 25.0, 30.0)
    assert len(win.sketch_selection) == 1
    _click(win, 40.0, 20.0, ctrl=True)
    assert len(win.sketch_selection) == 2
    win.act_sketch_delete.trigger()
    assert len(win.sketch_session.sketch.entities) == 2 and not win.sketch_selection
    win.act_undo.trigger()
    assert len(win.sketch_session.sketch.entities) == 4

    # Undo everything -> empty sketch; finishing an empty new sketch adds nothing
    while win.sketch_session.history.can_undo:
        win.undo()
    assert not win.sketch_session.sketch.entities
    assert win.finish_sketch() is None
    assert win.document.features == [] and not win.doc_history.can_undo
    win.close()
