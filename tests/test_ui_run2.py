"""Offscreen Qt tests of the Phase 3B run 2 Hole / Fillet / Chamfer panel inside CadMainWindow (slice S4).

Clicks are driven through ``CadMainWindow._on_entity_selected`` with the ``SelectionInfo`` the viewport emits for a
click (kind, B-Rep index and the click's display position): the code path a real click takes after VTK's cell
picker, which needs an initialised on-screen render window. Only simple straight holes and picked-edge fillets on
an unchanged model are relied on to build here (the step-0 geometry); other cases check the fields and that the
build is reported cleanly.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cad_core import Length, PartDocument, Sketch, SketchFeature, SketchPlane, create_mounting_bracket_document
from cad_core.modeling.features import (
    EdgeSelector,
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    FilletFeature,
    HoleFeature,
    HoleType,
)
from cad_core.modeling.hole_standards import preset_matches
from cad_core.modeling.operations import get_indexed_edges, get_indexed_faces
from cad_core.sketch.picking import world_to_display
from ui_desktop.app import create_application
from ui_desktop.main_window import (
    EXTRUDE_KEY,
    FILLET_KEY,
    HOLE_KEY,
    SKETCH_COMMAND_KEYS,
    SKETCH_TOOL_KEYS,
    CadMainWindow,
)
from ui_desktop.viewport import PREVIEW_TINTS, SelectionInfo

PLATE_MM3 = 40.0 * 20.0 * 10.0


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


def _plate(*, holes: bool = False) -> PartDocument:
    """A 40 x 20 x 10 plate; ``holes``: plus a sketch on its top plane with two circles (hole centres)."""
    doc = PartDocument(name="Plate")
    sk = Sketch(id="sk_1", name="Sketch 1")
    sk.add_rectangle(0.0, 0.0, 40.0, 20.0)
    doc.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.XY(), sk))
    doc.add_feature(ExtrudeFeature("ext_1", "Extrude 1", "sk_1", Length.from_mm(10.0)))
    if holes:
        sk2 = Sketch(id="sk_2", name="Sketch 2")
        sk2.add_circle(sk2.add_point(10.0, 10.0), 1.5)
        sk2.add_circle(sk2.add_point(30.0, 10.0), 1.5)
        doc.add_feature(SketchFeature("sk_2", "Sketch 2", SketchPlane.XY(10.0), sk2))
    return doc


def _volume(win: CadMainWindow) -> float:
    res = win.last_feature_preview
    assert res is not None and res.build is not None and res.build.metrics is not None
    return res.build.metrics.volume_mm3


def _face_at(shape, normal_z: float, z: float) -> int:
    for i in range(len(get_indexed_faces(shape))):
        pl = SketchPlane.from_shape_face(shape, i)
        if abs(pl.normal[2] - normal_z) < 1e-6 and abs(pl.origin_mm[2] - z) < 1e-6:
            return i
    raise AssertionError("face not found")


def _type_value(spin, text: str) -> None:
    spin.selectAll()
    QTest.keyClicks(spin, text)


def _rows_visible(panel, *widgets) -> list[bool]:
    return [panel.form.isRowVisible(w) for w in widgets]


# ---------------------------------------------------------------------------------------------------------------
# Hole
# ---------------------------------------------------------------------------------------------------------------


def test_hole_from_a_sketch_with_circles_preview_enter_ok_one_undo_step():
    win = _window(_plate(holes=True), show=True)
    depth = win.doc_history.undo_depth
    win.act_hole.trigger()
    p = win.feature_panel
    assert win.sketch_state == "feature" and p.kind == "hole" and win.feature_dock.isVisible()
    s = win.feature_session
    assert s.kind == "hole" and s.sketch_id == "sk_2"  # the latest sketch no feature uses, with hole centres
    assert p.positions_label.text() == "Sketch 2: 2 positions"
    assert p.cmb_size.currentText() == "M3" and p.cmb_fit.currentData() == "normal"
    assert p.hole_spins["diameter"].value() == pytest.approx(3.4)
    assert not p.custom_label.text()
    assert win.viewport.preview_active and win.viewport.preview_operation == "cut"
    assert "Hole:" in win.command_line.text
    # rows of a simple blind hole
    assert _rows_visible(p, p.cmb_hole_type, p.cmb_size, p.cmb_fit, p.hole_spins["depth"], p.chk_drill_point) == [True] * 5
    assert _rows_visible(p, p.hole_spins["cbore_diameter"], p.hole_spins["csk_diameter"], p.spin_csk_angle) == [False] * 3
    assert _rows_visible(p, p.cmb_extent, p.spin_distance, p.cmb_operation, p.spin_radius, p.edges_row) == [False] * 5

    p.cmb_hole_extent.setCurrentIndex(p.cmb_hole_extent.findData("through_all"))
    assert not p.form.isRowVisible(p.hole_spins["depth"]) and not p.form.isRowVisible(p.chk_drill_point)
    assert p.preview_pending  # debounced
    p.request_preview_now()
    expected = PLATE_MM3 - 2 * np.pi * 1.7**2 * 10.0
    assert _volume(win) == pytest.approx(expected, rel=1e-3)
    assert win.document.get_feature("hole_1") is None  # nothing written yet

    p.hole_spins["diameter"].setFocus()
    QApplication.processEvents()
    QTest.keyClick(p.hole_spins["diameter"], Qt.Key.Key_Return)  # Enter = OK
    assert win.sketch_state == "idle" and not win.feature_dock.isVisible() and not win.viewport.preview_active
    hole = win.document.get_feature("hole_1")
    assert isinstance(hole, HoleFeature) and hole.sketch_id == "sk_2" and hole.extent == ExtrudeExtent.THROUGH_ALL
    assert win._last_build.metrics.volume_mm3 == pytest.approx(expected, rel=1e-3)
    assert win.doc_history.undo_depth == depth + 1 and win.doc_history.undo_label == "Add Hole 1"
    item = win.feature_tree.item_for_feature("hole_1")
    assert item.text(0) == "Hole 1" and item.toolTip(0) == "Hole: double-click to edit"

    win.act_undo.trigger()  # Ctrl+Z
    assert win.document.get_feature("hole_1") is None
    assert win._last_build.metrics.volume_mm3 == pytest.approx(PLATE_MM3, rel=1e-9)
    win.act_redo.trigger()  # Ctrl+Y
    assert win.document.get_feature("hole_1") is not None
    win.close()


def test_hole_click_placement_on_a_face():
    win = _window(_plate())
    win.viewport.set_view_preset("iso")
    depth = win.doc_history.undo_depth
    before = [f.id for f in win.document.features]
    assert win.hole_sketch_id() is None  # no sketch with hole centres
    win.act_hole.trigger()
    p = win.feature_panel
    s = win.feature_session
    assert s.sketch_id is None and win.hole_picking_face  # click placement starts with Pick Face
    assert win.viewport._selection_mode == "face"
    assert "click a planar face" in win.command_line.text
    assert not p.btn_ok.isEnabled() and not win.viewport.preview_active
    assert p.btn_hole_pick_face.isVisibleTo(p) and not p.btn_hole_pick_face.isEnabled()

    # Esc stops the face pick first (the panel stays open), Pick Face starts it again
    win.act_sketch_escape.trigger()
    assert not win.hole_picking_face and win.sketch_state == "feature"
    p.btn_hole_pick_face.click()
    assert win.hole_picking_face

    shape = s.pick_build().shape
    top = _face_at(shape, 1.0, 10.0)
    win._on_entity_selected(SelectionInfo(kind="none", entity_id=-1))
    assert win.hole_picking_face  # still waiting
    win._on_entity_selected(SelectionInfo(kind="face", entity_id=top, display_xy=(1.0, 1.0)))
    assert not win.hole_picking_face and s.placement is not None and s.placement.face_index == top
    assert p.positions_label.text() == "On the face you picked: 0 positions - click to add" and win.feature_session.placement.face_index == top
    assert s.feature.direction == ExtrudeDirection.REVERSE  # into the body
    assert not p.btn_ok.isEnabled() and "where each hole goes" in p.hint_label.text()

    # clicks on the placement face add centres at the clicked point (the view ray onto the face's plane)
    cam = win.viewport.camera_state()
    for world in ((10.0, 10.0, 10.0), (30.0, 10.0, 10.0), (20.0, 5.0, 10.0)):
        xy = world_to_display(cam, world)
        win._on_entity_selected(SelectionInfo(kind="face", entity_id=top, display_xy=xy))
    placed = [s.placement.plane.to_world(np.asarray(uv)) for uv in s.centers_uv()]
    assert np.allclose(placed, [(10, 10, 10), (30, 10, 10), (20, 5, 10)], atol=1e-6)
    assert p.positions_label.text() == "On the face you picked: 3 positions - click to add" and win.feature_session.placement.face_index == top
    # a click on another face only gives a hint
    side = _face_at(shape, -1.0, 0.0)
    win._on_entity_selected(SelectionInfo(kind="face", entity_id=side, display_xy=(5.0, 5.0)))
    assert len(s.centers_uv()) == 3 and s.placement.face_index == top and "click on the face you picked" in win._status_label.text()
    p.btn_remove_last.click()
    assert len(s.centers_uv()) == 2 and p.positions_label.text().endswith("2 positions - click to add")
    p.btn_clear_positions.click()
    assert s.centers_uv() == [] and not p.btn_clear_positions.isEnabled()
    assert win.add_hole_center_world((10.0, 10.0, 10.0)) and win.place_hole_at_display(*world_to_display(cam, (30.0, 10.0, 10.0)))
    p.request_preview_now()
    assert win.last_feature_preview.ok and _volume(win) < PLATE_MM3 - 1.0
    assert p.btn_ok.isEnabled()

    fid = win.commit_solid_feature()
    assert fid == "hole_1" and win.sketch_state == "idle"
    ids = [f.id for f in win.document.features]
    assert ids[: len(before)] == before and len(ids) == len(before) + 2  # the position sketch + the hole
    sketch = win.document.get_feature(win.document.get_feature("hole_1").sketch_id)
    assert isinstance(sketch, SketchFeature) and sketch.face_ref is not None
    assert win.doc_history.undo_depth == depth + 1  # one undo step for both
    assert win.undo() and [f.id for f in win.document.features] == before
    win.close()


def test_hole_pick_face_refuses_a_curved_face():
    win = _window(create_mounting_bracket_document())
    win.feature_tree.tree.setCurrentItem(None)
    assert win.start_solid_feature("hole")
    s = win.feature_session
    if s.sketch_id is not None:  # the bracket may offer a sketch: switch to click placement
        assert win.start_hole_face_pick()
    shape = s.pick_build().shape
    curved = []
    for i in range(len(get_indexed_faces(shape))):
        try:
            SketchPlane.from_shape_face(shape, i)
        except ValueError:
            curved.append(i)
    win._on_entity_selected(SelectionInfo(kind="face", entity_id=curved[0], display_xy=(1.0, 1.0)))
    assert win.hole_picking_face and "not planar" in win._status_label.text() and s.placement is None
    win.feature_escape()
    win.feature_escape()
    assert win.sketch_state == "idle"
    win.close()


def test_hole_presets_custom_note_and_rows_per_type():
    win = _window(_plate(holes=True))
    assert win.start_solid_feature("hole", "sk_2")
    p = win.feature_panel
    f = win.feature_session.feature

    # a fit chosen: its preset fills in the dimensions
    p.cmb_fit.setCurrentIndex(p.cmb_fit.findData("close"))
    p.cmb_fit.activated.emit(p.cmb_fit.currentIndex())
    assert f.fit == "close" and f.diameter.mm == pytest.approx(3.2) and preset_matches(f)
    assert p.hole_spins["diameter"].value() == pytest.approx(3.2) and not p.custom_label.text()
    assert not p.form.isRowVisible(p.custom_label)

    # a dimension changed by hand makes it Custom
    _type_value(p.hole_spins["diameter"], "3.5")
    p.request_preview_now()
    assert f.diameter.mm == pytest.approx(3.5) and not preset_matches(f)
    assert p.custom_label.text().startswith("Custom") and p.form.isRowVisible(p.custom_label)
    # choosing the fit again re-applies the preset
    p.cmb_fit.activated.emit(p.cmb_fit.currentIndex())
    assert f.diameter.mm == pytest.approx(3.2) and not p.custom_label.text()

    # type: counterbore rows, its preset dimensions; countersink rows
    p.cmb_hole_type.setCurrentIndex(p.cmb_hole_type.findData("counterbore"))
    assert f.hole_type == HoleType.COUNTERBORE and f.cbore_diameter is not None and f.cbore_depth is not None
    assert preset_matches(f) and not p.custom_label.text()
    assert _rows_visible(p, p.hole_spins["cbore_diameter"], p.hole_spins["cbore_depth"]) == [True, True]
    assert _rows_visible(p, p.hole_spins["csk_diameter"], p.spin_csk_angle) == [False, False]
    assert p.hole_spins["cbore_diameter"].value() == pytest.approx(f.cbore_diameter.mm)
    p.cmb_hole_type.setCurrentIndex(p.cmb_hole_type.findData("countersink"))
    assert f.hole_type == HoleType.COUNTERSINK and f.csk_diameter is not None
    assert _rows_visible(p, p.hole_spins["csk_diameter"], p.spin_csk_angle) == [True, True]
    assert _rows_visible(p, p.hole_spins["cbore_diameter"], p.hole_spins["cbore_depth"]) == [False, False]
    # drill point: blind only
    p.chk_drill_point.setChecked(True)
    p.request_preview_now()
    assert f.drill_point
    res = win.last_feature_preview
    assert res.ok or res.message  # reported cleanly either way
    assert p.btn_ok.isEnabled() == res.ok
    win.cancel_solid_feature()
    win.close()


def test_ok_on_an_unchanged_hole_changes_nothing_inch_display():
    doc = _plate(holes=True)
    doc.add_feature(HoleFeature("hole_1", "Hole 1", "sk_2", Length.from_mm(3.4567891), Length.from_mm(6.1234567),
                                standard="iso_metric", size="M3", fit="normal"))
    win = _window(doc)
    win._cmb_units.setCurrentIndex(win._cmb_units.findData("in"))
    before = win.document.to_dict()
    depth = win.doc_history.undo_depth
    item = win.feature_tree.item_for_feature("hole_1")
    win.feature_tree.tree.itemDoubleClicked.emit(item, 0)  # tree double-click opens a hole too
    assert win.sketch_state == "feature" and win.feature_session.kind == "hole" and not win.feature_session.is_new
    p = win.feature_panel
    assert "Editing Hole 1" in p.title_label.text() and p.hole_spins["diameter"].suffix() == " in"
    assert p.custom_label.text().startswith("Custom")  # 3.4567891 mm is not the M3 preset
    assert not p.btn_hole_pick_face.isVisibleTo(p)  # an edited hole keeps its sketch
    assert p.values() == {}  # only fields the user changes are sent (display rounding never reaches the hole)
    p.hole_spins["depth"].setValue(1.0)
    p.hole_spins["depth"].setValue(round(6.1234567 / 25.4, 3))  # back to what was shown: the exact value again
    assert p.values() == {"depth": 6.1234567}
    assert win.commit_solid_feature() == "hole_1"
    assert win.document.to_dict() == before and win.doc_history.undo_depth == depth
    win.close()


# ---------------------------------------------------------------------------------------------------------------
# Fillet / Chamfer
# ---------------------------------------------------------------------------------------------------------------


def test_fillet_edges_by_index_and_by_face_highlight_and_enter_ok():
    win = _window(_plate(), show=True)
    depth = win.doc_history.undo_depth
    win.act_fillet.trigger()
    p = win.feature_panel
    s = win.feature_session
    assert win.sketch_state == "feature" and p.kind == "fillet" and s.kind == "fillet"
    assert p.edge_list.count() == 0 and not p.btn_ok.isEnabled()
    assert "Click the edges" in p.hint_label.text() and p.edge_hint_label.text().startswith("Click edges to add")
    assert _rows_visible(p, p.spin_radius, p.edges_row) == [True, True]
    assert _rows_visible(p, p.spin_edge_distance, p.cmb_hole_type, p.cmb_operation) == [False] * 3
    vp = win.viewport
    assert vp.pick_model_mode == "edges" and vp.edge_hover_enabled and vp._selection_mode == "auto"
    assert "click edges to add / remove them" in win.command_line.text

    # an edge click toggles it
    win._on_entity_selected(SelectionInfo(kind="edge", entity_id=0, display_xy=(1.0, 1.0)))
    assert p.edge_list.count() == 1 and vp.picked_edges == (0,)
    assert vp._picked_edge_actor.GetVisibility()
    win._on_entity_selected(SelectionInfo(kind="edge", entity_id=0, display_xy=(1.0, 1.0)))
    assert p.edge_list.count() == 0 and vp.picked_edges == ()
    # a click on nothing does nothing
    win._on_entity_selected(SelectionInfo(kind="none", entity_id=-1, display_xy=(1.0, 1.0)))
    assert p.edge_list.count() == 0
    # a face click adds all its edges
    top = _face_at(s.pick_build().shape, 1.0, 10.0)
    win._on_entity_selected(SelectionInfo(kind="face", entity_id=top, display_xy=(1.0, 1.0)))
    assert p.edge_list.count() == 4 and len(s.feature.edge_refs) == 4
    assert sorted(vp.picked_edges) == sorted(s.picked_edge_indices()) and len(vp.picked_edges) == 4
    # hover pre-highlight
    vp.set_hover_edge(vp.picked_edges[0])
    assert vp.hover_edge == vp.picked_edges[0] and vp._hover_edge_actor.GetVisibility()
    vp.edge_hovered.emit(vp.picked_edges[0])
    assert "click to remove it" in win._status_label.text()
    vp.set_hover_edge(None)
    assert vp.hover_edge is None and not vp._hover_edge_actor.GetVisibility()
    # Remove (the selected row)
    p.edge_list.setCurrentRow(0)
    p.btn_remove_edge.click()
    assert p.edge_list.count() == 3 and len(vp.picked_edges) == 3

    # preview: tinted "modify", the pick model's edges drawn over it and still pickable
    _type_value(p.spin_radius, "2")
    p.request_preview_now()
    assert win.last_feature_preview.ok and vp.preview_active and vp.preview_operation == "modify"
    assert "modify" in PREVIEW_TINTS and vp._edge_actor.GetVisibility() and not vp._face_actor.GetVisibility()
    assert vp._pick_target_visible(vp._face_actor) and vp._pick_target_visible(vp._edge_actor)
    assert len(vp.picked_edges) == 3 and vp._picked_edge_actor.GetVisibility()
    assert _volume(win) < PLATE_MM3

    QTest.keyClick(p.spin_radius, Qt.Key.Key_Return)  # Enter = OK
    assert win.sketch_state == "idle" and vp.pick_model_mode == "" and not vp.edge_hover_enabled
    assert vp.picked_edges == ()
    fil = win.document.get_feature("fil_1")
    assert isinstance(fil, FilletFeature) and fil.edge_selector == EdgeSelector.PICKED and len(fil.edge_refs) == 3
    assert fil.radius.mm == pytest.approx(2.0)
    assert win._last_build.metrics.volume_mm3 < PLATE_MM3
    assert win.doc_history.undo_depth == depth + 1 and win.doc_history.undo_label == "Add Fillet 1"
    assert win.feature_tree.step_text("fil_1") == ("Fillet", "Fillet 1")

    # edit it from the tree: the panel shows its edges, highlighted
    menu = win.feature_tree.context_menu_for(win.feature_tree.item_for_feature("fil_1"))
    next(a for a in menu.actions() if a.text() == "Edit Feature...").trigger()
    assert win.sketch_state == "feature" and not win.feature_session.is_new and p.edge_list.count() == 3
    assert len(vp.picked_edges) == 3
    assert win.commit_solid_feature() == "fil_1" and win.doc_history.undo_depth == depth + 1  # unchanged: no step
    win.close()


def test_esc_cancels_a_fillet_and_a_chamfer_with_the_document_unchanged():
    win = _window(_plate())
    before = win.document.to_dict()
    depth = win.doc_history.undo_depth
    win.act_fillet.trigger()
    win.toggle_picked_edge(0)
    win.toggle_picked_edge(1)
    win.feature_panel.request_preview_now()
    assert win.viewport.preview_active
    win.act_sketch_escape.trigger()  # Esc = Cancel
    assert win.sketch_state == "idle" and win.document.to_dict() == before and win.doc_history.undo_depth == depth
    assert not win.viewport.preview_active and win.viewport.picked_edges == ()
    assert "cancelled" in win._status_label.text()

    win.act_chamfer.trigger()
    p = win.feature_panel
    assert p.kind == "chamfer" and _rows_visible(p, p.spin_edge_distance, p.spin_radius) == [True, False]
    win.add_picked_face_edges(0)
    assert p.edge_list.count() > 0
    p.btn_clear_edges.click()
    assert p.edge_list.count() == 0 and win.feature_session.feature.edge_refs == []
    p.btn_cancel.click()
    assert win.sketch_state == "idle" and win.document.to_dict() == before and win.doc_history.undo_depth == depth
    win.close()


def test_editing_a_fillet_mid_tree_shows_its_pick_model_and_restores_the_document_model():
    doc = _plate()
    doc.add_feature(FilletFeature("fil_1", "Fillet 1", Length.from_mm(1.0), edge_selector=EdgeSelector.PICKED))
    win = _window(doc)
    # pick the fillet's edges through the panel (the stored references are the session's)
    win.edit_solid_feature("fil_1")
    assert "older edge selection" not in win.feature_panel.note_label.text()
    win.toggle_picked_edge(0)
    win.toggle_picked_edge(2)
    assert win.commit_solid_feature() == "fil_1"
    # a box on top, after the fillet
    sk3 = Sketch(id="sk_3", name="Sketch 3")
    sk3.add_rectangle(15.0, 5.0, 10.0, 10.0)
    win.document.add_feature(SketchFeature("sk_3", "Sketch 3", SketchPlane.XY(10.0), sk3))
    win.document.add_feature(ExtrudeFeature("ext_3", "Extrude 3", "sk_3", Length.from_mm(5.0)))
    win.rebuild_document()
    doc_mesh = win.viewport.display_mesh
    doc_edges = len(get_indexed_edges(win._last_build.shape))

    assert win.edit_solid_feature("fil_1")
    pick_shape = win.feature_session.pick_build().shape
    assert len(get_indexed_edges(pick_shape)) == 12 != doc_edges  # the plate as it is before the fillet
    shown = win.viewport.display_mesh
    assert shown is not doc_mesh and set(np.unique(shown.edge_ids)) == set(range(12))
    assert len(win.viewport.picked_edges) == 2
    win.cancel_solid_feature()
    assert win.viewport.display_mesh is doc_mesh and win.viewport.pick_model_mode == ""
    assert win.viewport._selection_mode == "auto"
    win.close()


def test_inspector_buttons_open_the_panel_with_the_edge_and_value():
    win = _window(_plate())
    before = win.document.to_dict()
    win._on_entity_selected(SelectionInfo(kind="edge", entity_id=3))
    assert win.inspector._edge_action_box.isVisibleTo(win.inspector)
    win.inspector._edge_op_spin.setValue(2.5)
    win.inspector._btn_edge_fillet.click()
    s = win.feature_session
    assert win.sketch_state == "feature" and s.kind == "fillet" and s.is_new
    assert s.picked_edge_indices() == [3] and win.feature_panel.edge_list.count() == 1
    assert s.feature.radius.mm == pytest.approx(2.5) and win.feature_panel.spin_radius.value() == pytest.approx(2.5)
    assert win.feature_panel.values() == {}  # untouched: the typed inspector value is kept exactly
    assert win.viewport.picked_edges == (3,)
    assert win.document.to_dict() == before  # nothing written until OK
    win.cancel_solid_feature()

    win._on_entity_selected(SelectionInfo(kind="edge", entity_id=5))
    win.inspector._edge_op_spin.setValue(0.75)
    win.inspector._btn_edge_chamfer.click()
    s = win.feature_session
    assert s.kind == "chamfer" and s.picked_edge_indices() == [5] and s.feature.distance.mm == pytest.approx(0.75)
    assert win.commit_solid_feature() == "cha_1" and win.doc_history.undo_label == "Add Chamfer 1"

    # Fillet... starts on the edge selected in the view
    win._on_entity_selected(SelectionInfo(kind="edge", entity_id=0))
    win.act_fillet.trigger()
    assert win.feature_session.picked_edge_indices() == [0]
    # while a panel is open (or a sketch) the inspector buttons do nothing
    state = win.document.to_dict()
    win.inspector.add_fillet_on_edge_requested.emit(1, 1.0)
    win.inspector.add_chamfer_on_edge_requested.emit(1, 1.0)
    assert win.feature_session.kind == "fillet" and win.feature_session.picked_edge_indices() == [0]
    win.cancel_solid_feature()
    win.start_sketch_on_plane("XY")
    win.inspector.add_fillet_on_edge_requested.emit(1, 1.0)
    assert win.sketch_state == "editing" and win.document.to_dict() == state
    win.cancel_sketch(confirm=False)
    win.close()


# ---------------------------------------------------------------------------------------------------------------
# Locking, empty model, keys, tree / inspector
# ---------------------------------------------------------------------------------------------------------------


def test_tree_inspector_and_document_actions_are_locked_while_a_run2_panel_is_open():
    win = _window(_plate(holes=True))
    for kind in ("hole", "fillet", "chamfer"):
        assert win.start_solid_feature(kind)
        assert win.sketch_state == "feature" and not win.feature_tree.isEnabled() and not win.inspector.isEnabled()
        assert all(not obj.isEnabled() for obj in win._sketch_locked)
        assert not win.act_hole.isEnabled() and not win.act_fillet.isEnabled() and not win.act_chamfer.isEnabled()
        assert not win.undo() and not win.start_solid_feature("extrude") and not win.edit_solid_feature("ext_1")
        win.feature_tree.feature_deleted.emit("ext_1")
        assert win.document.get_feature("ext_1") is not None
        win.cancel_solid_feature()
        assert win.feature_tree.isEnabled() and win.inspector.isEnabled() and win.act_hole.isEnabled()
    win.close()


def test_empty_model_gives_a_status_bar_hint():
    win = _window(PartDocument(name="Empty"))
    win.act_hole.trigger()
    assert win.sketch_state == "idle" and "Hole: there is no solid" in win._status_label.text()
    win.act_fillet.trigger()
    assert win.sketch_state == "idle" and "Fillet: there is no solid" in win._status_label.text()
    win.act_chamfer.trigger()
    assert win.sketch_state == "idle" and "Chamfer: there is no solid" in win._status_label.text()
    # a sketch alone is no body either
    sk = Sketch(id="sk_1", name="Sketch 1")
    sk.add_circle(sk.add_point(0.0, 0.0), 2.0)
    win.document.add_feature(SketchFeature("sk_1", "Sketch 1", SketchPlane.XY(), sk))
    win.rebuild_document()
    assert not win.start_solid_feature("hole") and win.sketch_state == "idle"
    win.close()


def test_hole_and_fillet_keys_do_not_clash_with_sketch_keys():
    win = _window(_plate())
    assert HOLE_KEY == "H" and FILLET_KEY == "F"
    assert win.act_hole.shortcut().toString() == "H" and win.act_fillet.shortcut().toString() == "F"
    assert win.act_chamfer.shortcut().toString() == "C"  # the circle's key, which only works in a sketch
    for key in (HOLE_KEY, FILLET_KEY):
        assert key not in SKETCH_TOOL_KEYS and key not in SKETCH_COMMAND_KEYS and key != EXTRUDE_KEY
    buttons = [win.part_tools.all_buttons()[key] for key in ("extrude", "revolve", "hole", "fillet", "chamfer")]
    assert [b.defaultAction().text() for b in buttons] == ["Extrude...", "Revolve...", "Hole...", "Fillet...", "Chamfer..."]
    assert [b.text() for b in buttons] == ["Extrude", "Revolve", "Hole", "Fillet", "Chamfer"]
    assert all(not b.icon().isNull() for b in buttons)
    win.start_sketch_on_plane("XY")
    assert not win.act_hole.isEnabled() and not win.act_fillet.isEnabled()
    win.cancel_sketch(confirm=False)
    assert win.act_hole.isEnabled() and win.act_fillet.isEnabled()
    win.close()


def test_hole_in_the_tree_and_inspector():
    doc = _plate(holes=True)
    doc.add_feature(HoleFeature("hole_1", "Hole 1", "sk_2", Length.from_mm(3.4), standard="iso_metric", size="M3",
                                fit="normal", extent=ExtrudeExtent.THROUGH_ALL))
    win = _window(doc)
    item = win.feature_tree.item_for_feature("hole_1")
    assert item.text(0) == "Hole 1" and item.data(0, win.feature_tree.WORD_ROLE) == "Hole" and item.text(1) == "OK"
    menu = win.feature_tree.context_menu_for(item)
    assert "Edit Feature..." in [a.text() for a in menu.actions()]
    win.inspector.set_feature(win.document, win.document.get_feature("hole_1"))
    form = win.inspector._form_layout
    texts = []
    for r in range(form.rowCount()):
        for role in (form.ItemRole.LabelRole, form.ItemRole.FieldRole):
            it = form.itemAt(r, role)
            w = it.widget() if it is not None else None
            if w is not None and hasattr(w, "text") and callable(w.text):
                texts.append(w.text())
    assert "Hole:" in texts and "Through All" in texts and "Sketch 2: 2 positions" in texts
    assert any("Double-click" in t for t in texts)
    # the summary has no count: the positions are counted as positions (the build cuts only holes on the body)
    assert any(t.startswith("M3 clearance (normal), ") for t in texts)
    assert "M3 clearance (normal)" in texts  # the Preset: row while the dimensions are the preset's
    win.close()


# ---------------------------------------------------------------------------------------------------------------
# Fix round: review findings
# ---------------------------------------------------------------------------------------------------------------


def _custom_counterbore_doc() -> PartDocument:
    doc = _plate(holes=True)
    doc.add_feature(HoleFeature(
        "hole_1", "Hole 1", "sk_2", Length.from_mm(3.4), Length.from_mm(5.0), hole_type=HoleType.COUNTERBORE,
        cbore_diameter=Length.from_mm(7.0), cbore_depth=Length.from_mm(2.0), standard="iso_metric", size="M3",
        fit="normal",
    ))
    return doc


def test_type_round_trip_on_an_edited_custom_counterbore_keeps_its_values():
    win = _window(_custom_counterbore_doc())
    before = win.document.to_dict()
    depth = win.doc_history.undo_depth
    assert win.edit_solid_feature("hole_1")
    p, s = win.feature_panel, win.feature_session
    p.cmb_hole_type.setCurrentIndex(p.cmb_hole_type.findData("simple"))
    p.cmb_hole_type.setCurrentIndex(p.cmb_hole_type.findData("counterbore"))
    assert s.feature.cbore_diameter.mm == pytest.approx(7.0) and s.feature.cbore_depth.mm == pytest.approx(2.0)
    assert p.hole_spins["cbore_diameter"].value() == pytest.approx(7.0)
    assert p.hole_spins["cbore_depth"].value() == pytest.approx(2.0)
    assert not s.dirty
    assert win.commit_solid_feature() == "hole_1"
    assert win.doc_history.undo_depth == depth and win.document.to_dict() == before
    win.close()


def test_a_typed_diameter_survives_a_type_change_inside_the_debounce():
    win = _window(_plate(holes=True))
    assert win.start_solid_feature("hole", "sk_2")
    p, s = win.feature_panel, win.feature_session
    _type_value(p.hole_spins["diameter"], "5")
    p.cmb_hole_type.setCurrentIndex(p.cmb_hole_type.findData("counterbore"))
    assert s.feature.hole_type == HoleType.COUNTERBORE
    assert s.feature.diameter.mm == pytest.approx(5.0) and p.hole_spins["diameter"].value() == pytest.approx(5.0)
    win.cancel_solid_feature()
    win.close()


def test_a_custom_hole_choosing_only_a_size_applies_that_size_with_the_default_fit():
    doc = _plate(holes=True)
    doc.add_feature(HoleFeature("hole_1", "Hole 1", "sk_2", Length.from_mm(4.0)))
    win = _window(doc)
    assert win.edit_solid_feature("hole_1")
    p, s = win.feature_panel, win.feature_session
    assert p.cmb_size.currentData() == "__other__" and p.cmb_fit.currentData() == "__other__"
    # choosing "(custom)" itself changes nothing
    p.cmb_size.activated.emit(p.cmb_size.currentIndex())
    assert not s.dirty and s.feature.diameter.mm == pytest.approx(4.0)
    i = p.cmb_size.findData("M5")
    p.cmb_size.setCurrentIndex(i)
    p.cmb_size.activated.emit(i)
    assert s.feature.size == "M5" and s.feature.fit == "normal" and preset_matches(s.feature)
    assert p.cmb_size.currentData() == "M5" and p.cmb_fit.currentData() == "normal"
    assert p.hole_spins["diameter"].value() == pytest.approx(s.feature.diameter.mm) and not p.custom_label.text()
    win.cancel_solid_feature()
    win.close()


def test_a_commit_that_raises_keeps_the_panel_open_with_a_status_message(monkeypatch):
    win = _window(_plate(holes=True))
    assert win.start_solid_feature("hole", "sk_2")
    p, s = win.feature_panel, win.feature_session
    win.update_feature_preview()
    depth = win.doc_history.undo_depth

    def boom(*_a, **_k):
        raise ValueError("Feature id 'hole_1' already exists")

    monkeypatch.setattr(s, "commit", boom)
    assert win.commit_solid_feature() is None
    assert win.sketch_state == "feature" and win.feature_session is s
    assert win._status_label.text().startswith("Not applied: Feature id")
    assert win.doc_history.undo_depth == depth
    monkeypatch.undo()
    win.cancel_solid_feature()
    win.close()


def test_edges_are_drawn_and_pickable_while_picking_edges_in_shaded_mode():
    win = _window(_plate())
    vp = win.viewport
    vp.set_display_mode("shaded")
    win._apply_body_visibility()
    assert not vp._edge_actor.GetVisibility()
    assert win.start_solid_feature("fillet")
    assert vp._edge_actor.GetVisibility() and vp._pick_target_visible(vp._edge_actor)
    win.toggle_picked_edge(0)
    win.update_feature_preview()  # the preview is shown: the edges stay drawn on top
    assert vp.preview_active and vp._edge_actor.GetVisibility()
    win.cancel_solid_feature()
    assert not vp._edge_actor.GetVisibility()
    win.close()


def test_the_pick_combo_is_locked_while_a_run2_panel_is_open():
    win = _window(_plate(holes=True))
    assert win._cmb_pick.isEnabled()
    for kind in ("hole", "fillet", "chamfer"):
        assert win.start_solid_feature(kind)
        assert not win._cmb_pick.isEnabled()
        win.cancel_solid_feature()
        assert win._cmb_pick.isEnabled()
    win.close()


def test_the_selected_edge_is_forgotten_when_its_highlight_is_cleared():
    win = _window(_plate(holes=True))
    win._on_entity_selected(SelectionInfo(kind="edge", entity_id=0, display_xy=(1.0, 1.0)))
    assert win._selected_edge == 0
    assert win.start_solid_feature("extrude", "sk_2")  # opening Extrude clears the view's selection
    win.cancel_solid_feature()
    assert win._selected_edge is None
    assert win.start_solid_feature("fillet")
    assert win.feature_session.picked_edge_indices() == []
    win.cancel_solid_feature()
    win.close()


def test_inspector_preset_row_says_custom_once_the_dimensions_differ():
    doc = _plate(holes=True)
    doc.add_feature(HoleFeature("hole_1", "Hole 1", "sk_2", Length.from_mm(4.0), standard="iso_metric", size="M3",
                                fit="normal"))
    win = _window(doc)
    win.inspector.set_feature(win.document, win.document.get_feature("hole_1"))
    form = win.inspector._form_layout
    texts = []
    for r in range(form.rowCount()):
        it = form.itemAt(r, form.ItemRole.FieldRole)
        w = it.widget() if it is not None else None
        if w is not None and hasattr(w, "text") and callable(w.text):
            texts.append(w.text())
    assert "custom (was M3 clearance (normal))" in texts
    win.close()


def test_hover_skips_edges_that_cannot_be_picked(monkeypatch):
    win = _window(_plate())
    assert win.start_solid_feature("fillet")
    vp, s = win.viewport, win.feature_session
    assert vp.hover_edge_filter == frozenset(s.pickable_edge_indices())
    vp.hover_edge_filter = frozenset({1})
    monkeypatch.setattr(vp, "pick_entity", lambda *a, **k: SelectionInfo(kind="edge", entity_id=0))
    assert vp.hover_at(5.0, 5.0) == -1 and vp.hover_edge is None
    monkeypatch.setattr(vp, "pick_entity", lambda *a, **k: SelectionInfo(kind="edge", entity_id=1))
    assert vp.hover_at(5.0, 5.0) == 1 and vp.hover_edge == 1
    monkeypatch.undo()
    win.cancel_solid_feature()
    assert vp.hover_edge_filter is None
    win.close()


def test_a_panel_that_fails_to_load_backs_out_to_idle(monkeypatch):
    from cad_core.modeling.feature_edit import SolidFeatureSession

    win = _window(_plate())
    before = win.document.to_dict()

    def boom(self):
        raise RuntimeError("edge labels failed")

    monkeypatch.setattr(SolidFeatureSession, "edge_labels", boom)
    assert not win.start_solid_feature("fillet")
    assert win.sketch_state == "idle" and win.feature_session is None
    assert not win.feature_dock.isVisibleTo(win)
    assert win.feature_tree.isEnabled() and win.inspector.isEnabled() and win.act_fillet.isEnabled()
    assert "could not be opened" in win._status_label.text()
    assert win.viewport.pick_model_mode == "" and win.document.to_dict() == before
    monkeypatch.undo()
    assert win.start_solid_feature("fillet")  # works again
    win.cancel_solid_feature()
    win.close()


def test_fillet_started_on_an_edge_that_cannot_be_picked_opens_with_no_edges(monkeypatch):
    from cad_core.modeling import feature_edit

    win = _window(_plate())
    real = feature_edit.SolidFeatureSession

    class Refusing(real):
        def __init__(self, *a, edge_index=None, **k):
            if edge_index is not None:
                raise ValueError(f"Edge #{edge_index} cannot be picked (a seam)")
            super().__init__(*a, **k)

    import ui_desktop.main_window as mw

    monkeypatch.setattr(mw, "SolidFeatureSession", Refusing)
    assert win.start_solid_feature("fillet", edge_index=3)
    assert win.sketch_state == "feature" and win.feature_session.picked_edge_indices() == []
    assert "Click the edges" in win.feature_panel.hint_label.text()
    win.cancel_solid_feature()
    win.close()


def test_hole_with_a_sketch_without_centres_selected_uses_the_sketch_with_centres():
    win = _window(_plate(holes=True))
    win.feature_tree.tree.setCurrentItem(win.feature_tree.item_for_feature("sk_1"))
    assert win.feature_tree.selected_feature_id() == "sk_1"
    assert win.hole_sketch_id() == "sk_2"
    win.feature_tree.tree.setCurrentItem(win.feature_tree.item_for_feature("sk_2"))
    assert win.hole_sketch_id() == "sk_2"
    win.close()
    win = _window(_plate())
    win.feature_tree.tree.setCurrentItem(win.feature_tree.item_for_feature("sk_1"))
    assert win.hole_sketch_id() is None  # the plate's own sketch has no hole centres: click placement
    win.close()


def test_a_click_on_an_edge_that_cannot_be_picked_only_gives_a_hint(monkeypatch):
    win = _window(_plate())
    assert win.start_solid_feature("fillet")
    s = win.feature_session

    def refuse(*_a, **_k):
        raise AssertionError("toggle_edge must not be called for a seam")

    monkeypatch.setattr(s, "pickable_edge_indices", lambda: [1, 2])
    monkeypatch.setattr(s, "toggle_edge", refuse)
    win._on_entity_selected(SelectionInfo(kind="edge", entity_id=0, display_xy=(1.0, 1.0)))
    assert "cannot be picked" in win._status_label.text() and win.feature_panel.edge_list.count() == 0
    assert win.sketch_state == "feature"
    monkeypatch.undo()
    win.cancel_solid_feature()
    win.close()


def test_us_screw_sizes_in_the_hole_panel():
    """A #10 screw has no tap drill or insert in the table: a fit it does not have becomes the normal one and cannot be chosen."""
    win = _window(_plate(holes=True))
    assert win.start_solid_feature("hole", "sk_2")
    p, s = win.feature_panel, win.feature_session

    def choose(combo, data):
        i = combo.findData(data)
        assert i >= 0
        combo.setCurrentIndex(i)
        combo.activated.emit(i)

    def can(fit):
        return p.cmb_fit.model().item(p.cmb_fit.findData(fit)).isEnabled()

    choose(p.cmb_fit, "tap")
    assert s.feature.fit == "tap" and can("insert")
    choose(p.cmb_size, "#10")
    assert (s.feature.size, s.feature.fit) == ("#10", "normal") and s.feature.diameter.mm == pytest.approx(0.2055 * 25.4, abs=1e-3)
    assert p.cmb_fit.currentData() == "normal" and not can("tap") and not can("insert") and can("loose") and not p.custom_label.text()
    choose(p.cmb_size, "M3")
    assert s.preset_state() == ("M3", "normal") and can("tap")
    win.cancel_solid_feature()
    win.close()


def test_a_screw_without_a_standard_recess_does_not_keep_the_recess_of_the_screw_before():
    win = _window(_plate(holes=True))
    assert win.start_solid_feature("hole", "sk_2")
    s = win.feature_session
    s.set_fields(hole_type="counterbore")
    s.apply_preset("M4", "normal")
    assert s.feature.cbore_diameter.mm == 8.0
    s.apply_preset("#12", "normal")
    assert s.feature.cbore_diameter.mm == pytest.approx(2 * s.feature.diameter.mm)
    win.cancel_solid_feature()
    win.close()
