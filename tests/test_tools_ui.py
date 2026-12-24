"""Stage 2 tools in the window (offscreen): menu, clicks, OK as one undo step, editing from Feature History, reload."""

import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cad_core import PartDocument
from tests.test_tools_core import disc, edge_at, face_at, plate, rim_at, round_face_at
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.viewport import SelectionInfo


@pytest.fixture
def win():
    create_application([])
    w = CadMainWindow(init_vtk=False)
    w.load_document(plate())
    yield w
    w.close()


def click(win, kind: str, index: int) -> None:
    win._on_entity_selected(SelectionInfo(kind, index))


def volume(win) -> float:
    return win._last_build.metrics.volume_mm3


def children(win, fid: str) -> list[tuple[str, str]]:
    item = win.feature_tree.item_for_feature(fid)
    return [(item.child(i).text(0).strip(), item.child(i).text(1)) for i in range(item.childCount())]


def check_undo_redo_reload(win, fid: str, tmp_path) -> None:
    """The tool feature ``fid`` was just added: undo removes it, redo brings it back, a saved file is the same part."""
    data, vol = win.document.to_dict(), volume(win)
    assert win.undo() and win.document.get_feature(fid) is None
    assert win.redo() and win.document.to_dict() == data and volume(win) == pytest.approx(vol)
    win.load_document(PartDocument.load_json(win.document.save_json(tmp_path / "part.cadproj.json")))
    assert win.document.to_dict() == data and volume(win) == pytest.approx(vol)
    assert win.feature_tree.item_for_feature(fid).text(1) == "OK"


def open_from_history(win, fid: str) -> None:
    win.feature_tree._on_item_double_clicked(win.feature_tree.item_for_feature(fid), 0)
    assert win.sketch_state == "tool" and win.tool_session.feature_id == fid and not win.tool_session.is_new


def test_measure_two_holes_edit_undo_reload(win, tmp_path):
    shape = win._last_build.shape
    win.tool_actions["measure"].trigger()
    p = win.tool_panel
    assert win.sketch_state == "tool" and not win.feature_tree.isEnabled() and not p.btn_ok.isEnabled()
    assert "Click an edge or a face" in p.hint_label.text()
    click(win, "face", round_face_at(shape, 10, 10))
    assert p.result_label.text().startswith("Diameter: 4.000 mm") and p.btn_ok.isEnabled()
    click(win, "face", round_face_at(shape, 30, 10))
    assert p.result_label.text() == "Between centres: 20.000 mm\nClosest distance: 16.000 mm"
    assert p.pick_list.count() == 2 and len(win.tool_guide_lines()) == 1 and win.viewport.picked_edges
    p.btn_ok.click()
    assert win.sketch_state == "idle" and win.feature_tree.isEnabled() and win.tool_guide_lines() == []
    assert children(win, "mea_1") == [("Between centres", "20.000 mm"), ("Closest distance", "16.000 mm")]
    check_undo_redo_reload(win, "mea_1", tmp_path)

    open_from_history(win, "mea_1")
    p.pick_list.setCurrentRow(1)
    p.btn_remove_pick.click()
    click(win, "face", face_at(shape, x=0))
    assert p.result_label.text().startswith("From centre: 10.000 mm")
    assert win.commit_tool() == "mea_1"
    assert children(win, "mea_1")[0] == ("From centre", "10.000 mm")
    assert win.undo() and children(win, "mea_1")[0] == ("Between centres", "20.000 mm")


def test_measure_shows_inches(win):
    win._cmb_units.setCurrentIndex(win._cmb_units.findData("in"))
    win.start_tool("measure")
    click(win, "edge", edge_at(win._last_build.shape, 20, 0, 0))
    assert win.tool_panel.result_label.text() == "Length: 1.575 in"


def test_tool_cancel_escape_and_enter(win):
    win.show()
    depth, data = win.doc_history.undo_depth, win.document.to_dict()
    win.start_tool("measure")
    click(win, "edge", rim_at(win._last_build.shape, 10, 10, 10))
    win.sketch_escape()
    assert win.sketch_state == "idle" and win.document.to_dict() == data and win.doc_history.undo_depth == depth
    assert not win.tool_dock.isVisible()
    win.start_tool("measure")
    assert not win.start_solid_feature("extrude") and not win.start_sketch_on_plane("XY") and not win.undo()
    click(win, "edge", rim_at(win._last_build.shape, 10, 10, 10))
    QApplication.processEvents()
    QTest.keyClick(win.tool_panel, Qt.Key.Key_Return)
    assert win.sketch_state == "idle" and win.document.get_feature("mea_1") is not None
    open_from_history(win, "mea_1")
    assert win.commit_tool() == "mea_1" and win.doc_history.undo_depth == depth + 1  # no change: no undo step


def test_measure_needs_a_body(win):
    win.load_document(PartDocument())
    assert not win.start_tool("measure") and "no solid" in win._status_label.text() and win.sketch_state == "idle"


def test_mirror_body_then_edit_to_one_hole(win, tmp_path):
    vol = volume(win)
    win.feature_tree.tree.setCurrentItem(None)
    win.tool_actions["mirror"].trigger()
    p = win.tool_panel
    assert [i.text() for i in p._source_items()] == ["Whole body", "Extrude 1", "Hole 1"] and p.sources() == []
    assert p.cmb_plane.currentText() == "YZ plane" and win.viewport.preview_active
    click(win, "face", face_at(win.tool_session.pick_shape(), x=40))
    assert p.cmb_plane.currentText().startswith("Face: Extrude 1") and p.btn_ok.isEnabled()
    assert len(win.tool_guide_lines()) == 1
    p.btn_ok.click()
    assert volume(win) == pytest.approx(2 * vol) and win.feature_tree.step_text("mir_1") == ("Mirror", "Mirror 1")
    check_undo_redo_reload(win, "mir_1", tmp_path)

    open_from_history(win, "mir_1")
    p._source_items()[2].setCheckState(Qt.CheckState.Checked)
    assert p._source_items()[0].checkState() == Qt.CheckState.Unchecked  # not the whole body any more
    p.cmb_plane.setCurrentIndex(0)
    res = win.update_tool_preview()
    assert res.ok and win.document.get_feature("mir_1").sources == []  # nothing is written before OK
    assert win.commit_tool() == "mir_1"
    feat = win.document.get_feature("mir_1")
    assert feat.sources == ["hole_1"] and feat.plane.fallback_plane.name == "XY"
    assert win.undo() and volume(win) == pytest.approx(2 * vol)


def test_mirror_copies_the_feature_selected_in_the_history(win):
    win.feature_tree.tree.setCurrentItem(win.feature_tree.item_for_feature("hole_1"))
    win.start_tool("mirror")
    assert win.tool_panel.sources() == ["hole_1"]
    click(win, "face", round_face_at(win.tool_session.pick_shape(), 10, 10))
    assert "not flat" in win._status_label.text()


def test_linear_pattern_type_edit_undo_reload(win, tmp_path):
    win.load_document(plate(holes=((5.0, 5.0),)))
    vol = volume(win)
    hole = 40.0 * 20.0 * 10.0 - vol
    win.tool_actions["linear_pattern"].trigger()
    p = win.tool_panel
    assert p.sources() == ["hole_1"] and p.cmb_axis.currentText() == "X axis"
    p.spin_count.setValue(4)
    assert p.preview_pending and win.update_tool_preview().ok
    p.btn_ok.click()
    assert volume(win) == pytest.approx(vol - 3 * hole)
    assert win.feature_tree.step_text("lin_1") == ("Pattern", "Linear Pattern 1")
    check_undo_redo_reload(win, "lin_1", tmp_path)

    open_from_history(win, "lin_1")
    assert p.spin_count.value() == 4 and p.spins["spacing"].value() == pytest.approx(10.0)
    click(win, "edge", edge_at(win.tool_session.pick_shape(), 0, 10, 10))
    assert p.cmb_axis.currentText().startswith("Edge: ")
    p.chk_reverse.setChecked(win.tool_session.used_axis()[1][1] < 0)
    p.spin_count.setValue(2)
    p.spins["spacing"].setValue(10.0)
    assert win.commit_tool() == "lin_1"  # Enter right after typing: the last values count
    assert volume(win) == pytest.approx(vol - hole) and win.undo() and volume(win) == pytest.approx(vol - 3 * hole)


def test_a_pattern_opened_in_inches_and_closed_is_not_changed(win):
    win.document.get_feature("ext_1")
    win.start_tool("linear_pattern")
    win.tool_panel.spins["spacing"].setValue(7.77)
    win.commit_tool()
    depth, data = win.doc_history.undo_depth, win.document.to_dict()["features"]
    win._cmb_units.setCurrentIndex(win._cmb_units.findData("in"))
    open_from_history(win, "lin_1")
    win.commit_tool()
    assert win.document.to_dict()["features"] == data and win.doc_history.undo_depth == depth


def test_circular_pattern_type_edit_undo_reload(win, tmp_path):
    win.load_document(disc())
    vol = volume(win)
    hole = math.pi * 4 * 10
    win.tool_actions["circular_pattern"].trigger()
    p = win.tool_panel
    assert p.sources() == ["hole_1"] and p.cmb_axis.currentText() == "Z axis" and p.spin_angle.value() == 360.0
    assert p.row_visible("angle") and not p.row_visible("spacing") and len(win.tool_guide_lines()) == 1
    p.spin_count.setValue(6)
    p.btn_ok.click()
    assert volume(win) == pytest.approx(vol - 5 * hole)
    check_undo_redo_reload(win, "cir_1", tmp_path)

    open_from_history(win, "cir_1")
    click(win, "edge", rim_at(win.tool_session.pick_shape(), 0, 0, 10))
    assert p.cmb_axis.currentText().startswith("Edge: ")
    p.spin_count.setValue(3)
    p.spin_angle.setValue(90.0)
    assert win.commit_tool() == "cir_1"
    feat = win.document.get_feature("cir_1")
    assert feat.axis == "edge" and feat.angle.degrees == 90.0
    assert volume(win) == pytest.approx(vol - 2 * hole) and win.undo() and volume(win) == pytest.approx(vol - 5 * hole)


def test_shell_click_type_edit_undo_reload(win, tmp_path):
    win.load_document(plate(holes=()))
    win.tool_actions["shell"].trigger()
    p = win.tool_panel
    assert not p.btn_ok.isEnabled() and "leave open" in p.hint_label.text()
    top = face_at(win.tool_session.pick_shape(), z=10)
    click(win, "face", top)
    assert p.btn_ok.isEnabled() and p.pick_list.item(0).text() == "Extrude 1 end cap" and win.viewport.preview_active
    p.spins["thickness"].setValue(1.0)
    p.btn_ok.click()
    assert volume(win) == pytest.approx(8000 - 38 * 18 * 9)
    assert win.feature_tree.step_text("she_1") == ("Shell", "Shell 1")
    check_undo_redo_reload(win, "she_1", tmp_path)

    open_from_history(win, "she_1")
    click(win, "face", face_at(win.tool_session.pick_shape(), z=0))  # the part as it was before the shell
    assert p.pick_list.count() == 2
    p.spins["thickness"].setValue(30.0)
    assert win.commit_tool() is None and win.sketch_state == "tool"  # refused: the panel stays open
    assert "Could not hollow" in p.error_label.text()
    p.spins["thickness"].setValue(2.0)
    assert win.commit_tool() == "she_1"
    assert volume(win) == pytest.approx(8000 - 36 * 16 * 10) and win.undo()
    assert volume(win) == pytest.approx(8000 - 38 * 18 * 9)


def test_offset_plane_sketch_on_it_edit_undo_reload(win, tmp_path):
    win.load_document(plate(holes=()))
    assert not win.start_sketch_on_latest_plane() and "no offset plane yet" in win._status_label.text()
    win.tool_actions["plane"].trigger()
    p = win.tool_panel
    assert p.cmb_plane.currentText() == "XY plane" and p.btn_ok.isEnabled() and not win.viewport.preview_active
    click(win, "face", face_at(win.tool_session.pick_shape(), z=10))
    assert p.cmb_plane.currentText() == "Face: Extrude 1 end cap"
    p.spins["offset"].setValue(15.0)
    p.btn_ok.click()
    item = win.feature_tree.item_for_feature("pln_1")
    assert item.text(0) == "Plane 1" and item.data(0, win.feature_tree.WORD_ROLE) == "Plane" and len(win.plane_lines()) == 1
    assert win.plane_lines()[0][:, 2] == pytest.approx([25.0] * 5)
    check_undo_redo_reload(win, "pln_1", tmp_path)

    menu = win.feature_tree.context_menu_for(win.feature_tree.item_for_feature("pln_1"))
    texts = {a.text(): a for a in menu.actions()}
    assert {"Edit Feature...", "New Sketch on This Plane", "Hide Plane"} <= set(texts)
    texts["New Sketch on This Plane"].trigger()
    assert win.sketch_state == "editing" and win.sketch_session.plane.origin_mm[2] == pytest.approx(25.0)
    sk = win.sketch_session.sketch
    sk.add_circle(sk.add_point(10.0, 10.0), 3.0)
    sid = win.finish_sketch()
    assert win.document.get_feature(sid).face_ref.feature_id == "pln_1"

    open_from_history(win, "pln_1")
    p.spins["offset"].setValue(-4.0)
    assert win.commit_tool() == "pln_1"
    assert win.document.get_feature(sid).plane.origin_mm[2] == pytest.approx(6.0)
    assert win.undo() and win.document.get_feature(sid).plane.origin_mm[2] == pytest.approx(25.0)
    win.set_sketch_visible("pln_1", False)
    assert win.plane_lines() == [] and "(hidden)" in win.feature_tree.item_for_feature("pln_1").text(0)


def test_offset_plane_in_an_empty_part_and_sketch_from_the_menu(win):
    win.load_document(PartDocument())
    win.start_tool("plane")
    win.tool_panel.cmb_plane.setCurrentIndex(2)
    assert win.commit_tool() == "pln_1"
    win.act_sketch_on_offset_plane.trigger()
    assert win.sketch_state == "editing" and win.sketch_session.plane.origin_mm == pytest.approx((10.0, 0.0, 0.0))
    win.cancel_sketch(confirm=False)


def test_lines_inside_the_part_are_drawn_over_it(win):
    """The measured distance and a pattern's direction run inside the part: they go to the layer above the model."""
    vp = win.viewport
    assert vp.overlay_renderer.HasViewProp(vp._guide_actor)

    def drawn() -> tuple[int, int]:
        return vp._guide_poly.GetNumberOfLines(), vp._guide_poly.GetNumberOfVerts()

    shape = win._last_build.shape
    win.start_tool("measure")
    click(win, "face", round_face_at(shape, 10, 10))
    assert drawn() == (0, 0)
    click(win, "face", round_face_at(shape, 30, 10))
    assert drawn() == (1, 2)
    assert vp._guide_poly.GetBounds()[:4] == pytest.approx((10, 30, 10, 10))
    win.cancel_tool()
    assert drawn() == (0, 0)
    win.start_tool("linear_pattern")
    assert drawn() == (1, 2)
    win.cancel_tool()
    win.start_tool("mirror")  # a plane is drawn in place, not over the part
    assert drawn() == (0, 0) and vp._ref_sketch_poly.GetNumberOfLines() == 1
    win.cancel_tool()


def test_shell_that_cannot_be_made_says_what_to_do_in_the_panel(win):
    from cad_core import Length
    from cad_core.modeling.features import EdgeSelector, FilletFeature

    doc = plate(holes=())
    doc.add_feature(FilletFeature("fil_1", "Fillet 1", Length.from_mm(2.0), EdgeSelector.ALL_EDGES))
    win.load_document(doc)
    win.start_tool("shell")
    p = win.tool_panel
    click(win, "face", face_at(win.tool_session.pick_shape(), z=10))
    assert p.btn_ok.isEnabled() and p.error_label.text() == ""  # 2 mm walls in a part with every edge rounded
    p.spins["thickness"].setValue(12.0)
    win.update_tool_preview()
    assert "Type a thinner wall." in p.error_label.text() and not p.btn_ok.isEnabled()
    p.btn_clear_picks.click()
    click(win, "face", face_at(win.tool_session.pick_shape(), y=0))
    p.spins["thickness"].setValue(3.0)
    win.update_tool_preview()
    assert 'delete "Fillet 1" in Feature History' in p.error_label.text() and p.error_label.wordWrap()
    assert win.commit_tool() is None and win.document.get_feature("she_1") is None
    win.cancel_tool()
