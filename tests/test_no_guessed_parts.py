"""A part is never built from sizes nobody gave, and a sketch that was not understood gives no part at all.

All sheets are made up. The model double always has a full set of sizes to offer, as the real one often does: a cylinder
with "30 mm" and "20 mm" written on it used to come out as a flat plate of that size.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtTest import QTest

from cad_core.units import Unit
from sketch_ingest import (
    BlueprintDimension,
    BlueprintFeature,
    BlueprintProfile,
    BlueprintView,
    DrawingBlueprint,
    DrawingIngestHarness,
    blueprint_view_to_ingest_result,
    generate_drawing_variants,
    ingest_to_blueprint_non_ai,
    ingest_to_part_document,
    missing_sizes,
    not_understood_reason,
    reasons_not_to_build,
    recheck_blueprint_after_edit,
    reconcile_multiview_dimensions,
    rect_vertices_mm,
)
from sketch_ingest.local_ai import JsonFileSettingsStore, LocalAiSettingsManager
from ui_desktop.app import create_application
from ui_desktop.drawing_studio_dialog import BaseDrawingStudioDialog
from ui_desktop.sketch_import_dialog import SketchImportDialog

PENCIL = (70, 70, 75)


@pytest.fixture(scope="module", autouse=True)
def _app():
    yield create_application([])


# ---- Made-up sheets -----------------------------------------------------------------------------------


def _paper() -> np.ndarray:
    return np.full((1200, 1600, 3), 235, np.uint8)


def _line(img, *points, closed=False) -> None:
    cv2.polylines(img, [np.array(points, np.int32)], closed, PENCIL, 4, cv2.LINE_AA)


def _arc(img, center, axes, start=0, end=360) -> None:
    cv2.ellipse(img, center, axes, 0, start, end, PENCIL, 4, cv2.LINE_AA)


def _cylinder(img) -> None:
    _arc(img, (800, 400), (300, 90))
    _arc(img, (800, 400), (100, 30))
    _line(img, (500, 400), (500, 750))
    _line(img, (1100, 400), (1100, 750))
    _arc(img, (800, 750), (300, 90), 0, 180)


def _lying_pin(img) -> None:
    _arc(img, (400, 600), (40, 120))
    _line(img, (400, 480), (1200, 480))
    _line(img, (400, 720), (1200, 720))
    _arc(img, (1200, 600), (40, 120), -90, 90)


def _cone(img) -> None:
    _line(img, (500, 800), (800, 250), (1100, 800))
    _arc(img, (800, 800), (300, 70))


def _pyramid(img) -> None:
    _line(img, (500, 800), (900, 900), (1200, 700), closed=True)
    _line(img, (500, 800), (820, 300), (900, 900))
    _line(img, (820, 300), (1200, 700))


def _bushing_with_rim(img) -> None:
    _arc(img, (800, 350), (150, 45))
    _arc(img, (800, 350), (100, 30))
    _line(img, (650, 350), (650, 700))
    _line(img, (950, 350), (950, 700))
    _arc(img, (800, 720), (280, 80))
    _line(img, (520, 720), (520, 820))
    _line(img, (1080, 720), (1080, 820))
    _arc(img, (800, 820), (280, 80), 0, 180)


def _round_head_pin(img) -> None:
    _arc(img, (500, 700), (200, 200))
    _line(img, (640, 560), (1100, 250))
    _line(img, (690, 640), (1160, 330))
    _arc(img, (1130, 290), (25, 50))


def _hex_head_pin(img) -> None:
    _line(img, (400, 500), (500, 430), (600, 500), (600, 620), (500, 690), (400, 620), closed=True)
    _line(img, (600, 500), (660, 480), (660, 600), (600, 620))
    _line(img, (500, 430), (560, 410), (660, 480))
    _line(img, (660, 520), (1200, 420))
    _line(img, (660, 590), (1200, 490))
    _arc(img, (1200, 455), (15, 35))


def _open_outline(img) -> None:
    _line(img, (400, 400), (1100, 400))
    _line(img, (400, 800), (1100, 800))


def _bent_bracket(img) -> None:
    """An L from the side, and its two legs from the front, each with two holes."""
    _line(img, (300, 300), (340, 300), (340, 800), (700, 800), (700, 840), (300, 840), closed=True)
    _line(img, (900, 300), (1050, 300), (1050, 840), (900, 840), closed=True)
    _line(img, (300, 950), (700, 950), (700, 1100), (300, 1100), closed=True)
    for center in ((975, 400), (975, 550), (420, 1025), (560, 1025)):
        cv2.circle(img, center, 20, PENCIL, 4, cv2.LINE_AA)


def _rounded_end(img) -> None:
    """Flat, but one side is a half circle, which the reader cannot follow."""
    _line(img, (500, 500), (500, 900), (900, 900), (900, 500))
    _arc(img, (700, 500), (200, 200), 180, 360)


def _plate(img) -> None:
    """80 x 50 with one hole."""
    _line(img, (400, 350), (1200, 350), (1200, 850), (400, 850), closed=True)
    cv2.circle(img, (600, 600), 50, PENCIL, 4, cv2.LINE_AA)


def _slab(img) -> None:
    """The plate drawn with its thin side showing, as the owner draws them."""
    _plate(img)
    _line(img, (400, 350), (440, 320), (1240, 320), (1200, 350))
    _line(img, (1240, 320), (1240, 820), (1200, 850))


def _disc(img) -> None:
    _arc(img, (800, 600), (300, 300))


SOLIDS = {
    "cylinder": _cylinder,
    "lying pin": _lying_pin,
    "cone": _cone,
    "pyramid": _pyramid,
    "bushing with rim": _bushing_with_rim,
    "hex head pin": _hex_head_pin,
    "round head pin": _round_head_pin,
}
UNREADABLE = {**SOLIDS, "open outline": _open_outline, "bent bracket": _bent_bracket, "rounded end": _rounded_end}


@pytest.fixture(scope="module")
def sheet(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sheets")

    def make(draw) -> Path:
        path = folder / f"{draw.__name__.strip('_')}.png"
        if not path.exists():
            img = _paper()
            draw(img)
            cv2.imwrite(str(path), img)
        return path

    return make


SIZES = {"overall_width": 80, "overall_height": 50, "part_thickness": 5, "hole_diameter": 10}
PLATE_HOLE = {"bbox_2d": [344, 458, 406, 542], "label": "hole"}


class _Model:
    """Offers the given sizes and holes on every question, whatever is drawn."""

    def __init__(self, sizes=SIZES, holes=()) -> None:
        self.labels = [
            {"handwriting": f"{v} mm", "value": v, "unit": "mm", "measures": k, "bbox_2d": [100, 100, 160, 130]}
            for k, v in sizes.items()
        ]
        self.holes = list(holes)

    def chat_json(self, _system, _prompt, **_kw):
        return {"labels": [dict(lb) for lb in self.labels], "objects": [{**h, "size": ""} for h in self.holes]}


def _read(path, *without, holes=(PLATE_HOLE,)) -> DrawingBlueprint:
    sizes = {k: v for k, v in SIZES.items() if k not in without}
    return DrawingIngestHarness(vlm_client=_Model(sizes, holes)).ingest(path)


# ---- Not understood: no part --------------------------------------------------------------------------


@pytest.mark.parametrize("name", UNREADABLE)
def test_a_sketch_that_is_not_understood_gives_no_part(sheet, name):
    bp = _read(sheet(UNREADABLE[name]), holes=())
    assert not_understood_reason(bp)
    assert reasons_not_to_build(bp) == [not_understood_reason(bp)]


@pytest.mark.parametrize("name", UNREADABLE)
def test_the_reader_without_ai_builds_none_of_them_either(sheet, name):
    assert reasons_not_to_build(ingest_to_blueprint_non_ai([sheet(UNREADABLE[name])]))


def test_an_empty_page_gives_no_part(sheet):
    def nothing(_img) -> None: ...

    assert not_understood_reason(ingest_to_blueprint_non_ai([sheet(nothing)]))
    assert not_understood_reason(_read(sheet(nothing), holes=()))


def test_the_views_of_a_bent_part_are_not_a_flat_part(sheet):
    assert "flat part" in not_understood_reason(_read(sheet(_bent_bracket), holes=()))  # drawn side by side at one scale


def test_a_hole_in_a_side_view_means_that_the_part_is_not_flat():
    top, front = _view("top", 80.0, 50.0), _view("front", 80.0, 5.0)
    bp = DrawingBlueprint(drawing_mode="multi_view", views=[top, front])
    assert not_understood_reason(bp) == ""
    front.features = [BlueprintFeature("h", "hole", (20.0, 2.5), diameter_mm=2.0)]
    assert "not flat" in not_understood_reason(bp)


def test_the_refusal_survives_saving_editing_and_the_drawing_versions(sheet, tmp_path):
    bp = _read(sheet(_cylinder), holes=())
    again = DrawingBlueprint.load(bp.save(tmp_path / "part.blueprint.json"))
    assert not_understood_reason(again) == not_understood_reason(bp) != ""
    assert not_understood_reason(recheck_blueprint_after_edit(again))
    assert all(not_understood_reason(v.blueprint) for v in generate_drawing_variants(again).variants)


# ---- Understood, but sizes are missing ----------------------------------------------------------------


@pytest.mark.parametrize("draw", [_plate, _slab])
def test_a_flat_part_with_every_size_written_can_be_built(sheet, draw):
    bp = _read(sheet(draw))
    assert len(bp.views[0].features) == 1
    assert not_understood_reason(bp) == "" and reasons_not_to_build(bp) == []


@pytest.mark.parametrize(
    "without, words",
    [
        (("overall_width",), ["overall width"]),
        (("overall_height",), ["overall height"]),
        (("part_thickness",), ["thickness"]),
        (("hole_diameter",), ["hole diameter"]),
        (tuple(SIZES), ["overall width", "overall height", "hole diameter", "thickness"]),
    ],
)
def test_every_size_that_is_not_written_is_asked_for(sheet, without, words):
    bp = _read(sheet(_plate), *without)
    assert not_understood_reason(bp) == ""
    assert [m.what for m in missing_sizes(bp)] == words
    assert all(any(word in reason for reason in reasons_not_to_build(bp)) for word in words)


def test_the_reader_without_ai_asks_for_every_size_too(sheet):
    bp = ingest_to_blueprint_non_ai([sheet(_plate)])
    assert [m.what for m in missing_sizes(bp)] == ["overall width", "overall height", "hole diameter", "thickness"]
    dims = {d.id for d in bp.views[0].dimensions}
    assert all(m.dimension_id in dims for m in missing_sizes(bp) if m.what != "thickness")  # there is a row to type it in


def test_one_written_size_is_enough_for_a_round_plate(sheet):
    bp = _read(sheet(_disc), "overall_height", "hole_diameter", holes=())
    assert bp.views[0].profile.shape == "circle"
    assert bp.views[0].profile.radius_mm == pytest.approx(40.0)
    assert reasons_not_to_build(bp) == []


def _dim(dim_id, view_id, kind, value, **kw) -> BlueprintDimension:
    return BlueprintDimension(dim_id, view_id, kind, value, Unit.MM, ["profile"], f"{value:g} mm", confidence=0.95, **kw)


def _view(role, w, h) -> BlueprintView:
    dims = [_dim(f"{role}_w", role, "width", w), _dim(f"{role}_h", role, "height", h)]
    return BlueprintView(role, role, BlueprintProfile("rectangle", w, h, rect_vertices_mm(w, h)), dimensions=dims)


def test_views_that_disagree_are_not_settled_by_a_guess():
    def sheet_of(front_width):
        bp = DrawingBlueprint(drawing_mode="multi_view", views=[_view("top", 80.0, 50.0), _view("front", front_width, 20.0)])
        return recheck_blueprint_after_edit(reconcile_multiview_dimensions(bp))

    assert missing_sizes(sheet_of(80.0)) == []
    assert [m.what for m in missing_sizes(sheet_of(95.0))] == ["overall width"]


def test_the_height_of_a_side_view_is_not_taken_as_how_deep_the_part_is():
    """Front and right side only: the part used to come out as deep as it is high."""
    bp = DrawingBlueprint(drawing_mode="multi_view", views=[_view("front", 80.0, 20.0), _view("right", 50.0, 20.0)])
    bp = reconcile_multiview_dimensions(bp)
    assert [m.what for m in missing_sizes(bp)] == ["thickness"]
    bp.part_thickness_mm, bp.thickness_provenance = 50.0, "user_edited"
    assert missing_sizes(recheck_blueprint_after_edit(bp)) == []


def test_a_hole_with_a_doubtful_size_is_asked_for():
    view = _view("single_2_5d", 80.0, 50.0)
    view.features = [BlueprintFeature("h", "hole", (20.0, 20.0), diameter_mm=9.0)]
    view.dimensions.append(BlueprintDimension("d", view.id, "diameter", 70.0, Unit.MM, ["h"], "70", check_value=True))
    bp = DrawingBlueprint(part_thickness_mm=5.0, thickness_provenance="written", views=[view])
    assert [(m.what, m.dimension_id) for m in missing_sizes(bp)] == [("hole diameter", "d")]


def test_no_thickness_is_made_up_on_the_way_to_the_part():
    res = blueprint_view_to_ingest_result(_view("single_2_5d", 80.0, 50.0))
    with pytest.raises(ValueError, match="thickness"):
        ingest_to_part_document(res)


# ---- Drawing Studio -----------------------------------------------------------------------------------


@pytest.fixture()
def studio(tmp_path):
    manager = LocalAiSettingsManager(JsonFileSettingsStore(tmp_path / "prefs.json"))
    manager.set_custom_data_dir(tmp_path / "local_ai")
    open_: list[BaseDrawingStudioDialog] = []

    def make(path, *without, holes=(PLATE_HOLE,)) -> BaseDrawingStudioDialog:
        model = _Model({k: v for k, v in SIZES.items() if k not in without}, holes)
        dlg = BaseDrawingStudioDialog(settings_manager=manager, harness=DrawingIngestHarness(vlm_client=model))
        open_.append(dlg)
        dlg.load_image_paths([path])
        assert dlg.analyze_loaded_photos() and dlg.wait_for_idle(60000)
        return dlg

    yield make
    for dlg in open_:
        dlg.reject()
        dlg.deleteLater()


def _canvas_text(dlg) -> str:
    return " ".join(i.text() for i in dlg.blueprint_view.scene().items() if hasattr(i, "text"))


def _type(dlg, dim_id: str, text: str) -> None:
    """Type into the cell as a user does: open it, write, Enter."""
    row = next(r for r in range(dlg.dim_table.rowCount()) if dlg.dim_table.item(r, 0).data(Qt.ItemDataRole.UserRole) == dim_id)
    dlg.right_tabs.setCurrentIndex(1)
    dlg.dim_table.setCurrentCell(row, 2)
    dlg.dim_table.editItem(dlg.dim_table.item(row, 2))
    editor = dlg.dim_table.focusWidget() if dlg.isActiveWindow() else None
    from PySide6.QtWidgets import QLineEdit

    editor = editor if isinstance(editor, QLineEdit) else dlg.dim_table.viewport().findChildren(QLineEdit)[-1]
    editor.selectAll()
    QTest.keyClicks(editor, text)
    QTest.keyClick(editor, Qt.Key.Key_Return)
    for _ in range(3):
        QCoreApplication.processEvents()


def test_the_studio_says_so_and_offers_no_part(studio, sheet):
    dlg = studio(sheet(_cylinder), holes=())
    assert not dlg.btn_build_3d.isEnabled() and not dlg.btn_build_edit.isEnabled()
    assert "not understood" in dlg.lbl_status.text() and "not understood" in dlg.lbl_build_reason.text()
    assert "not understood" in _canvas_text(dlg)
    # The sizes that were read are shown as text; no plate is drawn from them, and none is listed as a size of a part
    assert "80 mm" in _canvas_text(dlg) and "VIEW" not in _canvas_text(dlg)
    assert dlg.dim_table.rowCount() == 0 and not dlg.spin_thickness.isEnabled()
    assert "Holes: —" in dlg.lbl_metrics_bar.text()  # nothing is claimed about a part that is not there
    assert not dlg.build_3d_part() and not dlg.send_to_3d() and dlg.generated_document is None

    dlg.load_blueprint(_read(sheet(_plate)))
    assert dlg.btn_build_3d.isEnabled() and dlg.spin_thickness.isEnabled() and dlg.dim_table.rowCount() == 3
    assert "not understood" not in dlg.lbl_build_reason.text()


def test_the_studio_builds_only_after_every_missing_size_is_typed(studio, sheet):
    dlg = studio(sheet(_plate), *SIZES)
    asked = dlg.lbl_build_reason.text()
    assert all(word in asked for word in ("overall width", "overall height", "hole diameter", "thickness"))
    assert not dlg.build_3d_part() and dlg.generated_document is None  # not even when asked directly

    for what, text in (("overall width", "80"), ("overall height", "50"), ("hole diameter", "10")):
        dlg.right_tabs.setCurrentIndex(0)
        dlg.btn_build_3d.click()  # says what is missing and goes there
        assert not dlg.is_busy() and dlg.right_tabs.currentIndex() == 1 and what in dlg.lbl_status.text()
        (missing,) = [m for m in missing_sizes(dlg.source_blueprint) if m.what == what]
        _type(dlg, missing.dimension_id, text)
        assert what not in dlg.lbl_build_reason.text()
    assert not dlg.build_3d_part()
    dlg.spin_thickness.setValue(5.0)
    dlg.select_variant("v1_literal")
    dlg.btn_build_3d.click()
    assert dlg.wait_for_idle(60000) and dlg.generated_document is not None
    m = dlg.generated_document.last_build.metrics
    assert [m.bbox_max_mm[i] - m.bbox_min_mm[i] for i in range(3)] == pytest.approx([80.0, 50.0, 5.0], abs=0.02)
    assert m.volume_mm3 == pytest.approx((80 * 50 - np.pi * 25) * 5, rel=1e-3)


def test_typing_the_estimated_number_itself_counts_as_given(studio, sheet):
    dlg = studio(sheet(_plate), "overall_width")
    (missing,) = missing_sizes(dlg.source_blueprint)
    row = next(r for r in range(dlg.dim_table.rowCount()) if dlg.dim_table.item(r, 0).data(Qt.ItemDataRole.UserRole) == missing.dimension_id)
    _type(dlg, missing.dimension_id, dlg.dim_table.item(row, 2).text())
    assert missing_sizes(dlg.source_blueprint) == []


def test_the_versions_do_not_turn_a_guess_into_a_size(studio, sheet):
    """"Snap clean" rounds the sizes; a rounded guess is still a guess."""
    dlg = studio(sheet(_plate), "overall_width", "hole_diameter")
    for variant in dlg.variant_buttons:
        dlg.select_variant(variant)
        assert not dlg.build_3d_part()


def test_what_was_measured_from_the_drawing_is_said_next_to_the_button(studio, sheet):
    dlg = studio(sheet(_plate))
    assert dlg.btn_build_3d.isEnabled() and "hole positions" in dlg.lbl_build_reason.text()


# ---- "Import Sketch (no AI)" --------------------------------------------------------------------------


@pytest.fixture()
def importer(sheet):
    dlg = SketchImportDialog(initial_image_path=sheet(_plate))
    assert dlg.wait_for_idle(timeout_ms=20000) and dlg.ingest_result is not None
    dlg._dim_table.setRowCount(0)
    yield dlg
    dlg.close()


def _assign(dlg, axis: int, size: float) -> None:
    dlg.select_primitive(max(dlg.ingest_result.lines, key=lambda ln: abs(ln.end_mm[axis] - ln.start_mm[axis])).id)
    dlg._spin_sel_dim.setValue(size)
    dlg._assign_dimension_to_selected()


def test_the_import_window_needs_a_width_a_height_and_a_thickness(importer):
    dlg = importer

    def refused(word: str) -> bool:
        dlg._on_edit_in_sketch_mode()
        return dlg.wait_for_idle(10000) and dlg.generated_document is None and not dlg.open_in_sketch_mode and word in dlg._status_lbl.text()

    assert dlg._spin_depth.value() == 0.0
    assert refused("thickness")
    dlg._spin_depth.setValue(5.0)
    assert refused("width")
    _assign(dlg, 0, 80.0)
    assert refused("height")
    _assign(dlg, 1, 50.0)
    dlg._on_generate_3d()
    assert dlg.wait_for_idle(timeout_ms=20000) and dlg.generated_document is not None
    m = dlg.generated_document.last_build.metrics
    assert [m.bbox_max_mm[i] - m.bbox_min_mm[i] for i in range(3)] == pytest.approx([80.0, 50.0, 5.0], abs=0.15)
