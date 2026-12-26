"""Found in the review of everything since ``main``: ways a drawing still gave a part of the wrong size.

All drawings are made up.
"""

from __future__ import annotations

import math
import os

import cv2
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication

from cad_core.modeling.document import PartDocument
from cad_core.modeling.features import ExtrudeFeature, OperationType, SketchFeature
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.solver import Sketch
from cad_core.units import Length, Unit
from sketch_ingest import (
    BlueprintDimension,
    BlueprintFeature,
    BlueprintProfile,
    BlueprintView,
    DrawingBlueprint,
    DrawingIngestHarness,
    ingest_to_blueprint_non_ai,
    missing_sizes,
    recheck_blueprint_after_edit,
    reconcile_multiview_dimensions,
    rect_vertices_mm,
)
from sketch_ingest.blueprint import set_view_overall_size
from sketch_ingest.sketch_reader import parse_labels
from sketch_ingest.solid_parts import CYLINDER, SolidPart
from tests.test_no_guessed_parts import PENCIL, PLATE_HOLE, _paper, _plate
from ui_desktop.app import create_application
from ui_desktop.drawing_studio_dialog import BaseDrawingStudioDialog, _parse_length_mm
from ui_desktop.solid_form import CANCEL


@pytest.fixture(scope="module", autouse=True)
def _app():
    yield create_application([])


def _dim(dim_id, view_id, kind, value, targets=("profile",), **kw) -> BlueprintDimension:
    return BlueprintDimension(dim_id, view_id, kind, value, Unit.MM, list(targets), f"{value:g} mm", **{"confidence": 0.95, **kw})


def _drawing(shape="rectangle", w=80.0, h=50.0, holes=(), **profile) -> DrawingBlueprint:
    view = BlueprintView(
        id="v1", role="single_2_5d", profile=BlueprintProfile(shape, w, h, rect_vertices_mm(w, h), **profile),
        features=[BlueprintFeature(f"h{i}", "hole", (x, y), diameter_mm=d) for i, (x, y, d) in enumerate(holes)],
        dimensions=[_dim("w", "v1", "width", w), _dim("h", "v1", "height", h)]
        + [_dim(f"d{i}", "v1", "diameter", d, (f"h{i}",)) for i, (_x, _y, d) in enumerate(holes)],
    )
    return DrawingBlueprint(name="Part", part_thickness_mm=5.0, thickness_provenance="written", views=[view])


@pytest.fixture()
def studio(tmp_path):
    from sketch_ingest.local_ai import JsonFileSettingsStore, LocalAiSettingsManager

    manager = LocalAiSettingsManager(JsonFileSettingsStore(tmp_path / "prefs.json"))
    manager.set_custom_data_dir(tmp_path / "local_ai")
    open_: list[BaseDrawingStudioDialog] = []

    def make(blueprint=None, **kw) -> BaseDrawingStudioDialog:
        dlg = BaseDrawingStudioDialog(settings_manager=manager, initial_blueprint=blueprint, setup_prompt_fn=lambda _r: "cancel", **kw)
        open_.append(dlg)
        return dlg

    yield make
    for dlg in open_:
        dlg.reject()
        dlg.deleteLater()


def _volume(dlg) -> float:
    assert dlg.build_3d_part() and dlg.wait_for_idle(60000)
    return dlg.generated_document.last_build.metrics.volume_mm3


# ---- A round plate has the diameter that was typed ----------------------------------------------------


def test_a_round_plate_gets_the_diameter_that_was_typed(studio):
    sheet = _drawing("circle", 60.0, 60.0, holes=((30.0, 30.0, 10.0),), center_mm=(30.0, 30.0), radius_mm=30.0)
    set_view_overall_size(sheet.views[0], "x", 80.0)
    profile = sheet.views[0].profile
    assert (profile.width_mm, profile.height_mm, profile.radius_mm) == pytest.approx((80.0, 80.0, 40.0))
    assert profile.center_mm == sheet.views[0].features[0].center_mm == pytest.approx((40.0, 40.0))
    assert missing_sizes(sheet) == []  # a circle has one size: the height follows
    dlg = studio(sheet)
    dlg.select_variant("v1_literal")
    assert _volume(dlg) == pytest.approx(math.pi * (40.0**2 - 5.0**2) * 5.0, rel=1e-4)


# ---- Units and what is no size ------------------------------------------------------------------------


def _label(text, value, unit, measures) -> dict:
    return {"handwriting": text, "value": value, "unit": unit, "measures": measures}


class _Model:
    def __init__(self, labels, **solid) -> None:
        self.labels, self.solid = labels, {"words": "", "kind": "plate", "unit": "none", **solid}

    def chat_json(self, _system, prompt, **_kw):
        return dict(self.solid) if "What single object" in prompt else {"labels": self.labels, "objects": [{**PLATE_HOLE, "size": ""}]}


@pytest.fixture(scope="module")
def plate_photo(tmp_path_factory):
    img = _paper()
    _plate(img)
    path = tmp_path_factory.mktemp("plate") / "plate.png"
    cv2.imwrite(str(path), img)
    return path


BARE = [("8", 8, "overall_width"), ("5", 5, "overall_height"), ("1/4", 0.25, "part_thickness"), ("1", 1, "hole_diameter")]


@pytest.mark.parametrize(
    ("unit", "page", "mm"),
    [
        ("none", {"words": "all in inches", "unit": "in"}, 25.4),
        ("none", {"words": "", "unit": "in"}, 25.4),
        ("in", {}, 25.4),
        ("none", {"words": "all in cm", "unit": "cm"}, 10.0),
        ("none", {"words": "all in mm", "unit": "in"}, 1.0),
        ("none", {}, 1.0),
    ],
)
def test_bare_numbers_are_in_the_unit_of_the_page(plate_photo, unit, page, mm):
    labels = [_label(text, value, unit, what) for text, value, what in BARE]
    sheet = DrawingIngestHarness(vlm_client=_Model(labels, **page)).ingest(plate_photo)
    view = sheet.views[0]
    sizes = (view.profile.width_mm, view.profile.height_mm, sheet.part_thickness_mm, view.features[0].diameter_mm)
    assert sizes == pytest.approx((8 * mm, 5 * mm, 0.25 * mm, 1 * mm))
    if not page.get("words") and mm != 1.0:  # nobody wrote the unit down
        assert any("unit" in w for w in sheet.warnings) or all(d.needs_review for d in view.dimensions)


@pytest.mark.parametrize("text", ["2 ft", "5'", "45°", "3 m"])
def test_feet_and_angles_on_a_sheet_are_not_taken_for_millimeters(text):
    assert parse_labels([_label(text, 2, "none", "overall_width")], Unit.MM) == []


@pytest.mark.parametrize("text", ["2 ft", "5'", "1,250", "20 30", "5-6", "-4", "", "nan", "inf"])
def test_what_is_not_one_size_is_not_taken_when_typed(text):
    assert _parse_length_mm(text, Unit.MM) is None


@pytest.mark.parametrize(
    ("text", "unit", "mm"),
    [("20", Unit.MM, 20.0), ("20", Unit.INCH, 508.0), ("41 3/8", Unit.INCH, 1050.925), ('3/4"', Unit.MM, 19.05), ("19 mm", Unit.INCH, 19.0), ("2,5", Unit.MM, 2.5)],
)
def test_one_size_is_still_read_when_typed(text, unit, mm):
    assert _parse_length_mm(text, unit) == pytest.approx(mm)


def test_a_hole_written_with_its_radius_is_twice_as_wide():
    label = parse_labels([_label("R5", 5, "none", "hole_diameter")], Unit.MM)[0]
    assert label.mm == pytest.approx(10.0) and label.confidence < 0.8  # so it is shown for review


# ---- Never a guess ------------------------------------------------------------------------------------


def test_a_leftover_number_is_not_the_thickness_of_a_plate(tmp_path):
    img = _paper()
    _plate(img)
    for text, at in (("80 mm", (720, 930)), ("50 mm", (1240, 620)), ("10 mm DIA", (560, 520)), ("20 mm", (100, 600))):
        cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, 1.4 if at[0] < 600 else 1.6, PENCIL, 4, cv2.LINE_AA)
    cv2.imwrite(str(tmp_path / "p.png"), img)
    sheet = ingest_to_blueprint_non_ai([tmp_path / "p.png"])
    assert "thickness" in [m.what for m in missing_sizes(sheet)]


@pytest.mark.parametrize("variant", ["v1_literal", "v3_print_practical", "v4_polished"])
def test_saving_and_loading_does_not_turn_a_guess_into_a_size(studio, tmp_path, variant):
    sheet = _drawing(holes=((20.0, 25.0, 5.0),))
    sheet.views[0].dimensions[2].provenance, sheet.views[0].dimensions[2].needs_review = "inferred", True
    dlg = studio(sheet)
    dlg.select_variant(variant)
    loaded = DrawingBlueprint.load(dlg.save_blueprint_to(tmp_path / "a.blueprint.json"))
    assert [m.what for m in missing_sizes(loaded)] == ["hole diameter"]


def test_a_corrected_height_in_the_front_view_is_the_new_thickness():
    def view(role, w, h, dims) -> BlueprintView:
        return BlueprintView(id=role, role=role, profile=BlueprintProfile("rectangle", w, h, rect_vertices_mm(w, h)), dimensions=dims)

    sheet = reconcile_multiview_dimensions(DrawingBlueprint(name="B", drawing_mode="multi_view", views=[
        view("top", 80.0, 50.0, [_dim("tw", "top", "width", 80.0), _dim("td", "top", "height", 50.0)]),
        view("front", 80.0, 10.0, [_dim("fh", "front", "height", 10.0)]),
    ]))
    assert sheet.part_thickness_mm == pytest.approx(10.0)
    height = sheet.views[1].dimensions[0]
    height.value, height.provenance = 12.0, "user_edited"
    set_view_overall_size(sheet.views[1], "y", 12.0)
    assert recheck_blueprint_after_edit(sheet, ["fh"]).part_thickness_mm == pytest.approx(12.0)


# ---- Outlines that cross ------------------------------------------------------------------------------


def _extruded(circles):
    s = Sketch(id="s", name="Plate")
    s.add_point(0, 0, fixed=True, point_id="origin")
    s.add_rectangle(0, 0, 80, 50, width_name="w", height_name="h")
    for x, y, r in circles:
        s.add_circle(s.add_point(x, y), r)
    doc = PartDocument(name="x")
    doc.add_feature(SketchFeature(id="s", name="Plate", plane=SketchPlane.XY(), sketch=s))
    doc.add_feature(ExtrudeFeature(id="e", name="e", sketch_id="s", distance=Length.from_mm(20), operation=OperationType.NEW_BODY))
    return doc.rebuild()


@pytest.mark.parametrize("circles", [[(20, 25, 5), (29, 25, 5)], [(20, 25, 12.5), (40, 25, 12.5)], [(4, 25, 5)], [(78, 25, 5)], [(3, 3, 5)]])
def test_outlines_that_cross_are_refused_instead_of_built_wrong(circles):
    status = _extruded(circles).feature_statuses[-1]
    assert not status.success and "cross" in status.message


@pytest.mark.parametrize("circles", [[(20, 25, 5), (30.5, 25, 5)], [(20, 25, 10), (20, 25, 5)], [(20, 25, 10), (24, 25, 5)], [(5.01, 25, 5)]])
def test_outlines_beside_or_inside_each_other_are_still_built(circles):
    build = _extruded(circles)
    assert build.feature_statuses[-1].success
    nested = len(circles) == 2 and circles[0][2] == 10  # the inner circle is an island in the hole
    area = 4000 - sum(math.pi * r * r for _x, _y, r in circles) + (2 * math.pi * 25 if nested else 0)
    assert build.metrics.volume_mm3 == pytest.approx(area * 20, rel=1e-6)


def test_the_studio_says_that_holes_overlap_and_builds_nothing(studio):
    dlg = studio(_drawing(holes=((20.0, 25.0, 25.0), (40.0, 25.0, 25.0))))
    dlg.select_variant("v1_literal")
    assert not (dlg.build_3d_part() and dlg.wait_for_idle(60000) and dlg.generated_document is not None)
    assert "overlap" in dlg.lbl_build_reason.text().lower()


# ---- Nothing from another photo, nothing after closing -------------------------------------------------


def test_the_shape_form_of_a_second_photo_starts_empty(studio, tmp_path):
    seen = []

    def form(_reading, part):
        seen.append(part)
        return CANCEL, SolidPart(CYLINDER, {"outer_diameter": 28.0, "length": 20.0}, {"hole": "none"})

    paths = []
    for name in "ab":
        cv2.imwrite(str(tmp_path / f"{name}.png"), _paper())
        paths.append(tmp_path / f"{name}.png")
    dlg = studio(solid_form_fn=form)
    dlg.load_image_paths(paths)
    for row in (0, 1, 0):
        dlg.photo_list.setCurrentRow(row)
        dlg.open_solid_form()
    assert seen[0] is None and seen[1] is None and seen[2] is not None


def test_a_part_that_is_ready_as_the_window_closes_does_not_arrive(studio):
    dlg = studio(_drawing())
    dlg.select_variant("v1_literal")
    assert dlg.build_3d_part()
    dlg._worker.wait(20000)  # finished, but its signal is still waiting in the queue
    dlg.reject()
    for _ in range(5):
        QCoreApplication.processEvents()
    assert dlg.result() == 0 and dlg.generated_document is None
