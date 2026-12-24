"""The form that asks what a part is, and the drawing studio around it. The model is a double, the sheets are made up."""

from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from sketch_ingest import DrawingIngestHarness
from sketch_ingest.local_ai import JsonFileSettingsStore, LocalAiSettingsManager
from sketch_ingest.solid_parts import BENT_BRACKET, BOX, CONE, CYLINDER, FLAT_PART, OTHER, PYRAMID, SolidPart, SolidReading
from solid_sheets import draw_sheet
from test_solid_reading import BUSHING, Model, reading_of, said
from ui_desktop.app import create_application
from ui_desktop.drawing_studio_dialog import BaseDrawingStudioDialog
from ui_desktop.solid_form import BUILD, CANCEL, FLAT, SolidPartDialog


@pytest.fixture(scope="module", autouse=True)
def _app():
    yield create_application([])


@pytest.fixture()
def form():
    open_: list[SolidPartDialog] = []

    def make(reading=None, **kw) -> SolidPartDialog:
        open_.append(SolidPartDialog(reading=reading, **kw))
        return open_[-1]

    yield make
    for dlg in open_:
        dlg.deleteLater()


def choose(dlg: SolidPartDialog, kind: str) -> None:
    index = dlg.cmb_kind.findData(kind)
    assert index >= 0
    dlg.cmb_kind.setCurrentIndex(index)


@pytest.fixture()
def studio(tmp_path):
    """Opens a photo of a made-up sheet in the studio; ``answer`` is what the owner does with the form."""
    manager = LocalAiSettingsManager(JsonFileSettingsStore(tmp_path / "prefs.json"))
    manager.set_custom_data_dir(tmp_path / "local_ai")
    open_: list[BaseDrawingStudioDialog] = []

    def make(sheet, model, answer=lambda reading, part: (CANCEL, SolidPart())):
        path = tmp_path / f"{sheet}.png"
        cv2.imwrite(str(path), draw_sheet(sheet))
        asked = []

        def form_fn(reading, part):
            asked.append((reading, part))
            return answer(reading, part)

        dlg = BaseDrawingStudioDialog(
            settings_manager=manager,
            harness=DrawingIngestHarness(vlm_client=model),
            solid_form_fn=form_fn if answer is not None else None,
        )
        open_.append(dlg)
        dlg.load_image_paths([path])
        assert dlg.analyze_loaded_photos()
        dlg.wait_for_idle(60000)
        assert dlg.wait_for_idle(60000)  # the form may have started a build right after the reading
        return dlg, asked

    yield make
    for dlg in open_:
        dlg.reject()
        dlg.deleteLater()


# ---- The form -----------------------------------------------------------------------------------------


def test_the_form_says_what_it_looks_like_and_the_owner_can_disagree(form):
    dlg = form(SolidReading(OTHER, words="Hex key"))
    assert "something else" in dlg.lbl_title.text() and "Hex key" in dlg.lbl_read.text()
    assert not dlg.btn_build.isEnabled() and "cannot be built yet" in dlg.lbl_problem.text()
    choose(dlg, FLAT_PART)
    assert dlg.btn_build.isEnabled() and "Drawing Studio" in dlg.btn_build.text()
    dlg.btn_build.click()
    assert dlg.outcome == FLAT


def test_nothing_is_chosen_for_the_owner_when_nothing_was_read(form):
    dlg = form()
    assert dlg.part.kind == "" and not dlg.btn_build.isEnabled() and "Choose" in dlg.lbl_problem.text()
    dlg.btn_cancel.click()
    assert dlg.outcome == CANCEL


def test_flat_is_not_offered_again_when_the_sketch_could_not_be_read_as_flat(form):
    dlg = form(SolidReading(FLAT_PART), refused_as_flat=True)
    assert dlg.part.kind == "" and "could not be read as a flat part" in dlg.lbl_title.text()


# ---- In the studio ------------------------------------------------------------------------------------


def test_a_flat_part_goes_on_as_before_without_a_question(studio):
    from test_no_guessed_parts import SIZES

    model = Model("plate")
    labels = [{"handwriting": f"{v} mm", "value": v, "unit": "mm", "measures": k} for k, v in SIZES.items()]
    flat_answers, name = {"labels": labels, "objects": []}, model.chat_json
    model.chat_json = lambda s, p, **kw: name(s, p, **kw) if "single object" in p else flat_answers  # type: ignore[method-assign]
    dlg, asked = studio("plate", model)
    assert asked == [] and dlg.btn_build_3d.isEnabled()


def test_a_bushing_opens_the_form_and_cancel_leaves_the_studio_as_it_was(studio):
    dlg, asked = studio("bushing", Model("tube", BUSHING))
    assert len(asked) == 1 and asked[0][0].kind == "cylinder"
    assert not dlg.btn_build_3d.isEnabled() and "not understood" in dlg.lbl_build_reason.text()
    assert dlg.generated_document is None
    dlg.btn_solid.click()
    assert len(asked) == 2


def test_a_solid_that_the_ai_calls_flat_is_asked_about_too(studio):
    _, asked = studio("bushing", Model("plate"))
    assert len(asked) == 1


def test_the_real_window_opens_with_the_photo_and_what_was_filled_in_is_kept(studio):
    dlg, _ = studio("bent rod", Model("bent_rod", words="Hex key"), answer=lambda r, p: (CANCEL, SolidPart(OTHER)))
    dlg._solid_form_fn = None
    seen = []

    def look():
        window = QApplication.activeModalWidget()
        assert isinstance(window, SolidPartDialog)
        seen.append((window.part.kind, window.width()))
        window.reject()

    QTimer.singleShot(0, look)
    dlg.btn_solid.click()
    assert seen and seen[0][0] == OTHER and seen[0][1] > 900  # with the photo beside it


# ---- Boxes and cylinders ------------------------------------------------------------------------------


def type_into(dlg: SolidPartDialog, key: str, text: str) -> None:
    edit = dlg.edit(key)
    edit.setFocus()
    edit.selectAll()
    QTest.keyClicks(edit, text)


def answer(dlg: SolidPartDialog, key: str, value: str) -> None:
    combo = dlg.choice(key)
    assert combo.findData(value) > 0
    combo.setCurrentIndex(combo.findData(value))
    QCoreApplication.sendPostedEvents(None, 0)
    QCoreApplication.processEvents()


def test_build_waits_for_the_hole_question_and_for_every_size(form):
    dlg = form(reading_of(CYLINDER, *BUSHING))
    assert dlg.edit("outer_diameter").text() == "28 mm" and dlg.edit("length").text() == "20 mm"
    assert not dlg.btn_build.isEnabled() and "Hole along the middle" in dlg.lbl_problem.text()
    assert "ID 12 mm" in dlg.lbl_read.text()  # a hole size was read, although nothing asks for it yet
    answer(dlg, "hole", "blind")
    assert dlg.edit("hole_diameter").text() == "12 mm" and "ID 12 mm" not in dlg.lbl_read.text()
    assert not dlg.btn_build.isEnabled() and "Hole depth" in dlg.lbl_problem.text()
    type_into(dlg, "hole_depth", "30")
    assert not dlg.btn_build.isEnabled() and "deep" in dlg.lbl_problem.text()
    type_into(dlg, "hole_depth", "8")
    assert dlg.btn_build.isEnabled() and dlg.lbl_problem.isHidden()
    dlg.btn_build.click()
    assert dlg.outcome == BUILD and dlg.part.sizes["hole_depth"] == 8.0


def test_text_that_is_no_size_switches_build_off(form):
    dlg = form(reading_of(CYLINDER, *BUSHING))
    answer(dlg, "hole", "none")
    assert dlg.btn_build.isEnabled()
    type_into(dlg, "length", "abc")
    assert not dlg.btn_build.isEnabled() and "Length" in dlg.lbl_problem.text()


def test_changing_the_units_keeps_the_size_unless_the_page_has_no_unit(form):
    written = form(reading_of(CYLINDER, said('1 1/2"', 1.5, "length", "in"), unit="in"))
    assert written.unit == "in" and written.edit("length").text() == '1 1/2"'
    written.cmb_unit.setCurrentIndex(0)
    assert written.edit("length").text() == "38.1 mm"

    bare = form(reading_of(CYLINDER, said("35", 35, "length", "none"), unit="mm", unit_written=False))
    assert "No unit" in bare.lbl_read.text() and bare.edit("length").text() == "35 mm"
    bare.cmb_unit.setCurrentIndex(1)
    assert bare.edit("length").text() == '35"' and bare.part.sizes["length"] == pytest.approx(889.0)
    bare.cmb_unit.setCurrentIndex(0)
    type_into(bare, "length", "40")  # typed by the owner, so it is a real size from now on
    bare.cmb_unit.setCurrentIndex(1)
    assert bare.part.sizes["length"] == pytest.approx(40.0)


def test_another_shape_keeps_what_fits_and_asks_for_the_rest(form):
    dlg = form(reading_of(CYLINDER, *BUSHING))
    choose(dlg, BOX)
    assert set(dlg.part.sizes) == {"width", "depth", "height"} and not any(dlg.part.sizes.values())
    assert "20 mm" in dlg.lbl_read.text()  # to type from
    choose(dlg, CYLINDER)
    assert dlg.part.sizes["length"] == 20.0


def test_the_hole_of_a_box_can_be_put_in_the_middle(form):
    dlg = form()
    choose(dlg, BOX)
    for key, text in (("width", "60"), ("depth", "45"), ("height", "25")):
        type_into(dlg, key, text)
    answer(dlg, "hole", "through")
    assert dlg.edit("width").text() == "60 mm" or dlg.part.sizes["width"] == 60.0  # typed before the question
    type_into(dlg, "hole_diameter", "12")
    assert not dlg.btn_build.isEnabled()  # where the hole is was not said
    next(b for b in dlg.findChildren(QPushButton) if "Middle" in b.text() and b.isEnabled()).click()
    assert (dlg.part.sizes["hole_from_left"], dlg.part.sizes["hole_from_front"]) == (30.0, 22.5)
    assert dlg.btn_build.isEnabled()


def test_enter_in_a_size_box_does_not_build(form):
    dlg = form(reading_of(CYLINDER, *BUSHING))
    answer(dlg, "hole", "none")
    QTest.keyClick(dlg.edit("length"), Qt.Key.Key_Return)
    assert dlg.outcome == CANCEL


def test_from_the_photo_of_a_bushing_to_the_part_in_the_main_window(studio):
    from ui_desktop import main_window as mw

    def owner(reading, part):
        dlg = SolidPartDialog(reading=reading, part=part)
        answer(dlg, "hole", "through")
        dlg.btn_build.click()
        return dlg.outcome, dlg.part

    dlg, _ = studio("bushing", Model("tube", BUSHING), answer=owner)
    assert dlg.wait_for_idle(60000) and dlg.generated_document is not None, dlg.lbl_status.text()
    win = mw.CadMainWindow(init_vtk=False)
    win.accept_imported_document(dlg.generated_document)
    m = win.document.last_build.metrics
    assert [m.bbox_max_mm[i] - m.bbox_min_mm[i] for i in range(3)] == pytest.approx([28, 28, 20], abs=1e-3)
    assert m.volume_mm3 == pytest.approx(np.pi / 4 * (28**2 - 12**2) * 20, rel=1e-6)
    win.close()


def test_opening_the_form_again_shows_what_was_filled_in(form):
    part = SolidPart(CYLINDER, {"outer_diameter": 28.0, "length": 21.0, "hole_diameter": 12.0}, {"hole": "through"})
    dlg = form(reading_of(CYLINDER, *BUSHING), part=part)
    assert dlg.part.sizes == part.sizes and dlg.part.choices == part.choices and dlg.btn_build.isEnabled()


# ---- Bent bracket -------------------------------------------------------------------------------------

BRACKET = [
    said("45 mm", 45, "standing_leg"),
    said("50 mm", 50, "lying_leg"),
    said("2x dia 8", 8, "hole_diameter"),
]


def test_a_bracket_asks_for_what_the_views_leave_out(form):
    dlg = form(reading_of(BENT_BRACKET, *BRACKET))
    for word in ("Strip width", "Material thickness", "Inside bend radius", "Holes in the lying leg", "Holes in the standing leg"):
        assert word in dlg.lbl_problem.text()
    for key, text in (("strip_width", "30"), ("thickness", "3"), ("bend_radius", "0")):
        type_into(dlg, key, text)
    answer(dlg, "lying_holes", "0")
    assert not dlg.btn_build.isEnabled() and "'2x dia 8'" in dlg.lbl_read.text()
    answer(dlg, "standing_holes", "2")
    assert dlg.edit("standing_hole_diameter").text() == "8 mm" and dlg.part.sizes["thickness"] == 3.0
    type_into(dlg, "standing_1_from_corner", "15")
    type_into(dlg, "standing_2_from_corner", "35")
    assert not dlg.btn_build.isEnabled()
    next(b for b in dlg.findChildren(QPushButton) if "Middle of the Strip" in b.text()).click()
    assert dlg.part.sizes["standing_1_from_side"] == dlg.part.sizes["standing_2_from_side"] == 15.0
    assert dlg.btn_build.isEnabled(), dlg.lbl_problem.text()


def test_the_photo_of_a_bracket_becomes_the_part(studio):
    def owner(reading, part):
        dlg = SolidPartDialog(reading=reading, part=part)
        answer(dlg, "lying_holes", "0")
        answer(dlg, "standing_holes", "0")
        for key, text in (("strip_width", "30"), ("thickness", "3"), ("bend_radius", "2")):
            type_into(dlg, key, text)
        dlg.btn_build.click()
        return dlg.outcome, dlg.part

    dlg, _ = studio("bent bracket", Model("bent_strip", BRACKET), answer=owner)
    assert dlg.generated_document is not None, dlg.lbl_status.text()
    m = dlg.generated_document.last_build.metrics
    assert [m.bbox_max_mm[i] - m.bbox_min_mm[i] for i in range(3)] == pytest.approx([50, 30, 45], abs=1e-3)


# ---- Cone and pyramid ---------------------------------------------------------------------------------


def _press(dlg, text) -> None:
    next(b for b in dlg.findChildren(QPushButton) if text in b.text() and not b.isHidden()).click()


def test_a_slanted_size_is_not_built_before_its_line_is_chosen(form):
    dlg = form(reading_of(PYRAMID, said("30 mm", 30, "base_side"), said("30 mm", 30, "corner_edge")))
    assert dlg.edit("base_depth").text() == "" and dlg.choice("slope").currentData() == ""
    _press(dlg, "The Base Is Square")
    assert dlg.part.sizes["base_depth"] == 30.0
    assert not dlg.btn_build.isEnabled() and "Which line has the size" in dlg.lbl_problem.text()
    assert "not known yet" in dlg.lbl_height.text()
    answer(dlg, "slope", "corner_edge")
    assert dlg.lbl_height.text().startswith("Height: 21.2 mm") and dlg.btn_build.isEnabled(), dlg.lbl_problem.text()
    for line, mm, height in (("face_front", "30", "26 mm"), ("face_side", "30", "26 mm"), ("height", "30", "30 mm")):
        answer(dlg, "slope", line)
        type_into(dlg, line, mm)
        assert dlg.lbl_height.text().startswith(f"Height: {height}"), line


def test_a_slant_that_is_too_short_cannot_be_built(form):
    dlg = form(reading_of(CONE, said("50 mm", 50, "base_diameter"), said("20 mm", 20, "slant")))
    answer(dlg, "slope", "slant")
    assert not dlg.btn_build.isEnabled() and "must be more than 25 mm" in dlg.lbl_problem.text()
    type_into(dlg, "slant", "65")
    assert dlg.lbl_height.text().startswith("Height: 60 mm") and dlg.btn_build.isEnabled()


def test_the_height_is_only_shown_for_parts_with_a_tip(form):
    dlg = form(reading_of(CYLINDER, *BUSHING))
    assert dlg.lbl_height.isHidden()
    choose(dlg, PYRAMID)
    assert not dlg.lbl_height.isHidden()


def test_the_photo_of_a_pyramid_becomes_the_part(studio):
    def owner(reading, part):
        dlg = SolidPartDialog(reading=reading, part=part)
        _press(dlg, "The Base Is Square")
        answer(dlg, "slope", "corner_edge")
        dlg.btn_build.click()
        return dlg.outcome, dlg.part

    sizes = [said("40 mm", 40, "base_side"), said("35 mm", 35, "corner_edge")]
    dlg, _ = studio("pyramid", Model("pyramid", sizes), answer=owner)
    assert dlg.generated_document is not None, dlg.lbl_status.text()
    m = dlg.generated_document.last_build.metrics
    height = (35**2 - 20**2 - 20**2) ** 0.5
    assert [m.bbox_max_mm[i] - m.bbox_min_mm[i] for i in range(3)] == pytest.approx([40, 40, height], abs=1e-3)


def test_the_photo_of_a_bushing_with_a_rim_becomes_the_part(studio):
    lengths = []

    def owner(reading, part):
        dlg = SolidPartDialog(reading=reading, part=part)
        assert not dlg.btn_build.isEnabled() and "Whole length: not known yet" in dlg.lbl_height.text()
        answer(dlg, "rim_shape", "round")
        answer(dlg, "hole", "through")
        assert not dlg.btn_build.isEnabled() and "The length is measured" in dlg.lbl_problem.text()
        for measured in ("with_rim", "without_rim"):
            answer(dlg, "length_is", measured)
            lengths.append(dlg.lbl_height.text())
        dlg.btn_build.click()
        return dlg.outcome, dlg.part

    sizes = [
        said("52 mm", 52, "rim_diameter"), said("7 mm", 7, "rim_thickness"), said("31 mm", 31, "outer_diameter"),
        said("38 mm", 38, "length"), said("hole 17 mm", 17, "hole_diameter"),
    ]
    dlg, _ = studio("bushing with rim", Model("rimmed_tube", sizes), answer=owner)
    assert "38 mm" in lengths[0] and "45 mm" in lengths[1]
    assert dlg.generated_document is not None, dlg.lbl_status.text()
    m = dlg.generated_document.last_build.metrics
    assert [m.bbox_max_mm[i] - m.bbox_min_mm[i] for i in range(3)] == pytest.approx([52, 52, 45], abs=1e-3)
    assert m.volume_mm3 == pytest.approx(np.pi / 4 * (52**2 * 7 + 31**2 * 38 - 17**2 * 45), rel=1e-6)


# ---- From the owner's click test of the bracket --------------------------------------------------------------

BRACKET_READ = [
    said('11"', 11, "standing_leg", "in"), said('14"', 14, "lying_leg", "in"), said('9 3/4"', 9.75, "hole_diameter", "in"),
    said('11"', 11, "hole_position", "in"),
]


def texts_of(dlg) -> list[str]:
    from PySide6.QtWidgets import QLabel

    return [w.text() for w in dlg._body.findChildren(QLabel) if w.isVisibleTo(dlg._body)]


def rows_of(dlg) -> list[object]:
    """The boxes, questions and buttons of the form from top to bottom."""
    out = []
    for row in range(dlg._form.rowCount()):
        for role in (dlg._form.ItemRole.SpanningRole, dlg._form.ItemRole.FieldRole):
            item = dlg._form.itemAt(row, role)
            if item is not None and item.widget() is not None:
                out.append(item.widget())
                break
    return out


def test_a_hole_that_cannot_fit_the_legs_is_left_empty_with_the_reason(form):
    dlg = form(reading_of(BENT_BRACKET, *BRACKET_READ, unit="in"))
    answer(dlg, "lying_holes", "1")
    answer(dlg, "standing_holes", "1")
    for leg in ("lying", "standing"):
        assert dlg.edit(f"{leg}_hole_diameter").text() == ""
    notes = [t for t in texts_of(dlg) if "Not used" in t]
    assert len(notes) == 2 and all("9 3/4" in t and "cannot fit" in t and "3/4" in t for t in notes)
    assert "hole diameter" in dlg.lbl_problem.text() and not dlg.btn_build.isEnabled()


def test_the_hole_section_starts_with_what_is_missing_and_the_button(form):
    dlg = form(reading_of(BENT_BRACKET, *BRACKET_READ, unit="in"))
    answer(dlg, "lying_holes", "2")
    rows = rows_of(dlg)
    button = next(w for w in rows if isinstance(w, QPushButton) and "Middle of the Strip" in w.text())
    note = rows.index(dlg.lbl_places)
    first_box = min(i for i, w in enumerate(rows) if dlg.edit("lying_hole_diameter") in w.findChildren(type(dlg.edit("lying_leg"))))
    assert note < rows.index(button) < first_box
    assert "does not say where the holes go" in dlg.lbl_places.text()
    assert texts_of(dlg).count("Not on the sketch") == 4


def test_a_place_that_is_on_the_sketch_is_named(form):
    sizes = [*BRACKET_READ, said('2 1/8"', 2.125, "hole_position", "in")]
    dlg = form(reading_of(BENT_BRACKET, *sizes, unit="in"))
    answer(dlg, "lying_holes", "1")
    assert "2 1/8" in dlg.lbl_places.text() and "'11\"'" not in dlg.lbl_places.text()


def test_each_hole_can_be_measured_from_the_corner_or_from_the_end(form):
    dlg = form()
    choose(dlg, BENT_BRACKET)
    for key, text in {"lying_leg": "50", "standing_leg": "45", "strip_width": "30", "thickness": "3", "bend_radius": "0"}.items():
        type_into(dlg, key, text)
    answer(dlg, "standing_holes", "0")
    answer(dlg, "lying_holes", "2")
    assert dlg.choice("lying_1_measured").currentData() == "corner"
    type_into(dlg, "lying_hole_diameter", "6")
    type_into(dlg, "lying_1_from_corner", "12")
    dlg.choice("lying_2_measured").setCurrentIndex(dlg.choice("lying_2_measured").findData("end"))
    QCoreApplication.sendPostedEvents(None, 0)
    type_into(dlg, "lying_2_from_end", "2")
    _press(dlg, "Put All Holes in the Middle of the Strip")
    assert dlg.edit("lying_1_from_corner").mm == 12 and "over the end" in dlg.lbl_problem.text()
    type_into(dlg, "lying_2_from_end", "8")
    assert dlg.btn_build.isEnabled(), dlg.lbl_problem.text()
    from sketch_ingest.solid_builder import build_solid_part

    doc = build_solid_part(dlg.part)
    assert [f.name for f in doc.features if f.id.startswith("hole")] == ["Holes, Lying Leg", "Holes, Lying Leg, from the End"]


def test_the_warning_is_on_the_row_in_the_inspector_and_in_the_status_line():
    from PySide6.QtWidgets import QLabel

    from test_solid_builder import bracket
    from sketch_ingest.solid_builder import build_solid_part
    from ui_desktop import main_window as mw

    win = mw.CadMainWindow(init_vtk=False)
    win.accept_imported_document(build_solid_part(bracket(0.0, [(40.0, 15.0)])))
    win.document.update_sketch_dimension("sk_base", "lying_leg", 42.0)
    win.rebuild_document()
    row = win.feature_tree.item_for_feature("hole_lying")
    assert row.text(1) == "Warning" and "just under 38 mm" in row.toolTip(1)
    assert "Holes, Lying Leg" in win._status_label.text()
    for fid in ("hole_lying", "sk_base"):  # on its own row, and on the row that was changed
        win.inspector.set_feature(win.document, win.document.get_feature(fid))
        shown = [w.text() for w in win.inspector._form_widget.findChildren(QLabel) if not w.isHidden()]
        assert any("just under 38 mm" in t for t in shown), shown
    win.close()


def test_editing_the_sketch_of_an_end_hole_keeps_it_on_the_end():
    from test_solid_builder import bracket
    from sketch_ingest.solid_builder import build_solid_part
    from ui_desktop import main_window as mw

    part = bracket(0.0, [(10.0, 15.0)])
    part.sizes["lying_1_from_end"] = part.sizes.pop("lying_1_from_corner")
    part.choices["lying_1_measured"] = "end"
    win = mw.CadMainWindow(init_vtk=False)
    win.accept_imported_document(build_solid_part(part))
    win.edit_sketch("sk_lying_end_holes")
    win.set_sketch_dimension_value("dim_lying_1_from_end", 12.0)
    win.finish_sketch()
    assert win.document.get_feature("sk_lying_end_holes").origin_ref is not None
    win.document.update_sketch_dimension("sk_base", "lying_leg", 70.0)
    win.rebuild_document()
    assert win.document.get_feature("sk_lying_end_holes").plane.origin_mm[0] == pytest.approx(70.0)
    assert win.undo()
    assert win.document.get_feature("sk_lying_end_holes").sketch.get_dimension_value("lying_1_from_end").mm == 10.0
    assert win.document.get_feature("sk_lying_end_holes").origin_ref is not None
    win.close()
