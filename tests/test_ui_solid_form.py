"""The form that asks what a part is, and the drawing studio around it. The model is a double, the sheets are made up."""

from __future__ import annotations

import os

import cv2
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from sketch_ingest import DrawingIngestHarness
from sketch_ingest.local_ai import JsonFileSettingsStore, LocalAiSettingsManager
from sketch_ingest.solid_parts import FLAT_PART, OTHER, SolidPart, SolidReading
from solid_sheets import draw_sheet
from test_solid_reading import BUSHING, Model
from ui_desktop.app import create_application
from ui_desktop.drawing_studio_dialog import BaseDrawingStudioDialog
from ui_desktop.solid_form import CANCEL, FLAT, SolidPartDialog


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
        assert dlg.analyze_loaded_photos() and dlg.wait_for_idle(60000)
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
