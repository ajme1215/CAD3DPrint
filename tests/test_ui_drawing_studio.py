"""Base Drawing Studio (Phase D): SVG renderer, Local AI settings dialog, studio dialog, main window wiring.

Offscreen Qt, no network and no real model: downloads, the server and the model replies are faked.
"""

from __future__ import annotations

import ast
import os
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication

from cad_core.units import Unit
from sketch_ingest import (
    BlueprintConflict,
    BlueprintDimension,
    BlueprintFeature,
    BlueprintProfile,
    BlueprintView,
    DrawingBlueprint,
    DrawingIngestHarness,
    IngestCancelledError,
    LocalAiSetupRequiredError,
    export_blueprint_svg,
    format_blueprint_summary_rows,
    generate_drawing_variants,
    recheck_blueprint_after_edit,
    reconcile_multiview_dimensions,
    rect_vertices_mm,
    render_blueprint_sheet_svg,
    render_view_svg,
)
from sketch_ingest.blueprint import SHORT_EDGE, BlueprintSection, mitered_board_vertices_mm
from sketch_ingest.local_ai import (
    DownloadCancelledError,
    DownloadProgress,
    HardwareProfile,
    JsonFileSettingsStore,
    LocalAiSettingsManager,
)
from ui_desktop import worker_utils
from ui_desktop.app import create_application
from ui_desktop.drawing_studio_dialog import BaseDrawingStudioDialog
from ui_desktop.local_ai_settings_dialog import LocalAiSettingsDialog

ROOT = Path(__file__).resolve().parent.parent
PHOTO = ROOT / "tests" / "fixtures" / "sample_hand_sketch.jpg"
RTX_4060 = HardwareProfile("win32", 16, 32768, "NVIDIA GeForce RTX 4060", 8188, "nvidia", True)


@pytest.fixture(scope="module", autouse=True)
def _app():
    yield create_application([])


@pytest.fixture()
def manager(tmp_path) -> LocalAiSettingsManager:
    mgr = LocalAiSettingsManager(JsonFileSettingsStore(tmp_path / "prefs.json"))
    mgr.set_custom_data_dir(tmp_path / "local_ai")
    return mgr


def _dim(dim_id, view_id, kind, value, targets=("profile",), **kw) -> BlueprintDimension:
    return BlueprintDimension(dim_id, view_id, kind, value, Unit.MM, list(targets), f"{value:g} mm", **kw)


def _plate() -> DrawingBlueprint:
    centers = {"h1": (10.0, 10.0), "h2": (70.0, 10.0), "h3": (10.0, 40.0), "h4": (70.0, 40.0)}
    view = BlueprintView(
        id="v1",
        role="single_2_5d",
        profile=BlueprintProfile("rectangle", 80.0, 50.0, rect_vertices_mm(80.0, 50.0)),
        features=[BlueprintFeature(fid, "hole", c, diameter_mm=10.0) for fid, c in centers.items()],
        dimensions=[
            _dim("w", "v1", "width", 80.0, confidence=0.95),
            _dim("h", "v1", "height", 50.0, confidence=0.95),
            *[_dim(f"d_{fid}", "v1", "diameter", 10.0, (fid,), confidence=0.95) for fid in centers],
        ],
    )
    return DrawingBlueprint(
        name="Plate", part_thickness_mm=20.0, thickness_provenance="written", views=[view]
    )


def _three_views(front_width: float = 80.0) -> DrawingBlueprint:
    """Top 80 x 50, Front ``front_width`` x 20, Right without dimensions; reconciled like an ingest."""

    def view(role, w, h, dims):
        return BlueprintView(
            id=role, role=role, profile=BlueprintProfile("rectangle", w, h, rect_vertices_mm(w, h)), dimensions=dims
        )

    return reconcile_multiview_dimensions(
        DrawingBlueprint(
            name="Block",
            drawing_mode="multi_view",
            views=[
                view("top", 80.0, 50.0, [
                    _dim("tw", "top", "width", 80.0, confidence=0.95),
                    _dim("td", "top", "height", 50.0, confidence=0.95),
                ]),
                view("front", front_width, 20.0, [
                    _dim("fw", "front", "width", front_width, confidence=0.95),
                    _dim("fh", "front", "height", 20.0, confidence=0.95),
                ]),
                view("right", 25.0, 15.0, []),
            ],
        )
    )


def _codes(bp: DrawingBlueprint) -> list[str]:
    return [c.code for c in bp.conflicts]


def _dims(bp: DrawingBlueprint) -> dict[str, BlueprintDimension]:
    return {d.id: d for v in bp.views for d in v.dimensions}


def _studio(manager, **kw) -> BaseDrawingStudioDialog:
    kw.setdefault("setup_prompt_fn", lambda _reason: "cancel")
    return BaseDrawingStudioDialog(settings_manager=manager, **kw)


def _edit_dimension(dlg: BaseDrawingStudioDialog, dim_id: str, text: str) -> None:
    from PySide6.QtCore import Qt

    for row in range(dlg.dim_table.rowCount()):
        if dlg.dim_table.item(row, 0).data(Qt.ItemDataRole.UserRole) == dim_id:
            dlg.dim_table.item(row, 2).setText(text)
            QCoreApplication.processEvents()
            return
    raise AssertionError(f"no row for {dim_id}")


def _pump(predicate, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while not predicate() and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.005)
    return bool(predicate())


# ---- Conflicts after an edit (GUI-free) ---------------------------------------------------------------


def test_recheck_keeps_an_unresolved_cross_view_mismatch():
    bp = _three_views(front_width=95.0)
    assert _codes(bp).count("cross_view_mismatch") == 1

    bp.part_thickness_mm = 25.0
    bp.thickness_provenance = "user_edited"
    out = recheck_blueprint_after_edit(bp)
    assert _codes(out).count("cross_view_mismatch") == 1
    # Neither written value was replaced by the other one
    assert _dims(out)["tw"].value == 80.0 and _dims(out)["fw"].value == 95.0
    assert _dims(out)["tw"].check_value and _dims(out)["fw"].check_value
    # And again: the check does not wear off after several edits
    assert _codes(recheck_blueprint_after_edit(out)).count("cross_view_mismatch") == 1


def test_recheck_clears_a_repaired_mismatch_and_its_flags():
    bp = _three_views(front_width=95.0)
    _dims(bp)["fw"].value = 80.0
    _dims(bp)["fw"].provenance = "user_edited"
    out = recheck_blueprint_after_edit(bp, ["fw"])
    assert "cross_view_mismatch" not in _codes(out)
    assert not any(d.check_value or d.needs_review for d in _dims(out).values())


def test_recheck_keeps_the_proportion_warning_until_one_of_its_values_is_edited():
    bp = _plate()
    bp.conflicts = [BlueprintConflict("aspect_ratio_mismatch", "warning", "odd shape", ["v1"], ["w", "h"])]
    for did in ("w", "h"):
        _dims(bp)[did].check_value = True
    kept = recheck_blueprint_after_edit(bp, ["d_h1"])
    assert "aspect_ratio_mismatch" in _codes(kept) and _dims(kept)["w"].check_value
    # The versions on screen show it as well
    for variant in generate_drawing_variants(kept).variants:
        assert "aspect_ratio_mismatch" in _codes(variant.blueprint)
    done = recheck_blueprint_after_edit(bp, ["w"])
    assert "aspect_ratio_mismatch" not in _codes(done) and not _dims(done)["h"].check_value


def test_thickness_that_disagrees_with_a_side_view_is_reported():
    bp = _three_views()
    assert bp.part_thickness_mm == pytest.approx(20.0)
    assert "thickness_height_mismatch" not in _codes(recheck_blueprint_after_edit(bp))
    bp.part_thickness_mm, bp.thickness_provenance = 30.0, "user_edited"
    assert "thickness_height_mismatch" in _codes(recheck_blueprint_after_edit(bp))


# ---- SVG renderer -------------------------------------------------------------------------------------


def test_studio_render_has_no_gui_kernel_or_ai_imports():
    tree = ast.parse((ROOT / "sketch_ingest" / "studio_render.py").read_text(encoding="utf-8"))
    tops = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            tops |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            tops.add(node.module.split(".")[0])
    assert not tops & {"PySide6", "PyQt5", "PyQt6", "vtk", "vtkmodules", "OCP", "cv2", "torch", "onnxruntime",
                       "transformers", "openai", "anthropic", "llama_cpp", "ui_desktop"}


def test_plate_svg_shows_rounded_corners_holes_and_sizes(tmp_path):
    v4 = next(v for v in generate_drawing_variants(_plate()).variants if v.id == "v4_polished")
    for theme in ("light", "dark", "auto"):
        svg = render_view_svg(v4.blueprint.views[0], theme=theme)
        ET.fromstring(svg)
        assert " A " in svg and svg.count("<circle") >= 4
        assert "80 mm" in svg and "50 mm" in svg
    with pytest.raises(ValueError):
        render_view_svg(v4.blueprint.views[0], theme="neon")

    path = export_blueprint_svg(v4.blueprint, tmp_path / "plate.svg")
    data = path.read_bytes()
    assert b"\r\n" not in data
    assert data.decode("utf-8") == export_blueprint_svg(v4.blueprint, tmp_path / "again.svg").read_text(encoding="utf-8")


def test_multi_view_sheet_and_summary_rows():
    bp = _three_views(front_width=95.0)
    svg = render_blueprint_sheet_svg(bp)
    ET.fromstring(svg)
    for word in ("TOP", "FRONT", "RIGHT"):
        assert word in svg.upper()
    assert format_blueprint_summary_rows(bp)


# ---- Local AI settings dialog -------------------------------------------------------------------------


def test_ai_toggle_is_off_by_default_warns_once_and_stays_on(manager, tmp_path):
    asked: list[str] = []
    answer = {"ok": False}

    def confirm(title, message):
        asked.append(message)
        return answer["ok"]

    dlg = LocalAiSettingsDialog(settings_manager=manager, hardware_profile=RTX_4060, disclosure_confirm_fn=confirm)
    assert not dlg.chk_enable_ai.isChecked()
    dlg.chk_enable_ai.setChecked(True)
    assert len(asked) == 1 and "mistakes" in asked[0]
    assert not dlg.chk_enable_ai.isChecked() and not manager.load().use_local_ai

    answer["ok"] = True
    dlg.chk_enable_ai.setChecked(True)
    assert manager.load().use_local_ai
    dlg.accept()

    # A new session: still on, no second warning
    later = LocalAiSettingsManager(JsonFileSettingsStore(tmp_path / "prefs.json"))
    dlg2 = LocalAiSettingsDialog(settings_manager=later, hardware_profile=RTX_4060, disclosure_confirm_fn=confirm)
    assert dlg2.chk_enable_ai.isChecked() and "SETUP REQUIRED" in dlg2.lbl_mode_banner.text()
    dlg2.chk_enable_ai.setChecked(False)
    assert not later.load().use_local_ai and "FALLBACK" in dlg2.lbl_mode_banner.text()
    dlg2.chk_enable_ai.setChecked(True)
    assert len(asked) == 2
    dlg2.accept()


def test_model_choice_is_remembered_and_windows_engines_are_listed(manager):
    dlg = LocalAiSettingsDialog(settings_manager=manager, hardware_profile=RTX_4060)
    assert dlg.selected_tier_id() == "qwen3-vl-8b-q4"
    assert {dlg.cmb_engine.itemData(i) for i in range(dlg.cmb_engine.count())} == {"win-vulkan-x64", "win-cpu-x64"}
    dlg.cmb_tier.setCurrentIndex(dlg.cmb_tier.findData("qwen3-vl-4b-q4"))
    dlg.accept()
    assert LocalAiSettingsDialog(settings_manager=manager, hardware_profile=RTX_4060).selected_tier_id() == "qwen3-vl-4b-q4"


def test_download_progress_finish_cancel_and_failure(manager):
    gate = threading.Event()

    def install(tier_id, *, engine_id, data_dir, progress_cb, cancel_check):
        progress_cb(DownloadProgress("model.gguf", 50, 100, "downloading"))
        while not gate.is_set():
            if cancel_check():
                raise DownloadCancelledError("stop")
            time.sleep(0.005)
        return ("srv", "model", "mmproj")

    dlg = LocalAiSettingsDialog(settings_manager=manager, hardware_profile=RTX_4060, install_fn=install)
    assert dlg.start_download() and not dlg.start_download()
    assert _pump(lambda: dlg.progress_bar.value() == 50)
    assert dlg.btn_cancel_download.isEnabled() and not dlg.btn_download.isEnabled()
    dlg.cancel_download()
    assert _pump(lambda: "cancelled" in dlg.lbl_progress.text().lower())
    assert dlg.btn_download.isEnabled()

    gate.set()
    dlg.start_download()
    assert _pump(lambda: "complete" in dlg.lbl_progress.text())
    assert dlg.progress_bar.value() == 100

    def broken(*_a, **_k):
        raise RuntimeError("no internet")

    dlg._install_fn = broken
    dlg.start_download()
    assert _pump(lambda: "no internet" in dlg.lbl_progress.text())

    assert dlg.start_verify() and dlg.wait_for_idle()
    assert "Check failed" in dlg.lbl_progress.text()
    dlg.accept()


# ---- Base Drawing Studio ------------------------------------------------------------------------------


def test_versions_suggestions_and_metrics(manager):
    dlg = _studio(manager, initial_blueprint=_plate())
    assert dlg.active_variant_id == "v4_polished"
    assert "Fillets: 4" in dlg.lbl_metrics_bar.text()
    dlg.variant_buttons["v1_literal"].click()
    assert dlg.active_variant_id == "v1_literal" and "Fillets: 0" in dlg.lbl_metrics_bar.text()
    dlg.set_suggestion_checked("aesthetic_outer_fillets", True)
    assert "Fillets: 4" in dlg.lbl_metrics_bar.text()
    dlg.set_suggestion_checked("aesthetic_outer_chamfers", True)
    assert not dlg.suggestion_checkboxes["aesthetic_outer_fillets"].isChecked()
    assert "Fillets: 0 / Chamfers: 4" in dlg.lbl_metrics_bar.text()
    dlg.reject()


def test_editing_one_value_does_not_hide_a_mismatch_between_views(manager):
    dlg = _studio(manager, initial_blueprint=_three_views(front_width=95.0))
    assert dlg.cmb_active_view.count() == 4

    def shown() -> str:
        return "\n".join(dlg.conflicts_list.item(i).text() for i in range(dlg.conflicts_list.count()))

    assert "Views disagree" in shown()
    dlg.spin_thickness.setValue(25.0)
    assert "Views disagree" in shown()
    _edit_dimension(dlg, "td", "55")
    assert "Views disagree" in shown()
    _edit_dimension(dlg, "fw", "90")  # still not 80
    assert "Views disagree" in shown() and "80 mm" in shown() and "90 mm" in shown()
    for vid in dlg.variant_buttons:
        dlg.select_variant(vid)
        assert "Views disagree" in shown(), vid
    _edit_dimension(dlg, "fw", "80")
    assert "Views disagree" not in shown()
    dlg.reject()


def test_typed_values_are_used_exactly_and_holes_move_with_the_outline(manager):
    dlg = _studio(manager, initial_blueprint=_plate())
    _edit_dimension(dlg, "w", "160")
    profile = dlg.source_blueprint.views[0]
    assert profile.profile.width_mm == pytest.approx(160.0)
    assert max(f.center_mm[0] for f in profile.features) == pytest.approx(140.0)

    _edit_dimension(dlg, "d_h1", "10")
    hole = next(f for f in dlg.active_blueprint.views[0].features if f.id == "h1")
    assert hole.diameter_mm == pytest.approx(10.0)  # typed by the user: no bolt clearance on top
    dlg.spin_thickness.setValue(2.0)
    assert dlg.active_blueprint.part_thickness_mm == pytest.approx(2.0)

    for bad in ("abc", "-4", "0"):
        _edit_dimension(dlg, "h", bad)
        assert dlg.source_blueprint.views[0].profile.height_mm == pytest.approx(50.0)
    dlg.reject()


def test_missing_thickness_is_shown_not_silently_assumed(manager):
    bp = _plate()
    bp.part_thickness_mm = None
    dlg = _studio(manager, initial_blueprint=bp)
    assert "Not on the drawing" in dlg.spin_thickness.text() and "10 mm" not in dlg.spin_thickness.text()
    assert not dlg.build_3d_part()
    dlg.spin_thickness.setValue(12.0)
    assert dlg.active_blueprint.part_thickness_mm == pytest.approx(12.0)
    assert not any("thickness" in m.lower() for m in dlg.active_blueprint.missing_dimensions)
    dlg.reject()


class _FakeHarness:
    """Harness double: waits until released or cancelled."""

    def __init__(self, result=None, error=None, block=False) -> None:
        self.result, self.error = result, error
        self.release, self.cancelled = threading.Event(), threading.Event()
        self.modes: list[str | None] = []
        if not block:
            self.release.set()

    def reset_cancel(self):
        self.cancelled.clear()

    def request_cancel(self):
        self.cancelled.set()

    def ingest(self, paths, *, view_role_hints=None, force_mode=None):
        self.modes.append(force_mode)
        self.read = [Path(p).name for p in paths]
        while not self.release.is_set():
            if self.cancelled.is_set():
                raise IngestCancelledError("Analysis cancelled.")
            time.sleep(0.005)
        if self.error is not None and force_mode is None:
            raise self.error
        return self.result


def test_photo_analysis_fills_the_drawing_and_the_photo_overlay(manager):
    dlg = _studio(manager, harness=_FakeHarness(result=_plate()))
    dlg.load_image_paths([PHOTO])
    assert dlg.analyze_loaded_photos() and not dlg.analyze_loaded_photos()
    assert dlg.wait_for_idle(30000)
    assert dlg.source_blueprint.name == "Plate" and dlg.btn_build_3d.isEnabled()
    assert getattr(dlg._prepared_images[0], "overlay_bgr", None) is not None
    assert not dlg.lbl_source_photo.pixmap().isNull()
    dlg.reject()


@pytest.mark.parametrize("choice, modes", [("cancel", [None]), ("fallback", [None, "non_ai_fallback"])])
def test_missing_model_offers_the_non_ai_reader(manager, choice, modes):
    harness = _FakeHarness(result=_plate(), error=LocalAiSetupRequiredError("not downloaded"))
    dlg = _studio(manager, harness=harness, setup_prompt_fn=lambda _r: choice)
    dlg.load_image_paths([PHOTO])
    done: list[bool] = []
    dlg.analysis_finished.connect(done.append)
    dlg.analyze_loaded_photos()
    assert _pump(lambda: bool(done), 30.0)
    assert harness.modes == modes and done == [choice == "fallback"]
    dlg.reject()


def test_analysis_can_be_cancelled_and_closing_stops_it(manager):
    harness = _FakeHarness(result=_plate(), block=True)
    dlg = _studio(manager, harness=harness)
    dlg.load_image_paths([PHOTO])
    dlg.analyze_loaded_photos()
    assert not dlg.btn_cancel_analysis.isHidden()
    dlg.btn_cancel_analysis.click()
    assert _pump(lambda: "cancelled" in dlg.lbl_status.text().lower(), 30.0)
    assert dlg.btn_cancel_analysis.isHidden() and dlg.btn_analyze.isEnabled()

    dlg.analyze_loaded_photos()
    dlg.reject()
    assert harness.cancelled.is_set() and not dlg.is_busy()
    assert worker_utils.wait_for_detached_workers()


def test_harness_cancel_stops_the_running_server(tmp_path):
    harness = DrawingIngestHarness(settings_manager=LocalAiSettingsManager(JsonFileSettingsStore(tmp_path / "p.json")))
    stopped = []

    class _Server:
        def stop(self, timeout_s=0.0):
            stopped.append(timeout_s)

    harness._active_server = _Server()
    harness.request_cancel()
    assert stopped
    with pytest.raises(IngestCancelledError):
        harness.ingest([PHOTO])
    # The next analysis is not affected by the old request
    assert harness.ingest([PHOTO], force_mode="non_ai_fallback").views


def test_save_load_export_and_bad_files(manager, tmp_path, monkeypatch):
    dlg = _studio(manager, initial_blueprint=_plate())
    saved = dlg.save_blueprint_to(tmp_path / "p.blueprint.json")
    assert DrawingBlueprint.load(saved).views[0].profile.width_mm == pytest.approx(80.0)
    assert dlg.export_svg_to(tmp_path / "p.svg").read_text(encoding="utf-8").lstrip().startswith("<")

    from ui_desktop import drawing_studio_dialog as mod

    for text in ("not json", "[1, 2]", '{"views": 3}'):
        bad = tmp_path / "bad.json"
        bad.write_text(text, encoding="utf-8")
        monkeypatch.setattr(mod.QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(bad), ""))
        dlg._load_blueprint_dialog()
        assert "not a blueprint" in dlg.lbl_status.text()
        assert dlg.source_blueprint.name == "Plate"
    dlg.reject()


@pytest.mark.parametrize("variant", ["v1_literal", "v4_polished"])
def test_send_to_3d_builds_the_drawn_part(manager, variant):
    dlg = _studio(manager, initial_blueprint=_plate())
    dlg.select_variant(variant)
    assert dlg.build_3d_part() and dlg.wait_for_idle(60000)
    doc = dlg.generated_document
    assert doc is not None and doc.last_build.success
    m = doc.last_build.metrics
    size = [m.bbox_max_mm[i] - m.bbox_min_mm[i] for i in range(3)]
    assert size == pytest.approx([80.0, 50.0, 20.0], abs=0.05)


def test_main_window_opens_both_screens():
    from ui_desktop.main_window import CadMainWindow

    win = CadMainWindow(init_vtk=False)
    assert win.act_drawing_studio.shortcut().toString() == "Ctrl+Shift+I"
    assert "Local AI" in win.act_local_ai_settings.text()
    assert win.act_drawing_studio in win._sketch_locked
    assert win.act_drawing_studio in win.part_tools.all_buttons()["paper"].menu().actions()
    win.close()


@pytest.mark.parametrize(
    "answer, read", [("separate", ["IMG_5992.jpg"]), ("one_part", [PHOTO.name, "IMG_5992.jpg"]), ("cancel", None)]
)
def test_several_photos_are_only_combined_when_they_show_one_part(manager, answer, read):
    asked: list[tuple[int, str]] = []
    harness = _FakeHarness(result=_plate())
    dlg = _studio(manager, harness=harness, photos_prompt_fn=lambda n, name: asked.append((n, name)) or answer)
    dlg.load_image_paths([PHOTO, PHOTO.with_name("IMG_5992.jpg")])
    dlg.photo_list.setCurrentRow(1)
    started = dlg.analyze_loaded_photos()
    assert asked == [(2, "IMG_5992.jpg")]
    assert started == (read is not None)
    if started:
        assert dlg.wait_for_idle(30000) and harness.read == read
        assert [p is not None for p in dlg._prepared_images] == [answer == "one_part", True]
        # The answer holds until the photo list changes
        dlg.photo_list.setCurrentRow(0)
        assert dlg.analyze_loaded_photos() and dlg.wait_for_idle(30000)
        assert len(asked) == 1 and harness.read[0] == PHOTO.name
        dlg.load_image_paths([PHOTO])
        dlg.analyze_loaded_photos()
        assert dlg.wait_for_idle(30000) and len(asked) == 2
    dlg.reject()


def test_basic_reader_says_it_has_no_ai_and_hands_its_photo_to_the_studio(monkeypatch):
    import ui_desktop.main_window as mw

    opened: list[object] = []

    class _Studio:
        generated_document = None

        def __init__(self, _parent, *, initial_image_paths=None):
            opened.append(initial_image_paths)

        def exec(self):
            return 0

    def click_the_button(dlg):
        assert "no AI" in dlg.windowTitle()
        dlg._path_edit.setText(str(PHOTO))
        dlg.btn_open_studio.click()
        return dlg.result()

    monkeypatch.setattr(mw, "BaseDrawingStudioDialog", _Studio)
    monkeypatch.setattr(mw.SketchImportDialog, "exec", click_the_button)
    win = mw.CadMainWindow(init_vtk=False)
    win._open_sketch_import_dialog()
    assert opened == [[PHOTO]]
    win.act_drawing_studio.trigger()
    assert opened[1] is None
    win.close()


def _two_boards() -> DrawingBlueprint:
    def board(name: str, quantity: int) -> DrawingBlueprint:
        inch = 25.4
        sizes = [3.0, 20.0, 1.0]
        starts = [0.0, 3.0, 23.0]
        view = BlueprintView(
            id="view_1",
            role="single_2_5d",
            profile=BlueprintProfile("rectangle", 24.0 * inch, 3.0 * inch, rect_vertices_mm(24.0 * inch, 3.0 * inch)),
            dimensions=[
                BlueprintDimension("w", "view_1", "width", 24.0, Unit.INCH, ["profile"]),
                BlueprintDimension("h", "view_1", "height", 3.0, Unit.INCH, ["profile"]),
                *[BlueprintDimension(f"s{i}", "view_1", "section", v, Unit.INCH, [f"section {i}"]) for i, v in enumerate(sizes)],
            ],
            sections=[BlueprintSection(a * inch, (a + v) * inch, i != 1) for i, (a, v) in enumerate(zip(starts, sizes))],
        )
        return DrawingBlueprint(name=name, default_unit=Unit.INCH, views=[view], quantity=quantity)

    first = board("Desk part 1", 4)
    first.other_parts = [board("Desk part 2", 2)]
    return first


def test_separate_parts_of_a_sheet_are_switched_edited_and_saved(manager, tmp_path):
    dlg = _studio(manager, initial_blueprint=_two_boards())
    assert not dlg.cmb_part.isHidden() and not dlg.spin_notch_depth.isHidden()
    assert [dlg.cmb_part.itemText(i) for i in range(2)] == ["Part 1 (make 4)", "Part 2 (make 2)"]

    dlg.cmb_part.setCurrentIndex(1)
    dlg.spin_thickness.lineEdit().setText("1 1/2")
    dlg.spin_thickness.interpretText()
    dlg.spin_notch_depth.lineEdit().setText('3/4"')
    dlg.spin_notch_depth.interpretText()
    _edit_dimension(dlg, "s0", "3 1/2")
    view = dlg.active_blueprint.views[0]
    assert dlg.active_blueprint.part_thickness_mm == pytest.approx(38.1)
    assert view.notch_depth_mm == pytest.approx(19.05)
    assert [round(s.size_mm / 25.4, 3) for s in view.sections] == [3.5, 19.5, 1.0]
    assert dlg.spin_thickness.text() == '1 1/2"'

    dlg.cmb_part.setCurrentIndex(0)  # untouched part, and back again
    assert dlg.active_blueprint.part_thickness_mm is None
    assert "marked, not cut" in dlg.spin_notch_depth.text()
    dlg.cmb_part.setCurrentIndex(1)
    assert dlg.active_blueprint.part_thickness_mm == pytest.approx(38.1)

    path = dlg.save_blueprint_to(tmp_path / "desk.blueprint.json")
    dlg.load_blueprint(DrawingBlueprint.load(path))
    assert dlg.cmb_part.count() == 2 and dlg.cmb_part.currentIndex() == 1
    assert dlg.active_blueprint.quantity == 2

    assert dlg.build_3d_part()
    assert dlg.wait_for_idle(60000)
    QCoreApplication.processEvents()
    names = [f.name for f in dlg.generated_document.features]
    assert names[-1] == "Notch 2"
    assert [p.name for p in dlg.sheet_blueprint().other_parts] == ["Desk part 1"]


def test_one_part_shows_no_part_list_and_no_notch_box(manager):
    dlg = _studio(manager, initial_blueprint=_plate())
    assert dlg.cmb_part.isHidden() and dlg.spin_notch_depth.isHidden()
    dlg.reject()


def test_mitered_boards_keep_their_slanted_end_when_edited_and_built(manager):
    inch = 25.4

    def board(name: str, long_edge: float, width: float) -> DrawingBlueprint:
        dims = [
            BlueprintDimension("long", "view_1", "width", long_edge, Unit.INCH, ["profile"]),
            BlueprintDimension("wide", "view_1", "height", width, Unit.INCH, ["profile"]),
            BlueprintDimension("short", "view_1", "length", long_edge - width, Unit.INCH, [SHORT_EDGE]),
        ]
        corners = mitered_board_vertices_mm(long_edge * inch, width * inch)
        profile = BlueprintProfile("mitered_board", long_edge * inch, width * inch, corners)
        view = BlueprintView(id="view_1", role="single_2_5d", profile=profile, dimensions=dims)
        return DrawingBlueprint(name=name, default_unit=Unit.INCH, views=[view], quantity=2, part_thickness_mm=inch)

    sheet = board("Top part 1", 64.0, 4.0)
    sheet.other_parts = [board("Top part 2", 60.0, 8.0)]
    dlg = _studio(manager, initial_blueprint=sheet)
    assert [dlg.cmb_part.itemText(i) for i in range(2)] == ["Part 1 (make 2)", "Part 2 (make 2)"]
    assert dlg.active_variant_id == "v1_literal"

    _edit_dimension(dlg, "long", "70 1/2")
    view = dlg.active_blueprint.views[0]
    corners = mitered_board_vertices_mm(70.5 * inch, 4.0 * inch)
    assert [v for corner in view.profile.vertices_mm for v in corner] == pytest.approx([v for corner in corners for v in corner])
    assert next(d for d in view.dimensions if d.id == "short").value == pytest.approx(66.5)
    row = next(r for r in range(dlg.dim_table.rowCount()) if dlg.dim_table.item(r, 4).text() == SHORT_EDGE)
    assert "Follows from" in dlg.dim_table.item(row, 2).toolTip()
    shown = [i.text() for i in dlg.blueprint_view.scene().items() if i.data(0) == "short_edge"]
    assert shown == ['66 1/2"']

    assert dlg.build_3d_part()
    assert dlg.wait_for_idle(60000)
    QCoreApplication.processEvents()
    volume = dlg.generated_document.rebuild().metrics.volume_mm3 / inch**3
    assert volume == pytest.approx(0.5 * (70.5 + 66.5) * 4.0, rel=1e-3)
