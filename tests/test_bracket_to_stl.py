"""A bracket sketch without its thickness: read it, type the size, build the part, export the STL.

The sheets are made up and drawn here. The model answers are what Qwen3-VL 8B said about them (2026-12-23).
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from sketch_ingest import DrawingIngestHarness, ingest_to_blueprint_non_ai, prepare_harness_image
from sketch_ingest.local_ai import JsonFileSettingsStore, LocalAiSettingsManager
from sketch_ingest.sketch_reader import find_loops, find_outlines
from sketch_ingest.solid_reader import WHAT_IS_IT_PROMPT
from ui_desktop.app import create_application
from ui_desktop.drawing_studio_dialog import BaseDrawingStudioDialog

PENCIL = (60, 60, 60)
FLAT = [(0, 0), (80, 0), (80, 20), (20, 20), (20, 60), (0, 60)]
HOLES = [(10, 10), (70, 10), (10, 50)]
ANGLE = [(0, 0), (60, 0), (60, 5), (5, 5), (5, 40), (0, 40)]


def _said(text, value, measures):
    return {"handwriting": text, "value": value, "unit": "mm", "measures": measures}


FLAT_ANSWERS = [
    {
        "labels": [
            _said("20 mm", 20, "overall_height"),
            _said("60 mm", 60, "overall_height"),
            _said("80 mm", 80, "overall_width"),
            _said("20 mm", 20, "overall_width"),
            _said("3x DIA 6", 6, "hole_diameter"),
        ]
    },
    {
        "objects": [
            {"bbox_2d": [193, 137, 817, 817], "label": "plate outline"},
            {"bbox_2d": [243, 200, 303, 270], "label": "hole"},
            {"bbox_2d": [243, 640, 303, 710], "label": "hole"},
            {"bbox_2d": [703, 640, 763, 710], "label": "hole"},
        ]
    },
]
ANGLE_ANSWERS = [
    {"labels": [_said("40 mm", 40, "overall_height"), _said("60 mm", 60, "overall_width"), _said("5 mm", 5, "part_thickness")]},
    {"objects": [{"bbox_2d": [197, 113, 827, 787], "label": "plate outline"}]},
]


class _Replay:
    """Gives back recorded answers in order; no model needed."""

    def __init__(self, answers) -> None:
        self.answers = list(answers)

    def chat_json(self, _system, prompt, **_kw):
        if prompt == WHAT_IS_IT_PROMPT:
            return {}  # these tests are about flat parts: no answer to what the object is
        return self.answers.pop(0)


@pytest.fixture(scope="module", autouse=True)
def _app():
    yield create_application([])


def _sheet(points, scale, origin, texts, holes=(), pointer=None) -> np.ndarray:
    img = np.full((1200, 1600, 3), 235, np.uint8)

    def px(u, v):
        return (round(origin[0] + scale * u), round(origin[1] - scale * v))

    cv2.polylines(img, [np.array([px(*p) for p in points])], True, PENCIL, 4, cv2.LINE_AA)
    for c in holes:
        cv2.circle(img, px(*c), 3 * scale, PENCIL, 4, cv2.LINE_AA)
    if pointer:
        cv2.line(img, px(*pointer[0]), px(*pointer[1]), PENCIL, 2, cv2.LINE_AA)
    for text, at in texts:
        cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, 1.5, PENCIL, 3, cv2.LINE_AA)
    return img


@pytest.fixture(scope="module")
def flat_sheet(tmp_path_factory) -> Path:
    """Flat L bracket 80 x 60, legs 20 wide, 3 holes; the pointer of the hole size crosses the outline."""
    path = tmp_path_factory.mktemp("flat") / "flat bracket.png"
    texts = [("80 mm", (680, 980)), ("60 mm", (130, 560)), ("20 mm", (370, 200)), ("20 mm", (1200, 765)), ("3x DIA 6", (1120, 480))]
    cv2.imwrite(str(path), _sheet(FLAT, 10, (350, 850), texts, HOLES, ((73, 12.5), (84, 34))))
    return path


@pytest.fixture(scope="module")
def angle_sheet(tmp_path_factory) -> Path:
    """Side of an angle bracket 60 x 40, 5 thick. How wide the bracket is, is not on the sheet."""
    path = tmp_path_factory.mktemp("angle") / "angle bracket.png"
    texts = [("60 mm", (730, 940)), ("40 mm", (220, 610)), ("5 mm", (1210, 815))]
    cv2.imwrite(str(path), _sheet(ANGLE, 12, (450, 830), texts))
    return path


@pytest.fixture()
def manager(tmp_path) -> LocalAiSettingsManager:
    mgr = LocalAiSettingsManager(JsonFileSettingsStore(tmp_path / "prefs.json"))
    mgr.set_custom_data_dir(tmp_path / "local_ai")
    return mgr


def _studio(manager, sheet, answers, **kw) -> BaseDrawingStudioDialog:
    dlg = BaseDrawingStudioDialog(
        settings_manager=manager, harness=DrawingIngestHarness(vlm_client=_Replay(answers)), **kw
    )
    dlg.load_image_paths([sheet])
    dlg.show()
    dlg.activateWindow()  # like the user's window: only an active one passes the focus on
    assert QTest.qWaitForWindowActive(dlg)
    assert dlg.analyze_loaded_photos() and dlg.wait_for_idle(60000)
    return dlg


def _same_outline(vertices, expected, tol) -> bool:
    return len(vertices) == len(expected) and all(
        min(np.hypot(v[0] - e[0], v[1] - e[1]) for v in vertices) <= tol for e in expected
    )


# ---- Reading ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["flat", "angle"])
def test_a_bracket_keeps_its_outline_and_says_that_the_thickness_is_missing(which, flat_sheet, angle_sheet):
    sheet, answers, outline = {"flat": (flat_sheet, FLAT_ANSWERS, FLAT), "angle": (angle_sheet, ANGLE_ANSWERS, ANGLE)}[which]
    bp = DrawingIngestHarness(vlm_client=_Replay(answers)).ingest(sheet)
    view = bp.views[0]
    # The written sizes are exact, the width of the legs too; the pointer line leaves no notch
    assert _same_outline(view.profile.vertices_mm, outline, 0.01), view.profile.vertices_mm
    assert bp.part_thickness_mm is None
    assert any("thickness" in m.lower() for m in bp.missing_dimensions)
    if which == "flat":
        centers = sorted(f.center_mm for f in view.features)
        assert np.allclose(centers, sorted(HOLES), atol=0.4)


def _leg_called_thickness() -> list[dict]:
    """On a second drawing of the same bracket the model called the width of a leg the thickness."""
    labels = [dict(lb) for lb in FLAT_ANSWERS[0]["labels"]]
    labels[3]["measures"] = "part_thickness"
    return [{"labels": labels}, FLAT_ANSWERS[1]]


@pytest.mark.parametrize("which", ["flat", "angle"])
def test_the_width_of_a_leg_is_not_the_thickness(which, flat_sheet, angle_sheet):
    sheet, answers = {"flat": (flat_sheet, _leg_called_thickness()), "angle": (angle_sheet, ANGLE_ANSWERS)}[which]
    bp = DrawingIngestHarness(vlm_client=_Replay(answers)).ingest(sheet)
    assert bp.part_thickness_mm is None
    assert any("not taken as the thickness" in w for w in bp.warnings)


def test_a_guessed_hole_on_the_edge_is_left_out(flat_sheet):
    """A box between two holes, with no circle there: the hole would cut the edge and give an invalid part."""
    guess = {"bbox_2d": [593, 540, 653, 610], "label": "hole"}
    answers = [FLAT_ANSWERS[0], {"objects": [*FLAT_ANSWERS[1]["objects"], guess]}]
    bp = DrawingIngestHarness(vlm_client=_Replay(answers)).ingest(flat_sheet)
    assert np.allclose(sorted(f.center_mm for f in bp.views[0].features), sorted(HOLES), atol=0.4)


@pytest.mark.parametrize("ai", [True, False])
@pytest.mark.parametrize("tilt", [3.0, -4.0])
def test_a_crooked_photo_gives_the_same_bracket(flat_sheet, tmp_path, tilt, ai):
    img = cv2.imread(str(flat_sheet))
    turn = cv2.getRotationMatrix2D((800, 600), tilt, 0.9)
    path = tmp_path / "crooked.png"
    cv2.imwrite(str(path), cv2.warpAffine(img, turn, (1600, 1200), borderMode=cv2.BORDER_REPLICATE))
    if ai:  # the model's boxes were for the straight sheet: take the circles where they are now
        prep = prepare_harness_image(path)
        x, y, w, h = find_outlines(prep.binary_ink)[0].box
        found = [b for b in find_loops(prep.binary_ink, (x, y, w, h), find_outlines(prep.binary_ink)[0]) if b[2] > 40]
        ph, pw = prep.binary_ink.shape
        boxes = [[round(1000 * v) for v in (b[0] / pw, b[1] / ph, (b[0] + b[2]) / pw, (b[1] + b[3]) / ph)] for b in found]
        answers = [FLAT_ANSWERS[0], {"objects": [{"bbox_2d": b, "label": "hole"} for b in boxes]}]
        bp = DrawingIngestHarness(vlm_client=_Replay(answers)).ingest(path)
    else:
        bp = ingest_to_blueprint_non_ai([path])
    view = bp.views[0]
    assert _same_outline(view.profile.vertices_mm, FLAT, 0.8), view.profile.vertices_mm
    assert np.allclose(sorted(f.center_mm for f in view.features), sorted(HOLES), atol=0.8)
    assert bp.part_thickness_mm is None


def test_a_written_thickness_is_kept_even_if_a_leg_has_the_same_size(flat_sheet):
    labels = FLAT_ANSWERS[0]["labels"] + [_said("20 mm thick", 20, "part_thickness")]
    bp = DrawingIngestHarness(vlm_client=_Replay([{"labels": labels}, FLAT_ANSWERS[1]])).ingest(flat_sheet)
    assert bp.part_thickness_mm == 20.0


@pytest.mark.parametrize("which", ["flat", "angle"])
def test_the_reader_without_ai_keeps_the_outline_too(which, flat_sheet, angle_sheet):
    sheet, outline = {"flat": (flat_sheet, FLAT), "angle": (angle_sheet, ANGLE)}[which]
    bp = ingest_to_blueprint_non_ai([sheet])
    view = bp.views[0]
    size = tuple(max(p[i] for p in outline) for i in (0, 1))
    assert (view.profile.width_mm, view.profile.height_mm) == pytest.approx(size, abs=0.6)
    assert _same_outline(view.profile.vertices_mm, outline, 0.8), view.profile.vertices_mm
    assert bp.part_thickness_mm is None


# ---- Typing the missing size --------------------------------------------------------------------------


def test_after_reading_the_thickness_box_is_open_and_ready_to_type(manager, flat_sheet):
    dlg = _studio(manager, flat_sheet, FLAT_ANSWERS)
    assert "Thickness" in dlg.right_tabs.tabText(dlg.right_tabs.currentIndex())
    assert "thickness" in dlg.lbl_status.text().lower()
    dlg.reject()


def test_clicking_into_the_box_and_typing_gives_that_size(manager, flat_sheet):
    """The digits used to land in the middle of the "Not on the drawing" sentence and were ignored."""
    dlg = _studio(manager, flat_sheet, FLAT_ANSWERS)
    box = dlg.spin_thickness
    dlg.btn_close.setFocus()
    assert "Not on the drawing" in box.text() and "10 mm" not in box.text()
    edit = box.lineEdit()
    box.setFocus()
    QTest.mouseClick(edit, Qt.MouseButton.LeftButton, pos=QPoint(edit.width() // 2, edit.height() // 2))
    QTest.keyClicks(box, "4")
    assert box.text() == "4"
    QTest.keyClick(box, Qt.Key.Key_Return)
    assert dlg.active_blueprint.part_thickness_mm == pytest.approx(4.0)
    assert "4 mm" in dlg.lbl_status.text()  # and no longer that it is missing
    # Left empty, it says again what will happen
    dlg.spin_thickness.setValue(0.0)
    dlg.btn_close.setFocus()
    assert "Not on the drawing" in box.text() and "10 mm" not in box.text()
    dlg.reject()


def test_enter_in_a_size_box_presses_no_button(manager, flat_sheet):
    """Enter used to open the Local AI Settings, the first button of the dialog."""
    dlg = _studio(manager, flat_sheet, FLAT_ANSWERS)
    from PySide6.QtWidgets import QPushButton

    pressed = []
    for btn in dlg.findChildren(QPushButton):
        btn.clicked.disconnect() if btn in (dlg.btn_local_ai_settings, dlg.btn_analyze) else None
        btn.clicked.connect(lambda *_a, b=btn: pressed.append(b.text()))
    dlg.spin_thickness.setFocus()
    QTest.keyClicks(dlg.spin_thickness, "4")
    QTest.keyClick(dlg.spin_thickness, Qt.Key.Key_Return)
    assert not pressed
    assert dlg.isVisible() and dlg.source_blueprint.part_thickness_mm == pytest.approx(4.0)
    dlg.reject()


@pytest.mark.parametrize("button", ["btn_build_3d", "btn_build_edit"])
def test_sending_without_a_thickness_asks_for_it_and_builds_nothing(manager, flat_sheet, button):
    """There used to be a choice to build it 10 mm thick; a part is no longer built from a size nobody gave."""
    dlg = _studio(manager, flat_sheet, FLAT_ANSWERS)
    dlg.right_tabs.setCurrentIndex(0)
    getattr(dlg, button).click()
    assert dlg.wait_for_idle(60000)
    assert dlg.generated_document is None and dlg.isVisible()
    assert "Thickness" in dlg.right_tabs.tabText(dlg.right_tabs.currentIndex())
    assert "thickness" in dlg.lbl_status.text().lower()
    dlg.reject()


@pytest.mark.parametrize("which, size", [("flat", (80.0, 60.0)), ("angle", (60.0, 40.0))])
def test_the_recommended_version_of_a_bracket_builds_too(manager, flat_sheet, angle_sheet, which, size):
    sheet, answers = {"flat": (flat_sheet, FLAT_ANSWERS), "angle": (angle_sheet, ANGLE_ANSWERS)}[which]
    dlg = _studio(manager, sheet, answers)
    assert dlg.active_variant_id == dlg.variant_bundle.recommended_variant_id
    dlg.spin_thickness.setValue(6.0)
    assert dlg.build_3d_part() and dlg.wait_for_idle(60000)
    built = dlg.generated_document.last_build
    m = built.metrics
    assert built.success and m.is_valid
    assert [m.bbox_max_mm[i] - m.bbox_min_mm[i] for i in range(3)] == pytest.approx([*size, 6.0], abs=0.02)


# ---- The whole way ------------------------------------------------------------------------------------


def _read_stl(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    n = struct.unpack("<I", raw[80:84])[0]
    assert len(raw) == 84 + 50 * n
    rec = np.frombuffer(raw[84:], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n)
    return rec["v"].astype(float)


@pytest.mark.parametrize(
    "which, typed, area",
    [("flat", 4.0, 80 * 20 + 20 * 40 - 3 * np.pi * 9.0), ("angle", 30.0, 60 * 5 + 5 * 35)],
)
def test_typed_thickness_gives_the_right_part_and_stl(manager, flat_sheet, angle_sheet, tmp_path, monkeypatch, which, typed, area):
    from ui_desktop import main_window as mw

    sheet, answers, outline = {"flat": (flat_sheet, FLAT_ANSWERS, FLAT), "angle": (angle_sheet, ANGLE_ANSWERS, ANGLE)}[which]
    dlg = _studio(manager, sheet, answers)
    dlg.select_variant("v1_literal")
    dlg.spin_thickness.setFocus()
    QTest.keyClicks(dlg.spin_thickness, f"{typed:g}")
    dlg.btn_close.setFocus()  # as a click on another button does; no Enter needed
    dlg.btn_build_3d.click()
    assert dlg.wait_for_idle(60000) and dlg.generated_document is not None

    win = mw.CadMainWindow(init_vtk=False)
    win.accept_imported_document(dlg.generated_document)
    dest = tmp_path / "part.stl"
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(dest), ""))
    monkeypatch.setattr(mw.QMessageBox, "information", lambda *_a, **_k: None)
    win._export_dialog("stl")
    win.close()

    tris = _read_stl(dest)
    pts = tris.reshape(-1, 3)
    size = [max(p[0] for p in outline), max(p[1] for p in outline), typed]
    assert list(pts.max(0) - pts.min(0)) == pytest.approx(size, abs=0.02)
    volume = float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6.0)
    assert volume == pytest.approx(area * typed, rel=0.004)
    edges: dict[tuple, int] = {}
    for tri in np.round(tris, 5):
        k = [tuple(p) for p in tri]
        for i in range(3):
            edges[(k[i], k[(i + 1) % 3])] = edges.get((k[i], k[(i + 1) % 3]), 0) + 1
    assert all(edges.get((b, a)) == n for (a, b), n in edges.items())  # closed: ready for the slicer
