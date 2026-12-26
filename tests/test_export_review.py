"""Found in the review of everything since ``main``: exports that were refused, half written or lost, and wrong sizes on screen."""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from cad_core.modeling.document import PartDocument
from cad_core.modeling.features import ChamferFeature, ExtrudeFeature, FilletFeature, OperationType, SketchFeature
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.tool_features import CircularPatternFeature
from cad_core.sketch.solver import Sketch
from cad_core.units import Angle, Length
from print_export import export_3mf, export_step, export_stl
from sketch_ingest.label_ocr import TesseractBatchRunner
from sketch_ingest.preprocess import load_sketch_image
from ui_desktop.app import create_application

ROOT = Path(__file__).resolve().parents[1]


def _block(x, y, w, d, h, *more, name="Block", fid="e1", doc=None, body="Main") -> PartDocument:
    s = Sketch(id=f"s_{fid}", name=f"Sketch {fid}")
    s.add_point(0, 0, fixed=True, point_id="origin")
    s.add_rectangle(x, y, w, d, width_name="w", height_name="h")
    doc = doc or PartDocument(name=name)
    doc.add_feature(SketchFeature(id=s.id, name=s.name, plane=SketchPlane.XY(), sketch=s))
    doc.add_feature(ExtrudeFeature(id=fid, name=fid, sketch_id=s.id, distance=Length.from_mm(h), operation=OperationType.NEW_BODY, body_name=body))
    for f in more:
        doc.add_feature(f)
    assert all(st.success for st in doc.rebuild().feature_statuses)
    return doc


# ---- What is exported ----------------------------------------------------------------------------------


def test_a_turned_copy_in_64ths_of_an_inch_is_watertight(tmp_path):
    x, y, w, d, h = (25.4 * v for v in (0.78125, 1.21875, 1.609375, 2.515625, 0.359375))
    copies = CircularPatternFeature("p", "Pattern", Angle.from_degrees(360), 2, "Y", sources=["e1"])
    report = export_stl(_block(x, y, w, d, h, copies).last_build.shape, tmp_path / "a.stl").validation
    assert report.is_print_ready
    assert report.signed_volume_mm3 == pytest.approx(2 * w * d * h, rel=1e-6)


def test_the_size_of_a_part_with_rounded_corners_is_the_real_one():
    doc = _block(0, 0, 60, 40, 10, ChamferFeature("ch", "Chamfer", Length.from_mm(2), edge_indices=[3]),
                 FilletFeature("fi", "Fillet", Length.from_mm(1.5), edge_indices=[4]))
    m = doc.last_build.metrics
    assert [b - a for a, b in zip(m.bbox_min_mm, m.bbox_max_mm)] == pytest.approx([60, 40, 10], abs=1e-3)


@pytest.mark.parametrize("name", ['Bracket 3" wide', "Clip <2> & \x07 more", "Größe 1/2″"])
def test_every_part_name_gives_a_3mf_that_can_be_read(tmp_path, name):
    export_3mf(_block(0, 0, 10, 10, 5).last_build.shape, tmp_path / "a.3mf", object_name=name)
    with zipfile.ZipFile(tmp_path / "a.3mf") as z:
        root = ET.fromstring(z.read("3D/3dmodel.model"))
    obj = next(e for e in root.iter() if e.tag.endswith("object"))
    assert obj.get("name") == name.replace("\x07", "")


@pytest.mark.parametrize("fmt", ["stl", "3mf", "step"])
def test_an_export_that_fails_keeps_the_old_file(tmp_path, fmt):
    code = f"""
import resource, signal
from pathlib import Path
from tests.test_export_review import _block
from print_export import export_3mf, export_step, export_stl
export = {{"stl": export_stl, "3mf": export_3mf, "step": export_step}}[{fmt!r}]
path = Path({str(tmp_path)!r}) / "part.{fmt}"
export(_block(0, 0, 10, 10, 5).last_build.shape, path)
old = path.read_bytes()
from cad_core import create_mounting_bracket_document
big = create_mounting_bracket_document().rebuild().shape
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (4096, resource.RLIM_INFINITY))  # as with a full disk
try:
    export(big, path)
except Exception as exc:
    print("refused", type(exc).__name__)
resource.setrlimit(resource.RLIMIT_FSIZE, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
assert path.read_bytes() == old, "the old file is gone"
print(sorted(p.name for p in path.parent.iterdir()))
"""
    if sys.platform == "win32":
        pytest.skip("a full disk is made with a Unix file size limit")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert done.returncode == 0, done.stderr[-600:]
    assert "refused" in done.stdout and f"['part.{fmt}']" in done.stdout


# ---- The export window ---------------------------------------------------------------------------------


@pytest.fixture()
def window(monkeypatch):
    create_application([])
    from ui_desktop import main_window as mod

    win = mod.CadMainWindow(init_vtk=False)
    win.said = []
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(mod.QMessageBox, kind, lambda *a, **_k: win.said.append(a[2]))
    win.answer = mod.QMessageBox.StandardButton.No
    monkeypatch.setattr(mod.QMessageBox, "question", lambda *a, **_k: (win.said.append(a[2]), win.answer)[1])
    win.save_as = lambda path: monkeypatch.setattr(mod.QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(path), ""))
    yield win
    win.close()


@pytest.mark.parametrize("fmt", ["stl", "3mf", "step"])
def test_a_missing_file_ending_is_added(window, tmp_path, fmt):
    window.load_document(_block(0, 0, 10, 10, 5))
    window.save_as(tmp_path / "my part 1.5")
    window._export_dialog(fmt)
    assert [p.name for p in tmp_path.iterdir()] == [f"my part 1.5.{fmt}"]
    before = (tmp_path / f"my part 1.5.{fmt}").read_bytes()
    window.load_document(_block(0, 0, 20, 10, 5))
    window._export_dialog(fmt)  # the save window could not ask about this name
    assert "already" in window.said[-1] and (tmp_path / f"my part 1.5.{fmt}").read_bytes() == before


def test_a_second_body_that_is_left_out_is_said(window, tmp_path):
    doc = _block(0, 0, 10, 10, 5)
    window.load_document(_block(100, 0, 10, 10, 5, fid="e2", doc=doc, body="Body 2"))
    window.save_as(tmp_path / "a.stl")
    window._export_dialog("stl")
    assert "Main" in window.said[-1] and "not in this file" in window.said[-1]


# ---- Windows: names with other letters -----------------------------------------------------------------


def test_photos_open_from_folders_with_other_letters(tmp_path, monkeypatch):
    """OpenCV on Windows cannot open such a path itself, so it must never be given one."""
    folder = tmp_path / "José 図面"
    folder.mkdir()
    photo = folder / "Skizze ß.png"
    photo.write_bytes(cv2.imencode(".png", np.full((40, 60, 3), 200, np.uint8))[1].tobytes())
    real_read, real_write = cv2.imread, cv2.imwrite
    monkeypatch.setattr(cv2, "imread", lambda p, *a: real_read(p, *a) if str(p).isascii() else None)
    monkeypatch.setattr(cv2, "imwrite", lambda p, *a: real_write(p, *a) if str(p).isascii() else False)
    image = load_sketch_image(photo)
    assert (image.width_px, image.height_px) == (60, 40)
    from sketch_ingest import prepare_harness_image
    from sketch_ingest.local_ai.runtime import encode_image_data_url

    assert prepare_harness_image(photo).oriented_bgr.size and encode_image_data_url(photo).startswith("data:image/png")


def test_the_text_reader_is_given_names_it_can_open(tmp_path, monkeypatch):
    folder = tmp_path / "José"
    folder.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(folder))
    seen = {}

    class Fake:
        returncode = 0

        def __init__(self, cmd, **kw):
            seen["cmd"], cwd = cmd, Path(kw.get("cwd") or ".")
            seen["names"] = (cwd / next(c for c in cmd if c.endswith("crops.txt"))).read_text(encoding="utf-8").split()
            seen["sizes"] = [(cwd / n).stat().st_size for n in seen["names"]]

        def communicate(self, timeout=None):
            return b"", b""

        def poll(self):
            return 0

    monkeypatch.setattr("sketch_ingest.label_ocr.subprocess.Popen", Fake)
    TesseractBatchRunner("tesseract").run([np.full((20, 30), 255, np.uint8)])
    assert all(n.isascii() for n in [*seen["names"], *seen["cmd"]]) and min(seen["sizes"]) > 0


# ---- Leaving the program -------------------------------------------------------------------------------


def test_leaving_while_a_long_job_runs_does_not_crash():
    code = """
import hashlib, sys, time
from PySide6.QtCore import QCoreApplication, QThread
from ui_desktop import worker_utils
class Long(QThread):
    def run(self):
        end = time.time() + 30
        while time.time() < end: hashlib.sha256(b"x" * 10**6)
app = QCoreApplication([])
job = Long(); job.start()
assert not worker_utils.release_worker(job, 50)
del job
worker_utils.leave_program(7, wait_ms=100)
"""
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=25,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert done.returncode == 7, done.stderr[-300:]
