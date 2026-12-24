"""Found in the review of everything since ``main``: ways to lose work, or to get a hole in an old place."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from cad_core.modeling import shell_ops
from cad_core.modeling.document import PartDocument
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.formulas import FormulaError, parse_formula
from cad_core.modeling.operations import get_indexed_faces, inspect_face
from cad_core.modeling.sizes import list_sizes, type_size
from cad_core.modeling.tool_edit import ToolSession
from sketch_ingest.solid_builder import build_solid_part
from sketch_ingest.solid_parts import FROM_END
from tests.test_solid_builder import bracket
from tests.test_tools_core import plate
from ui_desktop.app import create_application

ROOT = Path(__file__).resolve().parents[1]


def _survives(code: str) -> str:
    """Run ``code`` in a Python of its own: a crash of the kernel must not end the tests."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "tests")])}
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=240)
    assert done.returncode == 0, f"the program ended with {done.returncode}: {done.stderr[-400:]}"
    return done.stdout


# ---- Shell: a crash in the kernel must not end the program ---------------------------------------------


def test_a_shell_that_crashes_the_kernel_does_not_end_the_program():
    # a hole that just touches the side that is left open
    out = _survives(
        "from tests.test_tools_core import plate\n"
        "from cad_core.modeling.tool_edit import ToolSession\n"
        "doc = plate(holes=((28.0, 18.0),), dia=4.0)\n"
        "s = ToolSession(doc, 'shell'); s.click_face(5)\n"
        "r = s.update(thickness=3.0); print('alive', r.ok, r.message)\n"
        "s = ToolSession(plate(holes=()), 'shell'); s.click_face(5)\n"
        "print('next', s.update(thickness=3.0).ok)\n"
    )
    assert "alive" in out and "next True" in out  # and the next shell works again


def test_shells_are_the_same_with_and_without_the_helper(monkeypatch):
    solid = shell_ops._solids(plate(holes=((10.0, 10.0),)).rebuild().shape)[0]
    faces = [get_indexed_faces(solid)[3]]
    volumes = []
    for helper in (True, False):
        shell_ops._remembered.clear()
        if not helper:
            monkeypatch.setattr(shell_ops, "_in_helper", lambda *_a, **_k: shell_ops._NO_HELPER)
        volumes.append(shell_ops._volume(shell_ops.apply_shell(solid, faces, 2.0)))
    assert volumes[0] == pytest.approx(volumes[1], rel=1e-9)
    shell_ops._remembered.clear()


def test_a_shell_without_room_is_still_refused_in_plain_words():
    with pytest.raises(FeatureError, match="leave no room inside"):
        solid = shell_ops._solids(plate(holes=()).rebuild().shape)[0]
        shell_ops.apply_shell(solid, [get_indexed_faces(solid)[3]], 30.0)


# ---- Holes measured from the end of a leg --------------------------------------------------------------


def _hole_x(doc: PartDocument) -> list[float]:
    shape = doc.rebuild().shape
    infos = [inspect_face(shape, i) for i in range(len(get_indexed_faces(shape)))]
    return [round(i.centroid_mm[0], 3) for i in infos if i.surface_type == "Cylinder"]


def test_a_hole_measured_from_the_end_stays_when_the_end_is_drawn_again():
    part = bracket(0.0, [(35.0, 15.0)])
    part.sizes["lying_1_from_end"] = 50.0 - part.sizes.pop("lying_1_from_corner")
    part.choices["lying_1_measured"] = FROM_END
    doc = build_solid_part(part)
    assert _hole_x(doc) == [35.0]
    leg = next(r for r in list_sizes(doc) if r.label == "lying_leg")
    assert type_size(doc, leg.ref, "80", "mm").ok
    assert _hole_x(doc) == [65.0]
    # the end line is deleted and drawn again: the same place, another id
    old = doc.get_feature("sk_lying_end_holes").origin_ref.entity_id
    data = json.loads(json.dumps(doc.to_dict()))
    for f in data["features"]:
        if f["id"] == "sk_base":
            f["sketch"] = json.loads(json.dumps(f["sketch"]).replace(f'"{old}"', '"line_new"'))
    doc = PartDocument.from_dict(data)
    assert _hole_x(doc) == [65.0]  # it was 35 again, the place from when the part was made
    assert any("last known place" in s.warning for s in doc.last_build.feature_statuses)


# ---- Files ---------------------------------------------------------------------------------------------


def test_a_save_that_fails_halfway_keeps_the_old_file(tmp_path, monkeypatch):
    path = plate().save_json(tmp_path / "Teil ü 1.cadproj.json")
    before = path.read_bytes()
    real = Path.open

    def full_disk(self, mode="r", *a, **k):
        if "w" not in mode:
            return real(self, mode, *a, **k)
        file = real(self, mode, *a, **k)
        write = file.write
        file_write = lambda data: (write(data[: len(data) // 2]), file.flush(), (_ for _ in ()).throw(OSError(28, "No space left")))  # noqa: E731

        class Half:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                file.close()

            write = staticmethod(file_write)
            fileno, flush = file.fileno, file.flush

        return Half()

    monkeypatch.setattr(Path, "open", full_disk)
    with pytest.raises(OSError):
        plate(holes=()).save_json(path)
    monkeypatch.undo()
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == [path.name]  # and nothing is left lying around


@pytest.mark.parametrize("number", ["NaN", "Infinity", "1e999", "1e300"])
def test_a_file_with_a_number_that_is_no_size_is_refused(tmp_path, number):
    path = tmp_path / "damaged.cadproj.json"
    text = json.dumps(plate().to_dict())
    assert '"x": 30.0' in text
    path.write_text(text.replace('"x": 30.0', f'"x": {number}'), encoding="utf-8")
    with pytest.raises(ValueError, match="number"):
        PartDocument.load_json(path)


def test_a_file_that_cannot_be_opened_leaves_the_open_part_alone(tmp_path, monkeypatch):
    create_application([])
    from ui_desktop import main_window as mod

    window = mod.CadMainWindow(init_vtk=False)
    window.load_document(plate())
    window.document.name = "My unsaved part"
    data = plate(holes=()).to_dict()
    data["features"][0]["sketch"]["constraints"][0]["id"] = 7
    bad = tmp_path / "bad.cadproj.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    said = []
    monkeypatch.setattr(mod.QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(bad), ""))
    monkeypatch.setattr(mod.QMessageBox, "critical", lambda *a, **_k: said.append(a))
    volume = window._last_build.metrics.volume_mm3
    window._open_project()
    assert said and window.document.name == "My unsaved part"
    assert window._last_build.metrics.volume_mm3 == pytest.approx(volume)


# ---- Typing --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["5 İN", "5 ın"])
def test_a_unit_from_a_turkish_keyboard_is_refused_in_plain_words(text):
    with pytest.raises(FormulaError):
        parse_formula(text, "in")
