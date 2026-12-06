"""Regression tests for the /code-review findings on 583c6c4..HEAD (hardening pass before Phase 3B)."""

from __future__ import annotations

import math
import subprocess

import numpy as np
import pytest

from cad_core.modeling.planes import SketchPlane
from cad_core.sketch import solver as solver_mod
from cad_core.sketch.constraints import AngleConstraint, DirectionAngleConstraint, FixedRadiusConstraint
from cad_core.sketch.editor import ClickInfo, DimensionRequest, SketchEditSession, entity_polyline
from cad_core.sketch.solver import Sketch, SolveResult
from sketch_ingest import label_ocr
from sketch_ingest.pipeline import SketchToCadBinder


def _session() -> SketchEditSession:
    return SketchEditSession(SketchPlane.XY())


def _shape(s: SketchEditSession, kind: str, *pts, typed=None) -> str:
    out = s.add_shape(kind, [ClickInfo(p) for p in pts], typed)
    assert out.ok, out.message
    return out.entity_ids[0]


def test_fix_on_a_circle_also_locks_its_radius():
    """Fix on a circle locked only its center: the circle could still be resized."""
    s = _session()
    circle = _shape(s, "circle", (10.0, 10.0), (15.0, 10.0))
    out = s.add_constraint("fix", [circle])
    assert out.ok, out.message
    assert any(isinstance(c, FixedRadiusConstraint) and c.entity_id == circle for c in s.sketch.constraints)
    dof = s.dof_analysis()
    assert circle not in dof.free_radius_ids and dof.dof == 0
    before = s.snapshot()
    assert not s.add_dimension(DimensionRequest("diameter", (circle,)), 20.0).ok  # cannot be resized now
    assert s.snapshot() == before


def test_edits_stay_possible_on_a_sketch_stored_at_a_looser_residual(monkeypatch):
    """The 1e-6 mm acceptance gate must not lock a sketch that only solves to (say) 2e-5 mm -- older saves and
    imports were accepted up to the 1e-4 mm CONFLICTING threshold."""
    real_solve = solver_mod.Sketch.solve

    def loose_solve(self, *args, **kwargs):
        res = real_solve(self, *args, **kwargs)
        loose = SolveResult(res.status, res.dof, max(res.max_residual_mm, 2e-5), res.iterations, res.message)
        self.last_solve = loose
        return loose

    s0 = _session()
    _shape(s0, "line", (0.0, 0.0), (20.0, 0.0))
    monkeypatch.setattr(solver_mod.Sketch, "solve", loose_solve)
    s = SketchEditSession(SketchPlane.XY(), s0.sketch)
    assert s.last_solve is not None and s.last_solve.max_residual_mm == pytest.approx(2e-5)
    out = s.add_shape("line", [ClickInfo((50.0, 50.0)), ClickInfo((70.0, 60.0))])
    assert out.ok, out.message


def test_a_dimension_that_does_not_fit_its_references_is_refused_cleanly():
    """An angle dimension on a circle passed mutate() and failed later in solve(): the constraint stayed in the
    sketch and every later solve raised."""
    s = _session()
    line = _shape(s, "line", (0.0, 0.0), (20.0, 0.0))
    circle = _shape(s, "circle", (10.0, 10.0), (15.0, 10.0))
    before = s.snapshot()
    out = s.add_dimension(DimensionRequest("angle", (circle, line)), 30.0)
    assert not out.ok
    assert s.snapshot() == before
    assert not any(isinstance(c, AngleConstraint) for c in s.sketch.constraints)
    assert s.add_shape("line", [ClickInfo((40.0, 0.0)), ClickInfo((60.0, 5.0))]).ok  # still editable


@pytest.mark.parametrize("value", [0.0, -30.0])
def test_angle_to_x_can_be_set_to_zero_or_negative(value):
    s = _session()
    _shape(s, "line", (0.0, 0.0), (20.0, 10.0), typed={"length": 20.0, "angle": 25.0})
    ang = next(c for c in s.sketch.constraints if isinstance(c, DirectionAngleConstraint))
    out = s.set_dimension_value(ang.id, value)
    assert out.ok, out.message
    assert ang.angle.degrees == pytest.approx(value)
    # lengths still must be positive
    length = next(c for c in s.dimensions())
    assert not s.set_dimension_value(length.id, 0.0).ok


def test_move_to_origin_includes_an_arc_bulging_below_its_points():
    sk = Sketch()
    start, end, ctr = sk.add_point(0.0, 10.0), sk.add_point(20.0, 10.0), sk.add_point(10.0, 10.0)
    arc = sk.add_arc(ctr, start, end, ccw=True)  # 0 -> 180 deg ccw from the right end... either way one half bulges
    polyline = entity_polyline(sk, arc.id)
    assert min(y for _, y in polyline) < 10.0 - 1e-6 or max(y for _, y in polyline) > 10.0 + 1e-6
    SketchToCadBinder._move_to_origin(sk)
    pts = entity_polyline(sk, arc.id)
    assert min(x for x, _ in pts) == pytest.approx(0.0, abs=1e-9)
    assert min(y for _, y in pts) == pytest.approx(0.0, abs=1e-9)


class _FakeProc:
    def __init__(self, hang: bool) -> None:
        self.hang = hang
        self.killed = False

    def poll(self):
        return None if self.hang and not self.killed else 0

    def kill(self) -> None:
        self.killed = True

    def communicate(self, timeout=None):
        if self.hang and not self.killed:
            raise subprocess.TimeoutExpired("tesseract", timeout)
        return (b"", b"")


def test_tesseract_batch_kills_started_processes_when_a_later_launch_fails(monkeypatch):
    started: list[_FakeProc] = []

    def popen(*args, **kwargs):
        if started:
            raise OSError("bad tessdata path")
        started.append(_FakeProc(hang=True))
        return started[-1]

    monkeypatch.setattr(label_ocr.subprocess, "Popen", popen)
    runner = label_ocr.TesseractBatchRunner("tesseract", timeout_s=5.0)
    img = np.zeros((10, 10), np.uint8)
    with pytest.raises(OSError):
        runner.run([img], (("a", ("--psm", "7")), ("b", ("--psm", "8"))))
    assert started and started[0].killed


def test_tesseract_batch_shares_one_deadline(monkeypatch):
    """Hung configs used to be waited for one after another (configs x timeout_s); they run in parallel."""
    timeouts: list[float] = []
    procs: list[_FakeProc] = []
    clock = [100.0]

    class Recording(_FakeProc):
        def communicate(self, timeout=None):
            if timeout is not None:
                timeouts.append(timeout)
                clock[0] += timeout  # a hung process uses up its whole wait
            return super().communicate(timeout)

    monkeypatch.setattr(label_ocr.time, "monotonic", lambda: clock[0])

    def popen(*args, **kwargs):
        procs.append(Recording(hang=True))
        return procs[-1]

    monkeypatch.setattr(label_ocr.subprocess, "Popen", popen)
    runner = label_ocr.TesseractBatchRunner("tesseract", timeout_s=3.0)
    out = runner.run([np.zeros((10, 10), np.uint8)], (("a", ()), ("b", ()), ("c", ())))
    assert all(p.killed for p in procs) and set(out) == {"a", "b", "c"}
    assert timeouts[0] == pytest.approx(3.0) and sum(timeouts) == pytest.approx(3.0)  # not 3 x 3 s
