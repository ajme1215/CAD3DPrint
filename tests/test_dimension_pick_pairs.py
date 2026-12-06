"""Dimension tool (D): which dimension a pair of picks makes, and clean refusal of conflicting dimensions.

Hand-test bug: Dimension tool, click a circle, then a line -> it dimensioned the line on its own (length) and
went red (conflict). Expected: circle then line = distance from the circle's CENTER to the line (the same as
clicking the center point), and line then circle likewise. A conflicting new dimension is refused cleanly:
the sketch is unchanged and nothing is drawn red.
"""

import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from cad_core import PartDocument
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.constraints import DiameterConstraint, DistanceConstraint, LineLengthConstraint, PointLineDistanceConstraint
from cad_core.sketch.editor import ClickInfo, DimensionRequest, SketchEditSession
from cad_core.sketch.tool_state import DimensionAction, SketchToolState
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow
from ui_desktop.sketch_mode import COLOR_CONFLICT

TOL = 1.0

# Pick positions on the seeded sketch (see _seeded): rims / mid-segments, away from any sketch point
LINE = (10.0, 0.1)  # bottom line (0, 0) - (40, 0)
LINE2 = (40.1, 30.0)  # vertical line (40, 10) - (40, 50)
CIRCLE = (20.0, 30.0)  # top of the circle centered (20, 25), r = 5
CIRCLE2 = (24.0, 60.0)  # right of the circle centered (20, 60), r = 4
ARC = (70.0 + 10.0 * math.cos(math.radians(60)), 10.0 + 10.0 * math.sin(math.radians(60)))  # center (70, 10)
POINT = (0.0, 50.0)  # the free point at the start of the short line (0, 50) - (5, 55)
EMPTY = (100.0, 100.0)


def _session() -> SketchEditSession:
    return SketchEditSession(SketchPlane.XY())


def _seeded() -> tuple[SketchEditSession, dict[str, str]]:
    s = _session()
    ids: dict[str, str] = {}

    def add(name: str, kind: str, *pts) -> None:
        out = s.add_shape(kind, [ClickInfo(p) for p in pts])
        assert out.ok, out.message
        ids[name] = out.entity_ids[0]

    add("line", "line", (0.0, 0.0), (40.0, 0.0))
    add("line2", "line", (40.0, 10.0), (40.0, 50.0))
    add("circle", "circle", (20.0, 25.0), (25.0, 25.0))
    add("circle2", "circle", (20.0, 60.0), (24.0, 60.0))
    add("arc", "arc", (80.0, 10.0), (60.0, 10.0), (70.0, 20.0))
    add("short", "line", POINT, (5.0, 55.0))
    sk = s.sketch
    ids["c1"] = sk.entities[ids["circle"]].center_id
    ids["c2"] = sk.entities[ids["circle2"]].center_id
    ids["ca"] = sk.entities[ids["arc"]].center_id
    ids["p"] = sk.entities[ids["short"]].start_id
    assert (sk.points[ids["ca"]].x, sk.points[ids["ca"]].y) == pytest.approx((70.0, 10.0), abs=1e-6)
    return s, ids


def _picks(s: SketchEditSession, *positions, shift_first: bool = False) -> list:
    t = SketchToolState()
    t.set_tool("dimension")
    return [t.click(s, pos, tol_mm=TOL, shift=shift_first and i == 0) for i, pos in enumerate(positions)]


# -- GUI-free: every pair ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "first, second, kind, refs",
    [
        (CIRCLE, LINE, "point_line_distance", ("c1", "line")),  # the hand-test bug
        (LINE, CIRCLE, "point_line_distance", ("c1", "line")),
        (ARC, LINE, "point_line_distance", ("ca", "line")),
        (LINE, ARC, "point_line_distance", ("ca", "line")),
        (CIRCLE, LINE2, "point_line_distance", ("c1", "line2")),
        (CIRCLE, CIRCLE2, "distance", ("c1", "c2")),
        (CIRCLE2, CIRCLE, "distance", ("c2", "c1")),
        (CIRCLE, ARC, "distance", ("c1", "ca")),
        (ARC, CIRCLE, "distance", ("ca", "c1")),
        (POINT, LINE, "point_line_distance", ("p", "line")),
        (POINT, CIRCLE, "distance", ("p", "c1")),
        (POINT, ARC, "distance", ("p", "ca")),
    ],
)
def test_pair_picks_make_the_center_distance(first, second, kind, refs):
    s, ids = _seeded()
    acts = _picks(s, first, second)
    assert isinstance(acts[-1], DimensionAction), acts
    assert acts[-1].request == DimensionRequest(kind, tuple(ids[r] for r in refs))
    # the measured value is the geometric center distance
    sk = s.sketch
    c = {"c1": (20.0, 25.0), "c2": (20.0, 60.0), "ca": (70.0, 10.0), "p": POINT}
    a = c[refs[0]]
    if kind == "distance":
        b = c[refs[1]]
        want = math.hypot(a[0] - b[0], a[1] - b[1])
    else:
        want = a[1] if refs[1] == "line" else abs(40.0 - a[0])
    assert s.current_measure_mm(acts[-1].request) == pytest.approx(want, abs=1e-6)
    # and it can be added: the sketch solves and the center moves to the new value
    before = s.snapshot()
    out = s.add_dimension(acts[-1].request, want + 3.0)
    assert out.ok, out.message
    assert s.current_measure_mm(acts[-1].request) == pytest.approx(want + 3.0, abs=1e-6)
    assert s.undo() and s.snapshot() == before
    assert len(sk.entities) == 6


def test_single_picks_and_fresh_starts():
    s, ids = _seeded()
    # single picks keep their old meaning
    assert _picks(s, LINE)[0].request == DimensionRequest("line_length", (ids["line"],))
    assert _picks(s, CIRCLE)[0].request == DimensionRequest("diameter", (ids["circle"],))
    assert _picks(s, ARC)[0].request == DimensionRequest("radius", (ids["arc"],))
    # line then line: the second line's length (Shift+click first = angle, unchanged)
    acts = _picks(s, LINE, LINE2)
    assert acts[1].request == DimensionRequest("line_length", (ids["line2"],))
    acts = _picks(s, LINE, LINE2, shift_first=True)
    assert acts[0] is None and acts[1].request == DimensionRequest("angle", (ids["line"], ids["line2"]))
    # the same curve twice: its own dimension again (no self-distance)
    assert _picks(s, CIRCLE, CIRCLE)[1].request == DimensionRequest("diameter", (ids["circle"],))
    # circle then a point: a fresh point pick (then point + point = distance as before)
    t = SketchToolState()
    t.set_tool("dimension")
    t.click(s, CIRCLE, tol_mm=TOL)
    assert t.click(s, POINT, tol_mm=TOL) is None and t.busy
    # empty space ends the follow-up: the next curve is dimensioned on its own
    acts = _picks(s, CIRCLE, EMPTY, LINE)
    assert acts[1] is None and acts[2].request == DimensionRequest("line_length", (ids["line"],))
    # once the window committed the first value, the next pick starts afresh
    t = SketchToolState()
    t.set_tool("dimension")
    assert t.click(s, CIRCLE, tol_mm=TOL).request.kind == "diameter"
    assert "center" in t.prompt()
    t.end_dimension_pick()
    assert t.click(s, LINE, tol_mm=TOL).request == DimensionRequest("line_length", (ids["line"],))
    # Esc / tool switch clear it too
    t.escape()
    t.set_tool("dimension")
    t.click(s, CIRCLE, tol_mm=TOL)
    t.set_tool("dimension")
    assert t.click(s, LINE, tol_mm=TOL).request.kind == "line_length"


def test_center_on_the_line_or_concentric_has_no_pair_distance():
    s = _session()
    line = s.add_shape("line", [ClickInfo((0.0, 0.0)), ClickInfo((40.0, 0.0))]).entity_ids[0]
    lp = s.sketch.entities[line].end_id
    # an arc whose center is held on the line's end point: center-to-line distance is always 0
    arc = s.add_shape("arc", [ClickInfo((50.0, 0.0)), ClickInfo((30.0, 0.0)), ClickInfo((40.0, 10.0))]).entity_ids[0]
    center = s.sketch.entities[arc].center_id
    out = s.add_constraint("coincident", [center, lp])
    assert out.ok, out.message
    on_arc = (40.0 + 10 * math.cos(math.radians(45)), 10 * math.sin(math.radians(45)))
    acts = _picks(s, on_arc, (20.0, 0.1))
    assert acts[0].request.kind == "radius"
    assert acts[1].request == DimensionRequest("line_length", (line,))  # not a zero distance
    acts = _picks(s, (20.0, 0.1), on_arc)
    assert acts[1].request == DimensionRequest("radius", (arc,))
    # concentric circles: the second circle's own diameter
    s2 = _session()
    c1 = s2.add_shape("circle", [ClickInfo((0.0, 0.0)), ClickInfo((10.0, 0.0))]).entity_ids[0]
    c2 = s2.add_shape("circle", [ClickInfo((0.0, 0.0)), ClickInfo((5.0, 0.0))]).entity_ids[0]
    acts = _picks(s2, (0.0, 10.0), (0.0, 5.0))
    assert acts[0].request == DimensionRequest("diameter", (c1,))
    assert acts[1].request == DimensionRequest("diameter", (c2,))


# -- clean refusal ---------------------------------------------------------------------------------


def test_conflicting_center_distance_is_refused_with_the_sketch_unchanged():
    s, ids = _seeded()
    first = _picks(s, CIRCLE, LINE)[-1].request
    assert s.add_dimension(first, 25.0).ok
    depth = s.history.undo_depth
    before = s.snapshot()
    # a second center-to-line distance on the same pair, with another value: conflicting
    out = s.add_dimension(first, 30.0)
    assert not out.ok
    assert s.snapshot() == before and s.history.undo_depth == depth
    assert s.current_measure_mm(first) == pytest.approx(25.0, abs=1e-6)
    # ...and with the same value: redundant, also refused
    out = s.add_dimension(first, 25.0)
    assert not out.ok and s.snapshot() == before
    # undo still undoes the last real step
    assert s.undo() and not any(isinstance(c, PointLineDistanceConstraint) for c in s.sketch.constraints)


# -- the window (the real hand-test path: no value provider, inline editor) ---------------------------


def _window() -> CadMainWindow:
    create_application([])
    win = CadMainWindow(init_vtk=False)
    win.resize(1400, 900)
    win.viewport.vtk_widget.resize(1000, 700)
    win.load_document(PartDocument(name="Pairs"))
    win._act_new_sketch["XY"].trigger()
    assert win.sketch_state == "editing"
    return win


def _click(win: CadMainWindow, u: float, v: float, *, shift: bool = False) -> None:
    x, y = win.display_point_for_uv(u, v)
    win.sketch_click_display(x, y, shift, False)


def _draw(win: CadMainWindow, tool: str, *pts) -> str:
    before = set(win.sketch_session.sketch.entities)
    win.set_sketch_tool(tool)
    for p in pts:
        _click(win, *p)
    new = [e for e in win.sketch_session.sketch.entities if e not in before]
    assert new, tool
    return new[0]


def test_window_circle_then_line_dimensions_the_center_distance_and_refuses_conflicts():
    win = _window()
    sk = lambda: win.sketch_session.sketch  # noqa: E731
    line = _draw(win, "line", (0.3, 0.2), (40.0, 0.0))
    circle = _draw(win, "circle", (20.0, 25.0), (25.0, 25.0))
    center = sk().entities[circle].center_id
    ed = win.inline_editor
    assert win.sketch_value_provider is None

    # line length first (the hand test had the line dimensioned already)
    win.set_sketch_tool("dimension")
    _click(win, 20.0, 0.0)
    assert ed.is_open and ed.context[1].kind == "line_length"
    ed.setText("40")
    ed.returnPressed.emit()
    assert any(isinstance(c, LineLengthConstraint) for c in sk().constraints)

    # circle, then line: the open diameter editor turns into the center-to-line distance
    _click(win, 20.0, 30.0)
    assert ed.is_open and ed.context[1] == DimensionRequest("diameter", (circle,))
    _click(win, 10.0, 0.0)
    assert ed.is_open and ed.context[1] == DimensionRequest("point_line_distance", (center, line))
    assert ed.text() == "25"
    ed.setText("30")
    ed.returnPressed.emit()
    assert win.last_sketch_outcome.ok, win.last_sketch_outcome.message
    assert sk().points[center].y == pytest.approx(30.0, abs=1e-6)
    # the discarded diameter editor added nothing: one length + one center distance
    assert sum(isinstance(c, LineLengthConstraint) for c in sk().constraints) == 1
    assert not any(isinstance(c, DiameterConstraint) for c in sk().constraints)
    assert win.sketch_overlay.conflict.line_count == 0

    # after Enter the next pick starts afresh: line alone = its length again
    _click(win, 10.0, 0.0)
    assert ed.context[1].kind == "line_length"
    win.sketch_escape()  # cancels the editor; the next pick starts afresh too
    assert not ed.is_open

    # line then circle with a conflicting value: refused cleanly, nothing red, sketch unchanged
    before = win.sketch_session.snapshot()
    depth = win.sketch_session.history.undo_depth
    _click(win, 10.0, 0.0)
    _click(win, 20.0, 35.0)  # top of the circle (now centered at y = 30)
    assert ed.context[1] == DimensionRequest("point_line_distance", (center, line))
    ed.setText("12")
    ed.returnPressed.emit()
    out = win.last_sketch_outcome
    assert not out.ok and "sketch is unchanged" in out.message
    assert win.sketch_session.snapshot() == before and win.sketch_session.history.undo_depth == depth
    assert win.sketch_overlay.conflict.line_count == 0 and COLOR_CONFLICT not in win.sketch_overlay.label_colors
    assert "EF5350" not in win.sketch_panel.status_label.styleSheet()

    # circle, then circle: center-to-center distance
    other = _draw(win, "circle", (80.0, 30.0), (84.0, 30.0))
    win.set_sketch_tool("dimension")
    _click(win, 20.0, 35.0)
    _click(win, 84.0, 30.0)
    assert ed.context[1] == DimensionRequest("distance", (center, sk().entities[other].center_id))
    ed.setText("70")
    ed.returnPressed.emit()
    assert win.last_sketch_outcome.ok, win.last_sketch_outcome.message
    assert any(isinstance(c, DistanceConstraint) for c in sk().constraints)
    # undo works through all of it
    win.undo()
    assert not any(isinstance(c, DistanceConstraint) for c in sk().constraints)
    win.close()


def test_window_value_provider_commits_each_pick_separately():
    """With a value provider (scripts / tests) every pick's value is committed at once, so the next
    curve gets its own dimension (no center distance)."""
    win = _window()
    line = _draw(win, "line", (0.3, 0.2), (40.0, 0.0))
    circle = _draw(win, "circle", (20.0, 25.0), (25.0, 25.0))
    asked = []
    win.sketch_value_provider = lambda req, cur: asked.append(req) or cur
    win.set_sketch_tool("dimension")
    _click(win, 20.0, 30.0)
    _click(win, 10.0, 0.0)
    assert [r.kind for r in asked] == ["diameter", "line_length"]
    assert asked[1].refs == (line,) and asked[0].refs == (circle,)
    win.close()
