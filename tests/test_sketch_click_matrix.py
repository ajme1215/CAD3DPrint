"""Hardening 1: click-combination matrix for the sketcher (every tool x every pick combination).

Goal: normal clicking never leaves the sketch broken or red. A seeded sketch (rectangle tied to the origin,
a slanted line with one fixed end, a circle, an arc, H / V, Equal, Fix, a length and a diameter dimension)
is clicked with every tool (``SKETCH_TOOLS``), every constraint command (``CONSTRAINT_KINDS``) and every
single pick / ordered pair (/ triple where the tool takes 3 picks) of the targets

    endpoint (a free line end), center (circle center), line (the slanted line), edge (a second line: the
    rectangle's right side), circle (rim), arc, glyph (a constraint symbol), empty (blank canvas).

After each pick that produced an edit, the result must be either

* VALID: ``outcome.ok``, solver status not CONFLICTING, every coordinate finite, the saved sketch still
  solves, one more undo step, ``undo()`` restores the exact pre-edit sketch and ``redo()`` re-applies it, or
* a CLEAN REFUSAL: no exception, the sketch exactly as before (canonical JSON snapshot) and the undo depth
  unchanged (so a later undo still undoes the previous real step).

At the end of every sequence all committed steps are undone one by one (each restoring its exact state) and
redone. The GUI-free part drives ``SketchToolState.click`` and applies the actions to the session the way
``CadMainWindow._apply_sketch_action`` / ``_apply_modify`` / ``delete_sketch_selection`` do; the offscreen
part clicks a real ``CadMainWindow`` (glyph picking, constraint pick mode, preselect-then-command, the
right-click menu, Dimension through ``sketch_value_provider``, modify tools with a selection) and also checks
that a refused pick / dimension leaves no conflict highlight.

For the Dimension tool only the generic invariant is asserted here (which dimension a pick sequence produces
is covered by ``tests/test_dimension_pick_pairs.py``).
"""

from __future__ import annotations

import itertools
import json
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from cad_core import PartDocument
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch import draw_tools
from cad_core.sketch.annotations import constraint_glyphs, glyph_at
from cad_core.sketch.commands import ConstraintPick
from cad_core.sketch.editor import (
    CONSTRAINT_KINDS,
    ClickInfo,
    DimensionRequest,
    EditOutcome,
    SketchEditSession,
    _arc_geometry,
)
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchLine
from cad_core.sketch.solver import Sketch, SolveStatus
from cad_core.sketch.tool_state import (
    DIMENSION,
    MODIFY_TOOLS,
    SELECT,
    SKETCH_TOOLS,
    DimensionAction,
    DrawAction,
    ModifyAction,
    SelectAction,
    SketchToolState,
)

# Generated test set: part of the full run; `-m "not slow"` skips it for a quick check.
pytestmark = pytest.mark.slow

TARGETS = ("endpoint", "center", "line", "edge", "circle", "arc", "glyph", "empty")
# Window-level triples (slow) use points and lines only: what Symmetric takes
WINDOW_TRIPLE_TARGETS = ("endpoint", "center", "line", "edge")
# Window pick-mode pairs skip the circle center (a point like the endpoint; the GUI-free matrix has it)
WINDOW_PAIR_TARGETS = tuple(t for t in TARGETS if t != "center")
TOL_MM = 1.5  # GUI-free pick tolerance (the window's is 14 px at the current zoom)
GLYPH_MM = 2.0  # GUI-free glyph size (the window's is 12 px)
EMPTY_UV = (100.0, 75.0)


# ---------------------------------------------------------------------------
# The seeded sketch and the pick targets
# ---------------------------------------------------------------------------


def _build_seed() -> dict:
    s = SketchEditSession(SketchPlane.XY())
    rect = s.add_shape("rectangle", [ClickInfo((0.0, 0.0), snap_point_id="origin"), ClickInfo((40.0, 20.0))])
    line = s.add_shape("line", [ClickInfo((60.0, 0.0)), ClickInfo((80.0, 15.0))])
    circ = s.add_shape("circle", [ClickInfo((20.0, 50.0)), ClickInfo((28.0, 50.0))])
    arc = s.add_shape("arc", [ClickInfo((60.0, 50.0)), ClickInfo((80.0, 50.0)), ClickInfo((70.0, 58.0))])
    for out in (rect, line, circ, arc):
        assert out.ok, out.message
    line_id, circle_id, arc_id = line.entity_ids[0], circ.entity_ids[0], arc.entity_ids[0]
    sk = s.sketch
    ln = sk.entities[line_id]
    assert s.add_dimension(DimensionRequest("line_length", (rect.entity_ids[0],)), 40.0).ok
    assert s.add_dimension(DimensionRequest("diameter", (circle_id,)), 16.0).ok
    eq = s.add_constraint("equal", [circle_id, arc_id])
    assert eq.ok, eq.message
    assert s.add_constraint("fix", [ln.start_id]).ok
    return {
        "sketch": s.sketch.to_dict(),
        "line": line_id,
        "edge": rect.entity_ids[1],
        "rect_bottom": rect.entity_ids[0],
        "circle": circle_id,
        "arc": arc_id,
        "free_end": ln.end_id,
        "center": sk.entities[circle_id].center_id,
        "equal": eq.constraint_ids[0],
    }


SEED = _build_seed()
# Where each target was in the seeded sketch (used when an edit removed the geometry it was on)
_SEED_UV: dict[str, tuple[float, float]] = {}


def _target_uv(sk: Sketch, target: str, glyphs=None) -> tuple[float, float]:
    """Sketch-plane position of a pick target in the *current* sketch (geometry may have moved)."""
    if target == "empty":
        return EMPTY_UV
    if target == "endpoint" and SEED["free_end"] in sk.points:
        p = sk.points[SEED["free_end"]]
        return (p.x, p.y)
    if target == "center" and SEED["center"] in sk.points:
        p = sk.points[SEED["center"]]
        return (p.x, p.y)
    if target == "line" and isinstance(sk.entities.get(SEED["line"]), SketchLine):
        ln = sk.entities[SEED["line"]]
        a, b = sk.points[ln.start_id], sk.points[ln.end_id]
        return (a.x + 0.3 * (b.x - a.x), a.y + 0.3 * (b.y - a.y))  # off the midpoint (no midpoint snap)
    if target == "edge" and isinstance(sk.entities.get(SEED["edge"]), SketchLine):
        ln = sk.entities[SEED["edge"]]
        a, b = sk.points[ln.start_id], sk.points[ln.end_id]
        return (a.x + 0.3 * (b.x - a.x), a.y + 0.3 * (b.y - a.y))
    if target == "circle" and isinstance(sk.entities.get(SEED["circle"]), SketchCircle):
        c = sk.entities[SEED["circle"]]
        ctr = sk.points[c.center_id]
        return (ctr.x + c.radius * math.cos(math.radians(60)), ctr.y + c.radius * math.sin(math.radians(60)))
    if target == "arc" and isinstance(sk.entities.get(SEED["arc"]), SketchArc):
        (cx, cy), r, a0, sweep = _arc_geometry(sk, sk.entities[SEED["arc"]])
        ang = a0 + 0.35 * sweep  # off the quadrant at the top
        return (cx + r * math.cos(ang), cy + r * math.sin(ang))
    if target == "glyph":
        glyphs = constraint_glyphs(sk, GLYPH_MM) if glyphs is None else glyphs
        g = next((g for g in glyphs if g.constraint_id == SEED["equal"]), None)
        if g is not None:
            return g.pos
    return _SEED_UV[target]


_seed_sketch = Sketch.from_dict(json.loads(json.dumps(SEED["sketch"])))
_SEED_UV.update({t: _target_uv(_seed_sketch, t) for t in TARGETS})


def _fresh_session() -> SketchEditSession:
    return SketchEditSession(SketchPlane.XY(), Sketch.from_dict(json.loads(json.dumps(SEED["sketch"]))), name="Matrix")


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------


def _assert_sane(session: SketchEditSession, outcome: EditOutcome | None, what: str) -> None:
    """A committed edit left a valid, finite, still-solvable sketch."""
    sk = session.sketch
    if outcome is not None and outcome.solve is not None:
        assert outcome.solve.status != SolveStatus.CONFLICTING, f"{what}: committed a conflicting solve ({outcome.message})"
    for pid, p in sk.points.items():
        assert math.isfinite(p.x) and math.isfinite(p.y), f"{what}: point {pid} is not finite ({p.x}, {p.y})"
    for eid, ent in sk.entities.items():
        if isinstance(ent, SketchCircle):
            assert math.isfinite(ent.radius) and ent.radius > 0.0, f"{what}: circle {eid} radius {ent.radius}"
        for pid in sk.entity_point_ids(eid):
            assert pid in sk.points, f"{what}: entity {eid} refers to missing point {pid}"
    copy = Sketch.from_dict(json.loads(json.dumps(sk.to_dict())))
    res = copy.solve(max_nfev=session.max_nfev)
    assert res.status != SolveStatus.CONFLICTING, f"{what}: the committed sketch no longer solves ({res.message})"


class _Steps:
    """Committed snapshots of one click sequence, for the per-step and the final undo / redo checks."""

    def __init__(self, session: SketchEditSession) -> None:
        self.states = [session.snapshot()]

    def check_edit(self, session: SketchEditSession, before, depth: int, outcome: EditOutcome | None, what: str,
                   *, undo=None, redo=None) -> None:
        """Valid edit (one undo step; undo / redo exact) or clean refusal (nothing changed)."""
        undo = undo or session.undo
        redo = redo or session.redo
        after = session.snapshot()
        hist = session.history
        if outcome is not None and outcome.ok and after != before:
            assert hist.undo_depth == min(depth + 1, hist.limit), f"{what}: valid edit did not add exactly one undo step"
            _assert_sane(session, outcome, what)
            assert undo(), f"{what}: undo failed"
            assert session.snapshot() == before, f"{what}: undo did not restore the pre-edit sketch"
            assert redo(), f"{what}: redo failed"
            assert session.snapshot() == after, f"{what}: redo did not re-apply the edit"
            self.states.append(after)
        else:
            assert after == before, f"{what}: refused / no-op edit changed the sketch ({outcome and outcome.message})"
            assert hist.undo_depth == depth, f"{what}: refused / no-op edit changed the undo depth"

    def unwind(self, session: SketchEditSession, what: str, *, undo=None, redo=None) -> None:
        """Undo every committed step (each restores its exact state), then redo them all."""
        undo = undo or session.undo
        redo = redo or session.redo
        final = session.snapshot()
        assert final == self.states[-1], f"{what}: the sketch changed outside a committed edit"
        for state in reversed(self.states[:-1]):
            assert undo(), f"{what}: undo chain broke"
            assert session.snapshot() == state, f"{what}: undo chain restored a different sketch"
        assert not session.history.can_undo, f"{what}: more undo steps than committed edits"
        for _ in self.states[1:]:
            assert redo(), f"{what}: redo chain broke"
        assert session.snapshot() == final, f"{what}: redo chain did not end at the final sketch"


# ---------------------------------------------------------------------------
# GUI-free harness (mirrors CadMainWindow's action handling)
# ---------------------------------------------------------------------------


class _Harness:
    def __init__(self, tool: str, *, dim_mode: str = "provider") -> None:
        self.session = _fresh_session()
        # Dimension value entry: "provider" (CadMainWindow.sketch_value_provider: answered at once) or "inline"
        # (the in-canvas editor stays open; the next click closes it unanswered, Enter at the end commits)
        self.dim_mode = dim_mode
        self.open_dimension: DimensionRequest | None = None
        self.tools = SketchToolState(grid_step_mm=1.0, grid_snap=True)
        self.tools.set_tool(tool)
        self.selection: set[str] = set()
        self.sel_order: list[str] = []
        self.steps = _Steps(self.session)
        self.what = tool

    # -- picks ----------------------------------------------------------------

    def uv(self, target: str) -> tuple[float, float]:
        return _target_uv(self.session.sketch, target)

    def select(self, target: str, *, additive: bool = False) -> None:
        """A Select-tool click (glyphs first, like the window)."""
        uv = self.uv(target)
        cid = glyph_at(constraint_glyphs(self.session.sketch, GLYPH_MM), uv, 0.6 * TOL_MM)
        ref = cid if cid is not None else SketchToolState.select_target(self.session, uv, TOL_MM)
        self._apply(SelectAction(ref, additive=additive), f"select {target}")

    def click(self, target: str, *, shift: bool = False, ctrl: bool = False) -> None:
        what = f"{self.what}: click {target}"
        uv = self.uv(target)
        before = self.session.snapshot()
        self.tools.hover(self.session, uv, tol_mm=TOL_MM, shift=shift, ctrl=ctrl)
        assert self.session.snapshot() == before, f"{what}: hover changed the sketch"
        if self.tools.tool == SELECT:
            self.select(target, additive=ctrl)
            return
        self.open_dimension = None  # a click closes an open inline editor without answering it
        action = self.tools.click(self.session, uv, tol_mm=TOL_MM, shift=shift, ctrl=ctrl)
        self._apply(action, what)
        self.tools.hover(self.session, uv, tol_mm=TOL_MM, shift=shift, ctrl=ctrl)  # the window re-hovers

    def finish(self) -> None:
        """Enter (spline / polyline; commits an open inline dimension) then Esc: completes or drops the shape
        in progress."""
        if self.open_dimension is not None:
            request, self.open_dimension = self.open_dimension, None
            self._add_dimension(request, f"{self.what}: Enter commits {request.kind}")
        self._apply(self.tools.finish(self.session), f"{self.what}: finish")
        before = self.session.snapshot()
        self.tools.escape()
        assert self.session.snapshot() == before, f"{self.what}: Esc changed the sketch"

    def delete_selection(self) -> None:
        """Delete key (CadMainWindow.delete_sketch_selection)."""
        sk = self.session.sketch
        con_ids = {c.id for c in sk.constraints} & self.selection
        ent_ids = sorted(i for i in self.selection if i in sk.entities)
        if not ent_ids and not con_ids:
            return
        before, depth = self.session.snapshot(), self.session.history.undo_depth
        outcome = self.session.delete(entity_ids=ent_ids, constraint_ids=sorted(con_ids))
        self.selection.clear()
        self.steps.check_edit(self.session, before, depth, outcome, f"{self.what}: delete")

    # -- applying actions (as CadMainWindow._apply_sketch_action) -------------

    def _apply(self, action, what: str) -> None:
        session = self.session
        before, depth = session.snapshot(), session.history.undo_depth
        if action is None:
            assert session.snapshot() == before
            return
        if isinstance(action, SelectAction):
            if action.entity_id is None:
                if not action.additive:
                    self.selection.clear()
            elif action.additive:
                self.selection ^= {action.entity_id}
            else:
                self.selection = {action.entity_id}
            self.sel_order = [i for i in self.sel_order if i in self.selection]
            if action.entity_id in self.selection and action.entity_id not in self.sel_order:
                self.sel_order.append(action.entity_id)
            assert session.snapshot() == before, f"{what}: selecting changed the sketch"
            return
        if isinstance(action, DrawAction):
            outcome = session.add_shape(action.kind, list(action.clicks), dict(action.typed))
            self.tools.on_applied(session, action, outcome)
        elif isinstance(action, DimensionAction):
            if self.dim_mode == "inline":
                # the inline editor opens (replacing one left open by the previous pick): nothing is added yet
                session.current_measure_mm(action.request)
                self.open_dimension = action.request
                assert session.snapshot() == before, f"{what}: opening the dimension editor changed the sketch"
                return
            self._add_dimension(action.request, what)
            return
        else:
            assert isinstance(action, ModifyAction)
            outcome = self._modify(action)
        self.steps.check_edit(session, before, depth, outcome, f"{what} -> {type(action).__name__}")
        valid = set(session.sketch.entities) | set(session.sketch.points) | {c.id for c in session.sketch.constraints}
        self.selection &= valid  # _refresh_sketch_view drops stale selection

    def _add_dimension(self, request: DimensionRequest, what: str) -> None:
        """CadMainWindow.add_sketch_dimension / _on_inline_accepted: the value starts at the current measure
        (here: changed by 10 %); answering it ends the Dimension tool's follow-up pick."""
        session = self.session
        before, depth = session.snapshot(), session.history.undo_depth
        current = session.current_measure_mm(request)
        self.tools.end_dimension_pick()
        outcome = session.add_dimension(request, current * 1.1)
        self.steps.check_edit(session, before, depth, outcome, f"{what} -> {request.kind}")
        valid = set(session.sketch.entities) | set(session.sketch.points) | {c.id for c in session.sketch.constraints}
        self.selection &= valid

    def _modify(self, action: ModifyAction) -> EditOutcome:
        """CadMainWindow._apply_modify."""
        session = self.session
        value = float(action.value) if action.value is not None else 0.0
        if action.kind == "trim":
            return session.trim(action.target, action.pos)
        if action.kind == "extend":
            return session.extend(action.target, action.pos)
        if action.kind == "fillet":
            return session.fillet(action.target, value)
        if action.kind == "chamfer":
            return session.chamfer(action.target, value)
        if action.kind == "offset":
            ids = sorted(self.selection) if action.target in self.selection else session.chain_of(action.target)
            return session.offset(ids, value, action.pos)
        targets = [e for e in sorted(self.selection) if e != action.target]
        if not targets:
            return EditOutcome(False, "Mirror: select the geometry to mirror first, then click the axis line.")
        return session.mirror(targets, action.target)

    def done(self) -> None:
        self.steps.unwind(self.session, self.what)


# ---------------------------------------------------------------------------
# GUI-free matrix: tools
# ---------------------------------------------------------------------------


def _combos(n: int, targets: tuple[str, ...] = TARGETS) -> list[tuple[str, ...]]:
    return list(itertools.product(targets, repeat=n))


def _tool_cases() -> list:
    cases = []
    for tool in SKETCH_TOOLS:
        if tool in draw_tools.SKETCH_DRAW_TOOLS:
            need = draw_tools.draw_points_required(tool)
            lengths = [need] + ([3] if tool in draw_tools.MULTI_CLICK_TOOLS and need < 3 else [])
        else:
            lengths = [1, 2]  # select / modify / dimension: single picks and ordered pairs
        for n in lengths:
            for combo in _combos(n):
                cases.append(pytest.param(tool, combo, id=f"{tool}-{'+'.join(combo)}"))
    return cases


@pytest.mark.parametrize(("tool", "picks"), _tool_cases())
def test_tool_pick_matrix(tool: str, picks: tuple[str, ...]) -> None:
    h = _Harness(tool)
    h.what = f"{tool} {'+'.join(picks)}"
    if tool in ("mirror", "offset") and len(picks) == 2:
        # the usual order: select geometry first, then click with the tool
        h.tools.set_tool(SELECT)
        h.select(picks[0])
        h.tools.set_tool(tool)
        h.click(picks[1])
    else:
        for i, target in enumerate(picks):
            h.click(target, ctrl=(tool == SELECT and i > 0))
    if tool == SELECT:
        h.delete_selection()
    h.finish()
    h.done()


def _dimension_cases() -> list:
    cases = [pytest.param("shift", c, id=f"shift-{'+'.join(c)}") for c in _combos(1) + _combos(2)]
    cases += [pytest.param("inline", c, id=f"inline-{'+'.join(c)}") for c in _combos(1) + _combos(2) + _combos(3)]
    return cases


@pytest.mark.parametrize(("mode", "picks"), _dimension_cases())
def test_dimension_mode_pick_matrix(mode: str, picks: tuple[str, ...]) -> None:
    """Dimension with Shift held (the angle path), and with the inline editor left open between picks (the
    follow-up pick: a second curve turns into a distance; Enter at the end commits the last one). Generic
    invariant only."""
    h = _Harness(DIMENSION, dim_mode="inline" if mode == "inline" else "provider")
    h.what = f"dimension {mode} {'+'.join(picks)}"
    for target in picks:
        h.click(target, shift=(mode == "shift"))
    h.finish()
    h.done()


# ---------------------------------------------------------------------------
# GUI-free matrix: constraint commands (SketchEditSession.add_constraint)
# ---------------------------------------------------------------------------


def _constraint_cases() -> list:
    cases = []
    for kind in CONSTRAINT_KINDS:
        for n in (2, 3) if kind == "symmetric" else (2,):
            for combo in _combos(n):
                cases.append(pytest.param(kind, combo, id=f"{kind}-{'+'.join(combo)}"))
    return cases


@pytest.mark.parametrize(("kind", "picks"), _constraint_cases())
def test_constraint_command_matrix(kind: str, picks: tuple[str, ...]) -> None:
    """Picks resolved like Select clicks (a glyph -> its constraint id, empty space -> nothing), applied."""
    h = _Harness(SELECT)
    h.what = f"constraint {kind} {'+'.join(picks)}"
    refs = []
    for target in picks:
        uv = h.uv(target)
        cid = glyph_at(constraint_glyphs(h.session.sketch, GLYPH_MM), uv, 0.6 * TOL_MM)
        ref = cid if cid is not None else SketchToolState.select_target(h.session, uv, TOL_MM)
        if ref is not None:
            refs.append(ref)
    before, depth = h.session.snapshot(), h.session.history.undo_depth
    outcome = h.session.add_constraint(kind, refs)
    h.steps.check_edit(h.session, before, depth, outcome, f"{h.what} refs={refs}")
    h.done()


@pytest.mark.parametrize(("kind", "picks"), _constraint_cases())
def test_constraint_pick_mode_matrix(kind: str, picks: tuple[str, ...]) -> None:
    """"Tool first, then pick" (``ConstraintPick``, as CadMainWindow._constraint_pick_click): each pick is
    added or refused; a ready set is applied at once and picking starts over; Enter applies a complete set."""
    h = _Harness(SELECT)
    h.what = f"pick mode {kind} {'+'.join(picks)}"
    pick = ConstraintPick.start(h.session.sketch, kind, [])
    for target in picks:
        before, depth = h.session.snapshot(), h.session.history.undo_depth
        pick.try_add(h.session.sketch, SketchToolState.select_target(h.session, h.uv(target), TOL_MM))
        assert h.session.snapshot() == before and h.session.history.undo_depth == depth
        if pick.ready:
            outcome = h.session.add_constraint(kind, list(pick.refs))
            h.steps.check_edit(h.session, before, depth, outcome, f"{h.what}: apply {pick.refs}")
            pick = ConstraintPick(kind)
    if pick.complete:  # Enter
        before, depth = h.session.snapshot(), h.session.history.undo_depth
        outcome = h.session.add_constraint(kind, list(pick.refs))
        h.steps.check_edit(h.session, before, depth, outcome, f"{h.what}: Enter {pick.refs}")
    h.done()


def test_refusal_keeps_the_previous_step_undoable() -> None:
    """A refused edit after a real one: undo still undoes the real one (explicit, besides the matrix)."""
    h = _Harness("line")
    seed = h.session.snapshot()
    h.click("empty")
    h.click("endpoint")  # a real line from blank space to the free end
    assert h.session.history.undo_depth == 1
    after_line = h.session.snapshot()
    refused = h.session.add_constraint("horizontal", [SEED["circle"]])  # a circle cannot be horizontal
    assert not refused.ok and h.session.snapshot() == after_line and h.session.history.undo_depth == 1
    assert h.session.undo() and h.session.snapshot() == seed


# ---------------------------------------------------------------------------
# Offscreen CadMainWindow
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def win():
    from ui_desktop.app import create_application
    from ui_desktop.main_window import CadMainWindow

    create_application([])
    w = CadMainWindow(init_vtk=False)
    w.resize(1400, 900)
    w.viewport.vtk_widget.resize(1000, 700)
    w.load_document(PartDocument(name="Matrix"))
    w._quick_tips_closed = True
    w.sketch_value_provider = lambda request, current_mm: current_mm * 1.1
    w.sketch_cancel_confirm = lambda: True
    w._enter_sketch(_fresh_session(), "Matrix")  # the camera frames the seeded sketch once
    yield w
    w.cancel_sketch(confirm=False)
    w.close()


def _reset(w) -> None:
    """A fresh copy of the seeded sketch in the already-framed sketch view."""
    w.constraint_pick = None
    w.sketch_session = _fresh_session()
    w.sketch_selection.clear()
    w._sketch_sel_order.clear()
    w._sketch_conflict_ids = ()
    w.set_sketch_tool(SELECT)
    w._refresh_sketch_view()


def _win_click(w, target: str, *, ctrl: bool = False) -> None:
    sk = w.sketch_session.sketch
    uv = _target_uv(sk, target, glyphs=w.sketch_overlay.glyphs)
    x, y = w.display_point_for_uv(*uv)
    w.sketch_hover_display(x, y, False, ctrl)
    w.sketch_click_display(x, y, False, ctrl)


class _WinSteps(_Steps):
    """Window-level step checks: undo / redo through the window; refusals leave no stale red."""

    def __init__(self, w) -> None:
        super().__init__(w.sketch_session)
        self.w = w

    def run(self, action, what: str) -> None:
        w = self.w
        session = w.sketch_session
        before, depth = session.snapshot(), session.history.undo_depth
        conflict_before = w._sketch_conflict_ids
        w.last_sketch_outcome = None
        action()
        session = w.sketch_session
        outcome = w.last_sketch_outcome
        after = session.snapshot()
        if outcome is None:  # no edit attempted (a pick, a refused pick, a selection)
            assert after == before, f"{what}: the sketch changed without an edit"
            assert session.history.undo_depth == depth, f"{what}: undo depth changed without an edit"
            assert w._sketch_conflict_ids == conflict_before, f"{what}: a refused pick changed the conflict highlight"
            return
        if outcome.ok:
            assert w._sketch_conflict_ids == (), f"{what}: a valid edit left a conflict highlight"
        else:
            # a solver rollback may name constraints (red until the next edit); a refused edit must not
            # leave a highlight that names nothing
            assert after == before, f"{what}: rolled-back edit changed the sketch ({outcome.message})"
            if not outcome.conflict_ids:
                assert w._sketch_conflict_ids == (), f"{what}: refusal left a stale conflict highlight"
        self.check_edit(session, before, depth, outcome, what, undo=self._undo, redo=w.redo)

    def _undo(self) -> bool:
        ok = self.w.undo()
        assert self.w._sketch_conflict_ids == (), "undo left a conflict highlight"
        return ok

    def finish(self, what: str) -> None:
        self.unwind(self.w.sketch_session, what, undo=self._undo, redo=self.w.redo)


def _win_constraint_cases() -> list:
    cases = []
    for kind in CONSTRAINT_KINDS:
        # symmetric triples over a few targets here (the GUI-free pick-mode matrix has them all)
        combos = _combos(2, WINDOW_PAIR_TARGETS) + (_combos(3, WINDOW_TRIPLE_TARGETS) if kind == "symmetric" else [])
        for combo in combos:
            cases.append(pytest.param(kind, combo, id=f"{kind}-{'+'.join(combo)}"))
    return cases


@pytest.mark.parametrize(("kind", "picks"), _win_constraint_cases())
def test_window_constraint_pick_mode_matrix(win, kind: str, picks: tuple[str, ...]) -> None:
    """Constraint button with nothing selected (pick mode), then the picks; Esc ends the command."""
    _reset(win)
    steps = _WinSteps(win)
    what = f"pick mode {kind} {'+'.join(picks)}"
    steps.run(lambda: win.apply_sketch_constraint(kind), f"{what}: start")
    assert win.constraint_pick is not None and win.constraint_pick.kind == kind
    for target in picks:
        steps.run(lambda t=target: _win_click(win, t), f"{what}: pick {target}")
        assert win.constraint_pick is not None, f"{what}: pick mode ended on its own"
    before = win.sketch_session.snapshot()
    win.sketch_escape()
    assert win.constraint_pick is None and win.sketch_session.snapshot() == before
    steps.finish(what)


def test_window_redo_after_a_refusal_leaves_no_red(win) -> None:
    """Bug found by the matrix work: a rolled-back edit between Undo and Redo left its conflict highlight
    (red) on after Redo (Undo cleared it, Redo did not)."""
    _reset(win)
    steps = _WinSteps(win)
    steps.run(lambda: win.apply_sketch_constraint("fix"), "fix: start")  # pick mode
    steps.run(lambda: _win_click(win, "center"), "fix: pick center")  # applied: the circle center is fixed
    assert win.sketch_session.history.undo_depth == 1
    win.sketch_escape()
    assert win.undo()
    rect_bottom = SEED["rect_bottom"]
    refused = win._apply_constraint_refs("horizontal", [rect_bottom])  # already horizontal: redundant
    assert not refused.ok and refused.conflict_ids and win._sketch_conflict_ids  # red, as designed
    assert win.redo()
    assert win._sketch_conflict_ids == (), "redo left the refused edit's conflict highlight"
    steps.finish("redo after refusal")


@pytest.mark.parametrize(
    ("first", "second"), [pytest.param(a, b, id=f"{a}+{b}") for a, b in _combos(2)]
)
def test_window_select_then_command_matrix(win, first: str, second: str) -> None:
    """Select two things (glyphs select constraints), then every constraint command and Delete."""
    what = f"select {first}+{second}"
    _reset(win)
    steps = _WinSteps(win)
    steps.run(lambda: _win_click(win, first), f"{what}: click {first}")
    steps.run(lambda: _win_click(win, second, ctrl=True), f"{what}: ctrl+click {second}")
    seed = win.sketch_session.snapshot()
    selection, order = set(win.sketch_selection), list(win._sketch_sel_order)
    for command in (*CONSTRAINT_KINDS, "delete"):
        if win.sketch_session.snapshot() != seed:
            _reset(win)  # the previous command edited the sketch (its steps are checked): start over
        # the same selection again (as the two clicks above made it)
        win.sketch_selection, win._sketch_sel_order = set(selection), list(order)
        steps = _WinSteps(win)
        if command == "delete":
            steps.run(win.delete_sketch_selection, f"{what}: delete")
        else:
            steps.run(lambda k=command: win.apply_sketch_constraint(k), f"{what}: {command}")
            before = win.sketch_session.snapshot()
            win.sketch_escape()  # ends a pick mode the command may have started
            assert win.sketch_session.snapshot() == before
        steps.finish(f"{what}: {command}")


def _context_menu_cases() -> list:
    return [pytest.param(a, b, id=f"{a}+{b}") for a, b in _combos(2)]


@pytest.mark.parametrize(("first", "second"), _context_menu_cases())
def test_window_context_menu_matrix(win, first: str, second: str) -> None:
    """Click + Ctrl+click, right-click the second target, then every entry the menu offers (constraints,
    dimensions, Construction, Delete), and the pattern commands on that selection."""
    _reset(win)
    _win_click(win, first)
    _win_click(win, second, ctrl=True)
    uv = _target_uv(win.sketch_session.sketch, second, glyphs=win.sketch_overlay.glyphs)
    menu = win.build_sketch_context_menu(*win.display_point_for_uv(*uv))
    assert menu is not None
    skip = {"Finish Sketch", "Cancel Sketch", "Look At", "Select"}
    entries = [a.text() for a in menu.actions() if a.isEnabled() and a.text() and a.text() not in skip]
    seed = win.sketch_session.snapshot()
    selection, order = set(win.sketch_selection), list(win._sketch_sel_order)
    win.sketch_pattern_provider = lambda kind: {"count": 3, "dx_mm": 7.0, "dy_mm": 0.0, "angle_deg": 90.0}
    try:
        for entry in [*entries, "linear pattern", "circular pattern"]:
            what = f"menu {first}+{second}: {entry}"
            if win.sketch_session.snapshot() != seed:
                _reset(win)
            win.sketch_selection, win._sketch_sel_order = set(selection), list(order)
            steps = _WinSteps(win)
            if entry.endswith("pattern"):
                steps.run(lambda k=entry.split()[0]: win.sketch_pattern(k), what)
            else:
                act = next(a for a in win.build_sketch_context_menu().actions() if a.text() == entry)
                steps.run(act.trigger, what)
            win.sketch_escape()
            steps.finish(what)
    finally:
        win.sketch_pattern_provider = None


@pytest.mark.parametrize(
    ("tool", "first", "second"),
    [pytest.param(t, a, b, id=f"{t}-{a}+{b}") for t in (DIMENSION, "trim", "mirror", "offset") for a, b in _combos(2)],
)
def test_window_tool_pick_matrix(win, tool: str, first: str, second: str) -> None:
    """Dimension (value from ``sketch_value_provider``) and modify tools through the real window (the others
    run the same ``_apply_modify`` code in the GUI-free matrix). Mirror / offset: the first pick is a
    Select-tool selection, then the tool's pick."""
    _reset(win)
    steps = _WinSteps(win)
    what = f"window {tool} {first}+{second}"
    if tool in ("mirror", "offset"):
        steps.run(lambda: _win_click(win, first), f"{what}: select {first}")
        win.set_sketch_tool(tool)
        steps.run(lambda: _win_click(win, second), f"{what}: {tool} {second}")
    else:
        win.set_sketch_tool(tool)
        for target in (first, second):
            steps.run(lambda t=target: _win_click(win, t), f"{what}: {target}")
            if tool == DIMENSION:
                # a refused new dimension is a clean refusal: nothing drawn red
                assert win._sketch_conflict_ids == (), f"{what}: {target}: dimension left a conflict highlight"
    before = win.sketch_session.snapshot()
    win.sketch_escape()
    win.sketch_escape()
    assert win.sketch_session.snapshot() == before and win.sketch_tools.tool == SELECT
    steps.finish(what)
