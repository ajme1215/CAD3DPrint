"""Hardening 2: seeded random-action test of the GUI-free sketch editor (no Qt / VTK).

Drives ``SketchEditSession`` + ``SketchToolState`` the way ``CadMainWindow`` does (``_apply_sketch_action`` /
``_apply_modify``, the constraint / dimension / delete / construction / pattern commands, undo / redo, Esc) with
random tool switches, clicks biased toward existing points / lines / circles / arcs (and empty space), typed HUD
values, constraints on random references and random dimension values, starting from several seeded sketches.

Every run is reproducible: each test case owns a ``random.Random(seed)``; a failure names the seed, the step,
the action and the last few actions. Invariants checked after EVERY step:

* no exception escapes;
* the live sketch equals the session's committed undo state, every coordinate is finite, every reference
  resolves, and the committed sketch solves again (not CONFLICTING) without moving beyond a tiny tolerance;
* a refused edit (``outcome.ok`` False) leaves the sketch exactly as it was and the undo / redo depths unchanged;
* undo / redo give back exactly the states this test recorded for the committed edits.
"""

from __future__ import annotations

import json
import math
import random
import traceback
from dataclasses import dataclass, field

import pytest

from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.constraints import (
    DirectionAngleConstraint,
    FixedPointConstraint,
    HorizontalConstraint,
    MidpointConstraint,
    PerpendicularConstraint,
)
from cad_core.sketch.editor import (
    CONSTRAINT_KINDS,
    ORIGIN_POINT_ID,
    ClickInfo,
    DimensionRequest,
    EditOutcome,
    SketchEditSession,
    constraint_references,
    dimension_value,
)
from cad_core.sketch.entities import SketchArc, SketchCircle, SketchLine
from cad_core.sketch.solver import Sketch, SolveStatus
from cad_core.sketch.tool_state import (
    SKETCH_TOOLS,
    DimensionAction,
    DrawAction,
    ModifyAction,
    SelectAction,
    SketchToolState,
)

# Generated test set: part of the full run; `-m "not slow"` skips it for a quick check.
pytestmark = pytest.mark.slow

N_SEEDS = 10
N_STEPS = 50  # 10 x 50 = 500 random actions
TOL_MM = 1.0  # pick tolerance (mm) handed to the tool state, as the viewport does at a normal zoom
RESOLVE_MOVE_TOL_MM = 1e-4  # re-solving a committed sketch may not move a point further than this (0.1 um)
COORD_LIMIT_MM = 1e7


# ---------------------------------------------------------------------------
# Seed sketches
# ---------------------------------------------------------------------------


def _ok(out: EditOutcome) -> EditOutcome:
    assert out.ok, out.message
    return out


def _line_pts(s: SketchEditSession, eid: str) -> tuple[str, str]:
    ln = s.sketch.entities[eid]
    return ln.start_id, ln.end_id


def _seed_rect_dims(s: SketchEditSession) -> None:
    """Free rectangle with a width and a height dimension (2 DOF left: its position)."""
    ids = _ok(s.add_shape("rectangle", [ClickInfo((10.0, 10.0)), ClickInfo((50.0, 35.0))])).entity_ids
    _ok(s.add_dimension(DimensionRequest("line_length", (ids[0],)), 40.0))
    _ok(s.add_dimension(DimensionRequest("line_length", (ids[1],)), 25.0))


def _seed_circle_arc_lines(s: SketchEditSession) -> None:
    """Open U of two lines closed by a 3-point arc, plus a circle inside."""
    l1 = _ok(s.add_shape("line", [ClickInfo((-30.0, -10.0)), ClickInfo((30.0, -10.0))])).entity_ids[0]
    _, e1 = _line_pts(s, l1)
    l2 = _ok(s.add_shape("line", [ClickInfo((30.0, -10.0), snap_point_id=e1), ClickInfo((30.0, 20.0))])).entity_ids[0]
    _, e2 = _line_pts(s, l2)
    s1, _ = _line_pts(s, l1)
    _ok(s.add_shape("arc", [ClickInfo((30.0, 20.0), snap_point_id=e2), ClickInfo((-30.0, 20.0)), ClickInfo((0.0, 35.0))]))
    _ok(s.add_shape("line", [ClickInfo((-30.0, -10.0), snap_point_id=s1), ClickInfo((-30.0, 5.0))]))
    _ok(s.add_shape("circle", [ClickInfo((0.0, 5.0)), ClickInfo((6.0, 5.0))]))


def _seed_slot(s: SketchEditSession) -> None:
    """A slot plus a small circle at the origin."""
    _ok(s.add_shape("slot", [ClickInfo((0.0, 0.0)), ClickInfo((30.0, 0.0), hv="h"), ClickInfo((30.0, 6.0))]))
    _ok(s.add_shape("circle", [ClickInfo((15.0, 20.0)), ClickInfo((18.0, 20.0))]))


def _seed_polyline_fillet(s: SketchEditSession) -> None:
    """Open polyline of three lines with a filleted corner."""
    a = _ok(s.add_shape("polyline", [ClickInfo((0.0, 0.0)), ClickInfo((40.0, 0.0))])).entity_ids[0]
    _, ea = _line_pts(s, a)
    b = _ok(s.add_shape("polyline", [ClickInfo((40.0, 0.0), snap_point_id=ea), ClickInfo((40.0, 30.0))])).entity_ids[0]
    _, eb = _line_pts(s, b)
    _ok(s.add_shape("polyline", [ClickInfo((40.0, 30.0), snap_point_id=eb), ClickInfo((10.0, 30.0))]))
    _ok(s.fillet(ea, 5.0))


def _seed_partly_constrained(s: SketchEditSession) -> None:
    """Rectangle on the origin with only its width set, a circle with a diameter, a free slanted line."""
    ids = _ok(
        s.add_shape("rectangle", [ClickInfo((0.0, 0.0), snap_point_id=ORIGIN_POINT_ID), ClickInfo((50.0, 30.0))])
    ).entity_ids
    _ok(s.add_dimension(DimensionRequest("line_length", (ids[0],)), 50.0))
    circ = _ok(s.add_shape("circle", [ClickInfo((25.0, 15.0)), ClickInfo((30.0, 15.0))])).entity_ids[0]
    _ok(s.add_dimension(DimensionRequest("diameter", (circ,)), 10.0))
    _ok(s.add_shape("line", [ClickInfo((-20.0, 0.0)), ClickInfo((-5.0, 25.0))]))


def _seed_fully_constrained(s: SketchEditSession) -> None:
    """Rectangle on the origin with width and height: 0 DOF."""
    ids = _ok(
        s.add_shape("rectangle", [ClickInfo((0.0, 0.0), snap_point_id=ORIGIN_POINT_ID), ClickInfo((40.0, 20.0))])
    ).entity_ids
    _ok(s.add_dimension(DimensionRequest("line_length", (ids[0],)), 40.0))
    _ok(s.add_dimension(DimensionRequest("line_length", (ids[1],)), 20.0))
    assert s.dof_analysis().dof == 0


SEED_SKETCHES = (
    _seed_rect_dims,
    _seed_circle_arc_lines,
    _seed_slot,
    _seed_polyline_fillet,
    _seed_partly_constrained,
    _seed_fully_constrained,
)


def _seeded_session(seed: int) -> SketchEditSession:
    s = SketchEditSession(SketchPlane.XY())
    SEED_SKETCHES[seed % len(SEED_SKETCHES)](s)
    # The fuzz run starts from a clean history: the seed sketch is the base state
    s.history.reset(s.snapshot("Seed"))
    return s


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------


def _coords(sk: Sketch) -> dict[str, tuple[float, ...]]:
    out: dict[str, tuple[float, ...]] = {pid: (p.x, p.y) for pid, p in sk.points.items()}
    for eid, e in sk.entities.items():
        if isinstance(e, SketchCircle):
            out[eid] = (e.radius,)
    return out


def check_integrity(sk: Sketch, where: str) -> None:
    """Finite coordinates and no dangling references."""
    for key, vals in _coords(sk).items():
        assert all(math.isfinite(v) and abs(v) < COORD_LIMIT_MM for v in vals), f"{where}: {key} not finite: {vals}"
    for eid in sk.entities:
        for pid in sk.entity_point_ids(eid):
            assert pid in sk.points, f"{where}: entity {eid} uses missing point {pid}"
    ids = [c.id for c in sk.constraints]
    assert len(ids) == len(set(ids)), f"{where}: duplicate constraint ids {ids}"
    for c in sk.constraints:
        pts, ents = constraint_references(c)
        assert pts <= set(sk.points), f"{where}: {c.id} refers to missing points {pts - set(sk.points)}"
        assert ents <= set(sk.entities), f"{where}: {c.id} refers to missing entities {ents - set(sk.entities)}"


def check_solves(snapshot_data: str, where: str) -> None:
    """The committed sketch solves again (not CONFLICTING) without moving."""
    sk = Sketch.from_dict(json.loads(snapshot_data))
    before = _coords(sk)
    res = sk.solve(max_nfev=300)
    assert res.status != SolveStatus.CONFLICTING, f"{where}: committed sketch does not solve: {res.message}"
    after = _coords(sk)
    moved = max((abs(a - b) for k in before for a, b in zip(before[k], after[k])), default=0.0)
    assert moved <= RESOLVE_MOVE_TOL_MM, f"{where}: re-solving the committed sketch moved geometry by {moved:.3g} mm"


# ---------------------------------------------------------------------------
# The driver
# ---------------------------------------------------------------------------


@dataclass
class Fuzzer:
    seed: int
    rng: random.Random
    session: SketchEditSession
    tools: SketchToolState = field(default_factory=SketchToolState)
    selection: list[str] = field(default_factory=list)  # click order, like the window's selection order
    states: list[str] = field(default_factory=list)  # committed states (model of the undo history)
    cur: int = 0
    log: list[str] = field(default_factory=list)
    step: int = 0

    def __post_init__(self) -> None:
        self.states = [self.session.snapshot().data]
        self.cur = 0

    # -- helpers -------------------------------------------------------------------

    @property
    def sk(self) -> Sketch:
        return self.session.sketch

    def where(self) -> str:
        tail = "\n    ".join(self.log[-8:])
        return f"seed={self.seed} step={self.step} action={self.log[-1] if self.log else '-'}\n  last actions:\n    {tail}"

    def note(self, text: str) -> None:
        self.log.append(f"[{self.step}] {text}")

    def _bbox(self) -> tuple[float, float, float, float]:
        xs = [p.x for p in self.sk.points.values()] or [0.0]
        ys = [p.y for p in self.sk.points.values()] or [0.0]
        return min(xs) - 15.0, min(ys) - 15.0, max(xs) + 15.0, max(ys) + 15.0

    def random_pos(self) -> tuple[float, float]:
        """A cursor position biased toward existing geometry (points, lines, circle / arc rims), else empty space."""
        rng, sk = self.rng, self.sk
        r = rng.random()
        jitter = rng.choice([0.0, 0.0, 0.2, 0.6, 2.0])

        def jit(x: float, y: float) -> tuple[float, float]:
            return (x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter))

        pts = list(sk.points.values())
        lines = [e for e in sk.entities.values() if isinstance(e, SketchLine)]
        curves = [e for e in sk.entities.values() if isinstance(e, (SketchCircle, SketchArc))]
        if r < 0.35 and pts:
            p = rng.choice(pts)
            return jit(p.x, p.y)
        if r < 0.6 and lines:
            ln = rng.choice(lines)
            a, b = sk.points[ln.start_id], sk.points[ln.end_id]
            t = rng.choice([0.5, rng.random(), rng.uniform(-0.3, 1.3)])
            return jit(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y))
        if r < 0.78 and curves:
            e = rng.choice(curves)
            c = sk.points[e.center_id]
            if isinstance(e, SketchCircle):
                rad = e.radius
            else:
                s = sk.points[e.start_id]
                rad = math.hypot(s.x - c.x, s.y - c.y)
            ang = rng.uniform(0.0, 2.0 * math.pi)
            return jit(c.x + rad * math.cos(ang), c.y + rad * math.sin(ang))
        x0, y0, x1, y1 = self._bbox()
        return (rng.uniform(x0, x1), rng.uniform(y0, y1))

    def random_refs(self, n: int) -> list[str]:
        pool = list(self.sk.points) + list(self.sk.entities)
        if not pool:
            return []
        return [self.rng.choice(pool) for _ in range(n)]

    def plausible_refs(self, kind: str) -> list[str]:
        """References of the right types for a constraint kind (when the sketch has them)."""
        rng, sk = self.rng, self.sk
        pts = list(sk.points)
        lines = [e for e, ent in sk.entities.items() if isinstance(ent, SketchLine)]
        curves = [e for e, ent in sk.entities.items() if isinstance(ent, (SketchCircle, SketchArc))]
        centered = [e for e, ent in sk.entities.items() if hasattr(ent, "center_id")]

        def some(items: list[str], n: int) -> list[str]:
            return rng.sample(items, n) if len(items) >= n else []

        if kind == "coincident":
            return rng.choice([some(pts, 2), some(pts, 1) + some(lines + curves, 1)])
        if kind in ("horizontal", "vertical"):
            return rng.choice([some(lines, 1), some(lines, 2), some(pts, 2)])
        if kind in ("parallel", "perpendicular"):
            return some(lines, 2)
        if kind == "tangent":
            return rng.choice([some(lines, 1) + some(curves, 1), some(curves, 2)])
        if kind == "equal":
            return rng.choice([some(lines, 2), some(curves, 2)])
        if kind == "concentric":
            return some(centered, 2)
        if kind == "midpoint":
            return some(pts, 1) + some(lines, 1)
        if kind == "fix":
            return rng.choice([some(pts, 1), some(lines + curves, 1)])
        # symmetric
        return rng.choice([some(pts, 2) + some(lines, 1), some(lines, 3), some(curves, 2) + some(lines, 1)])

    def random_value(self, current: float, *, angle: bool = False) -> float:
        rng = self.rng
        v = rng.choice([current, current * rng.uniform(0.8, 1.25), current * rng.uniform(0.2, 3.0), rng.uniform(0.5, 80.0)])
        if angle:
            return min(179.0, max(1.0, v))
        return max(0.05, v)

    def after_undo_redo(self) -> None:
        """What ``CadMainWindow`` does after a sketch undo / redo: drop the clicks in progress and the selection."""
        self.tools.clear_pending()
        self.selection.clear()

    def prune_selection(self) -> None:
        valid = set(self.sk.entities) | set(self.sk.points) | {c.id for c in self.sk.constraints}
        self.selection = [i for i in self.selection if i in valid]

    # -- applying edits (with the refused-edit / undo model checks) -------------------------

    def edit(self, label: str, fn) -> EditOutcome:
        before = self.session.snapshot().data
        undo_d, redo_d = self.session.history.undo_depth, self.session.history.redo_depth
        out = fn()
        after = self.session.snapshot().data
        if not out.ok:
            assert after == before, f"{self.where()}\n  refused edit changed the sketch ({label}: {out.message})"
            assert (self.session.history.undo_depth, self.session.history.redo_depth) == (undo_d, redo_d), (
                f"{self.where()}\n  refused edit changed the undo history ({label}: {out.message})"
            )
            return out
        if after != self.states[self.cur]:
            del self.states[self.cur + 1:]
            self.states.append(after)
            self.cur += 1
        return out

    def apply_action(self, action) -> None:
        """``CadMainWindow._apply_sketch_action`` / ``_apply_modify``, GUI-free."""
        s = self.session
        if action is None:
            return
        if isinstance(action, SelectAction):
            if action.entity_id is None:
                if not action.additive:
                    self.selection.clear()
            elif action.additive:
                if action.entity_id in self.selection:
                    self.selection.remove(action.entity_id)
                else:
                    self.selection.append(action.entity_id)
            else:
                self.selection = [action.entity_id]
            return
        if isinstance(action, DrawAction):
            self.note(f"  -> draw {action.kind} {[c.pos for c in action.clicks]} typed={action.typed}")
            out = self.edit("draw", lambda: s.add_shape(action.kind, list(action.clicks), dict(action.typed)))
            self.tools.on_applied(s, action, out)
            return
        if isinstance(action, DimensionAction):
            # CadMainWindow.add_sketch_dimension: measure, ask for the value (sometimes cancelled), add it,
            # then end_dimension_pick() so the next click starts a fresh dimension
            req = action.request
            current = s.current_measure_mm(req)
            if self.rng.random() < 0.1:
                self.note(f"  -> dimension {req} cancelled")
            else:
                value = self.random_value(current, angle=req.kind == "angle")
                self.note(f"  -> dimension {req} value={value:.4g} (current {current:.4g})")
                self.edit("dimension", lambda: s.add_dimension(req, value))
            self.tools.end_dimension_pick()
            return
        assert isinstance(action, ModifyAction), action
        value = float(action.value) if action.value is not None else 0.0
        self.note(f"  -> modify {action}")
        if action.kind == "trim":
            self.edit("trim", lambda: s.trim(action.target, action.pos))
        elif action.kind == "extend":
            self.edit("extend", lambda: s.extend(action.target, action.pos))
        elif action.kind == "fillet":
            self.edit("fillet", lambda: s.fillet(action.target, value))
        elif action.kind == "chamfer":
            self.edit("chamfer", lambda: s.chamfer(action.target, value))
        elif action.kind == "offset":
            ids = sorted(self.selection) if action.target in self.selection else s.chain_of(action.target)
            self.edit("offset", lambda: s.offset(ids, value, action.pos))
        else:
            targets = [e for e in sorted(self.selection) if e != action.target]
            if targets:
                self.edit("mirror", lambda: s.mirror(targets, action.target))

    # -- one random step ---------------------------------------------------------------

    ACTIONS = (
        ("tool", 12), ("click", 34), ("hud", 6), ("enter", 3), ("arc_toggle", 1), ("escape", 5),
        ("constraint", 9), ("set_dim", 6), ("delete", 4), ("construction", 2), ("pattern", 2),
        ("undo", 9), ("redo", 5),
    )

    def do_step(self) -> None:
        rng, s, tools = self.rng, self.session, self.tools
        names = [a for a, _ in self.ACTIONS]
        what = rng.choices(names, weights=[w for _, w in self.ACTIONS])[0]
        if what == "tool":
            tool = rng.choice(SKETCH_TOOLS)
            self.note(f"tool {tool}")
            tools.set_tool(tool)
        elif what == "click":
            pos = self.random_pos()
            shift, ctrl = rng.random() < 0.15, rng.random() < 0.1
            self.note(f"click {tools.tool} at ({pos[0]:.4g}, {pos[1]:.4g}) shift={shift} ctrl={ctrl}")
            tools.hover(s, pos, tol_mm=TOL_MM, shift=shift, ctrl=ctrl)
            self.apply_action(tools.click(s, pos, tol_mm=TOL_MM, shift=shift, ctrl=ctrl))
        elif what == "hud":
            text = rng.choice(["5", "12", "0", "7.5", "-3", "45", "3", "20"])
            tab = rng.random() < 0.4
            self.note(f"hud type {text!r} tab={tab} ({tools.tool})")
            if tab:
                tools.hud_tab()
            tools.hud_type(text)
        elif what == "enter":
            self.note(f"enter ({tools.tool})")
            action = tools.hud_enter(s)
            if action is None:
                action = tools.finish(s)
            self.apply_action(action)
        elif what == "arc_toggle":
            self.note("toggle arc")
            tools.toggle_arc()
        elif what == "escape":
            self.note(f"escape ({tools.tool})")
            if tools.escape() == "" and self.selection:
                self.selection.clear()
        elif what == "constraint":
            kind = rng.choice(CONSTRAINT_KINDS)
            refs = self.plausible_refs(kind) if rng.random() < 0.7 else self.random_refs(rng.randint(1, 3))
            self.note(f"constraint {kind} {refs}")
            out = self.edit("constraint", lambda: s.add_constraint(kind, refs))
            if out.ok:
                self.selection.clear()
        elif what == "set_dim":
            dims = s.all_dimensions()
            if not dims:
                self.note("set_dim (none)")
                return
            c = rng.choice(dims)
            current, kind = dimension_value(c)
            value = self.random_value(current, angle=kind == "angle")
            if isinstance(c, DirectionAngleConstraint):
                value = rng.uniform(1.0, 359.0)
            key = getattr(c, "name", None) or c.id
            self.note(f"set_dim {key} {current:.4g} -> {value:.4g}")
            self.edit("set_dim", lambda: s.set_dimension_value(key, value))
        elif what == "delete":
            if self.selection and rng.random() < 0.5:
                sel = set(self.selection)
            else:
                pool = list(self.sk.entities) + [c.id for c in self.sk.constraints]
                sel = {rng.choice(pool)} if pool else set()
            cons = sorted({c.id for c in self.sk.constraints} & sel)
            ents = sorted(i for i in sel if i in self.sk.entities)
            self.note(f"delete ents={ents} cons={cons}")
            if ents or cons:
                self.edit("delete", lambda: s.delete(entity_ids=ents, constraint_ids=cons))
                self.selection.clear()
        elif what == "construction":
            ids = [i for i in self.selection if i in self.sk.entities] or self.random_refs(1)
            ids = [i for i in ids if i in self.sk.entities]
            self.note(f"construction {ids}")
            if ids:
                self.edit("construction", lambda: s.toggle_construction(ids))
        elif what == "pattern":
            ids = [i for i in self.selection if i in self.sk.entities] or [
                i for i in self.random_refs(1) if i in self.sk.entities
            ]
            if not ids or len(self.sk.entities) > 40:
                self.note("pattern (skipped)")
                return
            if rng.random() < 0.5:
                step = (rng.uniform(-30, 30), rng.uniform(-30, 30))
                count = rng.randint(2, 3)
                self.note(f"linear pattern {ids} step={step} count={count}")
                self.edit("pattern", lambda: s.linear_pattern(ids, step, count))
            else:
                center = self.random_pos()
                count, angle = rng.randint(2, 4), rng.choice([360.0, 90.0, -120.0])
                self.note(f"circular pattern {ids} center={center} count={count} angle={angle}")
                self.edit("pattern", lambda: s.circular_pattern(ids, center, count, angle))
        elif what == "undo":
            self.note("undo")
            done = s.undo()
            assert done == (self.cur > 0), f"{self.where()}\n  undo returned {done} with model depth {self.cur}"
            if done:
                self.cur -= 1
                assert s.snapshot().data == self.states[self.cur], f"{self.where()}\n  undo did not restore the previous state"
                self.after_undo_redo()
        else:
            self.note("redo")
            done = s.redo()
            can = self.cur + 1 < len(self.states)
            assert done == can, f"{self.where()}\n  redo returned {done}, model says {can}"
            if done:
                self.cur += 1
                assert s.snapshot().data == self.states[self.cur], f"{self.where()}\n  redo did not restore the next state"
                self.after_undo_redo()
        self.prune_selection()

    def check(self) -> None:
        where = self.where()
        s = self.session
        data = s.snapshot().data
        assert data == self.states[self.cur], f"{where}\n  live sketch differs from the model's committed state"
        assert s.history.current is not None and s.history.current.data == data, (
            f"{where}\n  live sketch differs from the session's committed undo state"
        )
        assert s.history.undo_depth == self.cur, f"{where}\n  undo depth {s.history.undo_depth} != model {self.cur}"
        assert s.history.redo_depth == len(self.states) - 1 - self.cur, f"{where}\n  redo depth mismatch"
        check_integrity(s.sketch, where)
        check_solves(data, where)


def run_fuzz(seed: int, steps: int = N_STEPS) -> Fuzzer:
    fz = Fuzzer(seed, random.Random(seed), _seeded_session(seed))
    fz.check()
    for step in range(steps):
        fz.step = step
        try:
            fz.do_step()
        except Exception as exc:  # noqa: BLE001 -- any escaping exception is a failure naming seed / step
            if isinstance(exc, AssertionError) and str(exc).startswith("seed="):
                raise  # one of this test's own invariant checks (already names seed / step)
            pytest.fail(f"{fz.where()}\n  raised {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        fz.check()
    return fz


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("builder", SEED_SKETCHES, ids=lambda f: f.__name__.removeprefix("_seed_"))
def test_seed_sketches_are_valid(builder) -> None:
    s = SketchEditSession(SketchPlane.XY())
    builder(s)
    check_integrity(s.sketch, builder.__name__)
    check_solves(s.snapshot().data, builder.__name__)


@pytest.mark.parametrize("seed", range(N_SEEDS))
def test_random_sketch_actions(seed: int) -> None:
    fz = run_fuzz(seed)
    assert len(fz.log) >= N_STEPS


def test_random_actions_are_reproducible() -> None:
    a = run_fuzz(3, steps=15)
    b = run_fuzz(3, steps=15)
    assert a.log == b.log
    assert a.session.snapshot().data == b.session.snapshot().data


# Longer hunts (seeds 0..3400, up to 200 steps) found these; replayed up to just past the failing step.
REGRESSION_SEEDS = ((674, 70), (1266, 60), (3197, 92))


@pytest.mark.parametrize(("seed", "steps"), REGRESSION_SEEDS, ids=lambda v: str(v))
def test_random_actions_regression_seeds(seed: int, steps: int) -> None:
    run_fuzz(seed, steps)


# ---------------------------------------------------------------------------
# Regression tests: bugs the random-action test found, shrunk to minimal deterministic cases
# ---------------------------------------------------------------------------


def _assert_refused_cleanly(s: SketchEditSession, out: EditOutcome, before: str) -> None:
    assert not out.ok, out.message
    assert s.snapshot().data == before
    check_integrity(s.sketch, "refused")
    check_solves(before, "refused")


def test_vertical_on_a_horizontal_line_is_refused_not_collapsed() -> None:
    """Seed 31: a zero-length line is both horizontal and vertical, so the solver "solved" Vertical on a
    horizontal line by shrinking it to a point (and a later Trim on it divided by its zero length)."""
    s = SketchEditSession(SketchPlane.XY())
    out = _ok(s.add_shape("line", [ClickInfo((0.0, 0.0)), ClickInfo((20.0, 0.0))]))
    assert out.constraint_ids  # the automatic Horizontal
    before = s.snapshot().data
    refused = s.add_constraint("vertical", [out.entity_ids[0]])
    _assert_refused_cleanly(s, refused, before)
    assert "zero size" in refused.message
    assert s.history.undo_depth == 1


def test_polygon_sides_cannot_be_made_vertical_by_collapsing_it() -> None:
    """Seed 213: Vertical on two adjacent sides of a hexagon (all sides Equal) collapsed the polygon onto its
    center (radius at the solver's 1e-4 mm bound, accepted with a 2e-5 mm residual); re-solving then threw
    an unrelated free point 1.7e7 mm away."""
    s = SketchEditSession(SketchPlane.XY())
    ids = _ok(s.add_shape("polygon", [ClickInfo((0.0, 0.0)), ClickInfo((10.0, 0.0))], {"sides": 6.0})).entity_ids
    sides = [e for e in ids if isinstance(s.sketch.entities[e], SketchLine) and not s.sketch.entities[e].construction]
    _ok(s.add_constraint("vertical", [sides[0]]))
    before = s.snapshot().data
    _assert_refused_cleanly(s, s.add_constraint("vertical", [sides[1]]), before)


def test_trim_on_a_zero_length_line_is_refused() -> None:
    """Seed 31: Trim on a zero-length line raised ZeroDivisionError out of the edit pipeline."""
    sk = Sketch()
    ln = sk.add_line(sk.add_point(5.0, 5.0), sk.add_point(5.0, 5.0))
    sk.add_line(sk.add_point(0.0, 0.0), sk.add_point(10.0, 10.0))
    s = SketchEditSession(SketchPlane.XY(), sk)
    before = s.snapshot().data
    out = s.trim(ln.id, (5.0, 5.0))
    assert not out.ok and "Zero-length" in out.message
    assert s.snapshot().data == before


def test_unconverged_solve_is_rolled_back() -> None:
    """Seed 674 (shrunk): Coincident end -> origin drives a horizontal line toward zero length (its
    perpendicular partner is pinned at x = 0 through a fixed midpoint); least squares stopped ~2e-6 mm short,
    below the 1e-4 mm CONFLICTING threshold, so the edit was accepted and the next solve moved geometry again."""
    sk = Sketch()
    sk.add_point(0.0, 0.0, fixed=True, point_id=ORIGIN_POINT_ID)
    p3 = sk.add_point(0.0, -22.0 / 7.0, point_id="pt_3")
    p4 = sk.add_point(30.0, -22.0 / 7.0, point_id="pt_4")
    p5 = sk.add_point(30.0, 62.0 / 7.0, point_id="pt_5")
    p6 = sk.add_point(0.0, 62.0 / 7.0, point_id="pt_6")
    ctr = sk.add_point(14.511904761904766, 5.928571428571429, point_id="pt_22")
    mid = sk.add_point(0.0, 20.0 / 7.0, point_id="pt_23")
    end = sk.add_point(7.5, 19.0, point_id="pt_24")
    bottom = sk.add_line(p3, p4, entity_id="line_7")
    top = sk.add_line(p5, p6, entity_id="line_9")
    right = sk.add_line(p4, p5, construction=True, entity_id="line_11")
    left = sk.add_line(p6, p3, construction=True, entity_id="line_12")
    sk.add_arc(ctr, mid, end, ccw=False, entity_id="arc_25")
    sk.add_constraint(PerpendicularConstraint("c_perp_16", bottom.id, left.id))
    sk.add_constraint(PerpendicularConstraint("c_perp_17", top.id, right.id))
    sk.add_constraint(HorizontalConstraint("c_h_18", bottom.id))
    sk.add_constraint(MidpointConstraint("c_mid_26", mid.id, left.id))
    sk.add_constraint(FixedPointConstraint("c_fix_27", mid.id, 0.0, 20.0 / 7.0))
    s = SketchEditSession(SketchPlane.XY(), sk)
    before = s.snapshot().data
    check_solves(before, "fixture")
    out = s.add_constraint("coincident", ["pt_4", ORIGIN_POINT_ID])
    _assert_refused_cleanly(s, out, before)


def test_offset_of_a_chain_that_folds_back_stays_finite() -> None:
    """Seed 3197: offsetting a closed chain whose last line runs back over its first (anti-parallel within
    rounding) put the miter joint at y = -1.2e16 mm, and the edit was accepted."""
    sk = Sketch()
    o = sk.add_point(2.1118979300267272e-14, -1.656353277191408e-14)
    a = sk.add_point(3.977035024309956e-14, 54.9658299445717)
    b = sk.add_point(-0.9999999999999613, 55.965829944571574)
    c = sk.add_point(3.919171369767093e-21, 55.96582994457159)
    lines = [sk.add_line(o, a), sk.add_line(a, b), sk.add_line(b, c), sk.add_line(c, o)]
    s = SketchEditSession(SketchPlane.XY(), sk)
    before = s.snapshot().data
    out = s.offset([ln.id for ln in lines], 2.0, (-0.98, 55.96))
    if not out.ok:
        assert s.snapshot().data == before
    check_integrity(s.sketch, "offset")
    for p in s.sketch.points.values():
        assert abs(p.x) < 1e3 and abs(p.y) < 1e3, (p.id, p.x, p.y)


def test_dimension_pick_survives_deleting_the_picked_point() -> None:
    """Seeds 1095 / 2257: the Dimension tool kept a picked point after Delete removed it; the next point pick
    returned a request with the stale id and current_measure_mm raised KeyError."""
    s = SketchEditSession(SketchPlane.XY())
    first = _ok(s.add_shape("line", [ClickInfo((0.0, 0.0)), ClickInfo((20.0, 0.0))])).entity_ids[0]
    _ok(s.add_shape("line", [ClickInfo((0.0, 10.0)), ClickInfo((20.0, 10.0))]))
    tools = SketchToolState()
    tools.set_tool("dimension")
    assert tools.click(s, (20.0, 0.0), tol_mm=TOL_MM) is None  # first point picked
    _ok(s.delete(entity_ids=[first]))  # e.g. the Delete key with that line selected
    action = tools.click(s, (20.0, 10.0), tol_mm=TOL_MM)
    if isinstance(action, DimensionAction):
        assert all(r in s.sketch.points or r in s.sketch.entities for r in action.request.refs), action
        s.current_measure_mm(action.request)
