"""GUI-free drag-solve: move sketch geometry with the mouse while every constraint stays satisfied.

A ``DragSolver`` is created when a drag starts (``SketchEditSession.begin_drag``) and fed sketch-plane
positions on every mouse move. Each frame:

1. the dragged variables are set to their targets (a translated point / entity, or a new circle / arc
   radius for a rim drag),
2. ``newton_project`` pulls the system back onto r(q) = 0 with *weighted minimum-norm* Newton steps: the
   dragged variables weigh ``DRAG_WEIGHT`` times more than the rest, so the constraints are satisfied by
   moving the *other* geometry as little as possible, and the dragged geometry only gives way where the
   constraints leave it no choice (fully constrained geometry snaps back: it "stays put"),
   It first tries with the dragged variables *locked* (infinite weight) so free geometry lands exactly
   under the cursor; only when the constraints do not allow that does the weighted solve let it yield,
3. a frame that does not converge is retried half-way; if that fails too the sketch keeps the previous
   frame's (valid) state, so geometry never jumps into a broken configuration.

Only the connected part of the sketch around the dragged variables is solved (found once at the start
from the Jacobian sparsity): unrelated shapes cost nothing per frame. The solver writes accepted frames
straight into the sketch; ``SketchEditSession`` owns the undo step (one per drag) and Esc-to-cancel.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from cad_core.sketch.entities import SketchArc, SketchCircle, SketchEllipse, SketchLine, SketchSpline
from cad_core.sketch.equations import compile_equations
from cad_core.sketch.solver import Sketch, newton_project

Point2 = tuple[float, float]

GRAB_POINT = "point"  # a sketch point (endpoint, center, spline point): follows the cursor
GRAB_BODY = "body"  # a whole entity (line, ellipse, spline): translated with the cursor
GRAB_RIM = "rim"  # a circle / arc curve: the radius follows the cursor distance from the center
DRAG_WEIGHT = 1.0e4


@dataclass(frozen=True, slots=True)
class DragGrab:
    kind: str  # GRAB_POINT | GRAB_BODY | GRAB_RIM
    ref: str  # point id (GRAB_POINT) or entity id


@dataclass(frozen=True, slots=True)
class DragFrame:
    """Outcome of one drag frame."""

    ok: bool  # the sketch now satisfies its constraints at (or toward) the cursor
    moved: bool  # some geometry actually moved this frame
    partial: bool  # only the half-way target could be reached
    iterations: int
    max_residual_mm: float
    elapsed_ms: float


def _rank(m: np.ndarray) -> int:
    if m.size == 0:
        return 0
    s = np.linalg.svd(m, compute_uv=False)
    return int(np.sum(s > 1e-9 * max(float(s[0]), 1.0)))


class DragSolver:
    """Interactive drag of one grabbed item; see the module docstring."""

    def __init__(self, sketch: Sketch, grab: DragGrab, start_uv: Point2, *, max_iter: int = 10, tol: float = 1e-9) -> None:
        self.sketch = sketch
        self.grab = grab
        self.start_uv = (float(start_uv[0]), float(start_uv[1]))
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.last_frame: DragFrame | None = None

        full = sketch._build_system(active_only=False)
        self._translate_cols: list[tuple[int, float, float]] = []  # (x column, base x, base y) in full indexing
        self._rim: tuple | None = None
        self._collect_targets(full)

        dragged_cols = {c for c, _, _ in self._translate_cols} | {c + 1 for c, _, _ in self._translate_cols}
        if self._rim is not None:
            dragged_cols.update(self._rim_columns(full))
        self.active = bool(dragged_cols)

        # Connected component of the dragged variables (through shared equation rows)
        comp_cols, comp_owners = self._component(full, dragged_cols)
        inv_pt = {idx: pid for pid, idx in full.pt_index.items()}
        inv_rad = {idx: cid for cid, idx in full.rad_index.items()}
        # inv_pt maps x columns; a y column is its x column + 1
        pt_ids = sorted({inv_pt[c] for c in comp_cols if c in inv_pt} | {inv_pt[c - 1] for c in comp_cols if (c - 1) in inv_pt})
        rad_ids = sorted(inv_rad[c] for c in comp_cols if c in inv_rad)
        self.pt_index: dict[str, int] = {}
        for pid in pt_ids:
            self.pt_index[pid] = 2 * len(self.pt_index)
        self.rad_index: dict[str, int] = {cid: 2 * len(pt_ids) + i for i, cid in enumerate(rad_ids)}
        n = 2 * len(pt_ids) + len(rad_ids)
        self.equations = compile_equations(sketch, self.pt_index, self.rad_index, n, only_owners=comp_owners)
        self.q = np.zeros(n, dtype=np.float64)
        self.lb = np.full(n, -np.inf)
        self.ub = np.full(n, np.inf)
        for pid, i in self.pt_index.items():
            self.q[i] = sketch.points[pid].x
            self.q[i + 1] = sketch.points[pid].y
        for cid, i in self.rad_index.items():
            ent = sketch.entities[cid]
            assert isinstance(ent, SketchCircle)
            self.q[i] = max(ent.radius, 1e-3)
            self.lb[i] = 1e-4
        self.weights = np.ones(n, dtype=np.float64)
        # Re-map the dragged columns into the component indexing
        self._targets: list[tuple[int, float, float]] = []
        for col, bx, by in self._translate_cols:
            pid = inv_pt[col]
            if pid in self.pt_index:
                i = self.pt_index[pid]
                self._targets.append((i, bx, by))
                self.weights[i] = self.weights[i + 1] = DRAG_WEIGHT
        if self._rim is not None:
            self._remap_rim()
        # Weights with the dragged variables locked, and whether that can ever work: the constraints must
        # leave the dragged variables free, i.e. dropping their Jacobian columns must not lower the rank
        # (decided once here instead of failing an attempt on every frame).
        dragged = self.weights > 1.0
        self._locked = np.where(dragged, np.inf, 1.0)
        self._lockable = True
        if self.equations.n_rows and np.any(dragged):
            _, jac = self.equations.evaluate(self.q)
            self._lockable = _rank(jac[:, ~dragged]) == _rank(jac)

    # -- setup ------------------------------------------------------------------

    def _collect_targets(self, full) -> None:
        sk = self.sketch
        grab = self.grab

        def translate(pid: str) -> None:
            if pid in full.pt_index and all(c != full.pt_index[pid] for c, _, _ in self._translate_cols):
                p = sk.points[pid]
                self._translate_cols.append((full.pt_index[pid], p.x, p.y))

        if grab.kind == GRAB_POINT:
            if grab.ref in sk.points:
                translate(grab.ref)
            return
        ent = sk.entities.get(grab.ref)
        if ent is None:
            return
        if grab.kind == GRAB_RIM and isinstance(ent, SketchCircle):
            self._rim = ("circle", ent.id, ent.center_id)
            return
        if grab.kind == GRAB_RIM and isinstance(ent, SketchArc):
            s, e, c = sk.points[ent.start_id], sk.points[ent.end_id], sk.points[ent.center_id]
            self._rim = (
                "arc",
                ent.id,
                ent.center_id,
                [(ent.start_id, math.atan2(s.y - c.y, s.x - c.x)), (ent.end_id, math.atan2(e.y - c.y, e.x - c.x))],
            )
            return
        if isinstance(ent, SketchLine):
            pids = [ent.start_id, ent.end_id]
        elif isinstance(ent, (SketchCircle, SketchArc, SketchEllipse, SketchSpline)):
            pids = sk.entity_point_ids(ent.id)
        else:  # pragma: no cover - every entity type is handled above
            pids = []
        for pid in pids:
            translate(pid)

    def _rim_columns(self, full) -> set[int]:
        assert self._rim is not None
        if self._rim[0] == "circle":
            col = full.rad_index.get(self._rim[1])
            return {col} if col is not None else set()
        cols: set[int] = set()
        for pid, _ in self._rim[3]:
            if pid in full.pt_index:
                cols.update((full.pt_index[pid], full.pt_index[pid] + 1))
        return cols

    def _remap_rim(self) -> None:
        assert self._rim is not None
        if self._rim[0] == "circle":
            col = self.rad_index.get(self._rim[1])
            self._rim_cols = [col] if col is not None else []
            for c in self._rim_cols:
                self.weights[c] = DRAG_WEIGHT
        else:
            self._rim_cols = []
            for pid, _ in self._rim[3]:
                if pid in self.pt_index:
                    i = self.pt_index[pid]
                    self.weights[i] = self.weights[i + 1] = DRAG_WEIGHT

    @staticmethod
    def _component(full, seeds: set[int]) -> tuple[set[int], set[str]]:
        """Columns and equation owners connected to ``seeds`` through shared rows (BFS on the sparsity)."""
        eqs = full.equations
        if eqs is None or eqs.n_rows == 0 or not seeds:
            return set(seeds), set()
        _, jac = eqs.evaluate(full.q0)
        nz = jac != 0.0
        rows_of_col = [np.nonzero(nz[:, j])[0] for j in range(jac.shape[1])]
        cols_of_row = [np.nonzero(nz[i, :])[0] for i in range(jac.shape[0])]
        # A point's x and y always belong together
        seen_cols: set[int] = set()
        seen_rows: set[int] = set()
        stack = list(seeds)
        pt_cols = set(full.pt_index.values())
        while stack:
            c = stack.pop()
            if c in seen_cols:
                continue
            seen_cols.add(c)
            partner = c + 1 if c in pt_cols else (c - 1 if (c - 1) in pt_cols else None)
            if partner is not None and partner not in seen_cols:
                stack.append(partner)
            for r in rows_of_col[c]:
                if r in seen_rows:
                    continue
                seen_rows.add(int(r))
                stack.extend(int(x) for x in cols_of_row[r] if x not in seen_cols)
        owners = {eqs.row_owner[r] for r in seen_rows}
        return seen_cols, owners

    # -- frames -------------------------------------------------------------------

    def _target_vector(self, uv: Point2, fraction: float, q_from: np.ndarray) -> np.ndarray:
        dx = (uv[0] - self.start_uv[0])
        dy = (uv[1] - self.start_uv[1])
        q = q_from.copy()
        for i, bx, by in self._targets:
            tx, ty = bx + dx, by + dy
            q[i] = q_from[i] + fraction * (tx - q_from[i])
            q[i + 1] = q_from[i + 1] + fraction * (ty - q_from[i + 1])
        if self._rim is not None:
            sk = self.sketch
            ctr_id = self._rim[2]
            if ctr_id in self.pt_index:
                ci = self.pt_index[ctr_id]
                cx, cy = q_from[ci], q_from[ci + 1]
            else:
                c = sk.points[ctr_id]
                cx, cy = c.x, c.y
            r_target = max(math.hypot(uv[0] - cx, uv[1] - cy), 1e-3)
            if self._rim[0] == "circle":
                for c in self._rim_cols:
                    q[c] = q_from[c] + fraction * (r_target - q_from[c])
            else:
                for pid, _ in self._rim[3]:
                    if pid not in self.pt_index:
                        continue
                    i = self.pt_index[pid]
                    ang = math.atan2(q_from[i + 1] - cy, q_from[i] - cx)
                    tx, ty = cx + r_target * math.cos(ang), cy + r_target * math.sin(ang)
                    q[i] = q_from[i] + fraction * (tx - q_from[i])
                    q[i + 1] = q_from[i + 1] + fraction * (ty - q_from[i + 1])
        return q

    def move(self, uv: Point2) -> DragFrame:
        """Drag to sketch position ``uv``; accepted frames are written into the sketch."""
        t0 = time.perf_counter()
        if not self.active or self.q.size == 0:
            frame = DragFrame(False, False, False, 0, 0.0, (time.perf_counter() - t0) * 1e3)
            self.last_frame = frame
            return frame
        q_prev = self.q
        total_it = 0
        partial = False
        q_new = None
        max_res = float("inf")
        attempts = [
            (1.0, self.weights, self.max_iter),  # the dragged geometry yields where it must
            (0.5, self.weights, self.max_iter),  # half-way (fast mouse / near a singular configuration)
        ]
        if self._lockable:  # exactly under the cursor, if the constraints allow it
            attempts.insert(0, (1.0, self._locked, min(self.max_iter, 6)))
        for fraction, weights, max_iter in attempts:
            q_try = self._target_vector(uv, fraction, q_prev)
            q_sol, ok, it, max_res = newton_project(
                self.equations.evaluate,
                q_try,
                residuals=self.equations.residuals,
                lb=self.lb,
                ub=self.ub,
                weights=weights,
                max_iter=max_iter,
                tol=self.tol,
            )
            total_it += it
            if ok:
                q_new = q_sol
                partial = fraction < 1.0
                break
        if q_new is None:
            frame = DragFrame(False, False, False, total_it, max_res, (time.perf_counter() - t0) * 1e3)
            self.last_frame = frame
            return frame
        # Below 1e-9 mm it is solver round-off, not motion: keep the previous state bit-for-bit (so a drag
        # on fully constrained geometry leaves the sketch, and the undo history, untouched).
        moved = bool(np.max(np.abs(q_new - q_prev)) > 1e-9)
        if moved:
            self.q = q_new
            self._write_back()
        frame = DragFrame(True, moved, partial, total_it, max_res, (time.perf_counter() - t0) * 1e3)
        self.last_frame = frame
        return frame

    def _write_back(self) -> None:
        sk = self.sketch
        for pid, i in self.pt_index.items():
            sk.points[pid].x = float(self.q[i])
            sk.points[pid].y = float(self.q[i + 1])
        for cid, i in self.rad_index.items():
            ent = sk.entities[cid]
            assert isinstance(ent, SketchCircle)
            ent.radius = float(self.q[i])
