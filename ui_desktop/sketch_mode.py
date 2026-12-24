"""Qt / VTK presentation of the interactive sketch mode (Phase 3A).

All editing logic lives in the GUI-free ``cad_core.sketch.editor`` (session, constraints, solve/rollback,
undo) and ``cad_core.sketch.tool_state`` (tools, snapping). This module only draws:

* ``SketchOverlay``: VTK actors on the sketch plane: plane grid, fully constrained geometry (green),
  under-constrained geometry (light blue), construction geometry (grey), selection / hover highlight,
  rubber-band preview and snap marker (yellow), the inference glyph and dashed alignment guides,
  constraint glyphs (``cad_core.sketch.annotations``), dimension labels, the window-select rectangle, and
  conflicting constraints / their geometry in red after a rolled-back edit.
* ``SketchPanel``: the right-dock panel: plane, "DOF remaining: N" readout, solver status, the editable
  dimension table, and Finish / Cancel buttons.
* ``HudWidget``: the floating typed-value box next to the cursor (never takes focus; the window forwards
  keys to ``SketchToolState``). ``InlineValueEditor``: the in-place dimension value editor.
* ``SKETCH_SHORTCUTS`` / ``ShortcutsDialog``: the keyboard cheat sheet (Help menu).
"""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np
import vtkmodules.vtkRenderingFreeType  # noqa: F401  (text rendering for dimension labels)
from PySide6.QtCore import QEvent, QObject, QPoint, Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkRenderingCore import vtkActor, vtkBillboardTextActor3D, vtkPolyDataMapper, vtkRenderer

from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.annotations import ConstraintGlyph, constraint_glyphs, dimension_label
from cad_core.sketch.constraints import (
    AngleConstraint,
    DiameterConstraint,
    DirectionAngleConstraint,
    DistanceConstraint,
    LineLengthConstraint,
    OffsetConstraint,
    PointLineDistanceConstraint,
    RadiusConstraint,
)
from cad_core.sketch.editor import SketchEditSession, constraint_references, dimension_value, entity_polyline
from cad_core.sketch.tool_state import HudView, PreviewState
from cad_core.modeling.sizes import plain_dimension_name
from cad_core.units import DocumentUnits, Length, MM_PER_INCH, Unit
from ui_desktop.viewport import fill_polyline_polydata
from ui_desktop.theme import main_button
from ui_desktop.window_layout import scrolling

COLOR_CONSTRAINED = (0.40, 0.80, 0.45)
COLOR_FREE = (0.35, 0.78, 1.00)
COLOR_CONSTRUCTION = (0.55, 0.58, 0.64)
COLOR_SELECTED = (1.00, 0.55, 0.10)
COLOR_HOVER = (1.00, 0.85, 0.35)
COLOR_PREVIEW = (1.00, 0.92, 0.20)
COLOR_GRID = (0.36, 0.42, 0.50)
COLOR_CONFLICT = (0.94, 0.33, 0.31)
COLOR_GUIDE = (0.95, 0.80, 0.30)
COLOR_WINDOW = (0.55, 0.75, 1.00)
COLOR_GLYPH = (0.80, 0.86, 0.95)

# Overlay lift along the plane normal (mm) so sketch lines draw over a face they lie on.
_LIFT_MM = 0.02


def dimension_kind_label(c: object) -> str:
    if isinstance(c, LineLengthConstraint):
        return "Length"
    if isinstance(c, DiameterConstraint):
        return "Diameter"
    if isinstance(c, RadiusConstraint):
        return "Radius"
    if isinstance(c, DistanceConstraint):
        return "Distance"
    if isinstance(c, AngleConstraint):
        return "Angle"
    if isinstance(c, DirectionAngleConstraint):
        return "Angle to X"
    if isinstance(c, PointLineDistanceConstraint):
        return "Point-Line"
    if isinstance(c, OffsetConstraint):
        return "Offset"
    return type(c).__name__.replace("Constraint", "")


def dashed(a: tuple[float, float], b: tuple[float, float], dash_mm: float) -> list[list[tuple[float, float]]]:
    """Split segment a-b into dashes of ``dash_mm`` with equal gaps (for alignment guides)."""
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    if length <= 1e-12 or dash_mm <= 0:
        return [[a, b]]
    n = max(1, int(length / (2 * dash_mm)))
    n = min(n, 400)
    out = []
    for i in range(n):
        t0, t1 = (2 * i) / (2 * n), (2 * i + 1) / (2 * n)
        out.append([(a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0), (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)])
    return out


def _make_text(renderer: vtkRenderer, text: str, pos: np.ndarray, color: tuple[float, float, float], size: int, *, background: bool = True) -> vtkBillboardTextActor3D:
    actor = vtkBillboardTextActor3D()
    actor.SetInput(text)
    actor.SetPosition(float(pos[0]), float(pos[1]), float(pos[2]))
    tp = actor.GetTextProperty()
    tp.SetFontSize(size)
    tp.SetColor(*color)
    if background:
        tp.SetBackgroundColor(0.10, 0.12, 0.16)
        tp.SetBackgroundOpacity(0.75)
    tp.SetJustificationToCentered()
    tp.SetVerticalJustificationToCentered()
    actor.PickableOff()
    renderer.AddActor(actor)
    return actor


class _LineLayer:
    """One polydata + actor pair for a family of overlay polylines."""

    def __init__(self, renderer: vtkRenderer, color: tuple[float, float, float], width: float, *, offset: int = -4, point_size: float = 0.0) -> None:
        self.poly = vtkPolyData()
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(self.poly)
        mapper.ScalarVisibilityOff()
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyLineOffsetParameters(offset, offset)
        mapper.SetRelativeCoincidentTopologyPointOffsetParameter(offset)
        self.actor = vtkActor()
        self.actor.SetMapper(mapper)
        prop = self.actor.GetProperty()
        prop.SetColor(*color)
        prop.SetLineWidth(width)
        if point_size > 0:
            prop.SetPointSize(point_size)
            prop.RenderPointsAsSpheresOn()
        prop.LightingOff()
        self.actor.PickableOff()
        self.actor.VisibilityOff()
        renderer.AddActor(self.actor)
        self._renderer = renderer
        self.line_count = 0

    def set(self, polylines: list[np.ndarray], vertices: np.ndarray | None = None) -> None:
        polylines = [p for p in polylines if len(p) >= 2]
        fill_polyline_polydata(self.poly, polylines, vertices)
        self.line_count = len(polylines)
        n_verts = 0 if vertices is None else len(np.asarray(vertices).reshape(-1, 3))
        self.actor.SetVisibility(1 if (polylines or n_verts) else 0)

    def remove(self) -> None:
        self._renderer.RemoveActor(self.actor)


class SketchOverlay:
    """VTK actors that draw a ``SketchEditSession`` on its plane in the 3D viewport."""

    def __init__(self, renderer: vtkRenderer, overlay_renderer: vtkRenderer | None = None) -> None:
        """``renderer`` draws the depth-tested plane grid; ``overlay_renderer`` (a layer on top sharing the
        camera) draws the sketch geometry so it is never hidden by the solid. Defaults to ``renderer``."""
        top = overlay_renderer if overlay_renderer is not None else renderer
        self._renderer = top
        self.grid = _LineLayer(renderer, COLOR_GRID, 1.0, offset=-1)
        self.grid.actor.GetProperty().SetOpacity(0.55)
        self.construction = _LineLayer(top, COLOR_CONSTRUCTION, 1.2)
        self.free = _LineLayer(top, COLOR_FREE, 2.4, point_size=7.0)
        self.constrained = _LineLayer(top, COLOR_CONSTRAINED, 2.4, point_size=7.0)
        self.hover = _LineLayer(top, COLOR_HOVER, 3.4, offset=-5)
        self.selected = _LineLayer(top, COLOR_SELECTED, 3.8, offset=-6)
        self.preview = _LineLayer(top, COLOR_PREVIEW, 1.8, offset=-6)
        self.marker = _LineLayer(top, COLOR_PREVIEW, 2.0, offset=-7)
        self.guides = _LineLayer(top, COLOR_GUIDE, 1.2, offset=-6)
        self.window = _LineLayer(top, COLOR_WINDOW, 1.4, offset=-8)
        self.conflict = _LineLayer(top, COLOR_CONFLICT, 3.6, offset=-7)
        self.sel_points = _LineLayer(top, COLOR_SELECTED, 1.0, offset=-8, point_size=11.0)
        self._labels: list[vtkBillboardTextActor3D] = []
        self._glyph_actors: list[vtkBillboardTextActor3D] = []
        self._inference_actor: vtkBillboardTextActor3D | None = None
        self._plane: SketchPlane | None = None
        self.label_texts: list[str] = []
        self.label_colors: list[tuple[float, float, float]] = []
        self.glyphs: list[ConstraintGlyph] = []  # constraint glyphs drawn (for click hit tests)
        self.glyph_colors: dict[str, tuple[float, float, float]] = {}  # constraint id -> drawn color
        self.inference_text = ""
        self.window_crossing: bool | None = None  # None: no window drawn
        self.constrained_ids: set[str] = set()  # fully constrained entities at the last update (hover text)
        self.hover_glyph_id: str | None = None
        self._glyph_actor_ids: list[str] = []

    # -- helpers ----------------------------------------------------------------

    def _world(self, pts_uv: list[tuple[float, float]] | np.ndarray) -> np.ndarray:
        assert self._plane is not None
        w = self._plane.to_world(np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2))
        return w + _LIFT_MM * np.asarray(self._plane.normal)[None, :]

    def set_plane(self, plane: SketchPlane, center_uv: tuple[float, float], half_extent_mm: float, unit: Unit) -> None:
        """Show the plane grid (10 mm, or 1/2 in in inch mode) around ``center_uv``."""
        self._plane = plane
        step = 10.0 if unit == Unit.MM else MM_PER_INCH * 0.5
        n = max(4, int(math.ceil(1.6 * half_extent_mm / step)))
        cu = round(center_uv[0] / step) * step
        cv = round(center_uv[1] / step) * step
        ext = n * step
        lines = []
        for i in range(-n, n + 1):
            lines.append(self._world([(cu + i * step, cv - ext), (cu + i * step, cv + ext)]) - _LIFT_MM * np.asarray(plane.normal))
            lines.append(self._world([(cu - ext, cv + i * step), (cu + ext, cv + i * step)]) - _LIFT_MM * np.asarray(plane.normal))
        self.grid.set(lines)

    def update(
        self,
        session: SketchEditSession,
        units: DocumentUnits,
        *,
        selected: set[str] | frozenset[str] = frozenset(),
        preview: PreviewState | None = None,
        marker_half_mm: float = 0.8,
        conflict_ids: set[str] | frozenset[str] | tuple[str, ...] = frozenset(),
        glyph_size_mm: float = 2.0,
    ) -> None:
        """Redraw everything. ``selected`` holds entity, point and constraint ids; ``conflict_ids`` the
        constraints a rolled-back edit blamed (drawn red with the geometry they reference)."""
        sk = session.sketch
        dof = session.dof_analysis()
        constrained_ids = session.constrained_entity_ids()
        self.constrained_ids = set(constrained_ids)
        cons_l: list[np.ndarray] = []
        free_l: list[np.ndarray] = []
        constr_l: list[np.ndarray] = []
        sel_l: list[np.ndarray] = []
        for eid, ent in sk.entities.items():
            w = self._world(entity_polyline(sk, eid))
            if ent.construction:
                constr_l.append(w)
            elif eid in constrained_ids:
                cons_l.append(w)
            else:
                free_l.append(w)
            if eid in selected:
                sel_l.append(w)
        used_pts: list[str] = []
        for eid in sk.entities:
            used_pts.extend(sk.entity_point_ids(eid))
        pts_free = [(sk.points[p].x, sk.points[p].y) for p in dict.fromkeys(used_pts) if p in dof.free_point_ids]
        pts_fixed = [(sk.points[p].x, sk.points[p].y) for p in dict.fromkeys(used_pts) if p not in dof.free_point_ids]
        if "origin" in sk.points:
            pts_fixed.append((sk.points["origin"].x, sk.points["origin"].y))
        self.entity_counts = (len(cons_l), len(free_l), len(constr_l))  # constrained, free, construction
        self.constrained.set(cons_l, self._world(pts_fixed) if pts_fixed else None)
        self.free.set(free_l, self._world(pts_free) if pts_free else None)
        self.construction.set(constr_l)
        self.selected.set(sel_l)
        sel_pts = [(sk.points[p].x, sk.points[p].y) for p in selected if p in sk.points]
        self.sel_points.set([], self._world(sel_pts) if sel_pts else None)
        conflict = set(conflict_ids)
        conf_l: list[np.ndarray] = []
        conf_pts: list[tuple[float, float]] = []
        for c in sk.constraints:
            if c.id in conflict:
                p_refs, e_refs = constraint_references(c)
                conf_l.extend(self._world(entity_polyline(sk, e)) for e in sorted(e_refs) if e in sk.entities)
                conf_pts.extend((sk.points[q].x, sk.points[q].y) for q in sorted(p_refs) if q in sk.points)
        self.conflict.set(conf_l, self._world(conf_pts) if conf_pts else None)
        self.set_preview(session, preview, marker_half_mm)
        self._update_labels(session, units, conflict)
        self._update_glyphs(session, glyph_size_mm, set(selected), conflict)

    def set_preview(self, session: SketchEditSession, preview: PreviewState | None, marker_half_mm: float = 0.8) -> None:
        if self._plane is None:
            return
        self._set_inference_text("", None)
        if preview is None:
            self.preview.set([])
            self.marker.set([])
            self.hover.set([])
            self.guides.set([])
            return
        self.preview.set([self._world(pl) for pl in preview.polylines])
        dashes: list[np.ndarray] = []
        for a, b in preview.guides:
            dashes.extend(self._world(d) for d in dashed(a, b, max(marker_half_mm, 1e-3)))
        self.guides.set(dashes)
        if preview.glyph and preview.snap_marker is not None:
            mx, my = preview.snap_marker
            self._set_inference_text(preview.glyph, (mx + 2.2 * marker_half_mm, my + 2.2 * marker_half_mm))
        if preview.snap_marker is not None:
            mx, my = preview.snap_marker
            s = marker_half_mm if preview.snap_kind == "point" else 0.6 * marker_half_mm
            sq = [(mx - s, my - s), (mx + s, my - s), (mx + s, my + s), (mx - s, my + s), (mx - s, my - s)]
            self.marker.set([self._world(sq)])
        else:
            self.marker.set([])
        if preview.hover_entity_id and preview.hover_entity_id in session.sketch.entities:
            self.hover.set([self._world(entity_polyline(session.sketch, preview.hover_entity_id))])
        else:
            self.hover.set([])

    def _set_inference_text(self, text: str, uv: tuple[float, float] | None) -> None:
        if self._inference_actor is not None:
            self._renderer.RemoveActor(self._inference_actor)
            self._inference_actor = None
        self.inference_text = text
        if text and uv is not None and self._plane is not None:
            self._inference_actor = _make_text(self._renderer, text, self._world([uv])[0], COLOR_PREVIEW, 13, background=False)

    def set_window(self, corners_uv: list[tuple[float, float]] | None, crossing: bool = False) -> None:
        """Draw (or hide) the window-select rectangle; crossing windows are drawn dashed."""
        if not corners_uv or self._plane is None:
            self.window.set([])
            self.window_crossing = None
            return
        ring = [*corners_uv, corners_uv[0]]
        if crossing:
            span = max(math.hypot(ring[1][0] - ring[0][0], ring[1][1] - ring[0][1]), 1e-6)
            parts = [self._world(d) for i in range(4) for d in dashed(ring[i], ring[i + 1], span / 40.0)]
        else:
            parts = [self._world(ring)]
        self.window.set(parts)
        self.window_crossing = crossing

    def _update_labels(self, session: SketchEditSession, units: DocumentUnits, conflict: set[str] | frozenset[str] = frozenset()) -> None:
        for a in self._labels:
            self._renderer.RemoveActor(a)
        self._labels.clear()
        self.label_texts = []
        self.label_colors = []
        for c in session.all_dimensions():
            text = dimension_label(c, units)
            color = COLOR_CONFLICT if c.id in conflict else (1.0, 0.95, 0.75)
            u, v = session.dimension_anchor(c)
            actor = _make_text(self._renderer, text, self._world([(u, v)])[0], color, 15)
            self._labels.append(actor)
            self.label_texts.append(text)
            self.label_colors.append(color)

    def _update_glyphs(self, session: SketchEditSession, size_mm: float, selected: set[str], conflict: set[str]) -> None:
        for a in self._glyph_actors:
            self._renderer.RemoveActor(a)
        self._glyph_actors.clear()
        self._glyph_actor_ids = []
        self.glyphs = constraint_glyphs(session.sketch, size_mm)
        self.glyph_colors = {}
        for g in self.glyphs:
            color = COLOR_CONFLICT if g.constraint_id in conflict else (COLOR_SELECTED if g.constraint_id in selected else COLOR_GLYPH)
            self.glyph_colors[g.constraint_id] = color
            self._glyph_actors.append(_make_text(self._renderer, g.text, self._world([g.pos])[0], color, 11))
            self._glyph_actor_ids.append(g.constraint_id)
        hover, self.hover_glyph_id = self.hover_glyph_id, None
        self.set_hover_glyph(hover)

    def set_hover_glyph(self, constraint_id: str | None) -> None:
        """Highlight the glyph(s) of the constraint under the cursor (hover colour), restore the rest."""
        if constraint_id == self.hover_glyph_id:
            return
        self.hover_glyph_id = constraint_id if constraint_id in self.glyph_colors else None
        for actor, cid in zip(self._glyph_actors, self._glyph_actor_ids):
            color = COLOR_HOVER if cid == self.hover_glyph_id else self.glyph_colors.get(cid, COLOR_GLYPH)
            actor.GetTextProperty().SetColor(*color)

    def drawn_glyph_color(self, constraint_id: str) -> tuple[float, float, float] | None:
        """The colour a constraint's glyph is drawn in right now (hover included)."""
        for actor, cid in zip(self._glyph_actors, self._glyph_actor_ids):
            if cid == constraint_id:
                return tuple(round(c, 3) for c in actor.GetTextProperty().GetColor())  # type: ignore[return-value]
        return None

    def clear(self) -> None:
        for layer in (
            self.grid, self.construction, self.free, self.constrained, self.hover, self.selected, self.preview,
            self.marker, self.guides, self.window, self.conflict, self.sel_points,
        ):
            layer.set([])
        for a in [*self._labels, *self._glyph_actors]:
            self._renderer.RemoveActor(a)
        self._labels.clear()
        self._glyph_actors.clear()
        self._glyph_actor_ids = []
        self.hover_glyph_id = None
        self.constrained_ids = set()
        self._set_inference_text("", None)
        self.label_texts = []
        self.label_colors = []
        self.glyphs = []
        self.glyph_colors = {}
        self._plane = None


NOTHING_YET = "Nothing drawn yet"
FULLY_SET = "Fully set: nothing can move"


def free_text(count: int) -> str:
    """How many sizes and positions of the sketch are still open."""
    return FULLY_SET if count == 0 else f"Still free: {count} size{'' if count == 1 else 's'} or position{'' if count == 1 else 's'}"


class SketchPanel(QWidget):
    """Right-dock panel shown while sketching."""

    finish_requested = Signal()
    cancel_requested = Signal()
    dimension_value_edited = Signal(str, float)  # constraint id, value in mm (degrees for angles)
    dimension_delete_requested = Signal(str)  # constraint id

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 6)
        inside = QWidget(self)
        outer.addWidget(scrolling(inside), 1)  # the buttons below stay in sight
        layout = QVBoxLayout(inside)
        layout.setContentsMargins(6, 6, 6, 0)
        self.title_label = QLabel("<b>Sketch</b>", self)
        layout.addWidget(self.title_label)
        self.plane_label = QLabel("", self)
        self.plane_label.setStyleSheet("color:#A3AEBD;")
        layout.addWidget(self.plane_label)
        self.dof_label = QLabel(NOTHING_YET, self)
        self.dof_label.setStyleSheet("font-size:11pt; font-weight:600;")
        layout.addWidget(self.dof_label)
        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        legend = QLabel(
            "<span style='color:#6CCB7F;'>&#9632; fixed</span> &nbsp; "
            "<span style='color:#59C7FF;'>&#9632; can still move</span> &nbsp; "
            "<span style='color:#8C94A3;'>&#9632; helper line</span>",
            self,
        )
        layout.addWidget(legend)
        self.prompt_label = QLabel("", self)
        self.prompt_label.setWordWrap(True)
        self.prompt_label.setStyleSheet("color:#A3AEBD;")
        layout.addWidget(self.prompt_label)

        layout.addWidget(QLabel("Dimensions (type a value to change the sketch):", self))
        self.table = QTableWidget(0, 3, self)
        self.table.setHorizontalHeaderLabels(["Name", "Type", "Value"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.setMinimumHeight(110)
        layout.addWidget(self.table, 1)

        layout = QVBoxLayout()
        layout.setContentsMargins(6, 0, 6, 0)
        outer.addLayout(layout)
        self.btn_delete_dim = QPushButton("Delete Dimension", self)
        self.btn_delete_dim.clicked.connect(self._on_delete_dim)
        layout.addWidget(self.btn_delete_dim)

        row = QHBoxLayout()
        self.btn_finish = main_button(QPushButton("Finish Sketch", self))
        self.btn_finish.clicked.connect(self.finish_requested.emit)
        self.btn_cancel = QPushButton("Cancel Sketch", self)
        self.btn_cancel.clicked.connect(self.cancel_requested.emit)
        row.addWidget(self.btn_finish)
        row.addWidget(self.btn_cancel)
        layout.addLayout(row)
        self._units = DocumentUnits()
        self._loading = False

    def refresh(
        self, session: SketchEditSession, units: DocumentUnits, *, title: str, status: str = "", formulas: Mapping[str, str] | None = None
    ) -> None:
        self._units = units
        dof = session.dof_analysis()
        self.title_label.setText(f"<b>{title}</b>")
        self.plane_label.setText("On a face of the part" if session.plane.name.startswith("Face ") else f"Plane: {session.plane.name}")
        empty = not session.sketch.entities
        self.dof_label.setText(NOTHING_YET if empty else free_text(dof.dof))
        self.dof_label.setStyleSheet(
            "font-size:11pt; font-weight:600; color:%s;" % ("#A3AEBD" if empty else "#6CCB7F" if dof.dof == 0 else "#59C7FF")
        )
        if status:
            self.status_label.setText(status)
        self._loading = True
        try:
            dims = session.all_dimensions()
            self.table.setRowCount(len(dims))
            for r, c in enumerate(dims):
                formula = (formulas or {}).get(c.id, "")
                name_it = QTableWidgetItem((getattr(c, "name", None) or plain_dimension_name(c, session.plane)) + (f" = {formula}" if formula else ""))
                if formula:
                    name_it.setToolTip(f"Follows {formula}. A number typed here ends the formula; change it in the Sizes panel")
                name_it.setFlags(name_it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                name_it.setData(Qt.ItemDataRole.UserRole, c.id)
                kind_it = QTableWidgetItem(dimension_kind_label(c))
                kind_it.setFlags(kind_it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                val, kind = dimension_value(c) or (0.0, "length")
                name_it.setData(Qt.ItemDataRole.UserRole + 1, kind)
                if kind == "angle":
                    val_it = QTableWidgetItem(f"{val:.4g}")
                    val_it.setToolTip("Value in degrees")
                else:
                    val_it = QTableWidgetItem(f"{units.to_display(val):.4g}")
                    val_it.setToolTip(f"Value in {units.display_unit.value}")
                self.table.setItem(r, 0, name_it)
                self.table.setItem(r, 1, kind_it)
                self.table.setItem(r, 2, val_it)
        finally:
            self._loading = False

    def set_status_error(self, error: bool) -> None:
        self.status_label.setStyleSheet("color:#F0706A; font-weight:600;" if error else "")

    def set_prompt(self, text: str) -> None:
        self.prompt_label.setText(text)

    def dimension_row_ids(self) -> list[str]:
        return [str(self.table.item(r, 0).data(Qt.ItemDataRole.UserRole)) for r in range(self.table.rowCount())]

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._loading or item.column() != 2:
            return
        cid = self.table.item(item.row(), 0).data(Qt.ItemDataRole.UserRole)
        if self.table.item(item.row(), 0).data(Qt.ItemDataRole.UserRole + 1) == "angle":
            try:
                deg = float(item.text().strip().rstrip("\u00b0").strip())
            except ValueError:
                self.status_label.setText(f"'{item.text()}' is not an angle.")
                self.dimension_value_edited.emit(str(cid), float("nan"))
                return
            self.dimension_value_edited.emit(str(cid), deg)
            return
        try:
            length = Length.parse(item.text(), default_unit=self._units.display_unit)
        except Exception:
            self.status_label.setText(f"'{item.text()}' is not a length.")
            self.dimension_value_edited.emit(str(cid), float("nan"))
            return
        self.dimension_value_edited.emit(str(cid), length.mm)

    def _on_delete_dim(self) -> None:
        rows = {i.row() for i in self.table.selectedItems()}
        if not rows:
            return
        cid = self.table.item(min(rows), 0).data(Qt.ItemDataRole.UserRole)
        self.dimension_delete_requested.emit(str(cid))


# ---------------------------------------------------------------------------
# Typed-value HUD, inline value editor, keyboard cheat sheet
# ---------------------------------------------------------------------------


class HudWidget(QFrame):
    """Floating box near the cursor with the active draw step's fields (e.g. ``L 25`` / ``A 30``).

    Typed (locked) values are bright, live measurements dim; the active field is outlined. It never takes
    focus or mouse input -- the main window forwards key presses to ``SketchToolState.hud_*``.

    The whole box stays inside the parent and off the point it belongs to: below and to the right of it, or on the
    other side where there is no room."""

    GAP = 18  # pixels between the point and the box: clear of the mouse arrow
    MARGIN = 4  # pixels to the border of the parent

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._point = QPoint()
        parent.installEventFilter(self)  # a smaller window must not cut the box off
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setStyleSheet(
            "HudWidget { background: rgba(20, 24, 30, 215); border: 1px solid #4A5563; border-radius: 4px; }"
            "QLabel { color: #C9D1D9; font-size: 10pt; padding: 1px 4px; }"
        )
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(4, 3, 4, 3)
        self._grid.setHorizontalSpacing(4)
        self._grid.setVerticalSpacing(2)
        self._rows: list[tuple[QLabel, QLabel]] = []
        self.texts: tuple[str, ...] = ()
        self.labels: tuple[str, ...] = ()
        self.hide()

    def show_view(self, view: HudView | None, pos: QPoint | None) -> None:
        if view is None or pos is None:
            self.hide()
            return
        while len(self._rows) < len(view.labels):
            name, value = QLabel(self), QLabel(self)
            value.setMinimumWidth(64)
            self._grid.addWidget(name, len(self._rows), 0)
            self._grid.addWidget(value, len(self._rows), 1)
            self._rows.append((name, value))
        for i, (name, value) in enumerate(self._rows):
            visible = i < len(view.labels)
            name.setVisible(visible)
            value.setVisible(visible)
            if not visible:
                continue
            name.setText(view.labels[i])
            value.setText(view.texts[i] or " ")
            locked = view.locked[i]
            border = "1px solid #E8D58A" if i == view.active else "1px solid transparent"
            color = "#FFF4C2; font-weight:600" if locked else "#8B96A3"
            value.setStyleSheet(f"color:{color}; border:{border}; background: rgba(0,0,0,90);")
        self.texts = view.texts
        self.labels = view.labels
        self.adjustSize()
        self._point = pos
        self._place()
        self.show()
        self.raise_()

    def _place(self) -> None:
        parent = self.parentWidget()
        self.move(
            self._beside(self._point.x(), self.width(), parent.width()),
            self._beside(self._point.y(), self.height(), parent.height()),
        )

    def _beside(self, at: int, size: int, room: int) -> int:
        """Where the box starts along one axis: after the point, else before it, else as far as the border allows."""
        last = room - size - self.MARGIN
        for start in (at + self.GAP, at - self.GAP - size):
            if self.MARGIN <= start <= last:
                return start
        return max(self.MARGIN, min(at + self.GAP, last))

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Resize and self.isVisible():
            self._place()
        return super().eventFilter(watched, event)


class InlineValueEditor(QLineEdit):
    """In-place value editor for a dimension (double-click a label, or the Dimension tool's new value).

    Enter emits ``accepted(text)``; Esc emits ``cancelled``. ``context`` tells the window what to do with
    the value (set an existing dimension, or add a new one)."""

    accepted = Signal(str)
    cancelled = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.context: object = None
        self.setFixedWidth(110)
        self.setStyleSheet("background:#1E242C; color:#FFF4C2; border:1px solid #E8D58A; padding:2px;")
        self.returnPressed.connect(lambda: self.accepted.emit(self.text()))
        self.hide()

    def open_at(self, pos: QPoint, text: str, context: object, tooltip: str = "") -> None:
        self.context = context
        self.setText(text)
        self.setToolTip(tooltip)
        self.selectAll()
        parent = self.parentWidget()
        x, y = pos.x() - self.width() // 2, pos.y() - self.height() // 2
        if parent is not None:
            x = max(0, min(x, parent.width() - self.width()))
            y = max(0, min(y, parent.height() - self.height()))
        self.move(x, y)
        self.show()
        self.raise_()
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    @property
    def is_open(self) -> bool:
        """Open for editing (independent of on-screen visibility, which needs a shown window)."""
        return self.context is not None

    def close_editor(self) -> None:
        self.context = None
        self.hide()

    def keyPressEvent(self, ev: QKeyEvent) -> None:  # noqa: N802 (Qt API)
        if ev.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            ev.accept()
            return
        super().keyPressEvent(ev)


# (key, action) rows of Help > Keyboard Shortcuts; single keys work while sketching
SKETCH_SHORTCUTS: tuple[tuple[str, str], ...] = (
    ("L", "Line"),
    ("P", "Polyline (chained lines)"),
    ("A", "3-point arc; in a polyline: toggle line / tangent arc"),
    ("R", "Rectangle"),
    ("C", "Circle"),
    ("T", "Trim (click the piece to remove)"),
    ("O", "Offset (type the distance, click the side)"),
    ("D", "Dimension (Shift+click two lines = angle)"),
    ("X", "Toggle construction on the selection"),
    ("N", "Look At: view straight down onto the sketch plane"),
    ("+ / - or wheel", "Polygon: more / fewer sides (3-64) while placing it"),
    ("Right-drag / middle-drag", "Pan (the sketch view stays square to the plane); wheel zooms"),
    ("Esc", "Cancel the shape in progress, then back to Select"),
    ("Delete", "Delete the selected geometry / constraints"),
    ("0-9 . - /", "Type a value into the HUD while drawing (e.g. 25, 1/2)"),
    ("Tab / Shift+Tab", "Next / previous HUD field"),
    ("Enter", "Place the point with the typed values; finish a spline / end a polyline"),
    ("Shift", "Force horizontal / vertical from the previous point"),
    ("Ctrl", "Hold: no snapping (raw cursor); Ctrl+click: add to selection"),
    ("Drag (Select)", "On geometry: drag it (constraints stay solved); on empty space: window select"),
    ("Window select", "Left-to-right: entities fully inside; right-to-left: anything crossing"),
    ("Double-click a dimension", "Edit its value in place"),
    ("Ctrl+Z / Ctrl+Y", "Undo / redo inside the sketch"),
    ("Right-click", "Menu with only the constraints / dimensions that fit the selection"),
    ("Constrain button", "With a selection: applied at once; without: pick the geometry (Enter applies, Esc ends)"),
    ("F1", "This list (also: Shortcuts link on the command line)"),
)


class ShortcutsDialog(QDialog):
    """Help > Keyboard Shortcuts: the sketching cheat sheet."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>Sketch mode</b>", self))
        self.table = QTableWidget(len(SKETCH_SHORTCUTS), 2, self)
        self.table.setHorizontalHeaderLabels(["Key", "Action"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for r, (key, what) in enumerate(SKETCH_SHORTCUTS):
            self.table.setItem(r, 0, QTableWidgetItem(key))
            self.table.setItem(r, 1, QTableWidgetItem(what))
        layout.addWidget(self.table)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(560, 520)
