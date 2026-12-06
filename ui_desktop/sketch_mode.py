"""Qt / VTK presentation of the interactive sketch mode (Phase 3A).

All editing logic lives in the GUI-free ``cad_core.sketch.editor`` (session, constraints, solve/rollback,
undo) and ``cad_core.sketch.tool_state`` (tools, snapping). This module only draws:

* ``SketchOverlay``: VTK actors on the sketch plane: plane grid, fully constrained geometry (green),
  under-constrained geometry (light blue), construction geometry (grey), selection / hover highlight,
  rubber-band preview and snap marker (yellow), and dimension labels.
* ``SketchPanel``: the right-dock panel: plane, "DOF remaining: N" readout, solver status, the editable
  dimension table, and Finish / Cancel buttons.
"""

from __future__ import annotations

import math

import numpy as np
import vtkmodules.vtkRenderingFreeType  # noqa: F401  (text rendering for dimension labels)
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkRenderingCore import vtkActor, vtkBillboardTextActor3D, vtkPolyDataMapper, vtkRenderer

from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.constraints import DiameterConstraint, DistanceConstraint, LineLengthConstraint, RadiusConstraint
from cad_core.sketch.editor import SketchEditSession, dimension_value_mm, entity_polyline
from cad_core.sketch.tool_state import PreviewState
from cad_core.units import DocumentUnits, Length, MM_PER_INCH, Unit
from ui_desktop.viewport import fill_polyline_polydata

COLOR_CONSTRAINED = (0.40, 0.80, 0.45)
COLOR_FREE = (0.35, 0.78, 1.00)
COLOR_CONSTRUCTION = (0.55, 0.58, 0.64)
COLOR_SELECTED = (1.00, 0.55, 0.10)
COLOR_HOVER = (1.00, 0.85, 0.35)
COLOR_PREVIEW = (1.00, 0.92, 0.20)
COLOR_GRID = (0.36, 0.42, 0.50)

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
    return type(c).__name__.replace("Constraint", "")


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
        self._labels: list[vtkBillboardTextActor3D] = []
        self._plane: SketchPlane | None = None
        self.label_texts: list[str] = []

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
    ) -> None:
        sk = session.sketch
        dof = session.dof_analysis()
        constrained_ids = session.constrained_entity_ids()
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
        self.set_preview(session, preview, marker_half_mm)
        self._update_labels(session, units)

    def set_preview(self, session: SketchEditSession, preview: PreviewState | None, marker_half_mm: float = 0.8) -> None:
        if self._plane is None:
            return
        if preview is None:
            self.preview.set([])
            self.marker.set([])
            self.hover.set([])
            return
        self.preview.set([self._world(pl) for pl in preview.polylines])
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

    def _update_labels(self, session: SketchEditSession, units: DocumentUnits) -> None:
        for a in self._labels:
            self._renderer.RemoveActor(a)
        self._labels.clear()
        self.label_texts = []
        for c in session.dimensions():
            val = dimension_value_mm(c)
            assert val is not None
            prefix = "⌀" if isinstance(c, DiameterConstraint) else ("R" if isinstance(c, RadiusConstraint) else "")
            text = f"{getattr(c, 'name', '') or c.id}: {prefix}{units.format_length(val, 2)}"
            u, v = session.dimension_anchor(c)
            p = self._world([(u, v)])[0]
            actor = vtkBillboardTextActor3D()
            actor.SetInput(text)
            actor.SetPosition(float(p[0]), float(p[1]), float(p[2]))
            tp = actor.GetTextProperty()
            tp.SetFontSize(15)
            tp.SetColor(1.0, 0.95, 0.75)
            tp.SetBackgroundColor(0.10, 0.12, 0.16)
            tp.SetBackgroundOpacity(0.75)
            tp.SetJustificationToCentered()
            actor.PickableOff()
            self._renderer.AddActor(actor)
            self._labels.append(actor)
            self.label_texts.append(text)

    def clear(self) -> None:
        for layer in (self.grid, self.construction, self.free, self.constrained, self.hover, self.selected, self.preview, self.marker):
            layer.set([])
        for a in self._labels:
            self._renderer.RemoveActor(a)
        self._labels.clear()
        self.label_texts = []
        self._plane = None


class SketchPanel(QWidget):
    """Right-dock panel shown while sketching."""

    finish_requested = Signal()
    cancel_requested = Signal()
    dimension_value_edited = Signal(str, float)  # constraint id, value in mm
    dimension_delete_requested = Signal(str)  # constraint id

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        self.title_label = QLabel("<b>Sketch</b>", self)
        layout.addWidget(self.title_label)
        self.plane_label = QLabel("", self)
        self.plane_label.setStyleSheet("color:#9AA5B1;")
        layout.addWidget(self.plane_label)
        self.dof_label = QLabel("DOF remaining: 0", self)
        self.dof_label.setStyleSheet("font-size:11pt; font-weight:600;")
        layout.addWidget(self.dof_label)
        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        legend = QLabel(
            "<span style='color:#66CC73;'>&#9632; fully constrained</span> &nbsp; "
            "<span style='color:#59C7FF;'>&#9632; under-constrained</span> &nbsp; "
            "<span style='color:#8C94A3;'>&#9632; construction</span>",
            self,
        )
        layout.addWidget(legend)
        self.prompt_label = QLabel("", self)
        self.prompt_label.setWordWrap(True)
        self.prompt_label.setStyleSheet("color:#E8D58A;")
        layout.addWidget(self.prompt_label)

        layout.addWidget(QLabel("Dimensions (edit a value to drive the sketch):", self))
        self.table = QTableWidget(0, 3, self)
        self.table.setHorizontalHeaderLabels(["Name", "Type", "Value"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.table, 1)

        self.btn_delete_dim = QPushButton("Delete Dimension", self)
        self.btn_delete_dim.clicked.connect(self._on_delete_dim)
        layout.addWidget(self.btn_delete_dim)

        row = QHBoxLayout()
        self.btn_finish = QPushButton("Finish Sketch", self)
        self.btn_finish.clicked.connect(self.finish_requested.emit)
        self.btn_cancel = QPushButton("Cancel Sketch", self)
        self.btn_cancel.clicked.connect(self.cancel_requested.emit)
        row.addWidget(self.btn_finish)
        row.addWidget(self.btn_cancel)
        layout.addLayout(row)
        self._units = DocumentUnits()
        self._loading = False

    def refresh(self, session: SketchEditSession, units: DocumentUnits, *, title: str, status: str = "") -> None:
        self._units = units
        dof = session.dof_analysis()
        self.title_label.setText(f"<b>{title}</b>")
        self.plane_label.setText(f"Plane: {session.plane.name}")
        self.dof_label.setText(f"DOF remaining: {dof.dof}")
        self.dof_label.setStyleSheet(
            "font-size:11pt; font-weight:600; color:%s;" % ("#66CC73" if dof.dof == 0 else "#59C7FF")
        )
        if status:
            self.status_label.setText(status)
        self._loading = True
        try:
            dims = session.dimensions()
            self.table.setRowCount(len(dims))
            for r, c in enumerate(dims):
                name_it = QTableWidgetItem(getattr(c, "name", None) or c.id)
                name_it.setFlags(name_it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                name_it.setData(Qt.ItemDataRole.UserRole, c.id)
                kind_it = QTableWidgetItem(dimension_kind_label(c))
                kind_it.setFlags(kind_it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                val = dimension_value_mm(c)
                assert val is not None
                val_it = QTableWidgetItem(f"{units.to_display(val):.4g}")
                val_it.setToolTip(f"Value in {units.display_unit.value}")
                self.table.setItem(r, 0, name_it)
                self.table.setItem(r, 1, kind_it)
                self.table.setItem(r, 2, val_it)
        finally:
            self._loading = False

    def set_status_error(self, error: bool) -> None:
        self.status_label.setStyleSheet("color:#EF5350; font-weight:600;" if error else "")

    def set_prompt(self, text: str) -> None:
        self.prompt_label.setText(text)

    def dimension_row_ids(self) -> list[str]:
        return [str(self.table.item(r, 0).data(Qt.ItemDataRole.UserRole)) for r in range(self.table.rowCount())]

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._loading or item.column() != 2:
            return
        cid = self.table.item(item.row(), 0).data(Qt.ItemDataRole.UserRole)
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
