"""Interactive Sketch Import & Review Dialog for Phase 2 paper-sketch ingestion."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable

import numpy as np
from PySide6.QtCore import QCoreApplication, QPoint, QPointF, QRect, QRectF, QThread, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsPathItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cad_core.modeling.document import PartDocument
from cad_core.units import Length, Unit
from sketch_ingest import (
    DimensionBinding,
    DimensionCallout,
    IngestResult,
    SketchIngestPipeline,
    VectorizationConfig,
    convert_selected_primitives,
    get_tesseract_status,
    ingest_to_part_document,
)


_ACTIVE_THREADS: set[QThread] = set()


class _WorkerThread(QThread):
    """Background worker QThread keeping OpenCV, Tesseract, and B-Rep rebuilds off the UI thread."""

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], object], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            result = self._fn()
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


def _point_to_segment_dist(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    vx, vy = x1 - x0, y1 - y0
    denom = vx * vx + vy * vy
    if denom <= 1e-12:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * vx + (py - y0) * vy) / denom))
    return math.hypot(px - (x0 + t * vx), py - (y0 + t * vy))


def _segment_intersects_rect(x0: float, y0: float, x1: float, y1: float, r: QRectF) -> bool:
    """Liang-Barsky line segment vs axis-aligned rectangle intersection test."""
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - float(r.left())),
        (dx, float(r.right()) - x0),
        (-dy, y0 - float(r.top())),
        (dy, float(r.bottom()) - y0),
    ):
        if abs(p) <= 1e-12:
            if q < 0.0:
                return False
        else:
            t = q / p
            if p < 0.0:
                if t > t1:
                    return False
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return False
                if t < t1:
                    t1 = t
    return t0 <= t1


def _circle_intersects_rect(cx: float, cy: float, radius: float, r: QRectF) -> bool:
    """Return True if circle perimeter touches/crosses r OR circle lies entirely inside r."""
    left, right, top, bottom = float(r.left()), float(r.right()), float(r.top()), float(r.bottom())
    if left <= cx - radius and cx + radius <= right and top <= cy - radius and cy + radius <= bottom:
        return True
    closest_x = min(max(cx, left), right)
    closest_y = min(max(cy, top), bottom)
    min_dist = math.hypot(cx - closest_x, cy - closest_y)
    far_x = max(abs(cx - left), abs(cx - right))
    far_y = max(abs(cy - top), abs(cy - bottom))
    max_dist = math.hypot(far_x, far_y)
    return min_dist <= radius and max_dist >= radius


class _ZoomableSketchView(QGraphicsView):
    """QGraphicsView with wheel zoom, middle/right pan, rubber-band box select, hover, and forgiving picking."""

    primitive_clicked = Signal(str)
    primitive_toggle_clicked = Signal(str)
    primitives_box_selected = Signal(list, bool)
    primitive_hovered = Signal(str)

    def __init__(self, scene: QGraphicsScene, parent: QWidget | None = None) -> None:
        super().__init__(scene, parent)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self._press_pt: QPoint | None = None
        self._panning = False
        self._pan_last_pos: QPoint | None = None
        self._dragging_box = False
        self._drag_additive = False
        self._rubber_band_item: QGraphicsRectItem | None = None
        self._pick_targets: list[tuple[str, str, object]] = []
        self._hovered_id: str = ""

    def clear_rubber_band(self) -> None:
        if self._rubber_band_item is not None:
            try:
                if self._rubber_band_item.scene() is self.scene():
                    self.scene().removeItem(self._rubber_band_item)
            except RuntimeError:
                pass
            self._rubber_band_item = None

    def set_pick_targets(self, targets: list[tuple[str, str, object]]) -> None:
        self._pick_targets = targets
        self._hovered_id = ""

    def pick_primitives_in_scene_rect(self, rect_scene: QRectF) -> list[str]:
        """Return IDs of all primitives inside or intersecting rect_scene."""
        r = rect_scene.normalized()
        hits: list[str] = []
        for pid, kind, geom in self._pick_targets:
            if kind == "line":
                x0, y0, x1, y1 = geom  # type: ignore[misc]
                if _segment_intersects_rect(float(x0), float(y0), float(x1), float(y1), r):
                    hits.append(pid)
            elif kind == "circle":
                cx, cy, r_scene = geom  # type: ignore[misc]
                if _circle_intersects_rect(float(cx), float(cy), float(r_scene), r):
                    hits.append(pid)
            else:
                pts = geom  # type: ignore[assignment]
                if pts and len(pts) >= 2:
                    if any(
                        _segment_intersects_rect(float(pts[i][0]), float(pts[i][1]), float(pts[i + 1][0]), float(pts[i + 1][1]), r)
                        for i in range(len(pts) - 1)
                    ):
                        hits.append(pid)
        return hits

    def pick_primitives_in_view_rect(self, rect_view: QRect) -> list[str]:
        """Return IDs of all primitives inside or intersecting a viewport QRect."""
        rn = rect_view.normalized()
        tl = self.mapToScene(rn.topLeft())
        br = self.mapToScene(rn.bottomRight())
        return self.pick_primitives_in_scene_rect(QRectF(tl, br).normalized())

    def pick_primitive_at_view_pos(self, view_pos: QPoint | QPointF, tolerance_px: float = 14.0) -> str | None:
        """Return closest primitive ID within tolerance_px screen pixels of view_pos."""
        if not self._pick_targets:
            return None
        pt = view_pos.toPoint() if isinstance(view_pos, QPointF) else view_pos
        scene_pt = self.mapToScene(pt)
        sx, sy = float(scene_pt.x()), float(scene_pt.y())
        t = self.transform()
        scale = max(math.hypot(t.m11(), t.m12()), 1e-6)

        best_id: str | None = None
        best_score = float("inf")

        for pid, kind, geom in self._pick_targets:
            if kind == "line":
                x0, y0, x1, y1 = geom  # type: ignore[misc]
                dist_px = _point_to_segment_dist(sx, sy, float(x0), float(y0), float(x1), float(y1)) * scale
                score = dist_px
            elif kind == "circle":
                cx, cy, r_scene = geom  # type: ignore[misc]
                center_dist = math.hypot(sx - float(cx), sy - float(cy))
                rim_dist_px = abs(center_dist - float(r_scene)) * scale
                if center_dist <= float(r_scene) and (float(r_scene) * scale) <= 24.0:
                    dist_px = min(rim_dist_px, 0.5 * center_dist * scale)
                else:
                    dist_px = rim_dist_px
                # Prefer picking compact holes/circles over overlapping edges within tolerance
                score = dist_px - 1.5
            else:
                # "arc" or "spline" polyline list of (x, y) scene points
                pts = geom  # type: ignore[assignment]
                if not pts or len(pts) < 2:
                    continue
                min_d = min(
                    _point_to_segment_dist(sx, sy, float(pts[i][0]), float(pts[i][1]), float(pts[i + 1][0]), float(pts[i + 1][1]))
                    for i in range(len(pts) - 1)
                )
                dist_px = min_d * scale
                score = dist_px

            if dist_px <= tolerance_px and score < best_score:
                best_score = score
                best_id = pid

        return best_id

    def pick_primitive_at_scene_pos(self, sx: float, sy: float, tolerance_px: float = 14.0) -> str | None:
        return self.pick_primitive_at_view_pos(self.mapFromScene(sx, sy), tolerance_px=tolerance_px)

    def mousePressEvent(self, event) -> None:
        btn = event.button()
        mods = event.modifiers()
        if btn in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton) or (
            btn == Qt.MouseButton.LeftButton and bool(mods & Qt.KeyboardModifier.AltModifier)
        ):
            self._panning = True
            self._pan_last_pos = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if btn == Qt.MouseButton.LeftButton:
            self._press_pt = event.pos()
            self._dragging_box = False
            self._drag_additive = bool(mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._panning and self._pan_last_pos is not None:
            delta = event.pos() - self._pan_last_pos
            self._pan_last_pos = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return

        if self._press_pt is not None:
            delta = event.pos() - self._press_pt
            if delta.manhattanLength() > 5:
                self._dragging_box = True
                r_scene = QRectF(self.mapToScene(self._press_pt), self.mapToScene(event.pos())).normalized()
                if self._rubber_band_item is None:
                    rb = QGraphicsRectItem(r_scene)
                    rb.setPen(QPen(QColor("#29B6F6"), 1.8, Qt.PenStyle.DashLine))
                    rb.setBrush(QColor(41, 182, 246, 38))
                    rb.setZValue(10)
                    self.scene().addItem(rb)
                    self._rubber_band_item = rb
                else:
                    self._rubber_band_item.setRect(r_scene)
            event.accept()
            return

        hovered = self.pick_primitive_at_view_pos(event.pos(), tolerance_px=14.0) or ""
        if hovered != self._hovered_id:
            self._hovered_id = hovered
            self.primitive_hovered.emit(hovered)
            if hovered:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            else:
                self.unsetCursor()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hovered_id:
            self._hovered_id = ""
            self.primitive_hovered.emit("")
            self.unsetCursor()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._panning and event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton, Qt.MouseButton.LeftButton):
            self._panning = False
            self._pan_last_pos = None
            self.unsetCursor()
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton and self._press_pt is not None:
            press_pt = self._press_pt
            was_box = self._dragging_box
            additive = self._drag_additive or bool(
                event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
            )
            self._press_pt = None
            self._dragging_box = False
            self._drag_additive = False
            self.clear_rubber_band()

            if was_box:
                hits = self.pick_primitives_in_view_rect(QRect(press_pt, event.pos()))
                self.primitives_box_selected.emit(hits, additive)
            else:
                picked = self.pick_primitive_at_view_pos(event.pos(), tolerance_px=14.0)
                if picked:
                    if additive:
                        self.primitive_toggle_clicked.emit(picked)
                    else:
                        self.primitive_clicked.emit(picked)
                elif not additive:
                    self.primitives_box_selected.emit([], False)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else (1.0 / 1.15)
        self.scale(factor, factor)


class SketchImportDialog(QDialog):
    """GUI dialog to ingest, inspect, edit, and extrude a paper sketch into 3D CAD."""

    analysis_finished = Signal(bool)
    generation_finished = Signal(bool)

    def __init__(self, parent: QWidget | None = None, *, initial_image_path: str | Path | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Paper Sketch — Deterministic OpenCV + Tesseract")
        self.resize(1240, 780)

        self.ingest_result: IngestResult | None = None
        self.generated_document: PartDocument | None = None
        self._image_path: Path | None = Path(initial_image_path) if initial_image_path else None
        self._suppress_table_signals = False
        self._worker: _WorkerThread | None = None
        self._cancelled = False
        self._selected_primitive_id: str | None = None
        self._selected_primitive_ids: list[str] = []
        self._hovered_primitive_id: str | None = None
        self._primitive_items: dict[str, tuple[object, QPen]] = {}
        self._primitive_scene_geom: dict[str, tuple[str, object]] = {}
        self._selection_halo_items: list[object] = []
        self._hover_halo_items: list[object] = []

        root = QVBoxLayout(self)

        # Top Bar: File selector + Tesseract Status Banner
        top_row = QHBoxLayout()
        self._path_edit = QLineEdit(self)
        self._path_edit.setPlaceholderText("Select scanned paper sketch or photo (.png, .jpg, .bmp, .tif)...")
        if self._image_path is not None:
            self._path_edit.setText(str(self._image_path))
        self._btn_browse = QPushButton("Browse Image...", self)
        self._btn_browse.clicked.connect(self._browse_image)
        self._btn_analyze = QPushButton("Re-Analyze Sketch", self)
        self._btn_analyze.clicked.connect(self.analyze_current_image)
        top_row.addWidget(QLabel("Sketch File:", self))
        top_row.addWidget(self._path_edit, 1)
        top_row.addWidget(self._btn_browse)
        top_row.addWidget(self._btn_analyze)
        root.addLayout(top_row)

        self._tess_banner = QLabel(self)
        self._tess_banner.setWordWrap(True)
        self._update_tesseract_banner()
        root.addWidget(self._tess_banner)

        # Main Splitter: Left = Canvas Preview, Right = Settings + Editable Dimensions Table
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(splitter, 1)

        # Left Preview Canvas
        left_panel = QWidget(splitter)
        left_vbox = QVBoxLayout(left_panel)
        left_vbox.setContentsMargins(0, 0, 0, 0)

        canvas_tools = QHBoxLayout()
        self._chk_show_bg = QCheckBox("Show Cleaned Sketch Background", self)
        self._chk_show_bg.setChecked(True)
        self._chk_show_bg.toggled.connect(self._redraw_preview)
        btn_fit = QPushButton("Fit View", self)
        btn_fit.clicked.connect(self._fit_view)
        self._lbl_summary = QLabel("No sketch loaded.", self)
        canvas_tools.addWidget(self._chk_show_bg)
        canvas_tools.addWidget(btn_fit)
        canvas_tools.addStretch(1)
        canvas_tools.addWidget(self._lbl_summary)
        left_vbox.addLayout(canvas_tools)

        self._scene = QGraphicsScene(self)
        self._view = _ZoomableSketchView(self._scene, self)
        self._view.setBackgroundBrush(QColor("#14181E"))
        self._view.primitive_clicked.connect(self.select_primitive)
        self._view.primitive_toggle_clicked.connect(lambda pid: self.select_primitive(pid, additive=True))
        self._view.primitives_box_selected.connect(self._on_box_selected)
        self._view.primitive_hovered.connect(self._on_primitive_hovered)

        # Shape Conversion Toolbar (deterministic snap/convert over drag/click selection)
        shape_bar = QHBoxLayout()
        shape_bar.addWidget(QLabel("Shapes (Convert Selection):", self))
        self._shape_buttons: list[QPushButton] = []
        for label_txt, shape_key in (
            ("Line", "line"),
            ("Circle", "circle"),
            ("Arc", "arc"),
            ("Rectangle", "rectangle"),
            ("Slot", "slot"),
            ("Spline", "spline"),
        ):
            btn_sh = QPushButton(label_txt, self)
            btn_sh.setEnabled(False)
            btn_sh.setToolTip(f"Deterministically convert selected strokes into a clean CAD {label_txt}")
            btn_sh.clicked.connect(lambda _chk=False, sk=shape_key: self.convert_selection_to(sk))
            shape_bar.addWidget(btn_sh)
            self._shape_buttons.append(btn_sh)
            setattr(self, f"_btn_conv_{shape_key}", btn_sh)

        self._btn_clear_sel = QPushButton("Clear Selection", self)
        self._btn_clear_sel.setEnabled(False)
        self._btn_clear_sel.clicked.connect(lambda: self.select_primitives([]))
        shape_bar.addWidget(self._btn_clear_sel)
        shape_bar.addStretch(1)
        left_vbox.addLayout(shape_bar)

        left_vbox.addWidget(self._view, 1)

        # Right Review Panel
        right_panel = QWidget(splitter)
        right_vbox = QVBoxLayout(right_panel)
        right_vbox.setContentsMargins(4, 0, 0, 0)

        # Cleanup & Extrusion Settings
        self._cfg_box = QGroupBox("Vectorization Cleanup & 3D Extrude Settings", right_panel)
        cfg_box = self._cfg_box
        cfg_form = QFormLayout(cfg_box)

        self._chk_deskew = QCheckBox("Auto-Deskew Perspective Quad", cfg_box)
        self._chk_deskew.setChecked(True)
        cfg_form.addRow(self._chk_deskew)

        self._chk_ortho = QCheckBox("Snap H / V / 90° Corners (Lines Only)", cfg_box)
        self._chk_ortho.setChecked(True)
        cfg_form.addRow(self._chk_ortho)

        self._spin_angle_tol = QDoubleSpinBox(cfg_box)
        self._spin_angle_tol.setRange(0.5, 20.0)
        self._spin_angle_tol.setDecimals(1)
        self._spin_angle_tol.setValue(8.0)
        self._spin_angle_tol.setSuffix(" deg")
        cfg_form.addRow("Angle Snap Tol:", self._spin_angle_tol)

        self._spin_straight = QDoubleSpinBox(cfg_box)
        self._spin_straight.setRange(0.005, 0.15)
        self._spin_straight.setDecimals(3)
        self._spin_straight.setSingleStep(0.005)
        self._spin_straight.setValue(0.035)
        cfg_form.addRow("Straightness Ratio:", self._spin_straight)

        self._spin_snap_mm = QDoubleSpinBox(cfg_box)
        self._spin_snap_mm.setRange(0.05, 10.0)
        self._spin_snap_mm.setDecimals(2)
        self._spin_snap_mm.setValue(0.75)
        self._spin_snap_mm.setSuffix(" mm")
        cfg_form.addRow("Endpoint Snap:", self._spin_snap_mm)

        self._cmb_unit = QComboBox(cfg_box)
        self._cmb_unit.addItem("mm", Unit.MM.value)
        self._cmb_unit.addItem("in", Unit.INCH.value)
        cfg_form.addRow("Default Unit:", self._cmb_unit)

        self._spin_depth = QDoubleSpinBox(cfg_box)
        self._spin_depth.setRange(0.1, 2000.0)
        self._spin_depth.setDecimals(2)
        self._spin_depth.setValue(10.0)
        self._spin_depth.setSuffix(" mm")
        cfg_form.addRow("Extrude Depth:", self._spin_depth)

        right_vbox.addWidget(cfg_box)

        # Editable OCR Dimensions Table
        self._dim_box = QGroupBox("Extracted OCR Dimensions & Bindings", right_panel)
        dim_box = self._dim_box
        dim_vbox = QVBoxLayout(dim_box)

        self._dim_table = QTableWidget(0, 7, dim_box)
        self._dim_table.setHorizontalHeaderLabels(["ID", "Raw OCR", "Value", "Unit", "Kind", "Target", "Status"])
        hdr = self._dim_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hdr.setStretchLastSection(True)
        self._dim_table.itemSelectionChanged.connect(self._on_table_selection_changed)
        dim_vbox.addWidget(self._dim_table, 1)

        self._selection_lbl = QLabel("Tip: Click any primitive (Ctrl/Shift+Click to multi-select) or Select All Holes.", dim_box)
        self._selection_lbl.setStyleSheet("color: #90CAF9; font-size: 8.5pt;")
        dim_vbox.addWidget(self._selection_lbl)

        tbl_btns = QHBoxLayout()
        btn_add_dim = QPushButton("+ Add Dimension", dim_box)
        btn_add_dim.clicked.connect(self._add_manual_dimension)
        self._btn_select_holes = QPushButton("Select All Holes", dim_box)
        self._btn_select_holes.setEnabled(False)
        self._btn_select_holes.clicked.connect(self.select_all_holes)
        self._spin_sel_dim = QDoubleSpinBox(dim_box)
        self._spin_sel_dim.setRange(0.01, 10000.0)
        self._spin_sel_dim.setDecimals(3)
        self._spin_sel_dim.setValue(10.0)
        self._spin_sel_dim.setEnabled(False)
        self._spin_sel_dim.setToolTip("Dimension value to assign to all currently selected primitives")
        self._btn_assign_dim = QPushButton("Assign / Update", dim_box)
        self._btn_assign_dim.setEnabled(False)
        self._btn_assign_dim.clicked.connect(self._assign_dimension_to_selected)
        btn_del_dim = QPushButton("- Remove Selected", dim_box)
        btn_del_dim.clicked.connect(self._remove_selected_dimension)
        tbl_btns.addWidget(btn_add_dim)
        tbl_btns.addWidget(self._btn_select_holes)
        tbl_btns.addWidget(self._spin_sel_dim)
        tbl_btns.addWidget(self._btn_assign_dim)
        tbl_btns.addWidget(btn_del_dim)
        tbl_btns.addStretch(1)
        dim_vbox.addLayout(tbl_btns)

        right_vbox.addWidget(dim_box, 1)

        splitter.setSizes([720, 500])

        # Bottom Action Buttons + Progress Indicator
        bottom_row = QHBoxLayout()
        self._status_lbl = QLabel("Ready.", self)
        self._status_lbl.setStyleSheet("color: #A8B3C2;")
        self._progress_bar = QProgressBar(self)
        self._progress_bar.setRange(0, 0)
        self._progress_bar.setMaximumWidth(180)
        self._progress_bar.setVisible(False)
        bottom_row.addWidget(self._status_lbl, 1)
        bottom_row.addWidget(self._progress_bar)
        btn_cancel = QPushButton("Cancel", self)
        btn_cancel.clicked.connect(self.reject)
        self._btn_generate = QPushButton("Generate 3D Model", self)
        self._btn_generate.setEnabled(False)
        self._btn_generate.clicked.connect(self._on_generate_3d)
        bottom_row.addWidget(btn_cancel)
        bottom_row.addWidget(self._btn_generate)
        root.addLayout(bottom_row)

        if self._image_path is not None and self._image_path.exists():
            self.analyze_current_image()

    def _update_tesseract_banner(self) -> None:
        status = get_tesseract_status()
        if status.available:
            self._tess_banner.setText(
                f"Tesseract OCR ready: {status.version} ({status.executable_path})"
            )
            self._tess_banner.setStyleSheet("color: #81C784; padding: 2px 4px;")
        else:
            self._tess_banner.setText(
                f"Tesseract OCR not detected — automatic text recognition disabled. "
                f"Install via: {status.install_hint} (you can still add dimensions manually below)."
            )
            self._tess_banner.setStyleSheet("color: #FFB74D; padding: 2px 4px;")

    def _browse_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Paper Sketch Image",
            str(Path.cwd()),
            "Sketch Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )
        if not path:
            return
        self._image_path = Path(path)
        self._path_edit.setText(path)
        self.analyze_current_image()

    def current_config(self) -> VectorizationConfig:
        return VectorizationConfig(
            snap_tolerance_mm=float(self._spin_snap_mm.value()),
            ortho_angle_tolerance_deg=float(self._spin_angle_tol.value()),
            auto_snap_orthogonal=self._chk_ortho.isChecked(),
            default_unit=Unit(self._cmb_unit.currentData()),
            enable_deskew=self._chk_deskew.isChecked(),
            straightness_ratio=float(self._spin_straight.value()),
            extrude_depth_mm=float(self._spin_depth.value()),
        )

    def _set_busy(self, busy: bool, status_text: str = "") -> None:
        self._btn_browse.setEnabled(not busy)
        self._btn_analyze.setEnabled(not busy)
        self._path_edit.setEnabled(not busy)
        self._cfg_box.setEnabled(not busy)
        self._dim_box.setEnabled(not busy)
        if busy:
            self._btn_generate.setEnabled(False)
            for b in self._shape_buttons:
                b.setEnabled(False)
            self._btn_clear_sel.setEnabled(False)
        else:
            has_geom = self.ingest_result is not None and bool(
                self.ingest_result.lines
                or self.ingest_result.circles
                or self.ingest_result.arcs
                or self.ingest_result.splines
            )
            self._btn_generate.setEnabled(has_geom)
            has_sel = bool(self._selected_primitive_ids)
            for b in self._shape_buttons:
                b.setEnabled(has_sel)
            self._btn_clear_sel.setEnabled(has_sel)
        self._progress_bar.setVisible(busy)
        if status_text:
            self._status_lbl.setText(status_text)

    def wait_for_idle(self, timeout_ms: int = 10000) -> bool:
        """Pump Qt events until any active background worker finishes (for tests and safe close)."""
        deadline = time.monotonic() + (timeout_ms / 1000.0)
        while self._worker is not None and time.monotonic() < deadline:
            QCoreApplication.processEvents()
            QThread.msleep(10)
        QCoreApplication.processEvents()
        return self._worker is None

    def _start_worker(
        self,
        fn: Callable[[], object],
        *,
        status_text: str,
        on_ok: Callable[[object], None],
        on_err: Callable[[str], None],
    ) -> None:
        if self._worker is not None:
            return
        self._set_busy(True, status_text)
        worker = _WorkerThread(fn, parent=None)
        self._worker = worker

        def _cleanup() -> None:
            _ACTIVE_THREADS.discard(worker)
            if self._worker is worker:
                self._worker = None
            worker.deleteLater()

        def _handle_ok(res: object) -> None:
            if self._worker is worker:
                self._worker = None
            if not self._cancelled:
                self._set_busy(False, "Ready.")
                on_ok(res)

        def _handle_err(msg: str) -> None:
            if self._worker is worker:
                self._worker = None
            if not self._cancelled:
                self._set_busy(False, f"Error: {msg}")
                on_err(msg)

        _ACTIVE_THREADS.add(worker)
        worker.finished_ok.connect(_handle_ok)
        worker.failed.connect(_handle_err)
        worker.finished.connect(_cleanup)
        worker.start()

    def _update_summary_label(self) -> str:
        obj = self.ingest_result
        if obj is None:
            self._lbl_summary.setText("No sketch loaded.")
            return "No sketch loaded."
        deskew_txt = "Deskewed | " if obj.perspective_corrected else ""
        summary = (
            f"{deskew_txt}Lines: {len(obj.lines)}, Arcs: {len(obj.arcs)}, "
            f"Circles: {len(obj.circles)}, Splines: {len(obj.splines)}, OCR: {len(obj.callouts)}"
        )
        self._lbl_summary.setText(summary)
        return summary

    def analyze_current_image(self) -> None:
        if self._worker is not None:
            return
        text_path = self._path_edit.text().strip()
        if not text_path:
            return
        src = Path(text_path)
        if not src.is_file():
            QMessageBox.warning(self, "File Not Found", f"Sketch file does not exist:\n{src}")
            return

        self._image_path = src
        cfg = self.current_config()

        def _run_analysis() -> IngestResult:
            pipe = SketchIngestPipeline()
            return pipe.run(src, config=cfg)

        def _on_ok(obj: object) -> None:
            assert isinstance(obj, IngestResult)
            self.ingest_result = obj
            self._populate_dimension_table()
            self._redraw_preview()
            self._fit_view()

            has_geom = bool(obj.lines or obj.circles or obj.arcs or obj.splines)
            self._btn_generate.setEnabled(has_geom)
            self._btn_select_holes.setEnabled(bool(obj.circles))
            self.select_primitives([])
            summary = self._update_summary_label()
            self._status_lbl.setText(f"Analysis complete — {summary}")
            self.analysis_finished.emit(True)

        def _on_err(msg: str) -> None:
            self.analysis_finished.emit(False)
            QMessageBox.critical(self, "Sketch Analysis Failed", msg)

        self._start_worker(
            _run_analysis,
            status_text="Analyzing paper sketch (OpenCV + Tesseract)...",
            on_ok=_on_ok,
            on_err=_on_err,
        )

    def _available_primitive_ids(self) -> list[str]:
        if self.ingest_result is None:
            return []
        ids = [l.id for l in self.ingest_result.lines]
        ids.extend(c.id for c in self.ingest_result.circles)
        ids.extend(a.id for a in self.ingest_result.arcs)
        ids.extend(sp.id for sp in self.ingest_result.splines)
        return ids

    def _populate_dimension_table(self) -> None:
        self._suppress_table_signals = True
        self._dim_table.setRowCount(0)
        if self.ingest_result is None:
            self._suppress_table_signals = False
            return

        binding_by_cid = {b.callout_id: b for b in self.ingest_result.bindings}
        prim_ids = self._available_primitive_ids()

        for c in self.ingest_result.callouts:
            b = binding_by_cid.get(c.id)
            self._append_table_row(
                callout_id=c.id,
                raw_text=c.raw_text,
                value=c.value,
                unit=c.unit.value,
                kind=b.kind if b else "line_length",
                target_id=b.target_primitive_id if b else (prim_ids[0] if prim_ids else ""),
                needs_review=c.needs_review,
                confidence=c.confidence,
            )
        self._suppress_table_signals = False

    def _append_table_row(
        self,
        *,
        callout_id: str,
        raw_text: str,
        value: float,
        unit: str,
        kind: str,
        target_id: str,
        needs_review: bool,
        confidence: float,
    ) -> None:
        row = self._dim_table.rowCount()
        self._dim_table.insertRow(row)

        it_id = QTableWidgetItem(callout_id)
        it_id.setFlags(it_id.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self._dim_table.setItem(row, 0, it_id)

        it_raw = QTableWidgetItem(raw_text)
        it_raw.setFlags(it_raw.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self._dim_table.setItem(row, 1, it_raw)

        it_val = QTableWidgetItem(f"{value:.3f}")
        self._dim_table.setItem(row, 2, it_val)

        cmb_unit = QComboBox(self._dim_table)
        cmb_unit.addItems([Unit.MM.value, Unit.INCH.value])
        cmb_unit.setCurrentText(unit)
        self._dim_table.setCellWidget(row, 3, cmb_unit)

        cmb_kind = QComboBox(self._dim_table)
        cmb_kind.addItems(["horizontal_distance", "vertical_distance", "line_length", "diameter", "radius"])
        cmb_kind.setCurrentText(kind)
        self._dim_table.setCellWidget(row, 4, cmb_kind)

        cmb_target = QComboBox(self._dim_table)
        prim_ids = self._available_primitive_ids()
        if prim_ids:
            cmb_target.addItems(prim_ids)
        if target_id and target_id in prim_ids:
            cmb_target.setCurrentText(target_id)
        self._dim_table.setCellWidget(row, 5, cmb_target)

        status_txt = f"Review ({confidence * 100:.0f}%)" if needs_review else f"OK ({confidence * 100:.0f}%)"
        it_status = QTableWidgetItem(status_txt)
        it_status.setFlags(it_status.flags() & ~Qt.ItemFlag.ItemIsEditable)
        if needs_review:
            it_status.setBackground(QColor("#664400"))
            it_status.setForeground(QColor("#FFD54F"))
        else:
            it_status.setForeground(QColor("#81C784"))
        self._dim_table.setItem(row, 6, it_status)

    def _add_manual_dimension(self) -> None:
        prim_ids = self._available_primitive_ids()
        if not prim_ids:
            return
        idx = self._dim_table.rowCount() + 1
        target = prim_ids[0]
        kind = "diameter" if target.startswith("circle_") else "line_length"
        self._append_table_row(
            callout_id=f"manual_{idx}",
            raw_text="Manual",
            value=10.0,
            unit=str(self._cmb_unit.currentData()),
            kind=kind,
            target_id=target,
            needs_review=False,
            confidence=1.0,
        )

    def _remove_selected_dimension(self) -> None:
        row = self._dim_table.currentRow()
        if row >= 0:
            self._dim_table.removeRow(row)

    def _describe_primitive(self, prim_id: str) -> tuple[str, str, float]:
        """Return (label_text, default_kind, measured_value_in_active_unit) for a primitive ID."""
        res = self.ingest_result
        unit = Unit(self._cmb_unit.currentData())
        if res is None:
            return prim_id, "line_length", 10.0
        for ln in res.lines:
            if ln.id == prim_id:
                dx = abs(ln.end_mm[0] - ln.start_mm[0])
                dy = abs(ln.end_mm[1] - ln.start_mm[1])
                length_mm = math.hypot(dx, dy)
                if dy <= max(0.05 * dx, 0.5):
                    kind = "horizontal_distance"
                elif dx <= max(0.05 * dy, 0.5):
                    kind = "vertical_distance"
                else:
                    kind = "line_length"
                val = Length.from_mm(length_mm).to(unit)
                return f"{prim_id} ({val:.2f} {unit.value}, {kind})", kind, val
        for cr in res.circles:
            if cr.id == prim_id:
                val = Length.from_mm(2.0 * cr.radius_mm).to(unit)
                return f"{prim_id} (Ø{val:.2f} {unit.value})", "diameter", val
        for ar in res.arcs:
            if ar.id == prim_id:
                r_mm = math.hypot(ar.start_mm[0] - ar.center_mm[0], ar.start_mm[1] - ar.center_mm[1])
                val = Length.from_mm(r_mm).to(unit)
                return f"{prim_id} (R{val:.2f} {unit.value})", "radius", val
        for sp in res.splines:
            if sp.id == prim_id:
                pts = sp.control_points_mm
                total_mm = sum(
                    math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                    for i in range(max(0, len(pts) - 1))
                )
                val = Length.from_mm(total_mm).to(unit)
                return f"{prim_id} (spline ~{val:.2f} {unit.value})", "line_length", val
        return prim_id, "line_length", 10.0

    def _clear_halo_list(self, items: list[object]) -> None:
        for it in items:
            try:
                if it.scene() is self._scene:  # type: ignore[attr-defined]
                    self._scene.removeItem(it)  # type: ignore[arg-type]
            except RuntimeError:
                pass
        items.clear()

    def _draw_halo_for_primitive(self, prim_id: str, *, color: QColor, width: float, z_val: float, radius_pad: float) -> list[object]:
        entry = self._primitive_scene_geom.get(prim_id)
        if entry is None:
            return []
        kind, geom = entry
        created: list[object] = []
        halo_pen = QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)

        if kind == "line":
            x0, y0, x1, y1 = geom  # type: ignore[misc]
            it = self._scene.addLine(float(x0), float(y0), float(x1), float(y1), halo_pen)
            it.setZValue(z_val)
            created.append(it)
        elif kind == "circle":
            cx, cy, r_px = geom  # type: ignore[misc]
            it = self._scene.addEllipse(
                float(cx) - float(r_px), float(cy) - float(r_px), 2.0 * float(r_px), 2.0 * float(r_px), halo_pen
            )
            it.setZValue(z_val)
            created.append(it)
            r_ring = float(r_px) + radius_pad
            ring_pen = QPen(color.lighter(115), max(1.5, width * 0.25), Qt.PenStyle.DashLine)
            ring_it = self._scene.addEllipse(
                float(cx) - r_ring, float(cy) - r_ring, 2.0 * r_ring, 2.0 * r_ring, ring_pen
            )
            ring_it.setZValue(z_val + 0.5)
            created.append(ring_it)
        else:
            pts = geom  # type: ignore[assignment]
            if pts and len(pts) >= 2:
                path = QPainterPath()
                path.moveTo(float(pts[0][0]), float(pts[0][1]))
                for p in pts[1:]:
                    path.lineTo(float(p[0]), float(p[1]))
                it = QGraphicsPathItem(path)
                it.setPen(halo_pen)
                it.setZValue(z_val)
                self._scene.addItem(it)
                created.append(it)
        return created

    def _update_overlay_halos(self) -> None:
        self._clear_halo_list(self._selection_halo_items)
        self._clear_halo_list(self._hover_halo_items)
        selected_set = set(self._selected_primitive_ids)
        if self._hovered_primitive_id and self._hovered_primitive_id not in selected_set:
            hover_col = QColor(129, 212, 250, 150)
            self._hover_halo_items.extend(
                self._draw_halo_for_primitive(self._hovered_primitive_id, color=hover_col, width=7.5, z_val=1.5, radius_pad=5.0)
            )
        sel_col = QColor(255, 238, 88, 175)
        for sid in self._selected_primitive_ids:
            self._selection_halo_items.extend(
                self._draw_halo_for_primitive(sid, color=sel_col, width=9.0, z_val=1.8, radius_pad=6.5)
            )

    def _on_primitive_hovered(self, prim_id: str) -> None:
        self._hovered_primitive_id = prim_id or None
        self._update_overlay_halos()

    def _highlight_primitive(self, prim_ids: list[str] | str | None) -> None:
        if isinstance(prim_ids, str):
            sel_set = {prim_ids}
        elif prim_ids:
            sel_set = set(prim_ids)
        else:
            sel_set = set()
        for pid, (item, orig_pen) in self._primitive_items.items():
            if pid in sel_set:
                hl_pen = QPen(QColor("#FFEE58"), 4.5)
                item.setPen(hl_pen)  # type: ignore[attr-defined]
                item.setZValue(5)  # type: ignore[attr-defined]
            else:
                item.setPen(orig_pen)  # type: ignore[attr-defined]
                item.setZValue(2)  # type: ignore[attr-defined]
        self._update_overlay_halos()

    def select_all_holes(self) -> None:
        """Select all detected circular holes for batch diameter assignment."""
        if self.ingest_result is None or not self.ingest_result.circles:
            return
        self.select_primitives([c.id for c in self.ingest_result.circles], additive=False)
        unit = Unit(self._cmb_unit.currentData())
        vals = [Length.from_mm(2.0 * c.radius_mm).to(unit) for c in self.ingest_result.circles]
        self._selection_lbl.setText(
            f"Selected {len(self._selected_primitive_ids)} holes: {', '.join(self._selected_primitive_ids)}"
        )
        self._spin_sel_dim.setValue(max(0.01, float(sum(vals) / len(vals))))

    def _on_box_selected(self, prim_ids: list, additive: bool) -> None:
        self.select_primitives([str(p) for p in prim_ids], additive=additive)

    def select_primitives(self, prim_ids: list[str], *, additive: bool = False) -> None:
        """Select zero, one, or many primitives cleanly (from drag-box, click, or programmatic call)."""
        if additive:
            merged = list(self._selected_primitive_ids)
            for pid in prim_ids:
                if pid not in merged:
                    merged.append(pid)
            self._selected_primitive_ids = merged
        else:
            seen: set[str] = set()
            self._selected_primitive_ids = [pid for pid in prim_ids if not (pid in seen or seen.add(pid))]

        self._selected_primitive_id = self._selected_primitive_ids[-1] if self._selected_primitive_ids else None
        self._highlight_primitive(self._selected_primitive_ids)

        has_sel = bool(self._selected_primitive_ids)
        for b in self._shape_buttons:
            b.setEnabled(has_sel)
        self._btn_clear_sel.setEnabled(has_sel)
        self._spin_sel_dim.setEnabled(has_sel)
        self._btn_assign_dim.setEnabled(has_sel)

        if not has_sel or self._selected_primitive_id is None:
            self._selection_lbl.setText("Tip: Drag a box or click any primitive (Ctrl/Shift+Drag to add).")
            return

        focus_id = self._selected_primitive_id
        desc, _, measured_val = self._describe_primitive(focus_id)
        if len(self._selected_primitive_ids) > 1:
            preview_ids = ", ".join(self._selected_primitive_ids[:5])
            suffix = ", ..." if len(self._selected_primitive_ids) > 5 else ""
            self._selection_lbl.setText(f"Selected ({len(self._selected_primitive_ids)}): {preview_ids}{suffix}")
        else:
            self._selection_lbl.setText(f"Selected: {desc}")

        matched_row = -1
        self._suppress_table_signals = True
        try:
            for row in range(self._dim_table.rowCount()):
                cmb_target: QComboBox = self._dim_table.cellWidget(row, 5)  # type: ignore[assignment]
                if cmb_target.currentText() == focus_id:
                    matched_row = row
                    self._dim_table.selectRow(row)
                    self._dim_table.scrollToItem(self._dim_table.item(row, 0))
                    break
        finally:
            self._suppress_table_signals = False

        if matched_row >= 0:
            try:
                existing_val = float(self._dim_table.item(matched_row, 2).text().strip())
                self._spin_sel_dim.setValue(existing_val)
            except ValueError:
                self._spin_sel_dim.setValue(max(0.01, measured_val))
        else:
            self._spin_sel_dim.setValue(max(0.01, measured_val))

    def select_primitive(self, prim_id: str, *, additive: bool = False) -> None:
        """Highlight one or more primitives on the canvas, sync table selection, and populate direct value input."""
        if additive and prim_id in self._selected_primitive_ids and len(self._selected_primitive_ids) > 1:
            remaining = [p for p in self._selected_primitive_ids if p != prim_id]
            self.select_primitives(remaining, additive=False)
            return
        self.select_primitives([prim_id], additive=additive)

    def _refresh_table_targets_after_conversion(
        self, removed_ids: set[str], remapped_single_target: str | None
    ) -> None:
        prim_ids = self._available_primitive_ids()
        for row in range(self._dim_table.rowCount() - 1, -1, -1):
            cmb_target: QComboBox = self._dim_table.cellWidget(row, 5)  # type: ignore[assignment]
            cur = cmb_target.currentText()
            if cur in removed_ids:
                if remapped_single_target is not None:
                    cur = remapped_single_target
                else:
                    self._dim_table.removeRow(row)
                    continue
            cmb_target.blockSignals(True)
            cmb_target.clear()
            if prim_ids:
                cmb_target.addItems(prim_ids)
                if cur in prim_ids:
                    cmb_target.setCurrentText(cur)
            cmb_target.blockSignals(False)

    def convert_selection_to(
        self,
        target_shape: str,
        *,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
    ) -> list[str]:
        """Deterministically convert currently selected primitives into clean CAD geometry."""
        if self.ingest_result is None or not self._selected_primitive_ids:
            return []
        removed_ids = set(self._selected_primitive_ids)
        try:
            new_ids = convert_selected_primitives(
                self.ingest_result,
                self._selected_primitive_ids,
                target_shape,
                diameter_mm=diameter_mm,
                width_mm=width_mm,
                height_mm=height_mm,
            )
        except Exception as exc:
            QMessageBox.warning(self, "Shape Conversion Failed", str(exc))
            return []

        remapped = new_ids[0] if len(new_ids) == 1 else None
        self._refresh_table_targets_after_conversion(removed_ids, remapped)
        self._redraw_preview()
        self.select_primitives(new_ids, additive=False)

        has_geom = bool(
            self.ingest_result.lines
            or self.ingest_result.circles
            or self.ingest_result.arcs
            or self.ingest_result.splines
        )
        self._btn_generate.setEnabled(has_geom)
        self._btn_select_holes.setEnabled(bool(self.ingest_result.circles))
        summary = self._update_summary_label()
        self._status_lbl.setText(f"Converted {len(removed_ids)} primitive(s) -> {target_shape.title()} ({', '.join(new_ids)}) | {summary}")
        return new_ids

    def _on_table_selection_changed(self) -> None:
        if self._suppress_table_signals:
            return
        row = self._dim_table.currentRow()
        if row < 0:
            return
        cmb_target: QComboBox = self._dim_table.cellWidget(row, 5)  # type: ignore[assignment]
        if cmb_target is not None:
            pid = cmb_target.currentText()
            if pid:
                self._selected_primitive_ids = [pid]
                self._selected_primitive_id = pid
                self._highlight_primitive(self._selected_primitive_ids)
                desc, _, measured_val = self._describe_primitive(pid)
                self._selection_lbl.setText(f"Selected: {desc}")
                self._spin_sel_dim.setEnabled(True)
                self._btn_assign_dim.setEnabled(True)
                for b in self._shape_buttons:
                    b.setEnabled(True)
                self._btn_clear_sel.setEnabled(True)
                try:
                    self._spin_sel_dim.setValue(float(self._dim_table.item(row, 2).text().strip()))
                except Exception:
                    self._spin_sel_dim.setValue(max(0.01, measured_val))

    def _assign_dimension_to_selected(self) -> None:
        if not self._selected_primitive_ids and not self._selected_primitive_id:
            return
        targets = self._selected_primitive_ids or ([self._selected_primitive_id] if self._selected_primitive_id else [])
        val = float(self._spin_sel_dim.value())
        last_row = -1

        for pid in targets:
            existing_row = -1
            for row in range(self._dim_table.rowCount()):
                cmb_target: QComboBox = self._dim_table.cellWidget(row, 5)  # type: ignore[assignment]
                if cmb_target.currentText() == pid:
                    existing_row = row
                    break
            if existing_row >= 0:
                val_item = self._dim_table.item(existing_row, 2)
                if val_item is not None:
                    val_item.setText(f"{val:.3f}")
                st_item = self._dim_table.item(existing_row, 6)
                if st_item is not None:
                    st_item.setText("OK (100%)")
                    st_item.setBackground(QColor(0, 0, 0, 0))
                    st_item.setForeground(QColor("#81C784"))
                last_row = existing_row
            else:
                _, default_kind, _ = self._describe_primitive(pid)
                idx = self._dim_table.rowCount() + 1
                self._append_table_row(
                    callout_id=f"manual_{idx}",
                    raw_text="Assigned",
                    value=val,
                    unit=str(self._cmb_unit.currentData()),
                    kind=default_kind,
                    target_id=pid,
                    needs_review=False,
                    confidence=1.0,
                )
                last_row = self._dim_table.rowCount() - 1

        if last_row >= 0:
            self._dim_table.selectRow(last_row)

    def _sync_table_into_result(self) -> None:
        if self.ingest_result is None:
            return
        old_by_id = {c.id: c for c in self.ingest_result.callouts}
        new_callouts: list[DimensionCallout] = []
        new_bindings: list[DimensionBinding] = []

        for row in range(self._dim_table.rowCount()):
            cid = self._dim_table.item(row, 0).text().strip()
            raw = self._dim_table.item(row, 1).text().strip()
            try:
                val = float(self._dim_table.item(row, 2).text().strip())
            except ValueError:
                raise ValueError(f"Invalid numeric dimension value at row {row + 1}")
            if val <= 0:
                raise ValueError(f"Dimension value must be positive at row {row + 1}")

            cmb_unit: QComboBox = self._dim_table.cellWidget(row, 3)  # type: ignore[assignment]
            cmb_kind: QComboBox = self._dim_table.cellWidget(row, 4)  # type: ignore[assignment]
            cmb_target: QComboBox = self._dim_table.cellWidget(row, 5)  # type: ignore[assignment]

            unit = Unit(cmb_unit.currentText())
            kind = cmb_kind.currentText()
            target_id = cmb_target.currentText()
            old = old_by_id.get(cid)

            new_callouts.append(
                DimensionCallout(
                    id=cid,
                    raw_text=raw,
                    value=val,
                    unit=unit,
                    bbox_px=old.bbox_px if old else (0, 0, 0, 0),
                    confidence=old.confidence if old else 1.0,
                    prefix=old.prefix if old else "",
                    multiplicity=old.multiplicity if old else 1,
                    needs_review=False,
                    center_mm=old.center_mm if old else None,
                )
            )
            if target_id:
                new_bindings.append(DimensionBinding(callout_id=cid, target_primitive_id=target_id, kind=kind, name=cid))

        self.ingest_result.callouts = new_callouts
        self.ingest_result.bindings = new_bindings
        self.ingest_result.config = self.current_config()

    def _redraw_preview(self) -> None:
        self._view.clear_rubber_band()
        self._selection_halo_items.clear()
        self._hover_halo_items.clear()
        self._primitive_scene_geom.clear()
        self._scene.clear()
        self._primitive_items.clear()
        res = self.ingest_result
        if res is None:
            self._view.set_pick_targets([])
            return

        pick_targets: list[tuple[str, str, object]] = []

        s = max(res.mm_per_px, 1e-6)
        h_px = float(res.image_height_px)

        def to_scene(pt_mm: tuple[float, float]) -> tuple[float, float]:
            return (pt_mm[0] / s, h_px - (pt_mm[1] / s))

        # Cleaned sketch grayscale background
        if self._chk_show_bg.isChecked() and res.preprocessed is not None:
            gray = np.ascontiguousarray(res.preprocessed.normalized_gray, dtype=np.uint8)
            gh, gw = gray.shape[:2]
            qimg = QImage(gray.data, gw, gh, gw, QImage.Format.Format_Grayscale8).copy()
            pix = QPixmap.fromImage(qimg)
            bg_item = self._scene.addPixmap(pix)
            bg_item.setOpacity(0.55)
            bg_item.setZValue(0)

        # Draw VectorLines (cyan)
        pen_line = QPen(QColor("#29B6F6"), 2.5)
        for ln in res.lines:
            x0, y0 = to_scene(ln.start_mm)
            x1, y1 = to_scene(ln.end_mm)
            item = self._scene.addLine(x0, y0, x1, y1, pen_line)
            item.setData(0, ln.id)
            item.setZValue(2)
            self._primitive_items[ln.id] = (item, pen_line)
            geom_l = (x0, y0, x1, y1)
            self._primitive_scene_geom[ln.id] = ("line", geom_l)
            pick_targets.append((ln.id, "line", geom_l))

        # Draw VectorCircles (orange)
        pen_circ = QPen(QColor("#FFA726"), 2.5)
        for cr in res.circles:
            cx, cy = to_scene(cr.center_mm)
            r_px = cr.radius_mm / s
            item = self._scene.addEllipse(cx - r_px, cy - r_px, 2 * r_px, 2 * r_px, pen_circ)
            item.setData(0, cr.id)
            item.setZValue(2)
            self._primitive_items[cr.id] = (item, pen_circ)
            geom_c = (cx, cy, r_px)
            self._primitive_scene_geom[cr.id] = ("circle", geom_c)
            pick_targets.append((cr.id, "circle", geom_c))

        # Draw VectorArcs (lime)
        pen_arc = QPen(QColor("#66BB6A"), 2.5)
        for ar in res.arcs:
            cx, cy = to_scene(ar.center_mm)
            r_px = math.hypot(ar.start_mm[0] - ar.center_mm[0], ar.start_mm[1] - ar.center_mm[1]) / s
            a0 = math.atan2(ar.start_mm[1] - ar.center_mm[1], ar.start_mm[0] - ar.center_mm[0])
            a1 = math.atan2(ar.end_mm[1] - ar.center_mm[1], ar.end_mm[0] - ar.center_mm[0])
            sweep = (a1 - a0) % (2.0 * math.pi) if ar.ccw else -((a0 - a1) % (2.0 * math.pi))
            path = QPainterPath()
            arc_pts: list[tuple[float, float]] = []
            for step_i in range(25):
                ang = a0 + sweep * (step_i / 24.0)
                px = cx + r_px * math.cos(ang)
                py = cy - r_px * math.sin(ang)
                arc_pts.append((px, py))
                if step_i == 0:
                    path.moveTo(px, py)
                else:
                    path.lineTo(px, py)
            item = QGraphicsPathItem(path)
            item.setPen(pen_arc)
            item.setData(0, ar.id)
            item.setZValue(2)
            self._scene.addItem(item)
            self._primitive_items[ar.id] = (item, pen_arc)
            self._primitive_scene_geom[ar.id] = ("arc", arc_pts)
            pick_targets.append((ar.id, "arc", arc_pts))

        # Draw VectorSplines (magenta)
        pen_sp = QPen(QColor("#EC407A"), 2.5)
        for sp in res.splines:
            if len(sp.control_points_mm) < 2:
                continue
            path = QPainterPath()
            sp_pts = [to_scene(p) for p in sp.control_points_mm]
            path.moveTo(*sp_pts[0])
            for pt_s in sp_pts[1:]:
                path.lineTo(*pt_s)
            if sp.closed:
                path.closeSubpath()
                sp_pts.append(sp_pts[0])
            item = QGraphicsPathItem(path)
            item.setPen(pen_sp)
            item.setData(0, sp.id)
            item.setZValue(2)
            self._scene.addItem(item)
            self._primitive_items[sp.id] = (item, pen_sp)
            self._primitive_scene_geom[sp.id] = ("spline", sp_pts)
            pick_targets.append((sp.id, "spline", sp_pts))

        self._view.set_pick_targets(pick_targets)
        valid_sel = [pid for pid in self._selected_primitive_ids if pid in self._primitive_items]
        self._selected_primitive_ids = valid_sel
        self._selected_primitive_id = valid_sel[-1] if valid_sel else None
        if valid_sel:
            self._highlight_primitive(valid_sel)
        else:
            self._update_overlay_halos()

        # Draw OCR Callout boxes & labels
        for c in res.callouts:
            bx, by, bw, bh = c.bbox_px
            if bw <= 0 or bh <= 0:
                continue
            col = QColor("#FFB300") if c.needs_review else QColor("#00E676")
            rect_item = QGraphicsRectItem(bx, by, bw, bh)
            rect_item.setPen(QPen(col, 1.8, Qt.PenStyle.DashLine))
            rect_item.setZValue(3)
            self._scene.addItem(rect_item)

            lbl = QGraphicsSimpleTextItem(f"{c.value:g} {c.unit.value}")
            lbl.setBrush(col)
            lbl.setPos(bx, max(0, by - 18))
            lbl.setZValue(4)
            self._scene.addItem(lbl)

    def _fit_view(self) -> None:
        rect = self._scene.itemsBoundingRect()
        if not rect.isNull():
            self._view.fitInView(rect.adjusted(-20, -20, 20, 20), Qt.AspectRatioMode.KeepAspectRatio)

    def _on_generate_3d(self) -> None:
        if self.ingest_result is None or self._worker is not None:
            return
        try:
            self._sync_table_into_result()
        except Exception as exc:
            QMessageBox.critical(self, "3D Generation Failed", str(exc))
            return

        ingest_res = self.ingest_result
        part_name = self._image_path.stem.replace("_", " ").title() if self._image_path else "Imported Sketch"
        depth = Length.from_mm(float(self._spin_depth.value()))

        def _run_build() -> PartDocument:
            doc = ingest_to_part_document(
                ingest_res,
                part_name=part_name,
                extrude_depth=depth,
            )
            build = doc.rebuild()
            if not build.success:
                errs = "; ".join(st.message for st in build.feature_statuses if not st.success)
                raise RuntimeError(f"3D rebuild failed: {errs}")
            return doc

        def _on_ok(obj: object) -> None:
            assert isinstance(obj, PartDocument)
            self.generated_document = obj
            self._status_lbl.setText("3D model ready.")
            self.generation_finished.emit(True)
            self.accept()

        def _on_err(msg: str) -> None:
            self.generation_finished.emit(False)
            QMessageBox.critical(self, "3D Generation Failed", msg)

        self._start_worker(
            _run_build,
            status_text="Solving sketch & building 3D B-Rep solid...",
            on_ok=_on_ok,
            on_err=_on_err,
        )

    def _detach_on_close(self) -> None:
        self._cancelled = True
        worker = self._worker
        if worker is not None and worker.isRunning():
            worker.wait(300)

    def reject(self) -> None:
        self._detach_on_close()
        super().reject()

    def closeEvent(self, event) -> None:
        self._detach_on_close()
        super().closeEvent(event)
