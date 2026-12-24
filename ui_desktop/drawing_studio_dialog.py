"""Base Drawing Studio dialog — Phase D unified 2.5D & multi-view review workbench.

Connects the Phase A managed local-only VLM engine, Phase B ``DrawingBlueprint`` +
4-stage Set-of-Mark harness, Phase C drawing versions (V1-V4) + 3D-print suggestions,
and Phase D blueprint SVG rendering before sending clean geometry to 3D CAD.
"""

from __future__ import annotations

import copy
import logging
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QPoint, QRectF, QSettings, QThread, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap, QTransform, QValidator
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsPathItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cad_core.modeling.document import PartDocument
from cad_core.units import Length, Unit
from sketch_ingest import (
    BlueprintConflict,
    BlueprintView,
    DrawingBlueprint,
    DrawingIngestHarness,
    DrawingVariant,
    IngestCancelledError,
    LocalAiSetupRequiredError,
    VARIANT_IDS,
    VariantStudioBundle,
    VectorizationConfig,
    apply_design_suggestions,
    blueprint_view_to_ingest_result,
    compute_variant_metrics,
    export_blueprint_svg,
    generate_drawing_variants,
    ingest_to_part_document,
    measured_from_drawing,
    missing_sizes,
    not_understood_reason,
    prepare_harness_image,
    primary_view,
    reasons_not_to_build,
    recheck_blueprint_after_edit,
    set_view_overall_size,
)
from sketch_ingest.blueprint import SHORT_EDGE, overlapping_holes, set_section_size
from sketch_ingest.image_files import read_image
from sketch_ingest.local_ai import LocalAiSettingsManager, QtSettingsAdapter
from sketch_ingest.pipeline import add_notches
from sketch_ingest.size_text import typed_size_mm
from sketch_ingest.solid_builder import build_solid_part
from sketch_ingest.solid_parts import FLAT_PART, SolidPart
from sketch_ingest.studio_render import _fmt_len as _fmt_len_short
from ui_desktop.local_ai_settings_dialog import LocalAiSettingsDialog
from ui_desktop.solid_form import BUILD, CANCEL, SolidFormFn, SolidPartDialog
from ui_desktop.worker_utils import release_worker

_LOG = logging.getLogger("cad3dprint.drawing_studio")

# Dimension kinds whose value can be typed in the table, with the view axis they size (None = hole diameter).
_EDITABLE_DIM_KINDS = ("width", "height", "depth", "thickness", "diameter", "section")

_ROLE_HINTS: tuple[tuple[str, str], ...] = (
    ("Auto", ""),
    ("2.5D Single View", "single_2_5d"),
    ("Top", "top"),
    ("Front", "front"),
    ("Right", "right"),
    ("Left", "left"),
    ("Back", "back"),
    ("Bottom", "bottom"),
)


_VARIANT_TITLES = {
    "v1_literal": "V1 — Cleaned As-Drawn",
    "v2_symmetric": "V2 — Symmetric",
    "v3_print_practical": "V3 — 3D-Print Practical",
    "v4_polished": "V4 — Polished",
}
_VARIANT_SUBTITLES = {
    "v1_literal": "Exact written dims, snapped",
    "v2_symmetric": "Equalized bolt patterns && insets",
    "v3_print_practical": "DFM clearances, walls, inner fillets",
    "v4_polished": "DFM + concentric outer fillets",
}


def _parse_length_mm(text: str, unit: Unit) -> float | None:
    """A typed size in mm; plain numbers are in ``unit``, and ``54 3/4``, ``3/4"`` or ``19 mm`` work too."""
    return typed_size_mm(text, unit.value)


class _LengthBox(QDoubleSpinBox):
    """Size box that always holds mm but shows and reads the drawing's unit, fractions of an inch included."""

    def __init__(self, missing_text: Callable[[Unit], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._unit = Unit.MM
        self._missing_text = missing_text
        self.lineEdit().setPlaceholderText("Type the size, for example 5")
        self.setDecimals(4)
        self.setRange(0.0, 2000.0)
        # Only a finished number counts, not every digit while typing "20"
        self.setKeyboardTracking(False)
        self.set_unit(Unit.MM)

    def set_unit(self, unit: Unit) -> None:
        self._unit = unit
        self.setSingleStep(25.4 / 16.0 if unit == Unit.INCH else 1.0)
        self.setSpecialValueText(self._missing_text(unit))
        self.setValue(self.value())  # show it in the new unit

    def setValue(self, value: float) -> None:  # noqa: N802 (Qt name)
        super().setValue(value)
        self._empty_if_missing()

    def _empty_if_missing(self) -> None:
        """While the box is in use, the sentence about the missing size makes room: digits typed into it were lost."""
        if self.hasFocus() and self.value() == self.minimum():
            self.lineEdit().clear()

    def focusInEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().focusInEvent(event)
        self._empty_if_missing()

    def focusOutEvent(self, event) -> None:  # noqa: N802 (Qt name)
        super().focusOutEvent(event)
        if self.value() == self.minimum():
            self.setValue(self.value())  # left empty: say again what will happen

    def textFromValue(self, value: float) -> str:  # noqa: N802 (Qt name)
        return _fmt_len_short(value, self._unit)

    def valueFromText(self, text: str) -> float:  # noqa: N802
        value = _parse_length_mm(text, self._unit)
        return self.value() if value is None else value

    def validate(self, text: str, pos: int) -> object:
        value = _parse_length_mm(text, self._unit)
        ok = value is not None and self.minimum() <= value <= self.maximum()
        return (QValidator.State.Acceptable if ok else QValidator.State.Intermediate, text, pos)


def _btn_text(text: str) -> str:
    """Escape ``&``, which Qt buttons would otherwise swallow as a keyboard-shortcut marker."""
    return text.replace("&", "&&")


def _bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    # Copy buffer so QImage owns its pixels cleanly after rgb goes out of scope
    img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(img)


class _StudioWorker(QThread):
    """Background worker keeping image prep, VLM inference, and B-Rep builds off the UI thread."""

    finished_ok = Signal(object)
    setup_required = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, fn: Callable[[], object], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn()
            self.finished_ok.emit(res)
        except LocalAiSetupRequiredError as exc:
            self.setup_required.emit(str(exc))
        except IngestCancelledError:
            self.cancelled.emit()
        except BaseException as exc:
            _LOG.error("Drawing Studio background task failed", exc_info=True)
            self.failed.emit(str(exc) or type(exc).__name__)


class _BlueprintCanvasView(QGraphicsView):
    """Zoomable, pannable 2D CAD Blueprint canvas rendered with exact QPainterPath arcs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        self.setBackgroundBrush(QColor("#11161D"))
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self._panning = False
        self._pan_last: QPoint | None = None
        self._user_zoomed = False

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # The drawing is often loaded before the window has its real size: keep it fitted until the user zooms
        if not self._user_zoomed:
            self.fit_all()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        self._user_zoomed = True
        self.scale(factor, factor)

    def mousePressEvent(self, event) -> None:
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._panning = True
            self._pan_last = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._panning and self._pan_last is not None:
            delta = event.pos() - self._pan_last
            self._pan_last = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._panning and event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._panning = False
            self._pan_last = None
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _add_grid(self, rect: QRectF) -> None:
        minor_pen = QPen(QColor("#1B2430"), 0.8)
        minor_pen.setCosmetic(True)
        major_pen = QPen(QColor("#283546"), 1.0)
        major_pen.setCosmetic(True)

        step = 10.0
        span = max(rect.width(), rect.height())
        if span > 400.0:
            step = 25.0
        elif span < 40.0:
            step = 5.0

        x0 = math.floor(rect.left() / step) * step
        y0 = math.floor(rect.top() / step) * step
        x = x0
        idx = 0
        while x <= rect.right() + step:
            pen = major_pen if (idx % 5 == 0) else minor_pen
            self._scene.addLine(x, rect.top(), x, rect.bottom(), pen).setZValue(-5)
            x += step
            idx += 1
        y = y0
        idx = 0
        while y <= rect.bottom() + step:
            pen = major_pen if (idx % 5 == 0) else minor_pen
            self._scene.addLine(rect.left(), y, rect.right(), y, pen).setZValue(-5)
            y += step
            idx += 1

    def _add_view_at(
        self,
        view: BlueprintView,
        ox: float,
        oy: float,
        *,
        unit: Unit,
        show_dimensions: bool,
        show_centerlines: bool,
        conflicts: Sequence[BlueprintConflict],
    ) -> QRectF:
        """Draw one ``BlueprintView`` in mm scene coordinates with bottom-left at ``(ox, oy + h)``."""
        w = max(1.0, float(view.profile.width_mm))
        h = max(1.0, float(view.profile.height_mm))

        def to_scene(x_mm: float, y_mm: float) -> tuple[float, float]:
            return (ox + x_mm, oy + (h - y_mm))

        res = blueprint_view_to_ingest_result(view)
        prof_pen = QPen(QColor("#7CC0F5"), 2.2)
        prof_pen.setCosmetic(True)
        feat_pen = QPen(QColor("#8ED081"), 1.8)
        feat_pen.setCosmetic(True)
        cl_pen = QPen(QColor("#627892"), 1.0, Qt.PenStyle.DashDotLine)
        cl_pen.setCosmetic(True)
        dim_pen = QPen(QColor("#D8B36A"), 1.1)
        dim_pen.setCosmetic(True)
        dim_color = QColor("#F1D491")
        title_color = QColor("#E6EDF5")

        # Rank feature conflicts by severity
        sev_rank = {"info": 1, "warning": 2, "error": 3}
        feat_sev: dict[str, str] = {}
        for c in conflicts:
            if c.view_ids and view.id not in c.view_ids:
                continue
            for fid in c.feature_ids:
                prev = feat_sev.get(fid)
                if prev is None or sev_rank.get(c.severity, 0) > sev_rank.get(prev, 0):
                    feat_sev[fid] = c.severity

        # View title
        title_item = QGraphicsSimpleTextItem(view.title)
        title_font = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
        title_item.setFont(title_font)
        title_item.setBrush(QBrush(title_color))
        title_item.setFlag(QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        if view.is_long_part:
            # A long part is only a few pixels high on screen: keep the title a text line above it
            title_item.setTransform(QTransform.fromTranslate(0.0, -title_item.boundingRect().height() - 6.0))
            title_item.setPos(ox, oy)
        else:
            title_item.setPos(ox, oy - max(6.0, 0.14 * h))
        self._scene.addItem(title_item)

        # Light translucent plate backdrop rect (or circle)
        fill_brush = QBrush(QColor(66, 133, 204, 24))
        if view.profile.shape == "circle" and res.circles:
            c0 = res.circles[0]
            cx_s, cy_s = to_scene(c0.center_mm[0], c0.center_mm[1])
            r_s = float(c0.radius_mm)
            el = self._scene.addEllipse(cx_s - r_s, cy_s - r_s, 2.0 * r_s, 2.0 * r_s, prof_pen, fill_brush)
            el.setZValue(1)
        else:
            # Draw subtle bounding/polygon fill for sharp shapes
            if len(view.profile.vertices_mm) >= 3 and not any(r > 1e-6 for r in view.profile.corner_radii_mm):
                poly_path = QPainterPath()
                p0x, p0y = to_scene(*view.profile.vertices_mm[0])
                poly_path.moveTo(p0x, p0y)
                for px, py in view.profile.vertices_mm[1:]:
                    poly_path.lineTo(*to_scene(px, py))
                poly_path.closeSubpath()
                p_item = QGraphicsPathItem(poly_path)
                p_item.setBrush(fill_brush)
                p_item.setPen(QPen(Qt.PenStyle.NoPen))
                p_item.setZValue(0)
                self._scene.addItem(p_item)

            for ln in res.lines:
                x0, y0 = to_scene(*ln.start_mm)
                x1, y1 = to_scene(*ln.end_mm)
                self._scene.addLine(x0, y0, x1, y1, prof_pen).setZValue(2)

            for arc in res.arcs:
                cx_mm, cy_mm = arc.center_mm
                x0_mm, y0_mm = arc.start_mm
                x1_mm, y1_mm = arc.end_mm
                r_mm = math.hypot(x0_mm - cx_mm, y0_mm - cy_mm)
                if r_mm <= 1e-4:
                    continue
                cx_s, cy_s = to_scene(cx_mm, cy_mm)
                # Qt arcTo angles match Y-up math angles (0 deg = +X, +90 deg = screen up)
                start_deg = math.degrees(math.atan2(y0_mm - cy_mm, x0_mm - cx_mm))
                end_deg = math.degrees(math.atan2(y1_mm - cy_mm, x1_mm - cx_mm))
                sweep_deg = ((end_deg - start_deg) % 360.0) if arc.ccw else -((start_deg - end_deg) % 360.0)
                path = QPainterPath()
                rect = QRectF(cx_s - r_mm, cy_s - r_mm, 2.0 * r_mm, 2.0 * r_mm)
                path.arcMoveTo(rect, start_deg)
                path.arcTo(rect, start_deg, sweep_deg)
                item = QGraphicsPathItem(path)
                item.setPen(prof_pen)
                item.setZValue(2)
                self._scene.addItem(item)

        # Symmetry centerlines
        if show_centerlines:
            if "bilateral_x" in view.implied_symmetry:
                mx, y0 = to_scene(0.5 * w, 0.0)
                _, y1 = to_scene(0.5 * w, h)
                self._scene.addLine(mx, y1 - 3.0, mx, y0 + 3.0, cl_pen).setZValue(1)
            if "bilateral_y" in view.implied_symmetry:
                x0, my = to_scene(0.0, 0.5 * h)
                x1, _ = to_scene(w, 0.5 * h)
                self._scene.addLine(x0 - 3.0, my, x1 + 3.0, my, cl_pen).setZValue(1)

        # Interior features + crosshairs + conflict highlights
        mono_font = QFont("Consolas", 8)
        labeled_groups: set[tuple[str, float]] = set()
        for feat in view.features:
            cx_s, cy_s = to_scene(*feat.center_mm)
            sev = feat_sev.get(feat.id)
            if feat.kind in ("hole", "circle_boss") and feat.diameter_mm and feat.diameter_mm > 0.0:
                r = 0.5 * float(feat.diameter_mm)
                pen = feat_pen
                if sev == "error":
                    pen = QPen(QColor("#F06464"), 2.0)
                    pen.setCosmetic(True)
                elif sev == "warning":
                    pen = QPen(QColor("#E8B04B"), 2.0)
                    pen.setCosmetic(True)
                fill = QBrush(QColor(142, 208, 129, 32)) if feat.kind == "circle_boss" else QBrush(QColor("#11161D"))
                self._scene.addEllipse(cx_s - r, cy_s - r, 2.0 * r, 2.0 * r, pen, fill).setZValue(3)
                if sev in ("error", "warning"):
                    ring_pen = QPen(QColor("#F06464" if sev == "error" else "#E8B04B"), 1.4, Qt.PenStyle.DashLine)
                    ring_pen.setCosmetic(True)
                    self._scene.addEllipse(cx_s - r - 2.2, cy_s - r - 2.2, 2.0 * (r + 2.2), 2.0 * (r + 2.2), ring_pen).setZValue(4)
                if show_centerlines:
                    ch = r + 2.0
                    self._scene.addLine(cx_s - ch, cy_s, cx_s + ch, cy_s, cl_pen).setZValue(3)
                    self._scene.addLine(cx_s, cy_s - ch, cx_s, cy_s + ch, cl_pen).setZValue(3)
                if show_dimensions:
                    gk = (feat.group_id or feat.id, round(float(feat.diameter_mm), 2))
                    if gk not in labeled_groups:
                        labeled_groups.add(gk)
                        cnt = sum(1 for f in view.features if f.kind == "hole" and f.group_id == feat.group_id) if feat.group_id else 1
                        prefix = f"{cnt}x " if cnt > 1 else ""
                        lbl = QGraphicsSimpleTextItem(f"{prefix}Ø{_fmt_len_short(float(feat.diameter_mm), unit)}")
                        lbl.setFont(mono_font)
                        lbl.setBrush(QBrush(dim_color))
                        lbl.setFlag(QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
                        lbl.setPos(cx_s + r + 1.2, cy_s - r - 1.2)
                        lbl.setZValue(5)
                        self._scene.addItem(lbl)

        # Sections of a long part: notches are hatched, every section has its size below
        off = max(5.0, 0.14 * max(w, h))
        for section in view.sections:
            x0, x1 = ox + section.start_mm, ox + section.end_mm
            if section.notched:
                hatch = QGraphicsRectItem(x0, oy, x1 - x0, h)
                hatch.setPen(prof_pen)
                hatch.setBrush(QBrush(QColor("#7CC0F5"), Qt.BrushStyle.BDiagPattern))
                hatch.setData(0, "notch")
                hatch.setZValue(3)
                self._scene.addItem(hatch)
            if show_dimensions:
                chain_y = oy + h + 0.4 * off
                for x in (x0, x1):
                    self._scene.addLine(x, oy + h + 1.2, x, chain_y + 0.05 * off, dim_pen)
                self._scene.addLine(x0, chain_y, x1, chain_y, dim_pen)
                s_lbl = QGraphicsSimpleTextItem(_fmt_len_short(section.size_mm, unit))
                s_lbl.setFont(mono_font)
                s_lbl.setBrush(QBrush(dim_color))
                s_lbl.setFlag(QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
                s_lbl.setTransform(QTransform.fromTranslate(-0.5 * s_lbl.boundingRect().width(), 2.0))
                s_lbl.setPos(0.5 * (x0 + x1), chain_y)
                s_lbl.setZValue(5)
                self._scene.addItem(s_lbl)

        # Overall width & height witness lines
        if show_dimensions:
            self._scene.addLine(ox, oy + h + 1.2, ox, oy + h + off + 1.8, dim_pen)
            self._scene.addLine(ox + w, oy + h + 1.2, ox + w, oy + h + off + 1.8, dim_pen)
            self._scene.addLine(ox, oy + h + off, ox + w, oy + h + off, dim_pen)
            w_lbl = QGraphicsSimpleTextItem(_fmt_len_short(w, unit))
            w_lbl.setFont(mono_font)
            w_lbl.setBrush(QBrush(dim_color))
            w_lbl.setFlag(QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            w_lbl.setPos(ox + 0.42 * w, oy + h + off + 1.2)
            self._scene.addItem(w_lbl)

            self._scene.addLine(ox + w + 1.2, oy, ox + w + off + 1.8, oy, dim_pen)
            self._scene.addLine(ox + w + 1.2, oy + h, ox + w + off + 1.8, oy + h, dim_pen)
            self._scene.addLine(ox + w + off, oy, ox + w + off, oy + h, dim_pen)
            h_lbl = QGraphicsSimpleTextItem(_fmt_len_short(h, unit))
            h_lbl.setFont(mono_font)
            h_lbl.setBrush(QBrush(dim_color))
            h_lbl.setFlag(QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            h_lbl.setPos(ox + w + off + 1.8, oy + 0.45 * h)
            self._scene.addItem(h_lbl)

            if view.profile.shape == "mitered_board":
                s_lbl = QGraphicsSimpleTextItem(_fmt_len_short(w - h, unit))
                s_lbl.setFont(mono_font)
                s_lbl.setBrush(QBrush(dim_color))
                s_lbl.setFlag(QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
                s_lbl.setTransform(QTransform.fromTranslate(0.0, -s_lbl.boundingRect().height() - 4.0))
                s_lbl.setPos(ox + 0.5 * (w - h), oy)
                s_lbl.setData(0, "short_edge")
                self._scene.addItem(s_lbl)

            text_room = 0.1 * w if view.is_long_part else 0.0
            return QRectF(ox - 6.0, oy - off - 6.0, w + off + 24.0 + text_room, h + 2.0 * off + 16.0)
        return QRectF(ox - 6.0, oy - 12.0, w + 12.0, h + 20.0)

    def render_blueprint(
        self,
        blueprint: DrawingBlueprint | None,
        *,
        active_view_id: str = "all",
        show_dimensions: bool = True,
        show_centerlines: bool = True,
        fit: bool = True,
    ) -> None:
        self._scene.clear()
        if blueprint is None or not blueprint.views:
            msg = QGraphicsSimpleTextItem("Load a sketch photo or blueprint (.blueprint.json) to preview.")
            msg.setBrush(QBrush(QColor("#8B9BB0")))
            self._scene.addItem(msg)
            self.setSceneRect(-40, -30, 380, 100)
            return
        reason = not_understood_reason(blueprint)
        if reason:
            # A drawing made of placeholder sizes would look like something that was read
            lines = ["This sketch was not understood, so there is no part to build.", reason]
            written = dict.fromkeys(d.raw_text for v in blueprint.views for d in v.dimensions if d.provenance == "written")
            if written:
                lines.append("Sizes read on it: " + ", ".join(written))
            lines.append("So far only flat parts, drawn straight from the front, can be built from a sketch.")
            msg = QGraphicsSimpleTextItem("\n\n".join(lines))
            msg.setBrush(QBrush(QColor("#E8B04B")))
            self._scene.addItem(msg)
            self._scene.setSceneRect(msg.boundingRect().adjusted(-30, -30, 30, 30))
            self.fit_all()
            return

        views = blueprint.views
        if active_view_id != "all":
            chosen = [v for v in views if v.id == active_view_id]
            views = chosen or views[:1]

        bounds: QRectF | None = None
        if len(views) == 1:
            bounds = self._add_view_at(
                views[0],
                0.0,
                0.0,
                unit=blueprint.default_unit,
                show_dimensions=show_dimensions,
                show_centerlines=show_centerlines,
                conflicts=blueprint.conflicts,
            )
        else:
            by_role = {v.role: v for v in views}
            if {"top", "front", "right"}.issubset(by_role) and len(views) == 3:
                top_v, front_v, right_v = by_role["top"], by_role["front"], by_role["right"]
                gap = max(18.0, 0.30 * max(top_v.profile.width_mm, front_v.profile.height_mm))
                front_y = top_v.profile.height_mm + gap
                right_x = max(top_v.profile.width_mm, front_v.profile.width_mm) + gap

                fold_pen = QPen(QColor("#3D5169"), 1.0, Qt.PenStyle.DashLine)
                fold_pen.setCosmetic(True)
                self._scene.addLine(0.0, top_v.profile.height_mm, 0.0, front_y, fold_pen)
                w_align = max(top_v.profile.width_mm, front_v.profile.width_mm)
                self._scene.addLine(w_align, top_v.profile.height_mm, w_align, front_y, fold_pen)
                self._scene.addLine(w_align, front_y, right_x, front_y, fold_pen)
                self._scene.addLine(w_align, front_y + front_v.profile.height_mm, right_x, front_y + front_v.profile.height_mm, fold_pen)

                for v, ox, oy in ((top_v, 0.0, 0.0), (front_v, 0.0, front_y), (right_v, right_x, front_y)):
                    vb = self._add_view_at(
                        v,
                        ox,
                        oy,
                        unit=blueprint.default_unit,
                        show_dimensions=show_dimensions,
                        show_centerlines=show_centerlines,
                        conflicts=blueprint.conflicts,
                    )
                    bounds = vb if bounds is None else bounds.united(vb)
            else:
                cur_x = 0.0
                for v in views:
                    vb = self._add_view_at(
                        v,
                        cur_x,
                        0.0,
                        unit=blueprint.default_unit,
                        show_dimensions=show_dimensions,
                        show_centerlines=show_centerlines,
                        conflicts=blueprint.conflicts,
                    )
                    bounds = vb if bounds is None else bounds.united(vb)
                    cur_x += max(20.0, v.profile.width_mm) + 32.0

        assert bounds is not None
        padded = bounds.adjusted(-12.0, -12.0, 12.0, 12.0)
        self._add_grid(padded)
        self._scene.setSceneRect(padded)
        if fit:
            self.fit_all()

    def fit_all(self) -> None:
        self._user_zoomed = False
        sr = self._scene.sceneRect()
        if sr.width() > 0 and sr.height() > 0:
            self.fitInView(sr, Qt.AspectRatioMode.KeepAspectRatio)


class BaseDrawingStudioDialog(QDialog):
    """Unified 2.5D & multi-view Drawing Studio dialog (V1-V4 versions + 3D-print suggestions)."""

    analysis_finished = Signal(bool)
    generation_finished = Signal(bool)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        initial_blueprint: DrawingBlueprint | None = None,
        initial_image_paths: Sequence[str | Path] | None = None,
        settings_manager: LocalAiSettingsManager | None = None,
        harness: DrawingIngestHarness | None = None,
        setup_prompt_fn: Callable[[str], str] | None = None,
        photos_prompt_fn: Callable[[int, str], str] | None = None,
        solid_form_fn: SolidFormFn | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Base Drawing Studio — 2.5D & Multi-View Workbench")
        self.resize(1380, 840)

        self.settings_manager = (
            settings_manager if settings_manager is not None else LocalAiSettingsManager(QtSettingsAdapter(QSettings()))
        )
        self._harness = harness if harness is not None else DrawingIngestHarness(settings_manager=self.settings_manager)
        self._setup_prompt_fn = setup_prompt_fn
        self._photos_prompt_fn = photos_prompt_fn
        self._solid_form_fn = solid_form_fn
        self._solid_parts: dict[object, SolidPart] = {}  # what was filled in, per drawing, for opening the form again
        self._read_paths: list[str] | None = None  # the photos the open drawing was read from; ``None``: from no photo

        self.source_blueprint: DrawingBlueprint | None = None
        self.variant_bundle: VariantStudioBundle | None = None
        self.active_variant_id: str = "v4_polished"
        self.active_blueprint: DrawingBlueprint | None = None
        self.active_suggestion_ids: list[str] = []
        self.generated_document: PartDocument | None = None
        self.open_in_sketch_mode: bool = False

        self._photo_entries: list[dict[str, object]] = []
        self._photos_meaning = ""  # answer to _prompt_photos_meaning, kept until the photo list changes
        self._prepared_images: list[object] = []
        self._parts: list[DrawingBlueprint] = []  # the separate parts of the sheet, edits included
        self._part_variants: list[str] = []  # the version chosen for each part ("" = the recommended one)
        self._part_index = 0
        self._worker: _StudioWorker | None = None
        self._suppress_ui = False
        self._analyzing = False

        root = QVBoxLayout(self)
        root.setSpacing(6)

        # ---- Top Bar: Engine badge, Settings, Photo controls, Analyze ----
        top_frame = QFrame(self)
        top_frame.setObjectName("studioBar")
        top_frame.setStyleSheet("#studioBar { background:#161B23; border:1px solid #2A3442; border-radius:4px; }")
        top_layout = QHBoxLayout(top_frame)
        top_layout.setContentsMargins(8, 6, 8, 6)

        self.lbl_engine_badge = QLabel(top_frame)
        self.lbl_engine_badge.setStyleSheet("padding:4px 8px; border-radius:3px; font-weight:600;")
        self.btn_local_ai_settings = QPushButton("Local AI Settings...", top_frame)
        self.btn_local_ai_settings.clicked.connect(self.open_local_ai_settings)
        self.btn_add_photos = QPushButton("Add Photo(s)...", top_frame)
        self.btn_add_photos.clicked.connect(self._browse_photos)
        self.btn_clear_photos = QPushButton("Clear", top_frame)
        self.btn_clear_photos.clicked.connect(self.clear_photos)
        self.btn_analyze = QPushButton("Analyze Drawing", top_frame)
        self.btn_analyze.setStyleSheet("background:#2B6CA3; font-weight:600;")
        self.btn_analyze.clicked.connect(self.analyze_loaded_photos)

        self.btn_cancel_analysis = QPushButton("Cancel", top_frame)
        self.btn_cancel_analysis.setToolTip("Stop reading the drawing")
        self.btn_cancel_analysis.clicked.connect(self.cancel_analysis)
        self.btn_cancel_analysis.hide()

        top_layout.addWidget(self.lbl_engine_badge)
        top_layout.addWidget(self.btn_local_ai_settings)
        top_layout.addStretch(1)
        top_layout.addWidget(self.btn_add_photos)
        top_layout.addWidget(self.btn_clear_photos)
        top_layout.addWidget(self.btn_analyze)
        top_layout.addWidget(self.btn_cancel_analysis)
        root.addWidget(top_frame)

        # Compact photo strip + progress bar
        photo_row = QHBoxLayout()
        self.photo_list = QListWidget(self)
        self.photo_list.setMaximumHeight(54)
        self.photo_list.setFlow(QListWidget.Flow.LeftToRight)
        self.photo_list.setSpacing(6)
        self.photo_list.currentRowChanged.connect(self._on_photo_selected)
        photo_row.addWidget(QLabel("Source Photos:", self))
        photo_row.addWidget(self.photo_list, 1)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setMaximumWidth(180)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.hide()
        self.lbl_status = QLabel("Ready. Add photo(s) or load a blueprint to start.", self)
        self.lbl_status.setStyleSheet("color:#9FB0C4;")
        photo_row.addWidget(self.progress_bar)
        photo_row.addWidget(self.lbl_status)
        root.addLayout(photo_row)

        # ---- Live Version Bar (V1 - V4) ----
        ver_frame = QFrame(self)
        ver_frame.setObjectName("studioVersions")
        ver_frame.setStyleSheet("#studioVersions { background:#181D26; border:1px solid #2A3442; border-radius:4px; }")
        ver_vbox = QVBoxLayout(ver_frame)
        ver_vbox.setContentsMargins(8, 6, 8, 6)
        ver_btns_row = QHBoxLayout()
        self._variant_group = QButtonGroup(self)
        self._variant_group.setExclusive(True)
        self.variant_buttons: dict[str, QPushButton] = {}
        for vid in VARIANT_IDS:
            btn = QPushButton(f"{_VARIANT_TITLES[vid]}\n{_VARIANT_SUBTITLES[vid]}", ver_frame)
            btn.setCheckable(True)
            btn.setMinimumHeight(46)
            btn.setStyleSheet(
                "QPushButton { text-align:left; padding:5px 10px; background:#202733; border:1px solid #354152; border-radius:4px; }"
                "QPushButton:checked { background:#234A6E; border:1px solid #6FB2EB; }"
                "QPushButton:hover { background:#283242; }"
            )
            btn.clicked.connect(lambda _chk=False, v=vid: self.select_variant(v))
            self._variant_group.addButton(btn)
            ver_btns_row.addWidget(btn, 1)
            self.variant_buttons[vid] = btn
        ver_vbox.addLayout(ver_btns_row)

        self.lbl_metrics_bar = QLabel("Min Wall: —  |  Holes: —  |  Fillets/Chamfers: —  |  Conflicts: —", ver_frame)
        self.lbl_metrics_bar.setStyleSheet("color:#C4D2E0; font-family:Consolas, monospace; font-size:8.5pt; padding-top:2px;")
        ver_vbox.addWidget(self.lbl_metrics_bar)
        root.addWidget(ver_frame)

        # ---- Main Splitter ----
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(splitter, 1)

        # Left Tabs: 2D Blueprint Canvas | Source Photo & Anchors
        self.left_tabs = QTabWidget(splitter)
        bp_tab = QWidget(self.left_tabs)
        bp_vbox = QVBoxLayout(bp_tab)
        bp_vbox.setContentsMargins(4, 4, 4, 4)

        canvas_tools = QHBoxLayout()
        self.lbl_part = QLabel("Part:", bp_tab)
        self.cmb_part = QComboBox(bp_tab)
        self.cmb_part.setToolTip("This sheet shows several separate parts. Each one is sent to 3D on its own.")
        self.cmb_part.currentIndexChanged.connect(self._on_part_selected)
        canvas_tools.addWidget(self.lbl_part)
        canvas_tools.addWidget(self.cmb_part)
        canvas_tools.addWidget(QLabel("View:", bp_tab))
        self.cmb_active_view = QComboBox(bp_tab)
        self.cmb_active_view.currentIndexChanged.connect(self._redraw_canvas)
        canvas_tools.addWidget(self.cmb_active_view)
        self.chk_show_dims = QCheckBox("Dimensions", bp_tab)
        self.chk_show_dims.setChecked(True)
        self.chk_show_dims.toggled.connect(self._redraw_canvas)
        self.chk_show_centerlines = QCheckBox("Centerlines", bp_tab)
        self.chk_show_centerlines.setChecked(True)
        self.chk_show_centerlines.toggled.connect(self._redraw_canvas)
        btn_fit = QPushButton("Fit View", bp_tab)
        btn_fit.clicked.connect(lambda: self.blueprint_view.fit_all())
        canvas_tools.addWidget(self.chk_show_dims)
        canvas_tools.addWidget(self.chk_show_centerlines)
        canvas_tools.addStretch(1)
        canvas_tools.addWidget(btn_fit)
        bp_vbox.addLayout(canvas_tools)

        self.blueprint_view = _BlueprintCanvasView(bp_tab)
        bp_vbox.addWidget(self.blueprint_view, 1)
        self.left_tabs.addTab(bp_tab, "2D Blueprint Drawing")

        src_tab = QWidget(self.left_tabs)
        src_vbox = QVBoxLayout(src_tab)
        src_tools = QHBoxLayout()
        self.chk_show_anchors = QCheckBox("Show what was found (V = views, F = closed shapes, L = handwritten labels)", src_tab)
        self.chk_show_anchors.setChecked(True)
        self.chk_show_anchors.toggled.connect(self._refresh_source_photo_view)
        src_tools.addWidget(self.chk_show_anchors)
        src_tools.addStretch(1)
        src_vbox.addLayout(src_tools)
        self.lbl_source_photo = QLabel("No photo loaded.", src_tab)
        self.lbl_source_photo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_source_photo.setStyleSheet("background:#11161D; border:1px solid #2A3442;")
        self.lbl_source_photo.setMinimumSize(320, 240)
        src_vbox.addWidget(self.lbl_source_photo, 1)
        self.left_tabs.addTab(src_tab, "Source Photo")

        # Right Tabs: Suggestions | Dimensions & Thickness | Checks & Conflicts
        self.right_tabs = QTabWidget(splitter)

        # Tab 0: Practical Suggestions
        sug_tab = QWidget(self.right_tabs)
        sug_vbox = QVBoxLayout(sug_tab)
        scroll = QScrollArea(sug_tab)
        scroll.setWidgetResizable(True)
        self._sug_container = QWidget(scroll)
        self._sug_layout = QVBoxLayout(self._sug_container)
        self._sug_layout.setSpacing(6)
        self._sug_layout.addStretch(1)
        scroll.setWidget(self._sug_container)
        sug_vbox.addWidget(scroll, 2)

        changes_box = QGroupBox("Applied Changes Summary", sug_tab)
        ch_vbox = QVBoxLayout(changes_box)
        self.changes_list = QListWidget(changes_box)
        ch_vbox.addWidget(self.changes_list)
        sug_vbox.addWidget(changes_box, 1)
        self.suggestion_checkboxes: dict[str, QCheckBox] = {}
        self.right_tabs.addTab(sug_tab, "Practical Suggestions")

        # Tab 1: Dimensions & Thickness
        dim_tab = QWidget(self.right_tabs)
        dim_vbox = QVBoxLayout(dim_tab)
        thick_form = QFormLayout()
        thick_row = QHBoxLayout()
        self.spin_thickness = _LengthBox(lambda _unit: "Not on the drawing: type it here", dim_tab)
        self.spin_thickness.valueChanged.connect(self._on_thickness_edited)
        self.cmb_unit = QComboBox(dim_tab)
        self.cmb_unit.addItem("mm", Unit.MM.value)
        self.cmb_unit.addItem("in", Unit.INCH.value)
        self.cmb_unit.currentIndexChanged.connect(self._on_unit_changed)
        thick_row.addWidget(self.spin_thickness, 1)
        thick_row.addWidget(QLabel("Units:", dim_tab))
        thick_row.addWidget(self.cmb_unit)
        thick_form.addRow("Part Thickness:", thick_row)
        self.lbl_notch_depth = QLabel("Notch Depth:", dim_tab)
        self.spin_notch_depth = _LengthBox(lambda _unit: "Not on the drawing: notches are marked, not cut", dim_tab)
        self.spin_notch_depth.valueChanged.connect(self._on_notch_depth_edited)
        thick_form.addRow(self.lbl_notch_depth, self.spin_notch_depth)
        dim_vbox.addLayout(thick_form)

        self.dim_table = QTableWidget(0, 7, dim_tab)
        self.dim_table.setHorizontalHeaderLabels(["View", "Kind", "Value", "Unit", "Applies To", "Source", "Status"])
        self.dim_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.dim_table.itemChanged.connect(self._on_dim_table_edited)
        self.dim_table.itemDelegate().commitData.connect(self._on_dim_cell_committed)
        dim_vbox.addWidget(self.dim_table, 1)
        self.right_tabs.addTab(dim_tab, "Dimensions && Thickness")

        # Tab 2: Checks & Conflicts
        chk_tab = QWidget(self.right_tabs)
        chk_vbox = QVBoxLayout(chk_tab)
        self.conflicts_list = QListWidget(chk_tab)
        self.conflicts_list.setWordWrap(True)
        chk_vbox.addWidget(self.conflicts_list, 1)
        self.right_tabs.addTab(chk_tab, "Checks && Conflicts")

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([820, 520])

        self.lbl_build_reason = QLabel("", self)
        self.lbl_build_reason.setWordWrap(True)
        root.addWidget(self.lbl_build_reason)

        # ---- Bottom Action Bar ----
        bottom = QHBoxLayout()
        self.btn_save_bp = QPushButton("Save Blueprint...", self)
        self.btn_save_bp.clicked.connect(self._save_blueprint_dialog)
        self.btn_load_bp = QPushButton("Load Blueprint...", self)
        self.btn_load_bp.clicked.connect(self._load_blueprint_dialog)
        self.btn_export_svg = QPushButton("Export 2D SVG...", self)
        self.btn_export_svg.clicked.connect(self._export_svg_dialog)
        self.btn_build_3d = QPushButton("Send to 3D CAD (Build Part)", self)
        self.btn_build_3d.setStyleSheet("background:#23754C; border-color:#34A36C; font-weight:600;")
        self.btn_build_3d.clicked.connect(lambda: self.send_to_3d(open_in_sketch_mode=False))
        self.btn_build_edit = QPushButton("Send && Edit in Sketch Mode", self)
        self.btn_build_edit.clicked.connect(lambda: self.send_to_3d(open_in_sketch_mode=True))
        self.btn_close = QPushButton("Close", self)
        self.btn_close.clicked.connect(self.reject)

        bottom.addWidget(self.btn_save_bp)
        bottom.addWidget(self.btn_load_bp)
        bottom.addWidget(self.btn_export_svg)
        self.btn_solid = QPushButton("Choose Shape...", self)
        self.btn_solid.setToolTip("For a part that is not flat: say what it is and type its sizes")
        self.btn_solid.clicked.connect(lambda: self.open_solid_form())
        bottom.addStretch(1)
        bottom.addWidget(self.btn_solid)
        bottom.addWidget(self.btn_build_3d)
        bottom.addWidget(self.btn_build_edit)
        bottom.addWidget(self.btn_close)
        root.addLayout(bottom)

        self.refresh_engine_badge()
        for btn in self.findChildren(QPushButton):
            btn.setAutoDefault(False)  # Enter in a size box must not press a button (it opened the AI settings)
        if initial_image_paths:
            self.load_image_paths(initial_image_paths)
        if initial_blueprint is not None:
            self.load_blueprint(initial_blueprint)
        self._update_action_states()

    # ------------------------------------------------------------------
    # Engine Status & Settings
    # ------------------------------------------------------------------

    def refresh_engine_badge(self) -> None:
        mode, _reason = self.settings_manager.resolve_effective_ingest_mode()
        if mode == "local_ai":
            self.lbl_engine_badge.setText("Engine: Local AI Ready (127.0.0.1)")
            self.lbl_engine_badge.setStyleSheet("background:#193426; border:1px solid #2E7D52; color:#A8F0C4; padding:4px 8px; border-radius:3px; font-weight:600;")
        elif mode == "setup_required":
            self.lbl_engine_badge.setText("Engine: Local AI Setup Required")
            self.lbl_engine_badge.setStyleSheet("background:#382C16; border:1px solid #9B7424; color:#FFD782; padding:4px 8px; border-radius:3px; font-weight:600;")
        else:
            self.lbl_engine_badge.setText("Engine: Non-AI Fallback (OpenCV + Tesseract)")
            self.lbl_engine_badge.setStyleSheet("background:#1B2838; border:1px solid #35587D; color:#B4D4F4; padding:4px 8px; border-radius:3px; font-weight:600;")

    def open_local_ai_settings(self) -> int:
        dlg = LocalAiSettingsDialog(self, settings_manager=self.settings_manager)
        res = dlg.exec()
        self.refresh_engine_badge()
        return res

    # ------------------------------------------------------------------
    # Photo Management & Analysis
    # ------------------------------------------------------------------

    def _browse_photos(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Sketch Photo(s)",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )
        if files:
            self.load_image_paths(files)

    def load_image_paths(
        self,
        paths: Sequence[str | Path],
        role_hints: Sequence[str] | None = None,
    ) -> None:
        self._photos_meaning = ""
        for idx, raw in enumerate(paths):
            p = Path(raw)
            hint = role_hints[idx] if (role_hints and idx < len(role_hints)) else ""
            self._photo_entries.append({"path": p, "role_hint": hint})
            row_widget = QWidget(self.photo_list)
            hl = QHBoxLayout(row_widget)
            hl.setContentsMargins(6, 2, 6, 2)
            hl.addWidget(QLabel(p.name, row_widget))
            cmb = QComboBox(row_widget)
            for label, val in _ROLE_HINTS:
                cmb.addItem(label, val)
            hi = cmb.findData(hint)
            if hi >= 0:
                cmb.setCurrentIndex(hi)
            entry_ref = self._photo_entries[-1]
            cmb.currentIndexChanged.connect(lambda _i, er=entry_ref, c=cmb: er.__setitem__("role_hint", str(c.currentData() or "")))
            hl.addWidget(cmb)
            item = QListWidgetItem(self.photo_list)
            item.setSizeHint(row_widget.sizeHint())
            self.photo_list.addItem(item)
            self.photo_list.setItemWidget(item, row_widget)
        if self.photo_list.count() > 0 and self.photo_list.currentRow() < 0:
            self.photo_list.setCurrentRow(0)
        self._refresh_source_photo_view()
        self._update_action_states()

    def clear_photos(self) -> None:
        self._photo_entries.clear()
        self._photos_meaning = ""
        self._solid_parts.clear()
        self._prepared_images.clear()
        self.photo_list.clear()
        self.lbl_source_photo.setPixmap(QPixmap())
        self.lbl_source_photo.setText("No photo loaded.")
        self._update_action_states()

    def _on_photo_selected(self, _row: int) -> None:
        self._refresh_source_photo_view()

    def _refresh_source_photo_view(self) -> None:
        row = self.photo_list.currentRow()
        if row < 0 or row >= len(self._photo_entries):
            return
        bgr = None
        if self.chk_show_anchors.isChecked() and row < len(self._prepared_images):
            prep = self._prepared_images[row]
            bgr = getattr(prep, "overlay_bgr", None)
        elif row < len(self._prepared_images):
            prep = self._prepared_images[row]
            bgr = getattr(prep, "oriented_bgr", None)
        if bgr is None:
            path = Path(self._photo_entries[row]["path"])  # type: ignore[arg-type]
            if path.is_file():
                bgr = read_image(path)
        if bgr is None:
            self.lbl_source_photo.setText(f"Could not display {self._photo_entries[row]['path']}")
            return
        pix = _bgr_to_qpixmap(bgr)
        scaled = pix.scaled(
            max(200, self.lbl_source_photo.width() - 8),
            max(160, self.lbl_source_photo.height() - 8),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.lbl_source_photo.setPixmap(scaled)

    def _prompt_setup_required(self, reason: str) -> str:
        if self._setup_prompt_fn is not None:
            return self._setup_prompt_fn(reason)
        box = QMessageBox(self)
        box.setWindowTitle("Local AI Model Setup Required")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(reason)
        btn_setup = box.addButton("Open Local AI Settings", QMessageBox.ButtonRole.AcceptRole)
        btn_fb = box.addButton("Use Non-AI Fallback Once", QMessageBox.ButtonRole.ActionRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is btn_setup:
            return "setup"
        if clicked is btn_fb:
            return "fallback"
        return "cancel"

    def _prompt_photos_meaning(self, count: int, selected_name: str) -> str:
        """``"one_part"``, ``"separate"`` or ``"cancel"``: unrelated drawings read as one part give nonsense."""
        if self._photos_prompt_fn is not None:
            return self._photos_prompt_fn(count, selected_name)
        box = QMessageBox(self)
        box.setWindowTitle("What are these photos?")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(f"You added {count} photos. Do they all show the same part?")
        box.setInformativeText(
            "Same part: they are combined, for example a top view and a front view.\n"
            f"Separate drawings: only the selected photo is read now ({selected_name}). "
            "To read another one, click it in the photo list and click Analyze Drawing again."
        )
        btn_sep = box.addButton("Separate drawings", QMessageBox.ButtonRole.AcceptRole)
        btn_one = box.addButton("Same part, different sides", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_sep)
        box.exec()
        clicked = box.clickedButton()
        if clicked is btn_sep:
            return "separate"
        return "one_part" if clicked is btn_one else "cancel"

    def analyze_loaded_photos(self, *, force_mode: str | None = None) -> bool:
        if self.is_busy() or not self._photo_entries:
            return False
        count = len(self._photo_entries)
        rows = list(range(count))
        if count > 1:
            row = max(0, self.photo_list.currentRow())
            if not self._photos_meaning and not all(e.get("role_hint") for e in self._photo_entries):
                answer = self._prompt_photos_meaning(count, Path(self._photo_entries[row]["path"]).name)  # type: ignore[arg-type]
                if answer == "cancel":
                    return False
                self._photos_meaning = answer
            if self._photos_meaning == "separate":
                rows = [row]
        paths = [Path(self._photo_entries[r]["path"]) for r in rows]  # type: ignore[arg-type]
        hints = [str(self._photo_entries[r].get("role_hint") or "") for r in rows]
        role_hints = [h if h else None for h in hints]
        has_any_hint = any(role_hints)

        self.progress_bar.setRange(0, 0)
        self.progress_bar.show()
        self.lbl_status.setText("Reading the drawing... This can take a few minutes with Local AI.")
        self._harness.reset_cancel()

        def _job() -> tuple[DrawingBlueprint, list[object]]:
            preps: list[object] = [None] * count  # one place per photo in the list, read now or not
            for r, p in zip(rows, paths):
                try:
                    preps[r] = prepare_harness_image(p, auto_orient=True)
                except Exception:
                    pass
            bp = self._harness.ingest(
                paths,
                view_role_hints=[h or "single_2_5d" for h in hints] if has_any_hint else None,
                force_mode=force_mode,
            )
            return bp, preps

        self._paths_in_work = [str(p) for p in paths]
        worker = _StudioWorker(_job, self)
        worker.finished_ok.connect(self._on_analysis_ok)
        worker.setup_required.connect(self._on_analysis_setup_required)
        worker.cancelled.connect(self._on_analysis_cancelled)
        worker.failed.connect(self._on_analysis_failed)
        self._worker = worker
        self._analyzing = True
        worker.start()
        self._update_action_states()
        return True

    def cancel_analysis(self) -> None:
        """Ask a running analysis to stop; the status line changes once it has."""
        if self._analyzing and self.is_busy():
            self.lbl_status.setText("Cancelling...")
            self.btn_cancel_analysis.setEnabled(False)
            self._harness.request_cancel()

    def _finish_worker(self) -> bool:
        """False when the window was closed before this result arrived: it was already waiting in the queue then."""
        if self._worker is None:
            return False
        self._worker.wait(2000)
        self._worker = None
        self._analyzing = False
        self.progress_bar.hide()
        return True

    def _on_analysis_cancelled(self) -> None:
        if not self._finish_worker():
            return
        self.lbl_status.setText("Analysis cancelled.")
        self._update_action_states()
        self.analysis_finished.emit(False)

    def _on_analysis_ok(self, payload: object) -> None:
        if not self._finish_worker():
            return
        bp, preps = payload  # type: ignore[misc]
        self._prepared_images = list(preps)
        self.load_blueprint(bp)
        self._read_paths = self._paths_in_work
        self._refresh_source_photo_view()
        self.lbl_status.setText(f"Loaded '{bp.name}' ({len(bp.views)} view(s)).")
        self._update_action_states()
        if self.source_blueprint is not None and not_understood_reason(self.source_blueprint):
            self.lbl_status.setText("The sketch was not understood, so there is no part to build.")
        elif self.source_blueprint is not None and missing_sizes(self.source_blueprint):
            self._go_to_missing_size(self.source_blueprint)
        self.analysis_finished.emit(True)
        if self._is_perhaps_solid():
            self.open_solid_form()

    # ------------------------------------------------------------------
    # Parts that are not flat
    # ------------------------------------------------------------------

    def _is_perhaps_solid(self) -> bool:
        """The local AI named a part that is not flat, or called a sketch flat that cannot be read as a flat part.

        A sheet with several boards on it was read as such, so it is not asked about.
        """
        bp = self.source_blueprint
        if bp is None or bp.solid is None or len(self._parts) > 1:
            return False
        return bp.solid.kind != FLAT_PART or bool(not_understood_reason(bp))

    def open_solid_form(self) -> str:
        """Ask what the part is and which sizes it has; returns how the form was left."""
        if self.is_busy():
            return CANCEL
        photo = self._photo_not_read()
        bp = self.source_blueprint if photo is None else None  # the open drawing is about another photo
        reading = bp.solid if bp is not None else None
        about = photo or self._part_index
        if self._solid_form_fn is not None:
            outcome, part = self._solid_form_fn(reading, self._solid_parts.get(about))
        else:
            dlg = SolidPartDialog(
                self,
                reading=reading,
                part=self._solid_parts.get(about),
                photo=self._photo_for_the_form(),
                refused_as_flat=bp is not None and bool(not_understood_reason(bp)),
                unit=str(self.cmb_unit.currentData()),
            )
            dlg.exec()
            outcome, part = dlg.outcome, dlg.part
        self._solid_parts.pop(about, None)
        if part.kind:
            self._solid_parts[about] = part
        if outcome == BUILD:
            self._build_solid(part, bp.name if bp is not None else "")
        return outcome

    def _photo_not_read(self) -> str | None:
        """The selected photo, if the open drawing was read from other ones."""
        row = self.photo_list.currentRow()
        if not 0 <= row < len(self._photo_entries) or (self._read_paths is None and self.source_blueprint is not None):
            return None
        path = str(self._photo_entries[row]["path"])
        return None if path in (self._read_paths or ()) else path

    def _build_solid(self, part: SolidPart, name: str) -> None:
        self.open_in_sketch_mode = False
        self._start_build(lambda: build_solid_part(part, name))

    def _photo_for_the_form(self) -> QPixmap | None:
        row = self.photo_list.currentRow()
        prep = self._prepared_images[row] if 0 <= row < len(self._prepared_images) else None
        bgr = getattr(prep, "oriented_bgr", None)
        return _bgr_to_qpixmap(bgr) if bgr is not None else None

    def _on_analysis_setup_required(self, reason: str) -> None:
        if not self._finish_worker():
            return
        self.lbl_status.setText(reason)
        self._update_action_states()
        choice = self._prompt_setup_required(reason)
        if choice == "setup":
            self.open_local_ai_settings()
            self.analysis_finished.emit(False)
        elif choice == "fallback":
            self.analyze_loaded_photos(force_mode="non_ai_fallback")
        else:
            self.analysis_finished.emit(False)

    def _on_analysis_failed(self, message: str) -> None:
        if not self._finish_worker():
            return
        self.lbl_status.setText(f"Analysis failed: {message}")
        self._update_action_states()
        self.analysis_finished.emit(False)

    # ------------------------------------------------------------------
    # Blueprint Loading, Variants (V1-V4), and Suggestions
    # ------------------------------------------------------------------

    def load_blueprint(self, blueprint: DrawingBlueprint) -> None:
        first = copy.deepcopy(blueprint)
        others, first.other_parts = first.other_parts, []
        # A blueprint saved while part 2 was open lists part 2 first: put the parts back in their order
        self._parts = sorted([first, *others], key=lambda p: p.name) if others else [first]
        self._part_variants = [""] * len(self._parts)
        self._part_index = next(i for i, p in enumerate(self._parts) if p is first)
        self._suppress_ui = True
        try:
            self.cmb_part.clear()
            for i, part in enumerate(self._parts, start=1):
                self.cmb_part.addItem(f"Part {i} (make {part.quantity})")
            self.cmb_part.setCurrentIndex(self._part_index)
        finally:
            self._suppress_ui = False
        self.lbl_part.setVisible(len(self._parts) > 1)
        self.cmb_part.setVisible(len(self._parts) > 1)
        self.source_blueprint = first
        self._solid_parts.clear()  # they were about another sketch
        self._read_paths = None
        self._regenerate_bundle(keep_variant=False)

    def _on_part_selected(self, index: int) -> None:
        if self._suppress_ui or self.source_blueprint is None or not 0 <= index < len(self._parts):
            return
        self._keep_current_part()
        self._part_index = index
        self.source_blueprint = self._parts[index]
        if self._part_variants[index]:
            self.active_variant_id = self._part_variants[index]
        self._regenerate_bundle(keep_variant=bool(self._part_variants[index]))

    def _keep_current_part(self) -> None:
        """Editing replaces ``source_blueprint``, so put it back in the list before it is needed from there."""
        if self._parts and self.source_blueprint is not None:
            self._parts[self._part_index] = self.source_blueprint
            self._part_variants[self._part_index] = self.active_variant_id

    def sheet_blueprint(self) -> DrawingBlueprint | None:
        """The whole sheet with every edit so far: the open part, with the others attached."""
        if self.source_blueprint is None:
            return None
        self._keep_current_part()
        sheet = copy.deepcopy(self.source_blueprint)
        sheet.other_parts = [copy.deepcopy(p) for i, p in enumerate(self._parts) if i != self._part_index]
        return sheet

    def _regenerate_bundle(self, *, keep_variant: bool = True) -> None:
        if self.source_blueprint is None:
            return
        bundle = generate_drawing_variants(self.source_blueprint)
        self.variant_bundle = bundle

        self._suppress_ui = True
        try:
            u_idx = self.cmb_unit.findData(self.source_blueprint.default_unit.value)
            if u_idx >= 0:
                self.cmb_unit.setCurrentIndex(u_idx)
        finally:
            self._suppress_ui = False

        # Update version buttons with Recommended marker
        for variant in bundle.variants:
            btn = self.variant_buttons.get(variant.id)
            if btn is None:
                continue
            rec = "  ★ Recommended" if variant.id == bundle.recommended_variant_id else ""
            btn.setText(f"{_btn_text(variant.label + rec)}\n{_VARIANT_SUBTITLES[variant.id]}")
            btn.setToolTip(variant.tagline)  # four whole sentences side by side made the window wider than the screen

        self._rebuild_suggestion_cards()
        target_vid = self.active_variant_id if (keep_variant and self.active_variant_id in VARIANT_IDS) else bundle.recommended_variant_id
        self.select_variant(target_vid)

    def _rebuild_suggestion_cards(self) -> None:
        # Clear previous widgets cleanly
        while self._sug_layout.count() > 0:
            item = self._sug_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.suggestion_checkboxes.clear()

        if self.variant_bundle is None:
            self._sug_layout.addStretch(1)
            return

        for sug in self.variant_bundle.suggestions:
            card = QFrame(self._sug_container)
            card.setObjectName("suggestionCard")
            card.setStyleSheet(
                "#suggestionCard { background:#1D2430; border:1px solid #303B4D; border-radius:4px; }"
                if sug.applicable
                else "#suggestionCard { background:#181D25; border:1px solid #262E3A; border-radius:4px; }"
            )
            cv = QVBoxLayout(card)
            cv.setContentsMargins(8, 6, 8, 6)
            cv.setSpacing(2)
            cat_tag = sug.category.upper()
            chk = QCheckBox(_btn_text(f"[{cat_tag}] {sug.title}"), card)
            chk.setEnabled(sug.applicable)
            chk.setStyleSheet("font-weight:600; color:#E4ECF5;" if sug.applicable else "color:#6F7C8C;")
            chk.toggled.connect(lambda checked, sid=sug.id: self._on_suggestion_toggled(sid, checked))
            cv.addWidget(chk)

            desc = QLabel(sug.description, card)
            desc.setWordWrap(True)
            desc.setStyleSheet("color:#B0C0D2; font-size:8.5pt;" if sug.applicable else "color:#647080; font-size:8.5pt;")
            cv.addWidget(desc)

            rat = QLabel(sug.rationale, card)
            rat.setWordWrap(True)
            rat.setStyleSheet("color:#7E92A8; font-size:8pt; font-style:italic;")
            cv.addWidget(rat)

            self._sug_layout.addWidget(card)
            self.suggestion_checkboxes[sug.id] = chk
        self._sug_layout.addStretch(1)

    def _current_variant(self) -> DrawingVariant | None:
        if self.variant_bundle is None:
            return None
        return next((v for v in self.variant_bundle.variants if v.id == self.active_variant_id), None)

    def select_variant(self, variant_id: str) -> None:
        if self.variant_bundle is None:
            return
        variant = next((v for v in self.variant_bundle.variants if v.id == variant_id), None)
        if variant is None:
            return
        self.active_variant_id = variant_id
        self.active_suggestion_ids = list(variant.applied_suggestion_ids)
        self.active_blueprint = copy.deepcopy(variant.blueprint)

        self._suppress_ui = True
        try:
            btn = self.variant_buttons.get(variant_id)
            if btn is not None:
                btn.setChecked(True)
            for sid, chk in self.suggestion_checkboxes.items():
                chk.setChecked(sid in self.active_suggestion_ids)
        finally:
            self._suppress_ui = False

        self._refresh_view_combo()
        self._refresh_thickness_box()
        self._refresh_changes_list([] if not_understood_reason(self.active_blueprint) else variant.changes_summary)
        self._refresh_metrics_bar()
        self._refresh_dim_table()
        self._refresh_conflicts_list()
        self._redraw_canvas()
        self._update_action_states()

    def set_suggestion_checked(self, suggestion_id: str, checked: bool) -> None:
        chk = self.suggestion_checkboxes.get(suggestion_id)
        if chk is not None and chk.isEnabled():
            chk.setChecked(checked)

    def _on_suggestion_toggled(self, suggestion_id: str, checked: bool) -> None:
        if self._suppress_ui or self.source_blueprint is None:
            return
        if checked:
            # Enforce mutual exclusivity between outer fillets and outer chamfers
            if suggestion_id == "aesthetic_outer_fillets":
                self._suppress_ui = True
                try:
                    other = self.suggestion_checkboxes.get("aesthetic_outer_chamfers")
                    if other is not None:
                        other.setChecked(False)
                finally:
                    self._suppress_ui = False
                if "aesthetic_outer_chamfers" in self.active_suggestion_ids:
                    self.active_suggestion_ids.remove("aesthetic_outer_chamfers")
            elif suggestion_id == "aesthetic_outer_chamfers":
                self._suppress_ui = True
                try:
                    other = self.suggestion_checkboxes.get("aesthetic_outer_fillets")
                    if other is not None:
                        other.setChecked(False)
                finally:
                    self._suppress_ui = False
                if "aesthetic_outer_fillets" in self.active_suggestion_ids:
                    self.active_suggestion_ids.remove("aesthetic_outer_fillets")
            if suggestion_id not in self.active_suggestion_ids:
                self.active_suggestion_ids.append(suggestion_id)
        else:
            self.active_suggestion_ids = [sid for sid in self.active_suggestion_ids if sid != suggestion_id]

        bp_out, changes = apply_design_suggestions(self.source_blueprint, self.active_suggestion_ids)
        self.active_blueprint = bp_out
        self._refresh_thickness_box()
        self._refresh_changes_list(changes)
        self._refresh_metrics_bar()
        self._refresh_dim_table()
        self._refresh_conflicts_list()
        self._redraw_canvas()

    # ------------------------------------------------------------------
    # Dimensions, Thickness, Conflicts, and Canvas Refresh
    # ------------------------------------------------------------------

    def _refresh_view_combo(self) -> None:
        self._suppress_ui = True
        try:
            prev = str(self.cmb_active_view.currentData() or "all")
            self.cmb_active_view.clear()
            self.cmb_active_view.addItem("All Views (Sheet)", "all")
            if self.active_blueprint is not None:
                for v in self.active_blueprint.views:
                    lbl = f"{v.role.replace('_', ' ').title()} ({v.id})"
                    self.cmb_active_view.addItem(lbl, v.id)
            idx = self.cmb_active_view.findData(prev)
            self.cmb_active_view.setCurrentIndex(idx if idx >= 0 else 0)
        finally:
            self._suppress_ui = False

    def _refresh_thickness_box(self) -> None:
        """Show the thickness of the version on screen, which is the one the 3D build uses."""
        self._suppress_ui = True
        try:
            val = self.active_blueprint.part_thickness_mm if self.active_blueprint is not None else None
            unit = self.active_blueprint.default_unit if self.active_blueprint is not None else Unit.MM
            self.spin_thickness.set_unit(unit)
            self.spin_thickness.setValue(float(val) if val is not None else 0.0)
            notched = [v for v in self.active_blueprint.views if v.notches] if self.active_blueprint is not None else []
            self.spin_notch_depth.set_unit(unit)
            self.spin_notch_depth.setValue(float(notched[0].notch_depth_mm or 0.0) if notched else 0.0)
            self.lbl_notch_depth.setVisible(bool(notched))
            self.spin_notch_depth.setVisible(bool(notched))
        finally:
            self._suppress_ui = False

    def _source_dimension(self, view_id: str, dim_id: str) -> tuple[BlueprintView, object] | None:
        """The dimension of the drawing itself behind a table row (``None`` for one a version added)."""
        if self.source_blueprint is None:
            return None
        for view in self.source_blueprint.views:
            if view.id == view_id:
                for dim in view.dimensions:
                    if dim.id == dim_id:
                        return view, dim
        return None

    def _refresh_changes_list(self, changes: Sequence[str]) -> None:
        self.changes_list.clear()
        self.changes_list.setWordWrap(True)
        if not changes:
            self.changes_list.addItem("No automatic adjustments applied.")
            return
        for line in changes:
            self.changes_list.addItem(line)

    def _refresh_metrics_bar(self) -> None:
        if self.active_blueprint is None or not_understood_reason(self.active_blueprint):
            self.lbl_metrics_bar.setText("Min Wall: —  |  Holes: —  |  Fillets/Chamfers: —  |  Conflicts: —")
            return
        m = compute_variant_metrics(self.active_blueprint)
        unit = self.active_blueprint.default_unit
        wall_txt = _fmt_len_short(m.min_wall_margin_mm, unit) if m.min_wall_margin_mm is not None else "—"
        self.lbl_metrics_bar.setText(
            f"Min Wall: {wall_txt}  |  Holes: {m.hole_count}  |  "
            f"Fillets: {m.filleted_corners} / Chamfers: {m.chamfered_corners}  |  "
            f"Errors: {m.conflict_errors}  Warnings: {m.conflict_warnings}"
        )

    def _refresh_dim_table(self) -> None:
        self._suppress_ui = True
        try:
            self.dim_table.setRowCount(0)
            if self.active_blueprint is None or not_understood_reason(self.active_blueprint):
                return  # sizes of a shape nobody knows
            for view in self.active_blueprint.views:
                for dim in view.dimensions:
                    row = self.dim_table.rowCount()
                    self.dim_table.insertRow(row)

                    it_view = QTableWidgetItem(view.id)
                    it_view.setFlags(it_view.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    it_view.setData(Qt.ItemDataRole.UserRole, dim.id)

                    it_kind = QTableWidgetItem(dim.kind)
                    it_kind.setFlags(it_kind.flags() & ~Qt.ItemFlag.ItemIsEditable)

                    shown = f"{dim.value:.3f}".rstrip("0").rstrip(".")
                    if dim.unit == Unit.INCH:
                        shown = _fmt_len_short(dim.value_mm, dim.unit).rstrip('"')
                    it_val = QTableWidgetItem(shown)
                    if dim.kind in _EDITABLE_DIM_KINDS and self._source_dimension(view.id, dim.id) is not None:
                        it_val.setToolTip("Double-click to type the correct value")
                    elif SHORT_EDGE in dim.target_ids:
                        it_val.setFlags(it_val.flags() & ~Qt.ItemFlag.ItemIsEditable)
                        it_val.setToolTip("Follows from the long edge (width) and the width of the board (height)")
                    elif dim.kind == "length":
                        it_val.setFlags(it_val.flags() & ~Qt.ItemFlag.ItemIsEditable)
                        it_val.setToolTip("Goes along with the overall width and height. Change it alone in the sketch, after the import")
                    else:
                        it_val.setFlags(it_val.flags() & ~Qt.ItemFlag.ItemIsEditable)
                        it_val.setToolTip("Added by this drawing version; untick its suggestion to remove it")

                    it_unit = QTableWidgetItem(dim.unit.value)
                    it_unit.setFlags(it_unit.flags() & ~Qt.ItemFlag.ItemIsEditable)

                    it_tgt = QTableWidgetItem(", ".join(dim.target_ids))
                    it_tgt.setFlags(it_tgt.flags() & ~Qt.ItemFlag.ItemIsEditable)

                    it_prov = QTableWidgetItem(dim.provenance)
                    it_prov.setFlags(it_prov.flags() & ~Qt.ItemFlag.ItemIsEditable)

                    if dim.note:
                        it_prov.setToolTip(dim.note)

                    status = "Check Value" if dim.check_value else ("Review" if dim.needs_review else "OK")
                    it_stat = QTableWidgetItem(status)
                    it_stat.setFlags(it_stat.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    if dim.check_value:
                        it_stat.setForeground(QBrush(QColor("#F06464")))
                    elif dim.needs_review:
                        it_stat.setForeground(QBrush(QColor("#E8B04B")))
                    else:
                        it_stat.setForeground(QBrush(QColor("#8ED081")))

                    for col, item in enumerate((it_view, it_kind, it_val, it_unit, it_tgt, it_prov, it_stat)):
                        self.dim_table.setItem(row, col, item)
        finally:
            self._suppress_ui = False

    def _refresh_conflicts_list(self) -> None:
        self.conflicts_list.clear()
        if self.active_blueprint is None:
            return
        bp = self.active_blueprint
        for c in bp.conflicts:
            item = QListWidgetItem(f"[{c.severity.upper()}] {c.message}")
            item.setData(Qt.ItemDataRole.UserRole, c.code)
            if c.severity == "error":
                item.setForeground(QBrush(QColor("#F06464")))
            elif c.severity == "warning":
                item.setForeground(QBrush(QColor("#E8B04B")))
            else:
                item.setForeground(QBrush(QColor("#7CC0F5")))
            self.conflicts_list.addItem(item)
        for m in bp.missing_dimensions:
            item = QListWidgetItem(f"[MISSING DIM] {m}")
            item.setForeground(QBrush(QColor("#D8B36A")))
            self.conflicts_list.addItem(item)
        for w in bp.warnings:
            item = QListWidgetItem(f"[NOTE] {w}")
            item.setForeground(QBrush(QColor("#9FB0C4")))
            self.conflicts_list.addItem(item)
        if self.conflicts_list.count() == 0:
            self.conflicts_list.addItem("No conflicts or warnings.")

    def _redraw_canvas(self) -> None:
        if self._suppress_ui:
            return
        active_vid = str(self.cmb_active_view.currentData() or "all")
        self.blueprint_view.render_blueprint(
            self.active_blueprint,
            active_view_id=active_vid,
            show_dimensions=self.chk_show_dims.isChecked(),
            show_centerlines=self.chk_show_centerlines.isChecked(),
            fit=True,
        )

    def _on_thickness_edited(self, val_mm: float) -> None:
        if self._suppress_ui or self.source_blueprint is None:
            return
        if val_mm > 0.0:
            self.source_blueprint.part_thickness_mm = float(val_mm)
            self.source_blueprint.thickness_provenance = "user_edited"
        else:
            self.source_blueprint.part_thickness_mm = None
            self.source_blueprint.thickness_provenance = "inferred"
        self.source_blueprint = recheck_blueprint_after_edit(self.source_blueprint)
        self._regenerate_bundle(keep_variant=True)
        if val_mm > 0.0:
            self.lbl_status.setText(f"Part thickness: {_fmt_len_short(val_mm, self.source_blueprint.default_unit)}.")

    def _on_notch_depth_edited(self, val_mm: float) -> None:
        if self._suppress_ui or self.source_blueprint is None:
            return
        for view in self.source_blueprint.views:
            if view.notches:
                view.notch_depth_mm = float(val_mm) if val_mm > 0.0 else None
        self.source_blueprint = recheck_blueprint_after_edit(self.source_blueprint)
        self._regenerate_bundle(keep_variant=True)

    def _on_unit_changed(self) -> None:
        if self._suppress_ui or self.source_blueprint is None:
            return
        u = Unit(str(self.cmb_unit.currentData() or Unit.MM.value))
        self.source_blueprint.default_unit = u
        self._regenerate_bundle(keep_variant=True)

    def _on_dim_cell_committed(self, _editor: QWidget) -> None:
        """Typing the number that is already there says that it is right, but Qt reports no change for it."""
        item = self.dim_table.currentItem()
        if item is None or item.column() != 2 or self._suppress_ui:
            return
        found = self._source_dimension(
            self.dim_table.item(item.row(), 0).text(), str(self.dim_table.item(item.row(), 0).data(Qt.ItemDataRole.UserRole) or "")
        )
        if found is not None and found[1].provenance != "user_edited" and (found[1].needs_review or found[1].check_value):
            self._on_dim_table_edited(item)

    def _on_dim_table_edited(self, item: QTableWidgetItem) -> None:
        if self._suppress_ui or self.source_blueprint is None or item.column() != 2:
            return
        row = item.row()
        view_id_item = self.dim_table.item(row, 0)
        if view_id_item is None:
            return
        view_id = view_id_item.text()
        dim_id = str(view_id_item.data(Qt.ItemDataRole.UserRole) or "")
        typed_text = item.text().strip()

        found = self._source_dimension(view_id, dim_id)
        if found is None:
            self._refresh_dim_table()
            return
        view, dim = found
        typed_mm = _parse_length_mm(typed_text, dim.unit)
        if typed_mm is None or typed_mm <= 0.0:
            self._refresh_dim_table()
            return
        new_mm = typed_mm
        if dim.kind == "section":
            index = [d.id for d in view.dimensions if d.kind == "section"].index(dim.id)
            if not set_section_size(view, index, new_mm):
                self.lbl_status.setText("That size does not fit: the sections must stay within the overall length.")
                self._refresh_dim_table()
                return
        new_val = round(Length.from_mm(new_mm).to(dim.unit), 6)
        dim.value = new_val
        dim.raw_text = f"{new_val:g} {dim.unit.value}"
        dim.provenance = "user_edited"
        dim.check_value = False
        dim.needs_review = False
        if dim.kind == "diameter":
            for feat in view.features:
                if feat.id in dim.target_ids:
                    feat.diameter_mm = new_mm
        elif not dim.target_ids or "profile" in dim.target_ids:
            sideways = dim.kind == "width" or (dim.kind == "depth" and view.role in ("right", "left"))
            set_view_overall_size(view, "x" if sideways else "y", new_mm)
        self.source_blueprint = recheck_blueprint_after_edit(self.source_blueprint, [dim_id])
        # The edited cell is still in use by Qt here: rebuild the table once the edit has ended
        QTimer.singleShot(0, self, lambda: self._regenerate_bundle(keep_variant=True))

    # ------------------------------------------------------------------
    # Save / Load / Export / Send to 3D CAD
    # ------------------------------------------------------------------

    def save_blueprint_to(self, path: str | Path) -> Path:
        """Save the drawing itself. A version (V1 to V4) is worked out again after loading: it rounds guesses, which then look like sizes."""
        sheet = self.sheet_blueprint()
        if sheet is None:
            raise ValueError("No blueprint loaded to save.")
        return sheet.save(path)

    def _save_blueprint_dialog(self) -> None:
        if self.active_blueprint is None:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Save Blueprint JSON", f"{self.active_blueprint.name}.blueprint.json", "Blueprint JSON (*.blueprint.json *.json)")
        if dest:
            try:
                self.save_blueprint_to(dest)
            except OSError as exc:
                self.lbl_status.setText(f"Could not save the blueprint: {exc}")
                return
            self.lbl_status.setText(f"Saved blueprint to {Path(dest).name}")

    def _load_blueprint_dialog(self) -> None:
        src, _ = QFileDialog.getOpenFileName(self, "Load Blueprint JSON", "", "Blueprint JSON (*.blueprint.json *.json)")
        if src:
            try:
                blueprint = DrawingBlueprint.load(src)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                _LOG.warning("Could not load blueprint %s: %s", src, exc)
                self.lbl_status.setText(f"{Path(src).name} is not a blueprint file saved by this app.")
                return
            self.load_blueprint(blueprint)
            self.lbl_status.setText(f"Loaded blueprint from {Path(src).name}")

    def export_svg_to(self, path: str | Path, *, theme: str = "light") -> Path:
        bp = self.active_blueprint or self.source_blueprint
        if bp is None:
            raise ValueError("No blueprint loaded to export.")
        return export_blueprint_svg(bp, path, theme=theme)

    def _export_svg_dialog(self) -> None:
        if self.active_blueprint is None:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Export 2D Blueprint SVG", f"{self.active_blueprint.name}.svg", "SVG Drawing (*.svg)")
        if dest:
            try:
                self.export_svg_to(dest)
            except OSError as exc:
                self.lbl_status.setText(f"Could not export the drawing: {exc}")
                return
            self.lbl_status.setText(f"Exported SVG to {Path(dest).name}")

    def _go_to_thickness_box(self, message: str) -> None:
        self.right_tabs.setCurrentIndex(1)
        self.spin_thickness.setFocus()
        self.lbl_status.setText(message)

    def _go_to_missing_size(self, bp: DrawingBlueprint) -> None:
        """Open the place where the first missing size is typed, and say which sizes are missing."""
        missing = missing_sizes(bp)
        asked = ", ".join(dict.fromkeys(m.what for m in missing))
        if missing[0].what == "thickness":
            self._go_to_thickness_box("The thickness is not on the drawing. Type it under Part Thickness.")
            return
        self.right_tabs.setCurrentIndex(1)
        for row in range(self.dim_table.rowCount()):
            if self.dim_table.item(row, 0).data(Qt.ItemDataRole.UserRole) == missing[0].dimension_id:
                self.dim_table.setCurrentCell(row, 2)
        self.dim_table.setFocus()
        self.lbl_status.setText(f"Not on the drawing: {asked}. Type the real size, then send the part again.")

    def send_to_3d(self, *, open_in_sketch_mode: bool = False) -> bool:
        """The two send buttons: a size nobody gave is asked for, never assumed."""
        bp = self.source_blueprint
        if bp is not None and not self.is_busy() and not not_understood_reason(bp) and missing_sizes(bp):
            self._go_to_missing_size(bp)
            return False
        return self.build_3d_part(open_in_sketch_mode=open_in_sketch_mode)

    def build_3d_part(self, *, open_in_sketch_mode: bool = False) -> bool:
        bp = self.active_blueprint or self.source_blueprint
        if bp is None or not bp.views or self.is_busy():
            return False
        # The versions round estimates, so the drawing as read and edited is what has to be complete
        if reasons_not_to_build(self.source_blueprint or bp) or not bp.part_thickness_mm:
            return False
        self.open_in_sketch_mode = open_in_sketch_mode
        bp_copy = copy.deepcopy(bp)
        view = primary_view(bp_copy)
        depth_mm = float(bp.part_thickness_mm)

        def _build() -> PartDocument:
            res = blueprint_view_to_ingest_result(view, part_thickness_mm=depth_mm)
            res.config = VectorizationConfig(
                extrude_depth_mm=depth_mm,
                default_unit=bp_copy.default_unit,
            )
            doc = ingest_to_part_document(
                res,
                part_name=bp_copy.name or "Drawing Studio Part",
                extrude_depth=Length.from_mm(depth_mm),
                mode="drive",
            )
            add_notches(doc, view, depth_mm)
            failed = next((s for s in doc.rebuild().feature_statuses if not s.success), None)
            if doc.last_build.shape is None:
                raise ValueError(failed.message if failed is not None else "the part is empty")
            return doc

        self._start_build(_build)
        return True

    def _start_build(self, build: Callable[[], PartDocument]) -> None:
        self.progress_bar.setRange(0, 0)
        self.progress_bar.show()
        self.lbl_status.setText("Building 3D CAD part...")
        worker = _StudioWorker(build, self)
        worker.finished_ok.connect(self._on_build_ok)
        worker.failed.connect(self._on_build_failed)
        self._worker = worker
        worker.start()
        self._update_action_states()

    def _on_build_ok(self, doc: object) -> None:
        if not self._finish_worker():
            return
        self.generated_document = doc  # type: ignore[assignment]
        self.lbl_status.setText("3D CAD part built successfully.")
        self._update_action_states()
        self.generation_finished.emit(True)
        self.accept()

    def _on_build_failed(self, message: str) -> None:
        if not self._finish_worker():
            return
        self.lbl_status.setText(f"3D build failed: {message}")
        self._update_action_states()
        self.generation_finished.emit(False)

    # ------------------------------------------------------------------
    # State & Worker Lifecycle
    # ------------------------------------------------------------------

    def is_busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _update_action_states(self) -> None:
        busy = self.is_busy()
        has_bp = self.active_blueprint is not None and bool(self.active_blueprint.views)
        has_photos = bool(self._photo_entries)
        self.btn_add_photos.setEnabled(not busy)
        self.btn_clear_photos.setEnabled(not busy and has_photos)
        self.btn_analyze.setEnabled(not busy and has_photos)
        self.btn_cancel_analysis.setVisible(busy and self._analyzing)
        self.btn_cancel_analysis.setEnabled(busy and self._analyzing)
        self.btn_save_bp.setEnabled(not busy and has_bp)
        self.btn_load_bp.setEnabled(not busy)
        self.btn_solid.setEnabled(not busy)
        source = self.source_blueprint or self.active_blueprint
        understood = has_bp and source is not None and not not_understood_reason(source)
        self.btn_export_svg.setEnabled(not busy and understood)
        self.btn_build_3d.setEnabled(not busy and understood)
        self.btn_build_edit.setEnabled(not busy and understood)
        self.spin_thickness.setEnabled(understood or not has_bp)
        for btn in self.variant_buttons.values():
            btn.setEnabled(understood or not has_bp)
        for chk in self.suggestion_checkboxes.values():
            chk.setEnabled(understood or not has_bp)
        self._refresh_build_reason(source if has_bp else None)

    def _refresh_build_reason(self, bp: DrawingBlueprint | None) -> None:
        """Next to the send buttons: why there is no part, what has to be typed, or what was only measured."""
        text, color = "", "#9FB0C4"
        if bp is not None and not_understood_reason(bp):
            text = f"This sketch was not understood, so there is no part to build. {not_understood_reason(bp)}"
            text, color = f"{text} If you know what it is, click Choose Shape.", "#F06464"
        elif bp is not None and overlapping_holes(bp):
            text, color = "Two holes overlap, so there is no part to build. Check their diameters and the overall size.", "#F06464"
        elif bp is not None and missing_sizes(bp):
            asked = ", ".join(dict.fromkeys(m.what for m in missing_sizes(bp)))
            text, color = f"Not on the drawing: {asked}. Type it under Dimensions & Thickness before the part can be built.", "#E8B04B"
        elif bp is not None:
            measured = measured_from_drawing(bp)
            if measured:
                text = f"Not written, so measured from the drawing: {', '.join(measured)}."
            if any(c.code == "aspect_ratio_mismatch" for c in bp.conflicts):
                text = f"{text} The written width and height do not fit the drawn shape: check them.".strip()
        self.lbl_build_reason.setText(text)
        self.lbl_build_reason.setStyleSheet(f"color: {color};")
        self.lbl_build_reason.setVisible(bool(text))

    def wait_for_idle(self, timeout_ms: int = 10000) -> bool:
        deadline = time.monotonic() + (timeout_ms / 1000.0)
        while self.is_busy() and time.monotonic() < deadline:
            QCoreApplication.processEvents()
            time.sleep(0.01)
        QCoreApplication.processEvents()
        return not self.is_busy()

    def _shutdown_worker(self) -> None:
        if self._analyzing and self.is_busy():
            self._harness.request_cancel()
        release_worker(self._worker, 5000)
        self._worker = None
        self._analyzing = False

    def reject(self) -> None:
        self._shutdown_worker()
        super().reject()

    def closeEvent(self, event) -> None:
        self._shutdown_worker()
        super().closeEvent(event)
