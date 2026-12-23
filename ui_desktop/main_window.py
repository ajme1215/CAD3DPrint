"""Main native Windows desktop window for CAD3DPrint."""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPoint, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QGuiApplication, QKeyEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QTextEdit,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from cad_core.modeling.document import BuildResult, PartDocument
from cad_core.modeling.feature_edit import (
    PreviewResult,
    SolidFeatureSession,
    arrow_tip_offset,
    axis_choice_of,
    describe_axis,
    describe_face_ref,
    distance_from_drag,
    drag_distance,
    sketch_profile_anchor,
)
from cad_core.modeling.features import (
    ChamferFeature,
    EdgeSelector,
    ExtrudeExtent,
    ExtrudeFeature,
    FilletFeature,
    RevolveFeature,
    SketchFeature,
)
from cad_core.modeling.operations import inspect_edge, inspect_face
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import FaceRef
from cad_core.sketch.annotations import dimension_at, entities_in_polygon, glyph_at
from cad_core.sketch.commands import (
    DIMENSION_TITLES,
    SKETCH_COMMANDS,
    ConstraintPick,
    classify_ref,
    describe_constraint,
    describe_ref,
    match_constraint,
    rich_tooltip,
    valid_constraints,
    valid_dimensions,
)
from cad_core.sketch.editor import (
    CONSTRAINT_KINDS,
    ORIGIN_POINT_ID,
    DimensionRequest,
    EditOutcome,
    SketchEditSession,
    dimension_value,
    entity_polyline,
)
from cad_core.sketch.picking import mm_per_pixel_on_plane, pick_on_plane, world_to_display
from cad_core.sketch.tool_state import (
    DIMENSION,
    MODIFY_TOOLS,
    SELECT,
    SKETCH_TOOLS,
    DimensionAction,
    DrawAction,
    ModifyAction,
    PreviewState,
    SelectAction,
    SketchToolState,
)
from cad_core.sample_parts import (
    create_flanged_pulley_document,
    create_mounting_bracket_document,
)
from cad_core.tessellation import PrintMesh, tessellate_shape
from cad_core.undo import UndoHistory
from cad_core.units import MM_PER_INCH, DocumentUnits, Length, Unit
from print_export.exporters import export_3mf, export_step, export_stl
from print_export.validator import validate_mesh
from sketch_ingest import DrawingBlueprint
from ui_desktop.crash_guard import log_handled_exception
from ui_desktop.drawing_studio_dialog import BaseDrawingStudioDialog
from ui_desktop.feature_tree import FeatureTreeWidget
from ui_desktop.inspector import PropertyInspectorWidget
from ui_desktop.local_ai_settings_dialog import LocalAiSettingsDialog
from ui_desktop.sketch_import_dialog import SketchImportDialog
from ui_desktop.sketch_mode import HudWidget, InlineValueEditor, ShortcutsDialog, SketchOverlay, SketchPanel
from ui_desktop.sketch_ui import CommandLine, HoverTip, QuickTipsPanel, SketchRibbon, command_icon
from ui_desktop.solid_panel import SolidFeaturePanel
from ui_desktop.viewport import CadViewportWidget, SelectionInfo

# Screen-pixel pick / snap tolerance in sketch mode (same as the import dialog's draw tools).
SKETCH_PICK_TOLERANCE_PX = 14.0
# On-screen size of a constraint glyph (px); glyph positions are laid out in mm from this
SKETCH_GLYPH_PX = 12.0
# Single-key sketch shortcuts -> tool (A and X are special, see _on_sketch_shortcut)
SKETCH_TOOL_KEYS: dict[str, str] = {
    "L": "line", "R": "rectangle", "C": "circle", "A": "arc", "P": "polyline", "T": "trim", "O": "offset",
    "D": "dimension",
}
_HUD_CHARS = set("0123456789.-/ ")
# Single-key sketch commands that are not tools
SKETCH_COMMAND_KEYS = ("X", "N")
# Phase 3B: single-key Solid command (outside sketch mode only; sketch keys never use it)
EXTRUDE_KEY = "E"
# A press on the depth arrow becomes a drag after this many pixels (a plain click changes nothing)
ARROW_DRAG_THRESHOLD_PX = 4.0


def is_text_input(widget: QWidget | None) -> bool:
    """True when ``widget`` takes typed text (sketch single-key commands must not steal its keys)."""
    if widget is None:
        return False
    if isinstance(widget, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)):
        return True
    if isinstance(widget, QComboBox) and widget.isEditable():
        return True
    return isinstance(widget, QAbstractItemView) and widget.state() == QAbstractItemView.State.EditingState

DATUM_PLANES: dict[str, Callable[[], SketchPlane]] = {
    "XY": SketchPlane.XY,
    "XZ": SketchPlane.XZ,
    "YZ": SketchPlane.YZ,
}


@dataclass(frozen=True, slots=True)
class DocumentSnapshot:
    """Canonical JSON of the document's name + feature tree (display units are not part of undo)."""

    data: str
    label: str = field(default="", compare=False)


class CadMainWindow(QMainWindow):
    """Standalone parametric CAD main window."""

    def __init__(self, *, init_vtk: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("CAD3DPrint — Standalone Parametric CAD")
        self.resize(1380, 860)

        # Start with an empty part; the samples are in the File menu
        self.document: PartDocument = PartDocument(name="New Part", units=DocumentUnits())
        self._last_build: BuildResult | None = None
        self._last_print_mesh: PrintMesh | None = None
        self._feature_seq = 100

        # Central 3D viewport
        self.viewport = CadViewportWidget(self, init_vtk=init_vtk)
        # Centre: sketch tool panel (while sketching) / viewport / command prompt line
        central = QWidget(self)
        cbox = QVBoxLayout(central)
        cbox.setContentsMargins(0, 0, 0, 0)
        cbox.setSpacing(0)
        cbox.addWidget(self.viewport, 1)
        self.command_line = CommandLine(central)
        cbox.addWidget(self.command_line)
        self.setCentralWidget(central)
        # Sketch tool panel: a title-less top dock spanning the whole window width (shown while sketching)
        self.sketch_ribbon = SketchRibbon(self)
        self.ribbon_dock = QDockWidget("Sketch Tools", self)
        self.ribbon_dock.setObjectName("dock_sketch_tools")
        self.ribbon_dock.setTitleBarWidget(QWidget(self.ribbon_dock))
        self.ribbon_dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.ribbon_dock.setWidget(self.sketch_ribbon)
        self.setCorner(Qt.Corner.TopLeftCorner, Qt.DockWidgetArea.TopDockWidgetArea)
        self.setCorner(Qt.Corner.TopRightCorner, Qt.DockWidgetArea.TopDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.TopDockWidgetArea, self.ribbon_dock)
        self.ribbon_dock.hide()
        self.viewport.entity_selected.connect(self._on_entity_selected)

        # Left Dock: Feature History Tree
        self.feature_tree = FeatureTreeWidget(self)
        left_dock = QDockWidget("Feature History", self)
        left_dock.setObjectName("dock_feature_history")
        left_dock.setWidget(self.feature_tree)
        left_dock.setMinimumWidth(265)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, left_dock)
        self.history_dock = left_dock

        self.feature_tree.feature_selected.connect(self._on_feature_selected)
        self.feature_tree.feature_suppressed_toggled.connect(self._on_feature_suppressed)
        self.feature_tree.feature_deleted.connect(self._on_feature_deleted)
        self.feature_tree.rebuild_requested.connect(self.rebuild_document)

        # Right Dock: Property & Dimension Inspector
        self.inspector = PropertyInspectorWidget(self)
        self.sketch_panel = SketchPanel(self)
        self.inspector_dock = QDockWidget("Inspector", self)
        self.inspector_dock.setObjectName("dock_inspector")
        self.inspector_dock.setWidget(self.inspector)
        self.inspector_dock.setMinimumWidth(315)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.inspector_dock)
        # Sketch panel: its own dock, tabbed with the Inspector, raised while sketching
        self.sketch_dock = QDockWidget("Sketch", self)
        self.sketch_dock.setObjectName("dock_sketch")
        self.sketch_dock.setWidget(self.sketch_panel)
        self.sketch_dock.setMinimumWidth(315)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.sketch_dock)
        self.tabifyDockWidget(self.inspector_dock, self.sketch_dock)
        self.sketch_dock.hide()
        # Phase 3B: Extrude / Revolve panel, also tabbed with the Inspector, raised while a solid feature is edited
        self.feature_panel = SolidFeaturePanel(self)
        self.feature_dock = QDockWidget("Feature", self)
        self.feature_dock.setObjectName("dock_feature")
        self.feature_dock.setWidget(self.feature_panel)
        self.feature_dock.setMinimumWidth(315)
        self.feature_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.feature_dock)
        self.tabifyDockWidget(self.inspector_dock, self.feature_dock)
        self.feature_dock.hide()
        self.inspector_dock.raise_()
        # View state (not part of the document / undo): hidden bodies and hidden finished sketches
        self.hidden_bodies: set[str] = set()
        self.hidden_sketches: set[str] = set()

        self.inspector.feature_modified.connect(self._on_inspector_modified)
        self.inspector.add_fillet_on_edge_requested.connect(self._on_add_edge_fillet)
        self.inspector.add_chamfer_on_edge_requested.connect(self._on_add_edge_chamfer)

        # Status bar
        self._status_label = QLabel("Ready")
        self.statusBar().addWidget(self._status_label, 1)

        # Sketch mode (Phase 3A): "idle" | "pick_face" | "editing"; Phase 3B adds "feature" (the Extrude /
        # Revolve panel is open). One state for both keeps them mutually exclusive: document actions are locked
        # whenever the state is not "idle".
        self.sketch_state: str = "idle"
        self._sketch_face_ref: FaceRef | None = None  # face link of the sketch being drawn (Sketch on Face)
        self.feature_session: SolidFeatureSession | None = None
        self.feature_picking_face = False  # "Up to face: Pick Face" waits for a click on the model
        self.last_feature_preview: PreviewResult | None = None
        self._feature_title = ""
        self._arrow_anchor: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
        self._arrow_drag: dict | None = None
        self.sketch_session: SketchEditSession | None = None
        self.sketch_tools = SketchToolState()
        self.sketch_selection: set[str] = set()
        self._sketch_title = ""
        self._saved_pick_mode = "auto"
        self.last_sketch_outcome: EditOutcome | None = None
        # Hook for the Dimension tool's value prompt: (request, current_mm) -> value_mm or None (cancel).
        # None uses a QInputDialog in display units; tests replace it.
        self.sketch_value_provider: Callable[[DimensionRequest, float], float | None] | None = None
        # Hook for the unsaved-changes question at Cancel Sketch; None asks with a QMessageBox.
        self.sketch_cancel_confirm: Callable[[], bool] | None = None
        self.sketch_overlay = SketchOverlay(self.viewport.renderer, self.viewport.overlay_renderer)
        self.viewport.sketch_clicked.connect(self.sketch_click_display)
        self.viewport.sketch_hovered.connect(self.sketch_hover_display)
        self.viewport.sketch_pressed.connect(self.sketch_press_display)
        self.viewport.sketch_dragged.connect(self.sketch_drag_display)
        self.viewport.sketch_released.connect(self.sketch_release_display)
        self.viewport.sketch_double_clicked.connect(self.sketch_double_click_display)
        # Phase 3A.5: typed-value HUD, inline dimension editor, ordered selection, drag / window select
        self.sketch_hud = HudWidget(self.viewport)
        self.inline_editor = InlineValueEditor(self.viewport)
        self.inline_editor.accepted.connect(self._on_inline_accepted)
        self.inline_editor.cancelled.connect(self._cancel_inline_editor)
        self.hover_tip = HoverTip(self.viewport)
        self.hover_tip_text = ""
        self.constraint_pick: ConstraintPick | None = None  # "tool first, then pick" constraint command
        self.last_context_menu: QMenu | None = None
        # Persistent UI preferences (Quick tips dismissal)
        self.settings = QSettings()
        self.quick_tips = QuickTipsPanel(self.viewport)
        self.quick_tips.dismissed.connect(self._on_quick_tips_dismissed)
        self._quick_tips_closed = False
        self.viewport.sketch_context_requested.connect(self.sketch_context_display)
        self.command_line.shortcuts_requested.connect(self.show_shortcuts)
        self._sketch_sel_order: list[str] = []  # selection in click order (constraints need it)
        self._sketch_conflict_ids: tuple[str, ...] = ()  # constraints blamed by the last rolled-back edit
        self._sketch_press: dict | None = None  # left press in Select: display pos, uv, grab, mode
        self._drag_pending_uv: tuple[float, float] | None = None
        self._drag_timer = QTimer(self)
        self._drag_timer.setSingleShot(True)
        self._drag_timer.setInterval(0)  # coalesce mouse moves: solve once per event-loop pass
        self._drag_timer.timeout.connect(self._flush_sketch_drag)
        self.shortcuts_dialog: ShortcutsDialog | None = None
        # Hook for pattern parameters: (kind) -> dict or None (cancel); None asks with input dialogs
        self.sketch_pattern_provider: Callable[[str], dict | None] | None = None
        # Sketch keys are routed window-wide (whatever has focus, except text fields): see eventFilter
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self.viewport.sketch_wheel_handler = self._on_sketch_wheel
        self.feature_tree.feature_edit_requested.connect(self._on_feature_edit_requested)
        self.feature_tree.plane_sketch_requested.connect(self.start_sketch_on_plane)
        self.sketch_panel.finish_requested.connect(self.finish_sketch)
        self.sketch_panel.cancel_requested.connect(self.cancel_sketch)
        self.sketch_panel.dimension_value_edited.connect(self.set_sketch_dimension_value)
        self.sketch_panel.dimension_delete_requested.connect(self._on_delete_dimension)

        # Document-level undo/redo (feature tree edits; a finished sketch is one step)
        self.doc_history: UndoHistory[DocumentSnapshot] = UndoHistory()

        self.feature_tree.body_visibility_toggled.connect(self.set_body_visible)
        self.feature_tree.sketch_visibility_toggled.connect(self.set_sketch_visible)

        # Phase 3B: feature panel and depth arrow
        self.feature_panel.preview_requested.connect(self.update_feature_preview)
        self.feature_panel.ok_requested.connect(self.commit_solid_feature)
        self.feature_panel.cancel_requested.connect(self.cancel_solid_feature)
        self.feature_panel.pick_face_requested.connect(self.start_up_to_face_pick)
        self.viewport.arrow_pressed.connect(self.arrow_press_display)
        self.viewport.arrow_dragged.connect(self.arrow_drag_display)
        self.viewport.arrow_released.connect(self.arrow_release_display)

        self._build_menus_and_toolbar()
        self._default_layout = self.saveState()  # View > Reset Layout
        self.rebuild_document(reset_camera=True)
        self._reset_doc_history()

    def _build_menus_and_toolbar(self) -> None:
        menubar = self.menuBar()
        # Actions / widgets that change the document outside sketch mode; disabled while sketching
        # (the Inspector too: its Apply / Add Fillet would change the document under an open sketch or feature panel)
        self._sketch_locked: list[QAction | QWidget] = [self.feature_tree, self.inspector]

        # File Menu
        file_menu = menubar.addMenu("&File")
        act_new = QAction("New Empty Part", self)
        act_new.triggered.connect(self._new_empty_document)
        file_menu.addAction(act_new)

        act_sample_bracket = QAction("Load Sample: Mounting Bracket", self)
        act_sample_bracket.triggered.connect(lambda: self.load_document(create_mounting_bracket_document()))
        file_menu.addAction(act_sample_bracket)

        act_sample_pulley = QAction("Load Sample: Flanged Pulley (Spline/Revolve)", self)
        act_sample_pulley.triggered.connect(lambda: self.load_document(create_flanged_pulley_document()))
        file_menu.addAction(act_sample_pulley)

        self.act_drawing_studio = QAction("Base Drawing Studio (AI)...", self)
        self.act_drawing_studio.setShortcut("Ctrl+Shift+I")
        self.act_drawing_studio.triggered.connect(self._open_drawing_studio_dialog)
        file_menu.addAction(self.act_drawing_studio)

        act_import_sketch = QAction("Import Paper Sketch (no AI)...", self)
        act_import_sketch.setShortcut("Ctrl+I")
        act_import_sketch.triggered.connect(self._open_sketch_import_dialog)
        file_menu.addAction(act_import_sketch)

        file_menu.addSeparator()
        act_open = QAction("Open Project (.cadproj.json)...", self)
        act_open.triggered.connect(self._open_project)
        file_menu.addAction(act_open)

        act_save = QAction("Save Project (.cadproj.json)...", self)
        act_save.triggered.connect(self._save_project)
        file_menu.addAction(act_save)

        file_menu.addSeparator()
        act_exp_3mf = QAction("Export 3MF (Bambu Studio / mm)...", self)
        act_exp_3mf.triggered.connect(lambda: self._export_dialog("3mf"))
        file_menu.addAction(act_exp_3mf)

        act_exp_stl = QAction("Export STL (mm)...", self)
        act_exp_stl.triggered.connect(lambda: self._export_dialog("stl"))
        file_menu.addAction(act_exp_stl)

        act_exp_step = QAction("Export STEP (AP214)...", self)
        act_exp_step.triggered.connect(lambda: self._export_dialog("step"))
        file_menu.addAction(act_exp_step)

        self._sketch_locked.extend(a for a in file_menu.actions() if not a.isSeparator())
        file_menu.addSeparator()
        act_exit = QAction("Exit", self)
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

        # Edit Menu: Undo / Redo go to the sketch while sketching, otherwise to the document
        edit_menu = menubar.addMenu("&Edit")
        self.act_undo = QAction("Undo", self)
        self.act_undo.setShortcut(QKeySequence("Ctrl+Z"))
        self.act_undo.triggered.connect(self.undo)
        edit_menu.addAction(self.act_undo)
        self.act_redo = QAction("Redo", self)
        self.act_redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.act_redo.triggered.connect(self.redo)
        edit_menu.addAction(self.act_redo)
        for act in (self.act_undo, self.act_redo):
            act.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            self.addAction(act)
        edit_menu.addSeparator()
        self.act_local_ai_settings = QAction("Drawing Ingest && Local AI Settings...", self)
        self.act_local_ai_settings.triggered.connect(self._open_local_ai_settings_dialog)
        edit_menu.addAction(self.act_local_ai_settings)

        # Model Menu
        model_menu = menubar.addMenu("&Model")
        act_rebuild = QAction("Rebuild All (F5)", self)
        act_rebuild.setShortcut("F5")
        act_rebuild.triggered.connect(self.rebuild_document)
        model_menu.addAction(act_rebuild)
        self._sketch_locked.append(act_rebuild)

        # Sketch Menu
        sketch_menu = menubar.addMenu("&Sketch")
        self._act_new_sketch: dict[str, QAction] = {}
        for plane_name in DATUM_PLANES:
            act = QAction(f"New Sketch on {plane_name} Plane", self)
            act.triggered.connect(lambda _=False, pn=plane_name: self.start_sketch_on_plane(pn))
            sketch_menu.addAction(act)
            self._act_new_sketch[plane_name] = act
            self._sketch_locked.append(act)
        self.act_sketch_on_face = QAction("Sketch on Face...", self)
        self.act_sketch_on_face.triggered.connect(self.start_sketch_on_face)
        sketch_menu.addAction(self.act_sketch_on_face)
        self._sketch_locked.append(self.act_sketch_on_face)
        sketch_menu.addSeparator()
        self.act_finish_sketch = QAction(command_icon("finish"), "Finish Sketch", self)
        self.act_finish_sketch.setToolTip(rich_tooltip("finish"))
        self.act_finish_sketch.triggered.connect(self.finish_sketch)
        sketch_menu.addAction(self.act_finish_sketch)
        self.act_cancel_sketch = QAction(command_icon("cancel"), "Cancel Sketch", self)
        self.act_cancel_sketch.setToolTip(rich_tooltip("cancel"))
        self.act_cancel_sketch.triggered.connect(lambda: self.cancel_sketch())
        sketch_menu.addAction(self.act_cancel_sketch)

        sketch_menu.addSeparator()
        constraints_menu = sketch_menu.addMenu("Constraints")
        self.sketch_constraint_actions: dict[str, QAction] = {}
        for kind in CONSTRAINT_KINDS:
            act = QAction(command_icon(kind), SKETCH_COMMANDS[kind].name, self)
            act.setToolTip(rich_tooltip(kind) + "<br><i>Select first then click, or click then pick.</i>")
            act.triggered.connect(lambda _=False, k=kind: self.apply_sketch_constraint(k))
            constraints_menu.addAction(act)
            self.sketch_constraint_actions[kind] = act
        self.act_toggle_construction = QAction(command_icon("construction"), "Construction", self)
        self.act_toggle_construction.setToolTip(rich_tooltip("construction"))
        self.act_toggle_construction.triggered.connect(self.toggle_sketch_construction)
        sketch_menu.addAction(self.act_toggle_construction)
        self.act_linear_pattern = QAction(command_icon("linear_pattern"), "Linear Pattern...", self)
        self.act_linear_pattern.setToolTip(rich_tooltip("linear_pattern"))
        self.act_linear_pattern.triggered.connect(lambda: self.sketch_pattern("linear"))
        sketch_menu.addAction(self.act_linear_pattern)
        self.act_circular_pattern = QAction(command_icon("circular_pattern"), "Circular Pattern...", self)
        self.act_circular_pattern.setToolTip(rich_tooltip("circular_pattern"))
        self.act_circular_pattern.triggered.connect(lambda: self.sketch_pattern("circular"))
        sketch_menu.addAction(self.act_circular_pattern)
        sketch_menu.addSeparator()
        self.act_look_at = QAction(command_icon("look_at"), "Look At", self)
        self.act_look_at.setToolTip(rich_tooltip("look_at"))
        self.act_look_at.triggered.connect(self.look_at_sketch)
        sketch_menu.addAction(self.act_look_at)

        # Solid Menu (Phase 3B): act on the sketch selected in Feature History, else the most recent sketch
        solid_menu = menubar.addMenu("S&olid")
        self.act_extrude = QAction(command_icon("extrude"), "Extrude...", self)
        self.act_extrude.setShortcut(QKeySequence(EXTRUDE_KEY))
        self.act_extrude.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self.act_extrude.setToolTip(
            f"<b>Extrude</b> ({EXTRUDE_KEY})<br>Pull the selected sketch (else the latest one) into a solid: "
            "type the distance or drag the arrow."
        )
        self.act_extrude.triggered.connect(lambda: self.start_solid_feature("extrude"))
        solid_menu.addAction(self.act_extrude)
        self.act_revolve = QAction(command_icon("revolve"), "Revolve...", self)
        self.act_revolve.setToolTip(
            "<b>Revolve</b><br>Turn the selected sketch (else the latest one) around an axis: the sketch X / Y "
            "axis or one of its lines."
        )
        self.act_revolve.triggered.connect(lambda: self.start_solid_feature("revolve"))
        solid_menu.addAction(self.act_revolve)
        self.addAction(self.act_extrude)
        self._sketch_locked.extend([self.act_extrude, self.act_revolve])

        # Single-key sketch shortcuts (enabled only while sketching; typing into editors is unaffected)
        self.sketch_shortcut_actions: dict[str, QAction] = {}
        for key in [*SKETCH_TOOL_KEYS, *SKETCH_COMMAND_KEYS]:
            act = QAction(f"Sketch shortcut {key}", self)
            act.setShortcut(QKeySequence(key))
            act.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            act.triggered.connect(lambda _=False, k=key: self._on_sketch_shortcut(k))
            self.addAction(act)
            self.sketch_shortcut_actions[key] = act

        help_menu = menubar.addMenu("&Help")
        self.act_shortcuts = QAction("Keyboard Shortcuts...", self)
        self.act_shortcuts.setShortcut(QKeySequence("F1"))
        self.act_shortcuts.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self.act_shortcuts.triggered.connect(self.show_shortcuts)
        help_menu.addAction(self.act_shortcuts)
        self.act_quick_tips = QAction("Quick Tips", self)
        self.act_quick_tips.triggered.connect(self.show_quick_tips)
        help_menu.addAction(self.act_quick_tips)

        # Esc / Delete only act while sketching (Esc also cancels Sketch on Face picking)
        self.act_sketch_escape = QAction("Cancel Current Shape / Select Tool", self)
        self.act_sketch_escape.setShortcut(QKeySequence(Qt.Key.Key_Escape))
        self.act_sketch_escape.triggered.connect(self.sketch_escape)
        self.act_sketch_delete = QAction("Delete Selected", self)
        self.act_sketch_delete.setShortcut(QKeySequence(Qt.Key.Key_Delete))
        self.act_sketch_delete.triggered.connect(self.delete_sketch_selection)
        for act in (self.act_sketch_escape, self.act_sketch_delete):
            act.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            self.addAction(act)

        # Sketch toolbar (start a sketch) and Sketch Tools toolbar (visible while sketching)
        sk_tb = QToolBar("Sketch", self)
        sk_tb.setObjectName("sketch_toolbar")  # saveState() needs an objectName per toolbar
        sk_tb.setMovable(False)
        for plane_name, act in self._act_new_sketch.items():
            tb_act = QAction(f"Sketch {plane_name}", self)
            tb_act.setToolTip(act.text())
            tb_act.triggered.connect(act.trigger)
            sk_tb.addAction(tb_act)
            self._sketch_locked.append(tb_act)
        tb_face = QAction("Sketch on Face", self)
        tb_face.triggered.connect(self.act_sketch_on_face.trigger)
        sk_tb.addAction(tb_face)
        self._sketch_locked.append(tb_face)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, sk_tb)
        # Solid toolbar (Phase 3B): the menu's actions, icon + text
        solid_tb = QToolBar("Solid", self)
        solid_tb.setObjectName("solid_toolbar")
        solid_tb.setMovable(False)
        solid_tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        solid_tb.addAction(self.act_extrude)
        solid_tb.addAction(self.act_revolve)
        self.solid_toolbar = solid_tb
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, solid_tb)
        self.addToolBarBreak(Qt.ToolBarArea.TopToolBarArea)

        # Sketch tool panel (visible while sketching): labeled groups, icon + text, wraps instead of hiding
        self._sketch_tool_group = QActionGroup(self)
        self._sketch_tool_group.setExclusive(True)
        self.sketch_tool_actions: dict[str, QAction] = {}
        for tool in SKETCH_TOOLS:
            info = SKETCH_COMMANDS[tool]
            act = QAction(command_icon(tool), info.name, self)
            act.setCheckable(True)
            act.setToolTip(rich_tooltip(tool))
            act.triggered.connect(lambda _=False, t=tool: self.set_sketch_tool(t))
            self._sketch_tool_group.addAction(act)
            self.sketch_tool_actions[tool] = act
        self.sketch_tool_actions[SELECT].setChecked(True)
        self.act_grid_snap = QAction(command_icon("grid_snap"), "Grid Snap", self)
        self.act_grid_snap.setToolTip(rich_tooltip("grid_snap"))
        self.act_grid_snap.setCheckable(True)
        self.act_grid_snap.setChecked(True)
        self.act_grid_snap.toggled.connect(self._on_grid_snap_toggled)
        tb_undo = QAction(command_icon("undo"), "Undo", self)
        tb_undo.setToolTip(rich_tooltip("undo"))
        tb_undo.triggered.connect(self.undo)
        tb_redo = QAction(command_icon("redo"), "Redo", self)
        tb_redo.setToolTip(rich_tooltip("redo"))
        tb_redo.triggered.connect(self.redo)
        tb_del = QAction(command_icon("delete"), "Delete", self)
        tb_del.setToolTip(rich_tooltip("delete"))
        tb_del.triggered.connect(self.delete_sketch_selection)
        ta = self.sketch_tool_actions
        rb = self.sketch_ribbon
        draw = rb.add_group("Draw")
        for key in ("line", "polyline", "rectangle", "circle", "arc", "polygon"):
            draw.add_action(key, ta[key])
        draw.add_menu(
            "more_draw", "More", "spline", [ta["center_rectangle"], ta["ellipse"], ta["spline"], ta["slot"]],
            "<b>More draw tools</b><br>Center rectangle, ellipse, spline, slot",
        )
        modify = rb.add_group("Modify")
        for key in ("trim", "extend", "fillet", "chamfer", "offset", "mirror"):
            modify.add_action(key, ta[key])
        modify.add_action("construction", self.act_toggle_construction)
        modify.add_menu(
            "pattern", "Pattern", "linear_pattern", [self.act_linear_pattern, self.act_circular_pattern],
            "<b>Pattern</b><br>Linear or circular copies of the selection",
        )
        constrain = rb.add_group("Constrain")
        for kind in CONSTRAINT_KINDS:
            constrain.add_action(kind, self.sketch_constraint_actions[kind])
        dim = rb.add_group("Dimension")
        dim.add_action("dimension", ta["dimension"])
        sk = rb.add_group("Sketch")
        sk.add_action("select", ta[SELECT])
        sk.add_action("look_at", self.act_look_at)
        sk.add_action("grid_snap", self.act_grid_snap)
        sk.add_action("finish", self.act_finish_sketch)
        sk.add_action("cancel", self.act_cancel_sketch)
        for key, act in (("undo", tb_undo), ("redo", tb_redo), ("delete", tb_del)):
            sk.add_action(key, act, icon_only=True)
        # names kept from the 3A toolbars: the panel, and its Constrain group
        self.sketch_toolbar = rb
        self.constraint_toolbar = constrain

        # View Menu
        view_menu = menubar.addMenu("&View")
        for label, preset in [
            ("Isometric", "iso"),
            ("Front", "front"),
            ("Top", "top"),
            ("Right", "right"),
            ("Fit All", "fit"),
        ]:
            act = QAction(label, self)
            if preset == "fit":
                act.triggered.connect(self.viewport.fit_all)
            else:
                act.triggered.connect(lambda _=False, p=preset: self.viewport.set_view_preset(p))
            view_menu.addAction(act)
        view_menu.addSeparator()
        self.act_show_bodies_sketching = QAction("Show Bodies While Sketching", self)
        self.act_show_bodies_sketching.setCheckable(True)
        self.act_show_bodies_sketching.setChecked(True)
        self.act_show_bodies_sketching.setToolTip("Show the solid (dimmed) behind the sketch; off hides it while sketching")
        self.act_show_bodies_sketching.toggled.connect(self.viewport.set_show_bodies_while_sketching)
        view_menu.addAction(self.act_show_bodies_sketching)
        view_menu.addSeparator()
        panels = view_menu.addMenu("Panels")
        self.panel_actions: dict[str, QAction] = {}
        for key, dock in (("Feature History", self.history_dock), ("Inspector", self.inspector_dock), ("Sketch", self.sketch_dock)):
            act = dock.toggleViewAction()
            act.setText(key)
            panels.addAction(act)
            view_menu.addAction(act)
            self.panel_actions[key] = act
        self.act_reset_layout = QAction("Reset Layout", self)
        self.act_reset_layout.triggered.connect(self.reset_layout)
        view_menu.addAction(self.act_reset_layout)

        # Tools Menu
        tools_menu = menubar.addMenu("&Tools")
        act_validate = QAction("Validate Print Mesh (Watertight / Manifold)...", self)
        act_validate.triggered.connect(self._show_validation_dialog)
        tools_menu.addAction(act_validate)

        # Main Toolbar
        tb = QToolBar("CAD Toolbar", self)
        tb.setObjectName("cad_toolbar")  # saveState() needs an objectName per toolbar
        tb.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)

        for label, preset in [("Iso", "iso"), ("Front", "front"), ("Top", "top"), ("Right", "right")]:
            act = QAction(label, self)
            act.triggered.connect(lambda _=False, p=preset: self.viewport.set_view_preset(p))
            tb.addAction(act)

        act_fit = QAction("Fit", self)
        act_fit.triggered.connect(self.viewport.fit_all)
        tb.addAction(act_fit)
        tb.addSeparator()

        tb.addWidget(QLabel(" Display: ", self))
        self._cmb_display = QComboBox(self)
        self._cmb_display.addItem("Shaded + Edges", "shaded_edges")
        self._cmb_display.addItem("Shaded", "shaded")
        self._cmb_display.addItem("Wireframe", "wireframe")
        self._cmb_display.currentIndexChanged.connect(
            lambda: self.viewport.set_display_mode(self._cmb_display.currentData())
        )
        tb.addWidget(self._cmb_display)

        tb.addWidget(QLabel(" Pick: ", self))
        self._cmb_pick = QComboBox(self)
        self._cmb_pick.addItem("Auto (Edge/Face)", "auto")
        self._cmb_pick.addItem("Face Only", "face")
        self._cmb_pick.addItem("Edge Only", "edge")
        self._cmb_pick.currentIndexChanged.connect(
            lambda: self.viewport.set_selection_mode(self._cmb_pick.currentData())
        )
        tb.addWidget(self._cmb_pick)

        tb.addSeparator()
        tb.addWidget(QLabel(" Units: ", self))
        self._cmb_units = QComboBox(self)
        self._cmb_units.addItem("mm", Unit.MM.value)
        self._cmb_units.addItem("in", Unit.INCH.value)
        self._cmb_units.currentIndexChanged.connect(self._on_unit_changed)
        tb.addWidget(self._cmb_units)
        self._sketch_locked.append(self._cmb_units)

        tb.addSeparator()
        self.act_tb_drawing_studio = QAction("Drawing Studio (AI)", self)
        self.act_tb_drawing_studio.setToolTip("Open Base Drawing Studio (Ctrl+Shift+I)")
        self.act_tb_drawing_studio.triggered.connect(self._open_drawing_studio_dialog)
        tb.addAction(self.act_tb_drawing_studio)

        act_tb_import = QAction("Import Sketch (no AI)", self)
        act_tb_import.triggered.connect(self._open_sketch_import_dialog)
        tb.addAction(act_tb_import)

        act_tb_val = QAction("Validate Mesh", self)
        act_tb_val.triggered.connect(self._show_validation_dialog)
        tb.addAction(act_tb_val)

        act_tb_3mf = QAction("Export .3MF", self)
        act_tb_3mf.triggered.connect(lambda: self._export_dialog("3mf"))
        tb.addAction(act_tb_3mf)

        act_tb_stl = QAction("Export .STL", self)
        act_tb_stl.triggered.connect(lambda: self._export_dialog("stl"))
        tb.addAction(act_tb_stl)

        act_tb_step = QAction("Export .STEP", self)
        act_tb_step.triggered.connect(lambda: self._export_dialog("step"))
        tb.addAction(act_tb_step)
        self._sketch_locked.extend([self.act_tb_drawing_studio, act_tb_import, act_tb_val, act_tb_3mf, act_tb_stl, act_tb_step])
        self._update_sketch_ui()

    def reset_layout(self) -> None:
        """View > Reset Layout: every dock back where it started (the Sketch panel only while sketching)."""
        self.restoreState(self._default_layout)
        for dock in (self.history_dock, self.inspector_dock):
            dock.show()
        if self.sketch_state == "editing":
            self.sketch_dock.show()
            self.sketch_dock.raise_()
        else:
            self.sketch_dock.hide()
            self.inspector_dock.raise_()
        self.feature_dock.setVisible(self.sketch_state == "feature")
        if self.sketch_state == "feature":
            self.feature_dock.raise_()
        self.ribbon_dock.setVisible(self.sketch_state == "editing")

    def displayed_body_names(self) -> list[str]:
        """Bodies shown in the viewport: the active body, or all of them when the rebuild fused them."""
        return FeatureTreeWidget.displayed_bodies(self._last_build)

    def set_body_visible(self, name: str, visible: bool) -> None:
        """Feature tree Hide / Show on a body (view state only: not saved, not undoable)."""
        if visible:
            self.hidden_bodies.discard(name)
        else:
            self.hidden_bodies.add(name)
        self._apply_body_visibility()
        self.feature_tree.refresh(self.document, self._last_build, hidden_bodies=self.hidden_bodies, hidden_sketches=self.hidden_sketches)

    def set_sketch_visible(self, feature_id: str, visible: bool) -> None:
        """Feature tree Hide / Show on a finished sketch's reference wires."""
        if visible:
            self.hidden_sketches.discard(feature_id)
        else:
            self.hidden_sketches.add(feature_id)
        self._update_reference_sketches()
        self.feature_tree.refresh(self.document, self._last_build, hidden_bodies=self.hidden_bodies, hidden_sketches=self.hidden_sketches)

    def _apply_body_visibility(self) -> None:
        names = self.displayed_body_names()
        visible = not names or any(n not in self.hidden_bodies for n in names)
        self.viewport.set_model_visible(visible)

    def load_document(self, doc: PartDocument) -> None:
        if self.sketch_state == "feature":
            self.cancel_solid_feature()
        if self.sketch_state != "idle":
            self._exit_sketch_mode()
        self.hidden_bodies.clear()
        self.hidden_sketches.clear()
        self.document = doc
        idx = self._cmb_units.findData(doc.units.display_unit.value)
        if idx >= 0:
            self._cmb_units.setCurrentIndex(idx)
        self.inspector.clear_geometry_selection()
        self.inspector.set_feature(self.document, None)
        self.rebuild_document(reset_camera=True)
        self._reset_doc_history()

    def _new_empty_document(self) -> None:
        self.load_document(PartDocument(name="New Part", units=DocumentUnits()))

    _studio_sheet: DrawingBlueprint | None = None

    def _open_drawing_studio_dialog(self, _checked: bool = False, *, image_path: Path | None = None) -> None:
        if image_path is None and self._studio_sheet is not None:
            dlg = BaseDrawingStudioDialog(self, initial_blueprint=self._studio_sheet)
        else:
            dlg = BaseDrawingStudioDialog(self, initial_image_paths=[image_path] if image_path is not None else None)
        if dlg.exec() and dlg.generated_document is not None:
            # A sheet with several parts opens again next time, so the other parts need no second reading
            sheet = dlg.sheet_blueprint()
            self._studio_sheet = sheet if sheet is not None and sheet.other_parts else None
            self.accept_imported_document(dlg.generated_document, edit_sketch=dlg.open_in_sketch_mode)

    def _open_local_ai_settings_dialog(self) -> None:
        dlg = LocalAiSettingsDialog(self)
        dlg.exec()

    def _open_sketch_import_dialog(self) -> None:
        dlg = SketchImportDialog(self)
        accepted = dlg.exec()
        if dlg.open_drawing_studio:
            self._open_drawing_studio_dialog(image_path=dlg.chosen_image_path())
        elif accepted and dlg.generated_document is not None:
            self.accept_imported_document(dlg.generated_document, edit_sketch=dlg.open_in_sketch_mode)

    def accept_imported_document(self, doc: PartDocument, *, edit_sketch: bool = False) -> None:
        """Load a part made by the sketch import dialog; "Edit in Sketch Mode" opens its sketch at once."""
        self.load_document(doc)
        if edit_sketch:
            sketch_id = next((f.id for f in doc.features if isinstance(f, SketchFeature)), None)
            if sketch_id is not None:
                self.edit_sketch(sketch_id)

    def rebuild_document(self, reset_camera: bool = False) -> None:
        result = self.document.rebuild()
        self._last_build = result
        self.feature_tree.refresh(self.document, result, hidden_bodies=self.hidden_bodies, hidden_sketches=self.hidden_sketches)

        # Keep selected feature synced in inspector
        sel_fid = self.feature_tree.selected_feature_id()
        if sel_fid is None and self.document.features:
            sel_fid = self.document.features[0].id
        self.inspector.set_feature(self.document, self.document.get_feature(sel_fid) if sel_fid else None)

        self._update_reference_sketches()

        if result.shape is not None:
            disp_mesh, print_mesh = tessellate_shape(result.shape)
            self._last_print_mesh = print_mesh
            self.viewport.load_display_mesh(disp_mesh, reset_camera=reset_camera)
            self._apply_body_visibility()
            m = result.metrics
            assert m is not None
            u = self.document.units
            bmin = m.bbox_min_mm
            bmax = m.bbox_max_mm
            dx = u.format_length(bmax[0] - bmin[0], 2)
            dy = u.format_length(bmax[1] - bmin[1], 2)
            dz = u.format_length(bmax[2] - bmin[2], 2)
            valid_txt = "Valid B-Rep" if m.is_valid else "B-Rep Warning"
            self._status_label.setText(
                f"{self.document.name} | {valid_txt} | Size: {dx} x {dy} x {dz} | "
                f"Faces: {m.face_count}, Edges: {m.edge_count}, Tris: {len(print_mesh.triangles)} | "
                f"Rebuild: {result.total_elapsed_ms:.1f} ms"
            )
        else:
            self._last_print_mesh = None
            self.viewport.clear_model()  # New / Open / Load of an empty part: no stale body on screen
            self.viewport.render()
            self._status_label.setText(f"{self.document.name} | Empty Part | Rebuild: {result.total_elapsed_ms:.1f} ms")

    def _on_feature_selected(self, feature_id: str) -> None:
        feat = self.document.get_feature(feature_id)
        self.inspector.set_feature(self.document, feat)

    def _document_locked(self) -> bool:
        """Tree / Inspector edits are refused while a sketch or the feature panel is open (their widgets are
        disabled too; this also covers signals emitted programmatically)."""
        if self.sketch_state == "idle":
            return False
        self._status_label.setText("Finish or cancel the open sketch / feature first.")
        return True

    def _on_feature_suppressed(self, feature_id: str, suppressed: bool) -> None:
        if self._document_locked():
            return
        self.document.set_suppressed(feature_id, suppressed)
        self.rebuild_document()
        self._commit_document("Unsuppress Feature" if not suppressed else "Suppress Feature")

    def _on_feature_deleted(self, feature_id: str) -> None:
        if self._document_locked():
            return
        self.document.remove_feature(feature_id)
        self.inspector.set_feature(self.document, None)
        self.rebuild_document()
        self._commit_document("Delete Feature")

    def _on_inspector_modified(self) -> None:
        if self._document_locked():
            return
        self.rebuild_document()
        self._commit_document("Edit Feature")

    def _on_entity_selected(self, sel: SelectionInfo) -> None:
        if self.sketch_state == "pick_face":
            self._on_face_picked_for_sketch(sel)
            return
        if self.sketch_state == "feature":
            # the panel is open: only an "Up to face" pick uses the click (the preview is not the document's mesh)
            if self.feature_picking_face:
                if sel.kind == "face":
                    self.pick_up_to_face(sel.entity_id)
                else:
                    self._status_label.setText("Up to Face: click a planar face (Esc stops picking).")
            else:
                self.viewport.clear_selection()
            return
        if self._last_build is None or self._last_build.shape is None or sel.kind == "none":
            self.inspector.clear_geometry_selection()
            return
        try:
            if sel.kind == "face":
                finfo = inspect_face(self._last_build.shape, sel.entity_id)
                self.inspector.show_face_info(finfo, self.document.units)
            elif sel.kind == "edge":
                einfo = inspect_edge(self._last_build.shape, sel.entity_id)
                self.inspector.show_edge_info(einfo, self.document.units)
        except Exception as exc:
            log_handled_exception("Selection inspection failed")
            self._status_label.setText(f"Selection error: {exc}")

    def _on_add_edge_fillet(self, edge_index: int, radius_mm: float) -> None:
        if self._document_locked():
            return
        self._feature_seq += 1
        fid = f"fillet_edge_{self._feature_seq}"
        self.document.add_feature(
            FilletFeature(
                id=fid,
                name=f"Fillet Edge #{edge_index}",
                radius=Length.from_mm(radius_mm),
                edge_selector=EdgeSelector.EXPLICIT,
                edge_indices=[edge_index],
            )
        )
        self.rebuild_document()
        self._commit_document("Add Fillet")

    def _on_add_edge_chamfer(self, edge_index: int, distance_mm: float) -> None:
        if self._document_locked():
            return
        self._feature_seq += 1
        fid = f"chamfer_edge_{self._feature_seq}"
        self.document.add_feature(
            ChamferFeature(
                id=fid,
                name=f"Chamfer Edge #{edge_index}",
                distance=Length.from_mm(distance_mm),
                edge_selector=EdgeSelector.EXPLICIT,
                edge_indices=[edge_index],
            )
        )
        self.rebuild_document()
        self._commit_document("Add Chamfer")

    def _on_unit_changed(self) -> None:
        raw_val = self._cmb_units.currentData()
        if raw_val is not None:
            unit = Unit(raw_val)
            self.document.units.display_unit = unit
            self.viewport.set_unit(unit)
            self.inspector.set_document_units(self.document.units)
            self.feature_tree.refresh(self.document, self._last_build)
            if self._last_build and self._last_build.metrics:
                m = self._last_build.metrics
                u = self.document.units
                dx = u.format_length(m.bbox_max_mm[0] - m.bbox_min_mm[0], 2)
                dy = u.format_length(m.bbox_max_mm[1] - m.bbox_min_mm[1], 2)
                dz = u.format_length(m.bbox_max_mm[2] - m.bbox_min_mm[2], 2)
                self._status_label.setText(
                    f"{self.document.name} | Unit switched to {unit.value} | Size: {dx} x {dy} x {dz}"
                )

    def _show_validation_dialog(self) -> None:
        if self._last_print_mesh is None:
            QMessageBox.information(self, "Mesh Validation", "No solid mesh to validate.")
            return
        rep = validate_mesh(self._last_print_mesh)
        dims = rep.dimensions_mm
        status = "PRINT READY (Watertight & 2-Manifold)" if rep.is_print_ready else "ISSUES DETECTED"
        msg = (
            f"Status: {status}\n"
            f"Vertices: {rep.vertex_count:,} | Triangles: {rep.triangle_count:,}\n"
            f"Boundary Edges (open): {rep.boundary_edge_count}\n"
            f"Non-Manifold Edges: {rep.non_manifold_edge_count}\n"
            f"Non-Manifold Vertices: {rep.non_manifold_vertex_count}\n"
            f"Inconsistent Winding Edges: {rep.inconsistent_winding_edges}\n"
            f"Degenerate Triangles: {rep.degenerate_triangle_count}\n"
            f"Shells: {rep.shell_count}\n"
            f"Volume: {rep.signed_volume_mm3:,.2f} mm^3\n"
            f"Dimensions: {dims[0]:.2f} x {dims[1]:.2f} x {dims[2]:.2f} mm"
        )
        if rep.issues:
            msg += "\n\nIssues:\n- " + "\n- ".join(rep.issues)
        QMessageBox.information(self, "Print Mesh Validation", msg)

    def _open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open CAD3DPrint Project", str(Path.cwd()), "CAD3DPrint Project (*.cadproj.json *.json)"
        )
        if not path:
            return
        try:
            doc = PartDocument.load_json(path)
            self.load_document(doc)
        except Exception as exc:
            log_handled_exception(f"Open project failed: {path}")
            QMessageBox.critical(self, "Open Failed", str(exc))

    def _save_project(self) -> None:
        default_name = f"{self.document.name.lower().replace(' ', '_')}.cadproj.json"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save CAD3DPrint Project", str(Path.cwd() / default_name), "CAD3DPrint Project (*.cadproj.json)"
        )
        if not path:
            return
        try:
            saved = self.document.save_json(path)
            self._status_label.setText(f"Saved project to {saved}")
        except Exception as exc:
            log_handled_exception(f"Save project failed: {path}")
            QMessageBox.critical(self, "Save Failed", str(exc))

    def _export_dialog(self, fmt: str) -> None:
        if self._last_build is None or self._last_build.shape is None:
            QMessageBox.warning(self, "Export", "No solid geometry available to export.")
            return
        slug = self.document.name.lower().replace(" ", "_")
        ext_map = {
            "3mf": ("3MF Manufacturing (*.3mf)", f"{slug}.3mf"),
            "stl": ("STL Mesh (*.stl)", f"{slug}.stl"),
            "step": ("STEP B-Rep (*.step *.stp)", f"{slug}.step"),
        }
        filt, default_fn = ext_map[fmt]
        path, _ = QFileDialog.getSaveFileName(self, f"Export {fmt.upper()}", str(Path.cwd() / "exports" / default_fn), filt)
        if not path:
            return
        try:
            if fmt == "3mf":
                res = export_3mf(self._last_build.shape, path, object_name=self.document.name)
            elif fmt == "stl":
                res = export_stl(self._last_build.shape, path, object_name=self.document.name)
            else:
                res = export_step(self._last_build.shape, path)
            QMessageBox.information(
                self,
                "Export Complete",
                f"Exported {res.format.upper()} ({res.file_size_bytes:,} bytes) to:\n{res.path}",
            )
        except Exception as exc:
            log_handled_exception(f"Export {fmt} failed")
            QMessageBox.critical(self, "Export Failed", str(exc))

    # ------------------------------------------------------------------
    # Document-level undo / redo
    # ------------------------------------------------------------------

    def _doc_state(self, label: str = "") -> DocumentSnapshot:
        data = self.document.to_dict()
        payload = {"name": data["name"], "features": data["features"]}
        return DocumentSnapshot(json.dumps(payload, sort_keys=True), label)

    def _reset_doc_history(self) -> None:
        self.doc_history.reset(self._doc_state("Open"))
        self._update_undo_actions()

    def _commit_document(self, label: str) -> bool:
        """Record the document state after an edit as one undo step (no-op if nothing changed)."""
        changed = self.doc_history.commit(self._doc_state(label))
        self._update_undo_actions()
        return changed

    def _apply_doc_state(self, state: DocumentSnapshot) -> None:
        payload = json.loads(state.data)
        restored = PartDocument.from_dict(
            {"name": payload["name"], "units": self.document.units.to_dict(), "features": payload["features"]}
        )
        self.document.name = restored.name
        self.document.features = restored.features
        self.inspector.set_feature(self.document, None)
        self.rebuild_document()

    def undo(self) -> bool:
        """Ctrl+Z: undo the last sketch edit while sketching, else the last document edit."""
        if self.sketch_state == "editing" and self.sketch_session is not None:
            label = self.sketch_session.history.undo_label
            if not self.sketch_session.undo():
                return False
            self.sketch_tools.clear_pending()
            self.sketch_selection.clear()
            self._sketch_conflict_ids = ()
            self._refresh_sketch_view(f"Undo {label}")
            return True
        if self.sketch_state != "idle":
            return False
        label = self.doc_history.undo_label
        state = self.doc_history.undo()
        if state is None:
            return False
        self._apply_doc_state(state)
        self._update_undo_actions()
        self._status_label.setText(f"Undo {label}")
        return True

    def redo(self) -> bool:
        """Ctrl+Y / Ctrl+Shift+Z: redo in the sketch while sketching, else in the document."""
        if self.sketch_state == "editing" and self.sketch_session is not None:
            label = self.sketch_session.history.redo_label
            if not self.sketch_session.redo():
                return False
            self.sketch_tools.clear_pending()
            self.sketch_selection.clear()
            # like undo: a rolled-back edit's red highlight must not outlive the state it was reported on
            self._sketch_conflict_ids = ()
            self._refresh_sketch_view(f"Redo {label}")
            return True
        if self.sketch_state != "idle":
            return False
        label = self.doc_history.redo_label
        state = self.doc_history.redo()
        if state is None:
            return False
        self._apply_doc_state(state)
        self._update_undo_actions()
        self._status_label.setText(f"Redo {label}")
        return True

    def _update_undo_actions(self) -> None:
        if not hasattr(self, "act_undo"):
            return
        if self.sketch_state == "editing" and self.sketch_session is not None:
            hist = self.sketch_session.history
            scope = "Sketch"
        else:
            hist = self.doc_history
            scope = ""
        can_undo = hist.can_undo and self.sketch_state in ("idle", "editing")
        can_redo = hist.can_redo and self.sketch_state in ("idle", "editing")
        self.act_undo.setEnabled(can_undo)
        self.act_redo.setEnabled(can_redo)
        self.act_undo.setText(f"Undo {hist.undo_label}".strip() + (f" ({scope})" if scope and can_undo else ""))
        self.act_redo.setText(f"Redo {hist.redo_label}".strip() + (f" ({scope})" if scope and can_redo else ""))

    # ------------------------------------------------------------------
    # Sketch mode: enter / leave
    # ------------------------------------------------------------------

    @property
    def in_sketch_mode(self) -> bool:
        return self.sketch_state == "editing"

    def _next_sketch_id(self) -> tuple[str, str]:
        ids = {f.id for f in self.document.features}
        n = sum(1 for f in self.document.features if isinstance(f, SketchFeature)) + 1
        while f"sk_{n}" in ids:
            n += 1
        return f"sk_{n}", f"Sketch {n}"

    def start_sketch_on_plane(self, plane_name: str) -> bool:
        """New Sketch on a datum plane ("XY", "XZ" or "YZ")."""
        if self.sketch_state != "idle":
            return False
        factory = DATUM_PLANES.get(plane_name.strip().upper())
        if factory is None:
            self._status_label.setText(f"Unknown datum plane {plane_name!r}")
            return False
        _, name = self._next_sketch_id()
        self._sketch_face_ref = None  # datum planes are not face links
        self._enter_sketch(SketchEditSession(factory(), name=name), f"{name} (new)")
        return True

    def start_sketch_on_face(self) -> bool:
        """Sketch on Face: the next viewport click must pick a planar face (Esc cancels)."""
        if self.sketch_state != "idle":
            return False
        if self._last_build is None or self._last_build.shape is None:
            self._status_label.setText("Sketch on Face: there is no solid to pick a face on. Use a datum plane.")
            return False
        self.sketch_state = "pick_face"
        self._saved_pick_mode = self.viewport._selection_mode
        self.viewport.set_selection_mode("face")
        self._update_sketch_ui()
        self._status_label.setText("Sketch on Face: click a planar face (Esc cancels).")
        return True

    def _on_face_picked_for_sketch(self, sel: SelectionInfo) -> None:
        if sel.kind != "face":
            self._status_label.setText("Sketch on Face: no face under the cursor; click a planar face (Esc cancels).")
            return
        self.sketch_on_face_index(sel.entity_id)

    def sketch_on_face_index(self, face_index: int) -> bool:
        """Start a sketch on B-Rep face ``face_index`` of the current solid (non-planar faces are rejected)."""
        if self.sketch_state not in ("idle", "pick_face") or self._last_build is None or self._last_build.shape is None:
            return False
        try:
            plane = SketchPlane.from_shape_face(self._last_build.shape, face_index)
        except ValueError:
            self._status_label.setText(
                f"Sketch on Face: face #{face_index} is not planar. Pick a planar face (Esc cancels)."
            )
            return False
        except IndexError as exc:
            self._status_label.setText(f"Sketch on Face: {exc}")
            return False
        if self.sketch_state == "pick_face":
            self.viewport.set_selection_mode(self._saved_pick_mode)
            self.sketch_state = "idle"
        # Phase 3B: remember the face link (the producing feature + role), else a fixed copy of the plane
        # (a linked reference keeps exactly the plane the sketch is drawn on as its fallback)
        ref = self._last_build.face_ref(face_index)
        self._sketch_face_ref = dataclasses.replace(ref, fallback_plane=plane) if ref is not None else FaceRef.fixed(plane)
        _, name = self._next_sketch_id()
        self._enter_sketch(SketchEditSession(plane, name=name), f"{name} (new, on face #{face_index})")
        return True

    def _on_feature_edit_requested(self, feature_id: str) -> None:
        feat = self.document.get_feature(feature_id)
        if isinstance(feat, SketchFeature):
            self.edit_sketch(feature_id)
        elif isinstance(feat, (ExtrudeFeature, RevolveFeature)):
            self.edit_solid_feature(feature_id)

    def edit_sketch(self, feature_id: str) -> bool:
        """Re-enter sketch mode on an existing SketchFeature (works on a copy until Finish)."""
        if self.sketch_state != "idle":
            return False
        feat = self.document.get_feature(feature_id)
        if not isinstance(feat, SketchFeature):
            return False
        session = SketchEditSession(feat.plane, feat.sketch, feature_id=feat.id, name=feat.name)
        self._sketch_face_ref = feat.face_ref
        self._enter_sketch(session, f"Editing {feat.name}")
        return True

    def _sketch_view_extent(self, session: SketchEditSession) -> tuple[tuple[float, float], float]:
        """Camera center (plane mm) and half extent: the sketch's geometry, else the model, else 60 mm."""
        sk = session.sketch
        pts = [(p.x, p.y) for pid, p in sk.points.items() if pid != ORIGIN_POINT_ID]
        if pts:
            arr = np.asarray(pts)
            lo, hi = arr.min(axis=0), arr.max(axis=0)
            radii = [e.radius for e in sk.entities.values() if hasattr(e, "radius")]
            pad = max(radii) if radii else 0.0
            half = 0.65 * float(max(hi[0] - lo[0], hi[1] - lo[1])) + pad + 10.0
            return ((float(lo[0] + hi[0]) / 2.0, float(lo[1] + hi[1]) / 2.0), half)
        if self._last_build is not None and self._last_build.metrics is not None:
            m = self._last_build.metrics
            lo3, hi3 = np.asarray(m.bbox_min_mm), np.asarray(m.bbox_max_mm)
            corners = np.array([[x, y, z] for x in (lo3[0], hi3[0]) for y in (lo3[1], hi3[1]) for z in (lo3[2], hi3[2])])
            uv = session.plane.to_local(corners)
            lo, hi = uv.min(axis=0), uv.max(axis=0)
            half = 0.65 * float(max(hi[0] - lo[0], hi[1] - lo[1])) + 10.0
            return ((float(lo[0] + hi[0]) / 2.0, float(lo[1] + hi[1]) / 2.0), half)
        return ((0.0, 0.0), 60.0)

    def _enter_sketch(self, session: SketchEditSession, title: str) -> None:
        self.sketch_session = session
        self.sketch_state = "editing"
        self._sketch_title = title
        self.sketch_selection.clear()
        self.sketch_tools = SketchToolState(grid_step_mm=self._grid_snap_step(), grid_snap=self.act_grid_snap.isChecked())
        self.sketch_tool_actions[SELECT].setChecked(True)
        center, half = self._sketch_view_extent(session)
        self.viewport.begin_sketch_view(session.plane, center, half)
        self.sketch_overlay.set_plane(session.plane, center, half, self.document.units.display_unit)
        self.sketch_dock.show()
        self.sketch_dock.raise_()
        self._update_sketch_ui()
        self._update_reference_sketches()
        self.viewport.vtk_widget.setFocus(Qt.FocusReason.OtherFocusReason)  # keys go to the sketch at once
        if not self._quick_tips_closed and not self.settings.value("ui/quick_tips_dismissed", False, type=bool):
            self.quick_tips.show_panel()
        self._refresh_sketch_view(f"Sketching on {session.plane.name}. Pick a tool in the panel above the view (hover a button for help).")

    def _exit_sketch_mode(self) -> None:
        if self.sketch_state == "pick_face":
            self.viewport.set_selection_mode(self._saved_pick_mode)
        was_editing = self.sketch_state == "editing"
        self.sketch_state = "idle"
        self.sketch_session = None
        self.sketch_selection.clear()
        self.sketch_tools.clear_pending()
        self.constraint_pick = None
        self.quick_tips.hide()
        self.sketch_overlay.clear()  # geometry, preview, guides, window, glyphs, labels, inference text
        self.sketch_hud.hide()
        self._close_inline_editor()
        if was_editing:
            self.viewport.end_sketch_view()
        self.viewport.render()
        self.sketch_dock.hide()
        self.inspector_dock.raise_()
        self._update_sketch_ui()

    def finish_sketch(self) -> str | None:
        """Finish Sketch: create or update the SketchFeature, rebuild, and record one document undo step.

        Returns the feature id, or None when there was nothing to finish (an empty new sketch is discarded).
        """
        if self.sketch_state != "editing" or self.sketch_session is None:
            return None
        session = self.sketch_session
        fid = session.feature_id
        if fid is not None:
            old = self.document.get_feature(fid)
            if not session.dirty or not isinstance(old, SketchFeature):
                self._exit_sketch_mode()
                self._update_reference_sketches()
                self._status_label.setText(f"{session.name}: no changes.")
                return fid
            new_feat = session.build_feature(fid, old.name)
            new_feat.suppressed = old.suppressed
            new_feat.face_ref = old.face_ref  # a re-edited face sketch stays linked to its face
            idx = self.document.features.index(old)
            self.document.features[idx] = new_feat
            label = f"Edit {old.name}"
        else:
            if not session.sketch.entities:
                self._exit_sketch_mode()
                self._update_reference_sketches()
                self._status_label.setText("Empty sketch discarded.")
                return None
            fid, name = self._next_sketch_id()
            new_feat = session.build_feature(fid, name)
            new_feat.face_ref = self._sketch_face_ref
            self.document.add_feature(new_feat)
            label = f"Add {name}"
        self._exit_sketch_mode()
        self.rebuild_document()
        self._commit_document(label)
        item = self.feature_tree.item_for_feature(fid)
        if item is not None:
            self.feature_tree.tree.setCurrentItem(item)
            self.inspector.set_feature(self.document, new_feat)
        return fid

    def cancel_sketch(self, confirm: bool = True) -> bool:
        """Cancel Sketch (or a pending Sketch on Face pick): the document is left untouched."""
        if self.sketch_state not in ("pick_face", "editing"):
            return False
        if self.sketch_state == "editing" and confirm and self.sketch_session is not None and self.sketch_session.dirty:
            if self.sketch_cancel_confirm is not None:
                ok = self.sketch_cancel_confirm()
            else:
                ok = (
                    QMessageBox.question(self, "Cancel Sketch", "Discard the changes made in this sketch?")
                    == QMessageBox.StandardButton.Yes
                )
            if not ok:
                return False
        self._exit_sketch_mode()
        self._update_reference_sketches()
        self._status_label.setText("Sketch cancelled; the document is unchanged.")
        return True

    def _set_prompt(self, text: str) -> None:
        """The command line under the viewport (and the Sketch panel) show the current step."""
        self.sketch_panel.set_prompt(text)
        self.command_line.set_prompt(text)

    def current_prompt(self) -> str:
        """What the command line says right now (constraint picking, else the active tool's step)."""
        if self.sketch_state == "pick_face":
            return "Sketch on Face: click a planar face of the model (Esc cancels)."
        if self.sketch_state == "feature":
            return self._feature_prompt()
        if self.sketch_state != "editing":
            return "Start a sketch: Sketch > New Sketch on XY / XZ / YZ, or double-click a plane in Feature History."
        if self.constraint_pick is not None:
            return self.constraint_pick.prompt()
        text = self.sketch_tools.prompt()
        n = len(self.sketch_selection)
        if self.sketch_tools.tool == SELECT and n:
            text += f" {n} selected: right-click for what fits."
        return text

    def _refresh_prompt(self) -> None:
        self._set_prompt(self.current_prompt())

    def _update_sketch_ui(self) -> None:
        editing = self.sketch_state == "editing"
        idle = self.sketch_state == "idle"
        for obj in self._sketch_locked:
            obj.setEnabled(idle)
        self.ribbon_dock.setVisible(editing)
        self.sketch_ribbon.setVisible(editing)
        for act in [
            *self.sketch_shortcut_actions.values(), *self.sketch_constraint_actions.values(),
            self.act_toggle_construction, self.act_linear_pattern, self.act_circular_pattern, self.act_look_at,
        ]:
            act.setEnabled(editing)
        if not editing:
            self.sketch_hud.hide()
            self._close_inline_editor()
            self._sketch_press = None
            self._sketch_conflict_ids = ()
            self._sketch_sel_order.clear()
        self.act_finish_sketch.setEnabled(editing)
        self.act_cancel_sketch.setEnabled(self.sketch_state in ("pick_face", "editing"))
        self.act_sketch_escape.setEnabled(not idle)
        self.act_sketch_delete.setEnabled(editing)
        if not editing:
            self.constraint_pick = None
            self.hover_tip.hide()
        self._update_undo_actions()
        self._refresh_prompt()

    def _update_reference_sketches(self) -> None:
        """Draw finished sketches that no Extrude / Revolve consumes yet (so a new sketch stays visible)."""
        consumed = {f.sketch_id for f in self.document.features if isinstance(f, (ExtrudeFeature, RevolveFeature))}
        editing_id = self.sketch_session.feature_id if self.sketch_session is not None else None
        polys: list[np.ndarray] = []
        for f in self.document.features:
            if not isinstance(f, SketchFeature) or f.suppressed or f.id in consumed or f.id == editing_id:
                continue
            if f.id in self.hidden_sketches:
                continue
            for eid, ent in f.sketch.entities.items():
                if ent.construction:
                    continue
                polys.append(f.plane.to_world(np.asarray(entity_polyline(f.sketch, eid))))
        self.viewport.set_reference_sketches(polys)

    # ------------------------------------------------------------------
    # Sketch mode: tools and input
    # ------------------------------------------------------------------

    def _grid_snap_step(self) -> float:
        return 1.0 if self.document.units.display_unit == Unit.MM else MM_PER_INCH / 16.0

    def _on_grid_snap_toggled(self, on: bool) -> None:
        self.sketch_tools.grid_snap = bool(on)

    def set_sketch_tool(self, tool: str) -> None:
        if self.sketch_state != "editing":
            return
        self.constraint_pick = None
        self.sketch_tools.set_tool(tool)
        act = self.sketch_tool_actions.get(self.sketch_tools.tool)
        if act is not None and not act.isChecked():
            act.setChecked(True)
        self._refresh_prompt()
        if self.sketch_session is not None:
            self.sketch_overlay.set_preview(self.sketch_session, None)
        self.viewport.render()

    def sketch_escape(self) -> None:
        if self.sketch_state == "feature":
            self.feature_escape()
            return
        if self.sketch_state == "pick_face":
            self._exit_sketch_mode()
            self._status_label.setText("Sketch on Face cancelled.")
            return
        if self.sketch_state != "editing":
            return
        if self.inline_editor.is_open:
            self._cancel_inline_editor()
            return
        if self._sketch_press is not None:
            self._cancel_sketch_press()
            return
        if self.constraint_pick is not None:
            name = self.constraint_pick.title
            self.constraint_pick = None
            self.sketch_selection.clear()
            self._sketch_sel_order.clear()
            self._refresh_sketch_view(f"{name} cancelled.")
            self._refresh_prompt()
            return
        what = self.sketch_tools.escape()
        if what == "select":
            self.sketch_tool_actions[SELECT].setChecked(True)
        elif what == "" and self.sketch_selection:
            self.sketch_selection.clear()
        self._refresh_prompt()
        self._refresh_sketch_view()

    def _tolerance_mm(self, x: float, y: float) -> float:
        assert self.sketch_session is not None
        return SKETCH_PICK_TOLERANCE_PX * mm_per_pixel_on_plane(self.viewport.camera_state(), self.sketch_session.plane, x, y)

    def display_point_for_uv(self, u: float, v: float) -> tuple[float, float]:
        """Display pixel (VTK convention) where sketch point (u, v) appears; the inverse of click picking."""
        assert self.sketch_session is not None
        return world_to_display(self.viewport.camera_state(), self.sketch_session.plane.to_world((u, v)))

    def sketch_click_display(self, x: float, y: float, shift: bool = False, ctrl: bool = False) -> None:
        """A left click in the viewport (display pixels) while sketching: ray -> plane -> active tool."""
        if self.sketch_state != "editing" or self.sketch_session is None:
            return
        uv = pick_on_plane(self.viewport.camera_state(), self.sketch_session.plane, x, y)
        if uv is None:
            self._status_label.setText("The view is edge-on to the sketch plane; rotate back to pick on it.")
            return
        if self.inline_editor.is_open:
            self._close_inline_editor()
        tol = self._tolerance_mm(x, y)
        if self.constraint_pick is not None:
            self._constraint_pick_click(uv, tol)
            return
        if self.sketch_tools.tool == SELECT:
            # constraint glyphs are clicked before the geometry under them
            cid = glyph_at(self.sketch_overlay.glyphs, uv, 0.6 * tol)
            if cid is not None:
                self._apply_sketch_action(SelectAction(cid, additive=ctrl))
                return
        action = self.sketch_tools.click(self.sketch_session, uv, tol_mm=tol, shift=shift, ctrl=ctrl)
        if action is not None:
            self._apply_sketch_action(action)
        else:
            self.sketch_hover_display(x, y, shift, ctrl)
        self._refresh_prompt()

    def sketch_hover_display(self, x: float, y: float, shift: bool = False, ctrl: bool | None = None) -> None:
        if self.sketch_state != "editing" or self.sketch_session is None:
            return
        uv = pick_on_plane(self.viewport.camera_state(), self.sketch_session.plane, x, y)
        if uv is None:
            return
        if ctrl is None:  # the hover signal carries no Ctrl state: read the keyboard
            ctrl = bool(QGuiApplication.queryKeyboardModifiers() & Qt.KeyboardModifier.ControlModifier)
        tol = self._tolerance_mm(x, y)
        preview = self.sketch_tools.hover(self.sketch_session, uv, tol_mm=tol, shift=shift, ctrl=ctrl)
        self.sketch_overlay.set_preview(self.sketch_session, preview, marker_half_mm=tol * 0.4)
        self._show_hud(preview.hud)
        self._update_hover_tip(uv, tol, x, y)
        self.viewport.render()

    def _update_hover_tip(self, uv: tuple[float, float], tol: float, x: float, y: float) -> None:
        """Highlight the constraint glyph under the cursor and name it / the geometry in a small tip."""
        assert self.sketch_session is not None
        tool = self.sketch_tools.tool
        text = ""
        glyph = None
        if self.constraint_pick is not None or tool in (SELECT, DIMENSION) or tool in MODIFY_TOOLS:
            sk = self.sketch_session.sketch
            if tool == SELECT or self.constraint_pick is not None:
                glyph = glyph_at(self.sketch_overlay.glyphs, uv, 0.6 * tol)
            if glyph is not None:
                c = next((k for k in sk.constraints if k.id == glyph), None)
                text = describe_constraint(sk, c) if c is not None else ""
            else:
                target = SketchToolState.select_target(self.sketch_session, uv, tol)
                if target is not None:
                    text = describe_ref(sk, target, self.sketch_overlay.constrained_ids)
        self.sketch_overlay.set_hover_glyph(glyph)
        self.hover_tip_text = text
        h = self.viewport.vtk_widget.height()
        self.hover_tip.show_at(text, QPoint(int(round(x)), int(round(h - 1 - y))))

    # -- HUD and keys -----------------------------------------------------------------

    def _qt_point_for_uv(self, uv: tuple[float, float]) -> QPoint:
        """Qt widget pixel (origin top-left) of sketch point ``uv`` inside the viewport."""
        x, y = self.display_point_for_uv(*uv)
        h = self.viewport.vtk_widget.height()
        return QPoint(int(round(x)), int(round(h - 1 - y)))

    def _show_hud(self, view) -> None:
        if view is None or self.sketch_session is None:
            self.sketch_hud.hide()
            return
        self.sketch_hud.show_view(view, self._qt_point_for_uv(view.anchor_uv))

    def _refresh_hud(self) -> None:
        """Re-run the preview / HUD at the last cursor position (after typing or a tool change)."""
        t = self.sketch_tools
        if self.sketch_session is None or t.last_raw is None:
            self.sketch_hud.hide()
            return
        preview = t.hover(self.sketch_session, t.last_raw, tol_mm=t.last_tol_mm, shift=t.last_shift)
        self.sketch_overlay.set_preview(self.sketch_session, preview, marker_half_mm=t.last_tol_mm * 0.4)
        self._show_hud(preview.hud)
        self._refresh_prompt()
        self.viewport.render()

    def _sketch_letter(self, text: str) -> str | None:
        """The single-key sketch command for typed ``text`` (L, R, C, ... X, N), if any."""
        k = (text or "").strip().upper()
        return k if len(k) == 1 and (k in SKETCH_TOOL_KEYS or k in SKETCH_COMMAND_KEYS) else None

    def sketch_key_wanted(self, key: int, text: str = "", modifiers=Qt.KeyboardModifier.NoModifier) -> bool:
        """Would ``handle_sketch_key`` use this key? (Answers Qt's ShortcutOverride, without side effects.)"""
        if self.sketch_state != "editing" or self.sketch_session is None or self.inline_editor.is_open:
            return False
        if modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier):
            return False
        t = self.sketch_tools
        live = bool(t.pending) or t.tool in ("fillet", "chamfer", "offset")
        if self.constraint_pick is not None and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return True
        if self._sketch_letter(text):
            return True
        if t.tool == "polygon" and text in ("+", "=", "-"):
            return True
        if key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab, Qt.Key.Key_Backspace, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return live
        return live and bool(text) and all(ch in _HUD_CHARS for ch in text)

    def handle_sketch_key(self, key: int, text: str = "", modifiers=Qt.KeyboardModifier.NoModifier) -> bool:
        """Sketch keys, wherever the focus is (except text fields): single-key commands (L, R, C, A, P, T, O,
        D, X, N), typed values while drawing (digits / . - / space go to the HUD, Tab / Shift+Tab switch
        fields, Backspace edits, Enter places the point or finishes a spline / ends a polyline) and +/- for
        a polygon's side count. True = consumed."""
        if self.sketch_state != "editing" or self.sketch_session is None or self.inline_editor.is_open:
            return False
        if modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier):
            return False
        t = self.sketch_tools
        if self.constraint_pick is not None and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self.constraint_pick.complete:
                self._finish_constraint_pick()
            else:
                self._status_label.setText(self.constraint_pick.prompt())
            return True
        letter = self._sketch_letter(text)
        if letter is not None:
            self._on_sketch_shortcut(letter)
            return True
        if t.tool == "polygon" and text in ("+", "=", "-"):
            t.adjust_polygon_sides(-1 if text == "-" else 1)
            self._refresh_hud()
            return True
        if key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            backwards = key == Qt.Key.Key_Backtab or bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
            if t.hud_tab(backwards=backwards):
                self._refresh_hud()
                return True
            return False
        if key == Qt.Key.Key_Backspace:
            if t.hud_backspace():
                self._refresh_hud()
                return True
            return False
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not t.pending and t.tool not in ("fillet", "chamfer", "offset"):
                return False
            action = t.hud_enter(self.sketch_session)
            if action is not None:
                self._apply_sketch_action(action)
            self._refresh_hud()
            return True
        if text and all(ch in _HUD_CHARS for ch in text) and t.hud_type(text):
            self._refresh_hud()
            return True
        return False

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 (Qt API)
        """Window-wide sketch keys (installed on the QApplication): any widget of this window that has focus
        passes them to the sketch, except text fields (line edits, spin boxes, a table cell being edited)."""
        et = event.type()
        if (
            et == QEvent.Type.KeyPress
            and self.sketch_state == "feature"
            and isinstance(event, QKeyEvent)
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and isinstance(obj, QWidget)
            and obj.window() is self
            and self._enter_means_ok(QApplication.focusWidget())
        ):
            # Feature panel: Enter = OK in the panel or the view (the typed value is read first)
            self.commit_solid_feature()
            return True
        if (
            et in (QEvent.Type.KeyPress, QEvent.Type.ShortcutOverride)
            and self.sketch_state == "editing"
            and isinstance(event, QKeyEvent)
            and isinstance(obj, QWidget)
            and obj.window() is self
            and not is_text_input(QApplication.focusWidget())
        ):
            if et == QEvent.Type.ShortcutOverride:
                # claim the key so no QAction shortcut fires; the KeyPress that follows is handled below
                if self.sketch_key_wanted(event.key(), event.text(), event.modifiers()):
                    event.accept()
                    return True
                return False
            if self.handle_sketch_key(event.key(), event.text(), event.modifiers()):
                return True
        return super().eventFilter(obj, event)

    def _on_sketch_wheel(self, step: int) -> bool:
        """Mouse wheel while sketching: a polygon in progress changes its side count instead of zooming."""
        t = self.sketch_tools
        if self.sketch_state == "editing" and t.tool == "polygon" and t.pending:
            t.adjust_polygon_sides(step)
            self._refresh_hud()
            return True
        return False

    def look_at_sketch(self) -> bool:
        """Look At (N): view straight down the sketch plane normal (keeps zoom and centre)."""
        if self.sketch_state != "editing":
            return False
        ok = self.viewport.look_at_plane()
        if ok and self.sketch_session is not None:
            self._redraw_sketch_geometry()
            self.viewport.render()
        return ok

    def _on_sketch_shortcut(self, key: str) -> None:
        """Single-key shortcuts: tools; A toggles a polyline's tangent-arc mode; X toggles construction."""
        if self.sketch_state != "editing":
            return
        if key == "X":
            self.toggle_sketch_construction()
            return
        if key == "N":
            self.look_at_sketch()
            return
        if key == "A" and self.sketch_tools.tool == "polyline" and self.sketch_tools.pending:
            on = self.sketch_tools.toggle_arc()
            self._status_label.setText("Polyline: tangent arc" if on else "Polyline: line")
            self._refresh_hud()
            return
        self.set_sketch_tool(SKETCH_TOOL_KEYS[key])

    def show_shortcuts(self) -> ShortcutsDialog:
        """Help > Keyboard Shortcuts (non-modal)."""
        if self.shortcuts_dialog is None:
            self.shortcuts_dialog = ShortcutsDialog(self)
        self.shortcuts_dialog.show()
        self.shortcuts_dialog.raise_()
        return self.shortcuts_dialog

    # -- Select: drag-solve and window selection ------------------------------------------

    def sketch_press_display(self, x: float, y: float, shift: bool = False, ctrl: bool = False) -> None:
        """Left press while sketching. In Select it may become a drag-solve (on geometry) or a window."""
        if self.sketch_state != "editing" or self.sketch_session is None or self.sketch_tools.tool != SELECT:
            return
        if self.constraint_pick is not None:  # picking references: a press is just the start of a click
            return
        uv = pick_on_plane(self.viewport.camera_state(), self.sketch_session.plane, x, y)
        if uv is None:
            return
        grab = self.sketch_session.grab_at(uv, self._tolerance_mm(x, y))
        self._sketch_press = {"xy": (x, y), "uv": uv, "grab": grab, "mode": None, "ctrl": ctrl}

    def sketch_drag_display(self, x: float, y: float, shift: bool = False, ctrl: bool = False) -> None:
        """Left-drag move: drag-solve the grabbed geometry, or grow the selection window."""
        if self.sketch_state != "editing" or self.sketch_session is None:
            return
        press = self._sketch_press
        if press is None:
            self.sketch_hover_display(x, y, shift, ctrl)
            return
        uv = pick_on_plane(self.viewport.camera_state(), self.sketch_session.plane, x, y)
        if uv is None:
            return
        if press["mode"] is None:
            if press["grab"] is not None and self.sketch_session.begin_drag(press["grab"], press["uv"]):
                press["mode"] = "drag"
            else:
                press["mode"] = "window"
        if press["mode"] == "drag":
            self._drag_pending_uv = uv
            if not self._drag_timer.isActive():
                self._drag_timer.start()
            return
        corners = self._window_corners(press["xy"], (x, y))
        self.sketch_overlay.set_window(corners, crossing=x < press["xy"][0])
        self.viewport.render()

    def _window_corners(self, a: tuple[float, float], b: tuple[float, float]) -> list[tuple[float, float]] | None:
        """The screen rectangle a-b as a sketch-plane quad (sketch mm)."""
        assert self.sketch_session is not None
        cam = self.viewport.camera_state()
        out = []
        for px, py in ((a[0], a[1]), (b[0], a[1]), (b[0], b[1]), (a[0], b[1])):
            uv = pick_on_plane(cam, self.sketch_session.plane, px, py)
            if uv is None:
                return None
            out.append(uv)
        return out

    def _flush_sketch_drag(self) -> None:
        """Solve the latest drag position (coalesced: at most one solve per event-loop pass)."""
        self._drag_timer.stop()
        uv, self._drag_pending_uv = self._drag_pending_uv, None
        if uv is None or self.sketch_session is None or not self.sketch_session.dragging:
            return
        frame = self.sketch_session.drag_to(uv)
        if frame is not None and frame.moved:
            self._redraw_sketch_geometry()
            self.viewport.render()

    def sketch_release_display(self, x: float, y: float, shift: bool = False, ctrl: bool = False) -> None:
        """Left release after a drag: finish the drag-solve / window selection (other tools: a click)."""
        if self.sketch_state != "editing" or self.sketch_session is None:
            return
        press, self._sketch_press = self._sketch_press, None
        if press is None or self.sketch_tools.tool != SELECT:
            self.sketch_click_display(x, y, shift, ctrl)
            return
        if press["mode"] == "drag":
            uv = pick_on_plane(self.viewport.camera_state(), self.sketch_session.plane, x, y)
            if uv is not None:
                self._drag_pending_uv = uv
            self._flush_sketch_drag()
            outcome = self.sketch_session.end_drag()
            if outcome is not None:
                self._after_sketch_edit(outcome)
            return
        if press["mode"] == "window":
            corners = self._window_corners(press["xy"], (x, y))
            self.sketch_overlay.set_window(None)
            if corners is not None:
                crossing = x < press["xy"][0]
                ids = entities_in_polygon(self.sketch_session.sketch, corners, crossing=crossing)
                if not (ctrl or press["ctrl"]):
                    self.sketch_selection.clear()
                    self._sketch_sel_order.clear()
                for eid in ids:
                    if eid not in self.sketch_selection:
                        self.sketch_selection.add(eid)
                        self._sketch_sel_order.append(eid)
                n = len(ids)
                kind = "crossing" if crossing else "inside"
                self._refresh_sketch_view(f"Window select ({kind}): {n} entit{'y' if n == 1 else 'ies'}")
            return
        self.sketch_click_display(x, y, shift, ctrl)

    def _cancel_sketch_press(self) -> None:
        """Esc during a drag / window: put the geometry back, drop the window."""
        press, self._sketch_press = self._sketch_press, None
        self._drag_pending_uv = None
        self._drag_timer.stop()
        dragging = press is not None and press["mode"] == "drag"
        if dragging and self.sketch_session is not None:
            self.sketch_session.cancel_drag()
        self.sketch_overlay.set_window(None)
        self._refresh_sketch_view("Drag cancelled." if dragging else "")

    # -- inline dimension editing ---------------------------------------------------------

    def sketch_double_click_display(self, x: float, y: float) -> None:
        """Double-click a dimension label: edit its value in place."""
        if self.sketch_state != "editing" or self.sketch_session is None:
            return
        self._sketch_press = None
        uv = pick_on_plane(self.viewport.camera_state(), self.sketch_session.plane, x, y)
        if uv is None:
            return
        cid = dimension_at(self.sketch_session, uv, 2.5 * self._tolerance_mm(x, y))
        if cid is not None:
            self.edit_dimension_inline(cid)

    def edit_dimension_inline(self, constraint_id: str) -> bool:
        """Open the in-place editor on an existing dimension (lengths in display units, angles in degrees)."""
        assert self.sketch_session is not None
        c = next((k for k in self.sketch_session.sketch.constraints if k.id == constraint_id), None)
        val = dimension_value(c) if c is not None else None
        if c is None or val is None:
            return False
        angle = val[1] == "angle"
        text = f"{val[0]:.6g}" if angle else f"{self.document.units.to_display(val[0]):.6g}"
        pos = self._qt_point_for_uv(self.sketch_session.dimension_anchor(c))
        unit = "degrees" if angle else self.document.units.display_unit.value
        self.inline_editor.open_at(pos, text, ("set", constraint_id, angle), f"{getattr(c, 'name', '') or c.id} ({unit})")
        return True

    def _open_new_dimension_editor(self, request: DimensionRequest, current: float) -> None:
        """Dimension tool: type the new dimension's value in place (Enter adds it, Esc cancels)."""
        assert self.sketch_session is not None
        angle = request.kind == "angle"
        text = f"{current:.6g}" if angle else f"{self.document.units.to_display(current):.6g}"
        sk = self.sketch_session.sketch
        pts: list[tuple[float, float]] = []
        for ref in request.refs:
            if ref in sk.points:
                pts.append((sk.points[ref].x, sk.points[ref].y))
            elif ref in sk.entities:
                pts.extend((sk.points[q].x, sk.points[q].y) for q in sk.entity_point_ids(ref))
        anchor = (sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts)) if pts else (0.0, 0.0)
        unit = "degrees" if angle else self.document.units.display_unit.value
        self.inline_editor.open_at(self._qt_point_for_uv(anchor), text, ("add", request), f"New dimension ({unit})")
        self._status_label.setText("Type the dimension value: Enter applies it, Esc cancels.")

    def _parse_inline(self, text: str, angle: bool) -> float | None:
        try:
            if angle:
                return float(text.strip().rstrip("°").strip())
            return Length.parse(text, default_unit=self.document.units.display_unit).mm
        except Exception:
            return None

    def _on_inline_accepted(self, text: str) -> None:
        ctx = self.inline_editor.context
        self._close_inline_editor()
        if self.sketch_session is None or not isinstance(ctx, tuple):
            return
        if ctx[0] == "set":
            _, cid, angle = ctx
            value = self._parse_inline(text, angle)
            if value is None:
                self._status_label.setText(f"'{text}' is not {'an angle' if angle else 'a length'}.")
                return
            self.set_sketch_dimension_value(cid, value)
        elif ctx[0] == "add":
            self.sketch_tools.end_dimension_pick()  # the value is committed: the next pick starts afresh
            request = ctx[1]
            value = self._parse_inline(text, request.kind == "angle")
            if value is None:
                self._status_label.setText(f"'{text}' is not a value.")
                return
            self._after_dimension_add(self.sketch_session.add_dimension(request, value))

    def _cancel_inline_editor(self) -> None:
        """Esc in the in-place editor: nothing is added, and the Dimension tool's next pick starts afresh."""
        self._close_inline_editor()
        self.sketch_tools.end_dimension_pick()
        self._refresh_prompt()

    def _close_inline_editor(self) -> None:
        if self.inline_editor.is_open:
            self.inline_editor.close_editor()
            self.viewport.vtk_widget.setFocus(Qt.FocusReason.OtherFocusReason)

    # -- constraints, construction, patterns -----------------------------------------------

    def ordered_sketch_selection(self) -> list[str]:
        """The selection in click order (constraints like Symmetric take the axis last)."""
        sel = self.sketch_selection
        out = [i for i in self._sketch_sel_order if i in sel]
        return out + sorted(i for i in sel if i not in out)

    def apply_sketch_constraint(self, kind: str) -> EditOutcome | None:
        """Constrain button / menu. Works both ways: with a fitting selection it is applied at once;
        otherwise the command starts picking (keeping the preselected references that fit) and the
        command line says what to pick next. Returns the outcome when something was applied."""
        if self.sketch_state != "editing" or self.sketch_session is None:
            return None
        sk = self.sketch_session.sketch
        refs = [i for i in self.ordered_sketch_selection() if i in sk.entities or i in sk.points]
        if refs and match_constraint(kind, [classify_ref(sk, r) for r in refs]) == "complete":
            return self._apply_constraint_refs(kind, refs)
        self._start_constraint_pick(kind, refs)
        return None

    def _apply_constraint_refs(self, kind: str, refs: list[str]) -> EditOutcome:
        assert self.sketch_session is not None
        outcome = self.sketch_session.add_constraint(kind, refs)
        if outcome.ok:
            self.sketch_selection.clear()
            self._sketch_sel_order.clear()
        self._after_sketch_edit(outcome)
        return outcome

    def _start_constraint_pick(self, kind: str, preselected: list[str]) -> None:
        assert self.sketch_session is not None
        self.sketch_tools.set_tool(SELECT)
        self.sketch_tool_actions[SELECT].setChecked(True)
        self.constraint_pick = ConstraintPick.start(self.sketch_session.sketch, kind, preselected)
        self._sync_pick_selection()
        self._refresh_sketch_view(self.constraint_pick.prompt())
        self._refresh_prompt()

    def _sync_pick_selection(self) -> None:
        pick = self.constraint_pick
        if pick is not None:
            self.sketch_selection = set(pick.refs)
            self._sketch_sel_order = list(pick.refs)

    def _constraint_pick_click(self, uv: tuple[float, float], tol: float) -> None:
        pick = self.constraint_pick
        assert pick is not None and self.sketch_session is not None
        target = SketchToolState.select_target(self.sketch_session, uv, tol)
        pick.try_add(self.sketch_session.sketch, target)
        self._sync_pick_selection()
        if pick.ready:
            self._finish_constraint_pick()
            return
        self._refresh_sketch_view(pick.message or pick.prompt())
        self._refresh_prompt()

    def _finish_constraint_pick(self) -> EditOutcome | None:
        """Apply the picked references; the command stays active for the next set (Esc ends it)."""
        pick = self.constraint_pick
        if pick is None or not pick.complete:
            return None
        outcome = self._apply_constraint_refs(pick.kind, list(pick.refs))
        self.constraint_pick = ConstraintPick(pick.kind)
        self._refresh_prompt()
        return outcome

    def sketch_context_display(self, x: float, y: float) -> None:
        """Right click (no drag) in the sketch: select what is under the cursor, then show what fits."""
        menu = self.build_sketch_context_menu(x, y)
        if menu is None:
            return
        h = self.viewport.vtk_widget.height()
        menu.exec(self.viewport.vtk_widget.mapToGlobal(QPoint(int(round(x)), int(round(h - 1 - y)))))

    def build_sketch_context_menu(self, x: float | None = None, y: float | None = None) -> QMenu | None:
        """The sketch right-click menu (only the constraints / dimensions valid for the selection)."""
        if self.sketch_state != "editing" or self.sketch_session is None:
            return None
        session = self.sketch_session
        if x is not None and y is not None and self.constraint_pick is None:
            uv = pick_on_plane(self.viewport.camera_state(), session.plane, x, y)
            if uv is not None:
                target = SketchToolState.select_target(session, uv, self._tolerance_mm(x, y))
                if target is not None and target not in self.sketch_selection:
                    self.sketch_selection = {target}
                    self._sketch_sel_order = [target]
                    self._refresh_sketch_view()
        sk = session.sketch
        refs = [i for i in self.ordered_sketch_selection() if i in sk.entities or i in sk.points]
        menu = QMenu(self)
        head = menu.addAction(f"{len(refs)} selected" if refs else "Nothing selected: right-click on geometry")
        head.setEnabled(False)
        kinds = valid_constraints(sk, refs)
        dims = valid_dimensions(sk, refs)
        if kinds:
            menu.addSeparator()
            for kind in kinds:
                act = menu.addAction(command_icon(kind), SKETCH_COMMANDS[kind].name)
                act.setToolTip(rich_tooltip(kind))
                act.triggered.connect(lambda _=False, k=kind, r=list(refs): self._apply_constraint_refs(k, r))
        if dims:
            menu.addSeparator()
            for req in dims:
                act = menu.addAction(command_icon("dimension"), f"{DIMENSION_TITLES[req.kind]} Dimension")
                act.triggered.connect(lambda _=False, rq=req: self.add_sketch_dimension(rq))
        ents = [r for r in refs if r in sk.entities]
        if ents or refs:
            menu.addSeparator()
        if ents:
            menu.addAction(self.act_toggle_construction)
        if refs:
            menu.addAction(command_icon("delete"), "Delete", self.delete_sketch_selection)
        menu.addSeparator()
        menu.addAction(self.act_look_at)
        menu.addAction(self.sketch_tool_actions[SELECT])
        menu.addSeparator()
        menu.addAction(self.act_finish_sketch)
        menu.addAction(self.act_cancel_sketch)
        self.last_context_menu = menu
        return menu

    def show_quick_tips(self) -> None:
        """Help > Quick Tips (also shown on the first sketch until dismissed for good)."""
        self.quick_tips.show_panel()

    def _on_quick_tips_dismissed(self, dont_show_again: bool) -> None:
        self._quick_tips_closed = True
        if dont_show_again:
            self.settings.setValue("ui/quick_tips_dismissed", True)
            self.settings.sync()

    def toggle_sketch_construction(self) -> EditOutcome | None:
        if self.sketch_state != "editing" or self.sketch_session is None:
            return None
        ids = [i for i in self.ordered_sketch_selection() if i in self.sketch_session.sketch.entities]
        if not ids:
            self._status_label.setText("Construction: select geometry first.")
            return None
        outcome = self.sketch_session.toggle_construction(ids)
        self._after_sketch_edit(outcome)
        return outcome

    def sketch_pattern(self, kind: str) -> EditOutcome | None:
        """Linear / circular pattern of the selection (plain copies with Equal constraints)."""
        if self.sketch_state != "editing" or self.sketch_session is None:
            return None
        ids = [i for i in self.ordered_sketch_selection() if i in self.sketch_session.sketch.entities]
        if not ids:
            self._status_label.setText("Pattern: select geometry first.")
            return None
        params = self.sketch_pattern_provider(kind) if self.sketch_pattern_provider else self._ask_pattern(kind)
        if params is None:
            return None
        if kind == "linear":
            outcome = self.sketch_session.linear_pattern(ids, (params["dx_mm"], params["dy_mm"]), params["count"])
        else:
            outcome = self.sketch_session.circular_pattern(
                ids, params.get("center", (0.0, 0.0)), params["count"], params.get("angle_deg", 360.0)
            )
        self._after_sketch_edit(outcome)
        return outcome

    def _ask_pattern(self, kind: str) -> dict | None:
        units = self.document.units
        unit = units.display_unit.value
        count, ok = QInputDialog.getInt(self, "Pattern", "Number of instances (incl. the original):", 3, 2, 500)
        if not ok:
            return None
        if kind == "linear":
            dx, ok = QInputDialog.getDouble(self, "Linear Pattern", f"Spacing X ({unit}):", units.to_display(10.0), -1e6, 1e6, 4)
            if not ok:
                return None
            dy, ok = QInputDialog.getDouble(self, "Linear Pattern", f"Spacing Y ({unit}):", 0.0, -1e6, 1e6, 4)
            if not ok:
                return None
            return {"count": count, "dx_mm": units.from_display(dx).mm, "dy_mm": units.from_display(dy).mm}
        angle, ok = QInputDialog.getDouble(self, "Circular Pattern", "Total angle (degrees, 360 = full turn):", 360.0, -360.0, 360.0, 3)
        if not ok:
            return None
        return {"count": count, "angle_deg": angle, "center": (0.0, 0.0)}

    def _apply_sketch_action(self, action: object) -> None:
        assert self.sketch_session is not None
        session = self.sketch_session
        if isinstance(action, SelectAction):
            if action.entity_id is None:
                if not action.additive:
                    self.sketch_selection.clear()
            elif action.additive:
                self.sketch_selection ^= {action.entity_id}
            else:
                self.sketch_selection = {action.entity_id}
            self._sketch_sel_order = [i for i in self._sketch_sel_order if i in self.sketch_selection]
            if action.entity_id in self.sketch_selection and action.entity_id not in self._sketch_sel_order:
                self._sketch_sel_order.append(action.entity_id)
            self._refresh_sketch_view()
            return
        if isinstance(action, DrawAction):
            outcome = session.add_shape(action.kind, list(action.clicks), dict(action.typed))
            self.sketch_tools.on_applied(session, action, outcome)  # a polyline continues from its end
            self._after_sketch_edit(outcome)
            return
        if isinstance(action, DimensionAction):
            self.add_sketch_dimension(action.request)
            return
        if isinstance(action, ModifyAction):
            self._after_sketch_edit(self._apply_modify(action))

    def _apply_modify(self, action: ModifyAction) -> EditOutcome:
        """Run a modify tool's pick on the session (selection-based for offset / mirror)."""
        assert self.sketch_session is not None
        session = self.sketch_session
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
            # the selection when the pick is on it, else the clicked entity's chain
            ids = sorted(self.sketch_selection) if action.target in self.sketch_selection else session.chain_of(action.target)
            return session.offset(ids, value, action.pos)
        # mirror: the clicked line is the axis
        targets = [e for e in sorted(self.sketch_selection) if e != action.target]
        if not targets:
            return EditOutcome(False, "Mirror: select the geometry to mirror first, then click the axis line.")
        return session.mirror(targets, action.target)

    def add_sketch_dimension(self, request: DimensionRequest) -> EditOutcome | None:
        """Dimension tool result: ask for the value (display units), then add it with solve/rollback."""
        assert self.sketch_session is not None
        current = self.sketch_session.current_measure_mm(request)
        if self.sketch_value_provider is None:
            self._open_new_dimension_editor(request, current)
            return None
        value = self._request_dimension_value(request, current)
        self.sketch_tools.end_dimension_pick()  # the value was answered: the next pick starts afresh
        if value is None:
            self._status_label.setText("Dimension cancelled.")
            self._refresh_prompt()
            return None
        outcome = self.sketch_session.add_dimension(request, value)
        self._after_dimension_add(outcome)
        return outcome

    def _after_dimension_add(self, outcome: EditOutcome) -> None:
        """A new dimension that conflicts (or is redundant) is refused cleanly: the session already restored
        the exact pre-edit sketch, and nothing is drawn red -- the reason goes to the status bar / panel."""
        if outcome.ok:
            self._after_sketch_edit(outcome)
            return
        refused = EditOutcome(
            False,
            f"Dimension not added (the sketch is unchanged): {outcome.message}",
            solve=outcome.solve,
            conflict_ids=(),
        )
        self._after_sketch_edit(refused)
        self.sketch_panel.set_status_error(False)  # a clean refusal, not a broken sketch: no red text

    def _request_dimension_value(self, request: DimensionRequest, current_mm: float) -> float | None:
        if self.sketch_value_provider is not None:
            return self.sketch_value_provider(request, current_mm)
        units = self.document.units
        kind = {
            "line_length": "Length", "diameter": "Diameter", "radius": "Radius", "distance": "Distance",
            "point_line_distance": "Distance", "angle": "Angle",
        }[request.kind]
        val, ok = QInputDialog.getDouble(
            self,
            "Dimension",
            f"{kind} ({units.display_unit.value}):",
            units.to_display(current_mm),
            units.to_display(1e-3),
            units.to_display(1e6),
            4,
        )
        return units.from_display(val).mm if ok else None

    def set_sketch_dimension_value(self, constraint_id: str, value_mm: float) -> EditOutcome | None:
        if self.sketch_state != "editing" or self.sketch_session is None:
            return None
        outcome = self.sketch_session.set_dimension_value(constraint_id, value_mm)
        self._after_sketch_edit(outcome)
        return outcome

    def _on_delete_dimension(self, constraint_id: str) -> None:
        if self.sketch_session is not None:
            self._after_sketch_edit(self.sketch_session.delete(constraint_ids=[constraint_id]))

    def delete_sketch_selection(self) -> EditOutcome | None:
        if self.sketch_state != "editing" or self.sketch_session is None or not self.sketch_selection:
            return None
        sk = self.sketch_session.sketch
        con_ids = {c.id for c in sk.constraints} & self.sketch_selection
        ent_ids = sorted(i for i in self.sketch_selection if i in sk.entities)
        if not ent_ids and not con_ids:
            return None
        outcome = self.sketch_session.delete(entity_ids=ent_ids, constraint_ids=sorted(con_ids))
        self.sketch_selection.clear()
        self._after_sketch_edit(outcome)
        return outcome

    def _after_sketch_edit(self, outcome: EditOutcome) -> None:
        msg = outcome.message
        if outcome.dropped_constraint_ids:
            msg += f" (skipped {len(outcome.dropped_constraint_ids)} redundant H/V constraint(s))"
        self.last_sketch_outcome = outcome
        # A rolled-back edit highlights the constraints it was blamed on (red) until the next edit
        self._sketch_conflict_ids = tuple(outcome.conflict_ids) if not outcome.ok else ()
        self._refresh_sketch_view(msg)
        # Rolled-back edits are reported in the sketch panel (red) and the status bar, not a modal box
        self.sketch_panel.set_status_error(not outcome.ok)

    def _glyph_size_mm(self) -> float:
        assert self.sketch_session is not None
        w = max(self.viewport.vtk_widget.width(), 1)
        h = max(self.viewport.vtk_widget.height(), 1)
        return SKETCH_GLYPH_PX * mm_per_pixel_on_plane(self.viewport.camera_state(), self.sketch_session.plane, w / 2, h / 2)

    def _redraw_sketch_geometry(self) -> None:
        assert self.sketch_session is not None
        self.sketch_overlay.update(
            self.sketch_session,
            self.document.units,
            selected=self.sketch_selection,
            conflict_ids=self._sketch_conflict_ids,
            glyph_size_mm=self._glyph_size_mm(),
        )

    def _refresh_sketch_view(self, status: str = "") -> None:
        """Redraw the sketch overlay and the sketch panel (DOF readout, dimensions) after any change."""
        if self.sketch_session is None:
            return
        session = self.sketch_session
        valid = set(session.sketch.entities) | set(session.sketch.points) | {c.id for c in session.sketch.constraints}
        self.sketch_selection &= valid
        self._redraw_sketch_geometry()
        self.sketch_panel.refresh(session, self.document.units, title=self._sketch_title, status=status)
        self._refresh_prompt()
        dof = session.dof_analysis().dof
        if status:
            self._status_label.setText(f"{status} | DOF remaining: {dof}")
        self._update_undo_actions()
        self.viewport.render()

    # ------------------------------------------------------------------
    # Solid features (Phase 3B): Extrude / Revolve panel, preview, depth arrow
    # ------------------------------------------------------------------

    @property
    def in_feature_mode(self) -> bool:
        return self.sketch_state == "feature"

    def target_sketch_id(self) -> str | None:
        """The sketch Extrude / Revolve act on: the one selected in Feature History, else the most recent sketch
        no Extrude / Revolve uses yet, else the most recent sketch."""
        sel = self.feature_tree.selected_feature_id()
        feat = self.document.get_feature(sel) if sel else None
        if isinstance(feat, SketchFeature) and not feat.suppressed:
            return feat.id
        sketches = [f for f in self.document.features if isinstance(f, SketchFeature) and not f.suppressed]
        used = {f.sketch_id for f in self.document.features if isinstance(f, (ExtrudeFeature, RevolveFeature))}
        unused = [f for f in sketches if f.id not in used]
        if unused:
            return unused[-1].id
        return sketches[-1].id if sketches else None

    def start_solid_feature(self, kind: str, sketch_id: str | None = None) -> bool:
        """Solid > Extrude... / Revolve...: open the feature panel on a new feature (``kind`` "extrude" / "revolve")."""
        if self.sketch_state != "idle":
            return False
        sid = sketch_id or self.target_sketch_id()
        if sid is None:
            self._status_label.setText("Select a sketch in Feature History first")
            return False
        try:
            session = SolidFeatureSession(self.document, kind, sketch_id=sid)
        except (KeyError, ValueError) as exc:
            self._status_label.setText(f"{kind.title()}: {exc}")
            return False
        self._enter_feature_mode(session, f"{session.feature.name} (new)")
        return True

    def edit_solid_feature(self, feature_id: str) -> bool:
        """Open the feature panel on an existing Extrude / Revolve (tree double-click or Edit Feature...)."""
        if self.sketch_state != "idle":
            return False
        feat = self.document.get_feature(feature_id)
        if isinstance(feat, ExtrudeFeature):
            kind = "extrude"
        elif isinstance(feat, RevolveFeature):
            kind = "revolve"
        else:
            return False
        self._enter_feature_mode(SolidFeatureSession(self.document, kind, feature_id=feature_id), f"Editing {feat.name}")
        return True

    def _enter_feature_mode(self, session: SolidFeatureSession, title: str) -> None:
        self.feature_session = session
        self.sketch_state = "feature"
        self.feature_picking_face = False
        self._arrow_drag = None
        self._feature_title = title
        f = session.feature
        sk = self.document.get_feature(session.sketch_id)
        choices = session.axis_choices() if isinstance(f, RevolveFeature) else []
        self.feature_panel.load(
            f,
            self.document.units,
            title=title,
            sketch_name=sk.name if sk is not None else session.sketch_id,
            axis_choices=choices,
            axis_index=axis_choice_of(f, choices) if isinstance(f, RevolveFeature) else -1,
            face_label=describe_face_ref(self.document, f.up_to_face) if isinstance(f, ExtrudeFeature) else "",
            axis_label=describe_axis(f, choices) if isinstance(f, RevolveFeature) else "",
            note="Suppressed: previewed as active, kept suppressed on OK." if f.suppressed else "",
        )
        self.inspector.clear_geometry_selection()
        self._arrow_anchor = None
        if isinstance(f, ExtrudeFeature):
            try:
                self._arrow_anchor = sketch_profile_anchor(self.document, session.sketch_id)
            except Exception:
                log_handled_exception("Extrude arrow: profile anchor failed")
        self.feature_dock.show()
        self.feature_dock.raise_()
        self.viewport.clear_selection()
        self._update_sketch_ui()
        self.update_feature_preview()
        self.feature_panel.focus_value()

    def _exit_feature_mode(self) -> None:
        if self.feature_picking_face:
            self._stop_face_pick()
        self.feature_panel.stop_pending()
        self.sketch_state = "idle"
        self.feature_session = None
        self._arrow_drag = None
        self._arrow_anchor = None
        self.viewport.clear_preview()
        self.viewport.clear_arrow()
        self.feature_dock.hide()
        self.inspector_dock.raise_()
        self._update_sketch_ui()
        self.viewport.render()

    def _enter_means_ok(self, focus: QWidget | None) -> bool:
        """Enter commits the feature panel when the focus is in the panel (not on another button) or the view."""
        if focus is None:
            return True
        if isinstance(focus, QAbstractButton) and focus is not self.feature_panel.btn_ok:
            return False  # e.g. Cancel / Pick Face: the button handles its own keys
        panel = self.feature_panel
        return focus is panel or panel.isAncestorOf(focus) or focus is self.viewport or self.viewport.isAncestorOf(focus)

    def _feature_prompt(self) -> str:
        session = self.feature_session
        if session is None:
            return ""
        if self.feature_picking_face:
            return "Up to Face: click a planar face of the model (Esc stops picking)."
        if session.kind == "extrude":
            return "Extrude: type the distance or drag the arrow in the view. Enter = OK, Esc = Cancel."
        return "Revolve: choose the axis and type the angle. Enter = OK, Esc = Cancel."

    def update_feature_preview(self) -> PreviewResult | None:
        """Rebuild the candidate from the panel's values and show it (the debounce timer ends here)."""
        session = self.feature_session
        if session is None or self.sketch_state != "feature":
            return None
        self.feature_panel.stop_pending()
        res = session.update(**self.feature_panel.values())
        self.last_feature_preview = res
        # the session may pick the side itself (cut from a face sketch, Up to Face): show it
        self.feature_panel.set_direction(session.feature.direction)
        self.feature_panel.set_result(res)
        if not session.is_new and not session.dirty:
            self.feature_panel.btn_ok.setEnabled(True)  # OK = close without a change
        self._show_feature_preview(res)
        self._update_arrow()
        if res.ok and not res.message:
            text = f"{session.feature.name}: preview"
            if res.build is not None and res.build.metrics is not None:
                u = self.document.units
                text += f" | Volume: {res.build.metrics.volume_mm3 * u.volume_scale():,.2f} {u.volume_suffix()}"
        else:
            text = res.message.splitlines()[0] if res.message else f"{session.feature.name}: cannot be built"
        if res.warnings:
            text += " | Warning: " + "; ".join(res.warnings)
        self._status_label.setText(text)
        self._refresh_prompt()
        return res

    def _show_feature_preview(self, res: PreviewResult) -> None:
        session = self.feature_session
        if session is None or self.feature_picking_face or not res.ok or res.shape is None:
            self.viewport.clear_preview()
            return
        try:
            mesh, _ = tessellate_shape(res.shape)
        except Exception:
            log_handled_exception("Feature preview tessellation failed")
            self.viewport.clear_preview()
            return
        self.viewport.set_preview_mesh(mesh, session.feature.operation.value)

    def _arrow_head_mm(self, length_mm: float) -> float:
        scale = 20.0
        if self._last_build is not None and self._last_build.metrics is not None:
            m = self._last_build.metrics
            scale = max(scale, float(np.linalg.norm(np.subtract(m.bbox_max_mm, m.bbox_min_mm))))
        return max(1.0, 0.06 * max(scale, abs(length_mm)))

    def _update_arrow(self) -> None:
        """Depth arrow at the profile centroid along the extrude direction (blind extrudes only)."""
        session = self.feature_session
        f = session.feature if session is not None else None
        if (
            not isinstance(f, ExtrudeFeature)
            or f.extent != ExtrudeExtent.BLIND
            or self._arrow_anchor is None
            or self.feature_picking_face
        ):
            self.viewport.clear_arrow()
            return
        anchor, normal = (np.asarray(v, dtype=np.float64) for v in self._arrow_anchor)
        tip = arrow_tip_offset(f.direction, f.distance.mm)
        head = self._arrow_head_mm(tip)
        shown = tip if abs(tip) >= 1.2 * head else (1.2 * head if tip >= 0 else -1.2 * head)  # stays grabbable
        end = anchor + shown * normal
        self.viewport.set_arrow(tuple(anchor), tuple(end), head)

    def _drag_axis_value(self, x: float, y: float) -> float | None:
        if self._arrow_anchor is None:
            return None
        anchor, normal = self._arrow_anchor
        try:
            return drag_distance(self.viewport.camera_state(), anchor, normal, (x, y))
        except ValueError:
            return None

    def arrow_press_display(self, x: float, y: float) -> None:
        """Left press on the depth arrow: start dragging (the press offset keeps the value from jumping)."""
        session = self.feature_session
        if self.sketch_state != "feature" or session is None or not isinstance(session.feature, ExtrudeFeature):
            return
        t0 = self._drag_axis_value(x, y)
        if t0 is None:
            self._status_label.setText("The arrow points straight at you: turn the view to drag it, or type the distance.")
            return
        f = session.feature
        self._arrow_drag = {"offset": arrow_tip_offset(f.direction, f.distance.mm) - t0, "xy": (x, y), "moved": False}

    def arrow_drag_display(self, x: float, y: float) -> None:
        """Arrow drag move: the distance follows the mouse (dragging through the sketch plane flips the side)."""
        session = self.feature_session
        if self._arrow_drag is None or session is None or not isinstance(session.feature, ExtrudeFeature):
            return
        if not self._arrow_drag["moved"]:
            px, py = self._arrow_drag["xy"]
            if math.hypot(x - px, y - py) < ARROW_DRAG_THRESHOLD_PX:
                return  # a click on the arrow (no drag) changes nothing
            self._arrow_drag["moved"] = True
        t = self._drag_axis_value(x, y)
        if t is None:
            return
        f = session.feature
        new_dir, dist = distance_from_drag(f.direction, t + self._arrow_drag["offset"])
        step = 0.1 if self.document.units.display_unit == Unit.MM else MM_PER_INCH / 100.0
        dist = max(round(dist / step) * step, step)
        session.set_fields(direction=new_dir.value, distance=dist)
        self.feature_panel.set_direction(new_dir)
        self.feature_panel.set_distance_mm(dist)
        self._update_arrow()
        self.feature_panel.schedule_preview()
        self._status_label.setText(f"{f.name}: {self.document.units.format_length(dist)} ({new_dir.value})")

    def arrow_release_display(self, x: float, y: float) -> None:
        if self._arrow_drag is None:
            return
        self.arrow_drag_display(x, y)
        moved = self._arrow_drag["moved"]
        self._arrow_drag = None
        if moved:
            self.update_feature_preview()

    def start_up_to_face_pick(self) -> bool:
        """"Up to face: Pick Face": the next click on the model picks the face (the document's model is shown)."""
        session = self.feature_session
        if self.sketch_state != "feature" or session is None or not isinstance(session.feature, ExtrudeFeature):
            return False
        if self._last_build is None or self._last_build.shape is None:
            self._status_label.setText("Up to Face: there is no solid to pick a face on.")
            return False
        self.feature_picking_face = True
        self._saved_pick_mode = self.viewport._selection_mode
        self.viewport.set_selection_mode("face")
        self.viewport.clear_preview()
        self.viewport.clear_arrow()
        self.feature_panel.set_picking_face(True)
        self._status_label.setText("Up to Face: click a planar face (Esc stops picking).")
        self._refresh_prompt()
        return True

    def _stop_face_pick(self) -> None:
        self.feature_picking_face = False
        self.viewport.set_selection_mode(self._saved_pick_mode)
        self.viewport.clear_selection()
        self.feature_panel.set_picking_face(False)

    def _face_ref_usable(self, ref: FaceRef) -> bool:
        """A linked face must come from a feature before the one being edited (no self / forward references)."""
        session = self.feature_session
        ids = [f.id for f in self.document.features]
        if session is None or ref.feature_id not in ids:
            return True
        return ids.index(ref.feature_id) < session.index

    def pick_up_to_face(self, face_index: int) -> bool:
        """Use face ``face_index`` of the document's model as the Up to Face target (planar faces only)."""
        session = self.feature_session
        build = self._last_build
        if not self.feature_picking_face or session is None or build is None or build.shape is None:
            return False
        try:
            plane = SketchPlane.from_shape_face(build.shape, face_index)
        except ValueError:
            self._status_label.setText(f"Up to Face: face #{face_index} is not planar. Pick a planar face (Esc stops picking).")
            return False
        except IndexError as exc:
            self._status_label.setText(f"Up to Face: {exc}")
            return False
        ref = build.face_ref(face_index)
        if ref is not None and ref.is_linked and not self._face_ref_usable(ref):
            owner = self.document.get_feature(ref.feature_id)
            self._status_label.setText(
                f"Up to Face: face #{face_index} is made by {owner.name if owner else ref.feature_id}, which comes "
                f"after or is {session.feature.name}. Pick a face made before it."
            )
            return False
        if ref is None:
            ref = FaceRef.fixed(plane)
        self._stop_face_pick()
        session.set_fields(up_to_face=ref, extent=ExtrudeExtent.UP_TO_FACE.value)
        self.feature_panel.set_face_label(describe_face_ref(self.document, ref))
        self.update_feature_preview()
        return True

    def feature_escape(self) -> None:
        """Esc in the feature panel: stop a face pick first, else Cancel."""
        if self.feature_picking_face:
            self._stop_face_pick()
            self.update_feature_preview()
            self._status_label.setText("Face pick stopped.")
            return
        self.cancel_solid_feature()

    def commit_solid_feature(self) -> str | None:
        """OK: write the feature into the document, rebuild and record ONE undo step. None if it cannot build."""
        session = self.feature_session
        if self.sketch_state != "feature" or session is None:
            return None
        if self.feature_picking_face:
            self._stop_face_pick()
        self.feature_panel.flush_edits()
        res = self.last_feature_preview
        if self.feature_panel.preview_pending or res is None:
            res = self.update_feature_preview()
        if not session.is_new and not session.dirty:  # nothing changed: close, even on a failing feature
            fid = session.feature_id
            session.cancel()
            self._exit_feature_mode()
            self._status_label.setText(f"{session.feature.name}: no changes.")
            return fid
        if res is None or not res.ok:
            msg = res.message.splitlines()[0] if res is not None and res.message else "it cannot be built"
            self._status_label.setText(f"Not applied: {msg}")
            return None
        fid, label = session.commit(self.document)
        self._exit_feature_mode()
        self.rebuild_document()
        self._commit_document(label)
        item = self.feature_tree.item_for_feature(fid)
        if item is not None:
            self.feature_tree.tree.setCurrentItem(item)
            self.inspector.set_feature(self.document, self.document.get_feature(fid))
        self._status_label.setText(f"{label} | {self._status_label.text()}")
        return fid

    def cancel_solid_feature(self) -> bool:
        """Cancel: close the panel; the document and its undo history are untouched."""
        session = self.feature_session
        if self.sketch_state != "feature" or session is None:
            return False
        session.cancel()
        self._exit_feature_mode()
        self._status_label.setText(f"{session.feature.name} cancelled; the document is unchanged.")
        return True

    def closeEvent(self, event) -> None:
        if self.sketch_state == "feature":
            self.cancel_solid_feature()  # (also stops the panel's pending preview)
        self.feature_panel.stop_pending()
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        if self.shortcuts_dialog is not None:  # non-modal cheat sheet: close it with the window
            self.shortcuts_dialog.close()
        self.viewport.shutdown()
        super().closeEvent(event)
