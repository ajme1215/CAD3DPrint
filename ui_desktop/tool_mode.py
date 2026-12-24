"""The main window's "tool" state: Measure and the other stage 2 tools (menu, panel, clicks on the model, preview).

``CadMainWindow`` inherits ``ToolModeMixin``. The state is ``sketch_state == "tool"``: like the feature panel it locks
the document until OK (one undo step) or Cancel. The tool's meaning of a click and all geometry live in the GUI-free
``ToolSession``; the panel is ``ToolPanel``.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QDockWidget, QMenu

from cad_core.modeling.feature_edit import PreviewResult, kind_of
from cad_core.modeling.features import PlaneFeature
from cad_core.modeling.tool_edit import PLANE_FIELDS, TOOL_KINDS, ToolSession, axis_line, plane_outline
from cad_core.tessellation import tessellate_shape
from ui_desktop.crash_guard import log_handled_exception
from ui_desktop.sketch_ui import command_icon
from ui_desktop.tool_panel import ToolPanel
from ui_desktop.viewport import SelectionInfo

#: kind -> (menu text, tooltip)
TOOL_MENU: dict[str, tuple[str, str]] = {
    "measure": ("Measure...", "Click one or two edges / faces: length, diameter, area, distance, angle"),
    "mirror": ("Mirror...", "Choose what to copy and the mirror plane, or click a flat face to mirror about it"),
    "linear_pattern": ("Linear Pattern...", "Choose what to copy, the direction (or click a straight edge), count and spacing"),
    "circular_pattern": ("Circular Pattern...", "Choose what to copy and the axis, or click a round edge"),
    "shell": ("Shell...", "Hollow the part: click the face(s) to leave open and type the wall thickness"),
    "plane": ("Offset Plane...", "Choose a plane or click a flat face, and type the offset"),
    "text": ("Text...", "Click a flat face and type the text: raised letters, or cut into the part"),
    "thread": ("Thread...", "Click the side of a rod or the wall of a hole: a metric thread that can be printed"),
    "move": ("Move / Rotate...", "Type how far the part moves along X, Y and Z, and how far it turns"),
}
#: Icons that are not named like their tool: the plain names belong to the sketch tools
TOOL_ICONS = {"mirror": "mirror_body", "linear_pattern": "linear_pattern_body", "circular_pattern": "circular_pattern_body"}
#: What a tool picks on the model: "auto" (edges and faces), "face" or "edge"
PICK_MODES = {"measure": "auto", "mirror": "face", "linear_pattern": "edge", "circular_pattern": "edge", "shell": "face", "plane": "face",
              "text": "face", "thread": "face", "move": "face"}
#: Tools that need a body to start
NEED_BODY = ("measure", "mirror", "linear_pattern", "circular_pattern", "shell", "text", "thread", "move")


class ToolModeMixin:
    """Part of ``CadMainWindow`` (see the module docstring)."""

    def _init_tool_mode(self) -> None:
        self.tool_session: ToolSession | None = None
        self.last_tool_preview: PreviewResult | None = None
        self.tool_panel = ToolPanel(self)
        self.tool_dock = QDockWidget("Tool", self)
        self.tool_dock.setObjectName("dock_tool")
        self.tool_dock.setWidget(self.tool_panel)
        self.tool_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.tool_dock)
        self.tabifyDockWidget(self.inspector_dock, self.tool_dock)
        self.tool_dock.hide()
        self.tool_panel.preview_requested.connect(self.update_tool_preview)
        self.tool_panel.ok_requested.connect(self.commit_tool)
        self.tool_panel.cancel_requested.connect(self.cancel_tool)
        self.tool_panel.remove_pick_requested.connect(self.remove_tool_pick)
        self.tool_panel.clear_picks_requested.connect(self.clear_tool_picks)
        self.tool_panel.center_requested.connect(self.center_tool_text)

    def _add_tool_actions(self, menu: QMenu) -> None:
        """The tools in the Solid menu."""
        self.tool_actions: dict[str, QAction] = {}
        menu.addSeparator()
        for kind, (text, tip) in TOOL_MENU.items():
            act = QAction(command_icon(TOOL_ICONS.get(kind, kind)), text, self)
            act.setToolTip(tip)
            act.setStatusTip(tip)
            act.triggered.connect(lambda _=False, k=kind: self.start_tool(k))
            menu.addAction(act)
            self.tool_actions[kind] = act
            self._sketch_locked.append(act)

    # -- open -------------------------------------------------------------------------------------------------------

    def start_tool(self, kind: str) -> bool:
        """Solid > Measure... etc.: open the tool panel on a new feature."""
        if self.sketch_state != "idle":
            return False
        word = TOOL_MENU[kind][0].removesuffix("...")
        if kind in NEED_BODY and (self._last_build is None or self._last_build.shape is None):
            self._status_label.setText(f"{word}: there is no solid yet. Extrude or revolve a sketch first.")
            return False
        try:
            selected = self.feature_tree.selected_feature_id()  # a mirror copies the feature selected in the history
            session = ToolSession(self.document, kind, source_ids=[selected] if selected else [])
        except (KeyError, ValueError) as exc:
            self._status_label.setText(f"{word}: {exc}")
            return False
        return self._enter_tool_mode(session, f"{session.feature.name} (new)")

    def edit_tool(self, feature_id: str) -> bool:
        """Open the tool panel on an existing tool feature (double-click in Feature History)."""
        kind = kind_of(self.document.get_feature(feature_id))
        if self.sketch_state != "idle" or kind not in TOOL_KINDS:
            return False
        session = ToolSession(self.document, kind, feature_id=feature_id)
        return self._enter_tool_mode(session, f"Editing {session.feature.name}")

    def _enter_tool_mode(self, session: ToolSession, title: str) -> bool:
        self._leave_bed()
        self.tool_session = session
        self.sketch_state = "tool"
        self.last_tool_preview = None
        note = self._panel_note(session)
        try:
            self.tool_panel.load(session, self.document.units, title=title, note=note)
            self.inspector.clear_geometry_selection()
            self.tool_dock.show()
            self.tool_dock.raise_()
            self._show_tool_pick_model(session)
            self._update_sketch_ui()
            self.update_tool_preview()
            self.tool_panel.focus_value()
        except Exception:
            log_handled_exception(f"{title}: opening the tool panel failed")
            session.cancel()
            self._exit_tool_mode()
            self._status_label.setText(f"{session.feature.name}: the panel could not be opened (see the log).")
            return False
        return True

    def _show_tool_pick_model(self, session: ToolSession) -> None:
        """Show and pick on the body as it is just before the feature (put back by ``_restore_document_model``)."""
        vp = self.viewport
        self._saved_doc_mesh = vp.display_mesh
        self._pick_model_loaded = True
        self._run2_saved_pick_mode = vp._selection_mode
        shape = session.pick_shape()
        if shape is not None:
            vp.load_display_mesh(tessellate_shape(shape)[0])
        else:
            vp.clear_model()
        mode = PICK_MODES[session.kind]
        vp.pick_model_mode = "faces" if mode == "face" else "edges"
        vp.set_selection_mode(mode)
        vp.set_edge_hover_enabled(mode != "face")
        vp.hover_edge_filter = frozenset(session.pickable_edge_indices())
        self._apply_body_visibility()
        vp.clear_selection()

    def _exit_tool_mode(self) -> None:
        self.tool_panel.stop_pending()
        self.sketch_state = "idle"
        self.tool_session = None
        self.viewport.clear_preview()
        self._restore_document_model()
        self.tool_dock.hide()
        self.inspector_dock.raise_()
        self._update_reference_sketches()  # without the tool's own lines
        self._update_sketch_ui()
        self.viewport.render()

    # -- while it is open -------------------------------------------------------------------------------------------

    def tool_prompt(self) -> str:
        session = self.tool_session
        if session is None:
            return ""
        return f"{session.feature.name}: {TOOL_MENU[session.kind][1]}. Enter = OK, Esc = Cancel."

    def plane_lines(self) -> list[np.ndarray]:
        """Outlines of the offset planes of the document that are not hidden (the open tool draws its own)."""
        build = self._last_build
        if build is None:
            return []
        open_id = self.tool_session.feature_id if self.tool_session is not None else None
        return [
            plane_outline(build.tool_planes[f.id], build.shape)
            for f in self.document.features
            if isinstance(f, PlaneFeature)
            and f.id in build.tool_planes
            and f.id not in self.hidden_sketches
            and f.id != open_id
        ]

    def tool_guide_lines(self) -> list[np.ndarray]:
        """Lines the open tool draws in the view (world mm polylines): the measured distance, the
        mirror plane, the direction of a pattern."""
        return self.tool_lines_on_top() + self._tool_plane_lines()

    def tool_lines_on_top(self) -> list[np.ndarray]:
        """Those that run inside the body, so they are drawn over it: the measured distance, a pattern's direction."""
        session = self.tool_session
        if session is None:
            return []
        result, axis = session.measurement(), session.used_axis()
        lines = [np.asarray(result.line)] if result is not None and result.line is not None else []
        return lines + ([axis_line(session, *axis)] if axis is not None else [])

    def _tool_plane_lines(self) -> list[np.ndarray]:
        session = self.tool_session
        plane = session.used_plane() if session is not None and session.kind in PLANE_FIELDS else None
        return [] if plane is None else [plane_outline(plane, self.tool_session.last_preview.shape)]

    def update_tool_preview(self) -> PreviewResult | None:
        """Rebuild the candidate from the panel's values and show it."""
        session = self.tool_session
        if session is None:
            return None
        panel = self.tool_panel
        panel.stop_pending()
        session.set_fields(**panel.values())
        panel.show_picks(session)
        self.viewport.set_picked_edges(session.highlight_edges())
        missing = session.missing_input()
        if missing:
            session.last_preview = None
            res = PreviewResult(False, missing, None, None)
            panel.set_hint(missing)
        else:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                res = session.update()
            finally:
                QApplication.restoreOverrideCursor()
            panel.set_result(res)
        self.last_tool_preview = res
        if not session.is_new and not session.dirty:
            panel.btn_ok.setEnabled(True)  # OK = close without a change
        panel.show_measurement(session.measurement())
        if res.ok and session.changes_model and res.shape is not None:
            self.viewport.set_preview_mesh(tessellate_shape(res.shape)[0], session.preview_operation)
        else:
            self.viewport.clear_preview()
        self._update_reference_sketches()
        text = res.message.splitlines()[0] if res.message else f"{session.feature.name}: preview"
        if res.ok and res.feature_status is not None:
            text = f"{session.feature.name}: {self._tool_status_text(session, res)}"
        self._status_label.setText(text)
        self._refresh_prompt()
        return res

    def _tool_status_text(self, session: ToolSession, res: PreviewResult) -> str:
        result = session.measurement()
        return result.format(self.document.units) if result is not None else res.feature_status.message

    def tool_click(self, sel: SelectionInfo) -> None:
        """A click on the model while a tool is open."""
        session = self.tool_session
        self.viewport.clear_selection()  # the tool's own highlight shows what is picked
        if session is None or sel.kind not in ("edge", "face"):
            return
        try:
            if sel.kind == "edge":
                session.click_edge(sel.entity_id)
            else:
                session.click_face(sel.entity_id, sel.world_mm)
        except (ValueError, IndexError) as exc:
            self._status_label.setText(f"{session.feature.name}: {exc}")
            return
        self.tool_panel.refresh_picks(session)
        self.update_tool_preview()
        if session.kind == "text" and not session.feature.text:
            self.tool_panel.focus_value()  # the click took the focus: typing goes into the box again

    def center_tool_text(self) -> None:
        """"Middle of the Face" of a text."""
        session = self.tool_session
        if session is None:
            return
        try:
            session.center_text()
        except ValueError as exc:
            self._status_label.setText(f"{session.feature.name}: {exc}")
            return
        self.tool_panel.refresh_picks(session)
        self.update_tool_preview()

    def remove_tool_pick(self, row: int) -> None:
        if self.tool_session is not None:
            self.tool_session.remove_pick(row)
            self.update_tool_preview()

    def clear_tool_picks(self) -> None:
        if self.tool_session is not None:
            self.tool_session.clear_picks()
            self.update_tool_preview()

    # -- close ------------------------------------------------------------------------------------------------------

    def commit_tool(self) -> str | None:
        """OK: write the feature, rebuild, record one undo step. None (the panel stays open) if it cannot build."""
        session = self.tool_session
        if session is None:
            return None
        self.tool_panel.flush_edits()
        res = self.last_tool_preview
        if self.tool_panel.preview_pending or res is None:
            res = self.update_tool_preview()
        if not session.is_new and not session.dirty:
            session.cancel()
            self._exit_tool_mode()
            self._status_label.setText(f"{session.feature.name}: no changes.")
            return session.feature_id
        if res is None or not res.ok:
            msg = res.message.splitlines()[0] if res is not None and res.message else "it cannot be built"
            self._status_label.setText(f"Not applied: {msg}")
            return None
        fid, label = session.commit(self.document)
        self._exit_tool_mode()
        self.rebuild_document()
        self._commit_document(label)
        item = self.feature_tree.item_for_feature(fid)
        if item is not None:
            self.feature_tree.tree.setCurrentItem(item)
            self.inspector.set_feature(self.document, self.document.get_feature(fid))
        self._status_label.setText(f"{label} | {self._status_label.text()}")
        return fid

    def cancel_tool(self) -> bool:
        session = self.tool_session
        if session is None:
            return False
        session.cancel()
        self._exit_tool_mode()
        self._status_label.setText(f"{session.feature.name} cancelled; the document is unchanged.")
        return True
