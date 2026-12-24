"""How the part stands on the printer: Lay Flat, the view on the printer bed, the print check and its better side.

``CadMainWindow`` inherits ``StandModeMixin``. While a face is chosen the state is ``sketch_state == "lay_flat"``. The design never
moves: the window keeps its mesh (``_design_mesh``) and shows either that or the same mesh as it stands (``on_bed``, a view, not
saved). Everything that opens a panel or a sketch goes back to the design first (``_leave_bed``), because there the model is worked on.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

from cad_core.modeling.errors import FeatureError
from cad_core.modeling.lay_flat import choose, stand_on, standing
from cad_core.modeling.placement import Placement
from cad_core.tessellation import DisplayMesh
from print_export.better_side import BetterSide, better_side, support_places
from print_export.print_checks import CannotCheck, Problem, check_part
from ui_desktop.crash_guard import log_handled_exception
from ui_desktop.print_check_panel import save_limits
from ui_desktop.sketch_ui import command_icon
from ui_desktop.viewport import SelectionInfo

_NO_AREAS, _NO_POINTS = np.zeros((0, 3, 3)), np.zeros((0, 3))


class StandModeMixin:
    """Part of ``CadMainWindow`` (see the module docstring)."""

    def _init_stand_mode(self) -> None:
        self.on_bed = False
        self._design_mesh: DisplayMesh | None = None
        self._placement = Placement()
        self._stand_problem = ""  # why the chosen face cannot be used now
        self._better: BetterSide | None = None
        self._print_problems: list[Problem] = []
        panel = self.print_panel
        panel.check_requested.connect(self.check_for_printing)
        panel.limits_changed.connect(self._on_print_limits_changed)
        panel.row_selected.connect(self._light_up_problem)
        panel.lay_flat_requested.connect(self.start_lay_flat)
        panel.as_drawn_requested.connect(self.stand_as_drawn)
        panel.bed_toggled.connect(self.show_on_bed)
        panel.better_requested.connect(self.lay_on_better_side)

    def _add_stand_actions(self, menu: QMenu) -> None:
        self.act_lay_flat = QAction(command_icon("lay_flat"), "Lay Flat...", self)
        self.act_lay_flat.setToolTip("Click the face the part stands on when it is printed. The design does not change")
        self.act_lay_flat.triggered.connect(lambda: self.start_lay_flat())
        self.act_as_drawn = QAction(command_icon("as_drawn"), "Stand as Drawn", self)
        self.act_as_drawn.setToolTip("Take Lay Flat back: the part is printed standing as it is drawn")
        self.act_as_drawn.triggered.connect(lambda: self.stand_as_drawn())
        for act in (self.act_lay_flat, self.act_as_drawn):
            menu.addAction(act)
            self._sketch_locked.append(act)

    def _add_bed_action(self, menu: QMenu) -> None:
        self.act_on_bed = QAction(command_icon("bed"), "Show on the Printer Bed", self)
        self.act_on_bed.setCheckable(True)
        self.act_on_bed.setToolTip("See the part as it stands on the printer; off shows it where it is drawn")
        self.act_on_bed.toggled.connect(self.show_on_bed)
        menu.addAction(self.act_on_bed)
        self._sketch_locked.append(self.act_on_bed)

    # -- how it stands ----------------------------------------------------------------------------------------------

    def _update_standing(self) -> None:
        """Find the chosen face again on the part as it was just built."""
        self._placement, self._stand_problem = Placement(), ""
        if self._last_build is not None:
            try:
                self._placement = standing(self._last_build, self.document.lay_flat, self._last_print_mesh)
            except FeatureError as exc:
                self._stand_problem = str(exc)
            except Exception:
                log_handled_exception("Lay Flat: finding the face failed")
                self._stand_problem = "The face the part stands on could not be found (see the log)"
        there = self._last_build is not None and self._last_build.shape is not None
        self.print_panel.set_standing(self.document.lay_flat is not None, self._stand_problem, there=there)

    def _stand_problem_text(self) -> str:
        return f"Lay Flat: {self._stand_problem}. The part stands as it is drawn. Use Lay Flat to choose a face again."

    def start_lay_flat(self) -> bool:
        """Tools > Lay Flat: the next click on a flat face chooses it (Esc cancels)."""
        if self.sketch_state != "idle":
            return False
        if self._last_build is None or self._last_build.shape is None:
            self._status_label.setText("Lay Flat: there is no part yet.")
            return False
        self.sketch_state = "lay_flat"
        self._saved_pick_mode = self.viewport._selection_mode
        self.viewport.set_selection_mode("face")
        self.viewport.clear_selection()
        self._update_sketch_ui()
        self._status_label.setText(self.current_prompt())
        return True

    def cancel_lay_flat(self) -> bool:
        if self.sketch_state != "lay_flat":
            return False
        self.sketch_state = "idle"
        self.viewport.set_selection_mode(self._saved_pick_mode)
        self.viewport.clear_selection()
        self._update_sketch_ui()
        self._status_label.setText("Lay Flat cancelled.")
        return True

    def _on_face_picked_to_stand_on(self, sel: SelectionInfo) -> None:
        if sel.kind == "face":
            self.lay_flat_on(sel.entity_id)
        else:
            self._status_label.setText("Lay Flat: there is no face under the mouse. Click a flat face (Esc cancels).")

    def lay_flat_on(self, face_index: int) -> bool:
        """The part stands on that face from now on (one undo step), and is shown so."""
        build = self._last_build
        if self.sketch_state not in ("idle", "lay_flat") or build is None or build.shape is None:
            return False
        try:
            stand_on(build.shape, face_index, self._last_print_mesh)
        except FeatureError as exc:
            self.viewport.clear_selection()
            self._status_label.setText(f"Lay Flat: {exc}. Click another face (Esc cancels).")
            return False
        pick = choose(build, face_index)
        self.cancel_lay_flat()
        self._stand(pick, "Lay Flat")
        self._status_label.setText("Lay Flat: the part stands on that face for printing. The design has not moved.")
        return True

    def stand_as_drawn(self) -> bool:
        """Take Lay Flat back."""
        if self._document_locked() or self.document.lay_flat is None:
            return False
        self._stand(None, "Stand as Drawn")
        self._status_label.setText("The part is printed standing as it is drawn.")
        return True

    def _stand(self, pick, label: str) -> None:
        self.document.lay_flat = pick
        self._forget_print_check()
        self._update_standing()
        self.on_bed = True
        self._show_model(fit=True)
        self._commit_document(label)

    # -- the view on the bed ----------------------------------------------------------------------------------------

    def show_on_bed(self, on: bool) -> None:
        """View > Show on the Printer Bed (a view: not saved, no undo step)."""
        if on != self.on_bed and self.sketch_state == "idle":
            self.on_bed = on
            self._show_model(fit=True)
        self._mark_bed_state()

    def _leave_bed(self) -> None:
        """Back to the design, before something is changed on it."""
        if self.on_bed:
            self.on_bed = False
            self._show_model(fit=not self._placement.stays)

    def _mark_bed_state(self) -> None:
        with QSignalBlocker(self.act_on_bed):
            self.act_on_bed.setChecked(self.on_bed)
        self.print_panel.set_on_bed(self.on_bed)
        self._refresh_prompt()

    def _show_model(self, *, fit: bool = False) -> None:
        """Draw the design, or the part as it stands on the bed."""
        design, mesh = self._design_mesh, self._last_print_mesh
        if design is None or mesh is None:
            self.on_bed = False
            self.viewport.set_bed(None)
            self.viewport.clear_model()  # New / Open / Load of an empty part: no stale body on screen
            self.viewport.render()
        else:
            shown = self._placement.meshes(design, mesh)[0] if self.on_bed else design
            self._show_bed(shown)
            self.viewport.load_display_mesh(shown, reset_camera=fit)
            self._apply_body_visibility()
        self._update_reference_sketches()
        self._draw_print_marks()
        self._mark_bed_state()

    def _show_bed(self, shown: DisplayMesh | None) -> None:
        if not self.on_bed or shown is None or not len(shown.vertices):
            self.viewport.set_bed(None)
            return
        low, high = shown.vertices.min(axis=0), shown.vertices.max(axis=0)
        limits = self.print_panel.limits()
        middle = 0.5 * (low + high)
        self.viewport.set_bed((float(middle[0]), float(middle[1]), float(low[2])), (limits.bed_x_mm, limits.bed_y_mm))

    # -- the print check --------------------------------------------------------------------------------------------

    def check_for_printing(self, *, show: bool = True) -> None:
        """Tools > Check for Printing: the part as it stands, with the limits of the Printing panel. Without ``show`` the view
        stays as it is."""
        if self._document_locked():
            return
        self.print_dock.show()
        self.print_dock.raise_()
        panel, build, design, mesh = self.print_panel, self._last_build, self._design_mesh, self._last_print_mesh
        self._forget_print_check()
        if build is None or build.shape is None or mesh is None or design is None:
            panel.show_failure("There is no part to check yet.")
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            shape = self._placement.shape(build.shape)
            display, mesh = self._placement.meshes(design, mesh)
            problems = check_part(shape, display, mesh, panel.limits())
            better = self._find_better_side(shape, display, mesh, problems)
        except CannotCheck as exc:
            panel.show_failure(str(exc))
            return
        except Exception:
            log_handled_exception("Print check failed")
            panel.show_failure("The part could not be checked: an error came up. It is written in the log.")
            return
        finally:
            QApplication.restoreOverrideCursor()
        notes = [self._stand_problem_text()] if self._stand_problem else []
        failed = self._failed_steps()
        if failed:
            notes.append(f"Checked without these steps, which failed: {', '.join(failed)}.")
        shown = self.displayed_body_names()
        others = [name for name in build.bodies if name not in shown]
        if others:
            notes.append(f"Only {' and '.join(shown)} was checked. Not checked: {', '.join(others)}.")
        self._print_problems, self._better = problems, better
        panel.show_result(problems, not_checked=notes)
        panel.show_better(better, support_places(problems))
        if show and self._placement.turns and not self.on_bed:
            self.on_bed = True  # "under" and "above" are easier to see on the part as it stands
            self._show_model(fit=True)
        self._draw_print_marks()

    def _find_better_side(self, shape, display, mesh, problems) -> BetterSide | None:
        try:
            return better_side(shape, display, mesh, self.print_panel.limits(), problems)
        except Exception:  # the result of the check itself is still good
            log_handled_exception("Looking for a better side failed")
            return None

    def lay_on_better_side(self) -> bool:
        """The button under the result: stand on the side that was found, and check again."""
        if self._better is None or self._document_locked() or not self.lay_flat_on(self._better.face):
            return False
        self.check_for_printing()
        return True

    def _as_shown(self, points: np.ndarray) -> np.ndarray:
        """Places are found on the part as it stands; the view may show it as it is drawn."""
        return points if self.on_bed else self._placement.inverse().points(points)

    def _draw_print_marks(self) -> None:
        found = self._print_problems
        self.viewport.set_print_marks(
            self._as_shown(np.concatenate([_NO_AREAS, *(p.areas for p in found)])),
            self._as_shown(np.concatenate([_NO_POINTS, *(p.points for p in found)])),
        )
        self._light_up_problem(self.print_panel.list.currentRow())

    def _light_up_problem(self, row: int) -> None:
        if 0 <= row < len(self._print_problems):
            p = self._print_problems[row]
            self.viewport.set_lit_marks(self._as_shown(p.areas), self._as_shown(p.points), [self._as_shown(line) for line in p.lines])
        else:
            self.viewport.set_lit_marks(_NO_AREAS, _NO_POINTS)

    def _on_print_limits_changed(self) -> None:
        save_limits(self.settings, self.print_panel.limits())
        if self.on_bed:
            self._show_bed(self.viewport.display_mesh)
        if self.print_panel.has_result:
            self.check_for_printing(show=False)

    def _forget_print_check(self) -> None:
        """The part changes: what was found before is no longer true."""
        self._better = None
        if not self.print_panel.is_fresh:
            self._print_problems = []
            self.print_panel.forget()
            self._draw_print_marks()

    # -- files for the printer --------------------------------------------------------------------------------------

    def _shape_for(self, fmt: str):
        """The shape an export writes: 3MF and STL as the part stands, STEP as it is drawn. ``None``: the user said no."""
        assert self._last_build is not None
        if fmt == "step":
            return self._last_build.shape
        if self._stand_problem and QMessageBox.question(
            self, "Export", f"{self._stand_problem}.\nIn this file the part would stand as it is drawn.\n\nExport anyway?"
        ) != QMessageBox.StandardButton.Yes:
            return None
        return self._placement.shape(self._last_build.shape)
