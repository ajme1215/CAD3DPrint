"""The AI helper in the window: a sentence in the line at the top becomes holes in the normal Hole panel, or edges in the Fillet or Chamfer panel.

``CadMainWindow`` inherits ``HelperModeMixin``. The AI only fills in an order form (``assistant/``). Here the form is shown on a card, what is
missing is asked, and the panel opens filled in. The helper never presses OK, and the Enter that sends something never reaches the panel.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QLineEdit, QMessageBox, QToolBar, QWidget

from assistant.edges import FILLET, ROLE, EdgeOrder, Which, find_edges
from assistant.engine import WARNING_TEXT, WARNING_TITLE, HelperCancelled, HelperEngine, HelperNoModel, HelperNotReady, HelperSwitch
from assistant.order import EVENLY, ROLES, THROUGH, Order, Place, Question
from assistant.places import Click, Found, find
from assistant.words import said_size
from cad_core.modeling.feature_edit import SolidFeatureSession
from cad_core.modeling.features import ExtrudeExtent, HoleType
from cad_core.units import Unit
from sketch_ingest.local_ai import QtSettingsAdapter
from ui_desktop.crash_guard import log_handled_exception
from ui_desktop.helper_card import HelperCard, HelperLine
from ui_desktop.local_ai_settings_dialog import LocalAiSettingsDialog
from ui_desktop.viewport import SelectionInfo
from ui_desktop.window_layout import FloatingPanel
from ui_desktop.worker_utils import release_worker

#: So long after the helper opened the Hole panel an Enter does nothing there: it was meant for the line
ENTER_WAIT_S = 1.0
_NO_AREAS, _NO_POINTS = np.zeros((0, 3, 3)), np.zeros((0, 3))


class _Asking(QThread):
    answered = Signal(object)
    failed = Signal(str, bool)  # why, and whether the model has to be downloaded first

    def __init__(self, ask: Callable[[str, str], Order | EdgeOrder], sentence: str, unit: str, parent: QWidget) -> None:
        super().__init__(parent)
        self._ask, self._sentence, self._unit = ask, sentence, unit

    def run(self) -> None:
        try:
            self.answered.emit(self._ask(self._sentence, self._unit))
        except (HelperCancelled, HelperNotReady, ValueError) as exc:
            if exc.__cause__ is not None:  # with what the model's own program said last
                log_handled_exception("The AI on this computer did not answer")
            self.failed.emit(str(exc) or "Cancelled.", isinstance(exc, HelperNoModel))
        except Exception:
            log_handled_exception("The AI helper failed")
            self.failed.emit("The helper could not read that: an error came up. It is written in the log.", False)


class HelperModeMixin:
    """Part of ``CadMainWindow`` (see the module docstring)."""

    def _init_helper(self) -> None:
        store = QtSettingsAdapter(self.settings)
        self.helper_switch = HelperSwitch(store)
        self.helper_engine = HelperEngine(store)
        #: Asks to switch the AI on, and to open the download window; tests replace them
        self.helper_confirm: Callable[[str, str], bool] = self._ask_helper_question
        self.helper_line = HelperLine(self)
        self.helper_bar = QToolBar("AI Helper", self)
        self.helper_bar.setObjectName("helper_bar")
        self.helper_bar.setMovable(False)
        self.helper_bar.setStyleSheet("QToolBar { padding: 0px; }")
        self.helper_bar.layout().setContentsMargins(0, 0, 0, 0)  # low: a small window needs the room
        self.helper_bar.toggleViewAction().setVisible(False)
        self.helper_bar.addWidget(self.helper_line)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.helper_bar)
        self.helper_card = HelperCard(self)
        self.helper_dock = FloatingPanel(self.helper_card, self, self.viewport)
        self.helper_line.sent.connect(self.ask_helper)
        self.helper_line.cancelled.connect(self.cancel_helper)
        self.helper_card.chosen.connect(self._on_helper_choice)
        self.helper_card.typed.connect(self._on_helper_typed)
        self.helper_card.closed.connect(self.cancel_helper)
        self._helper_worker: _Asking | None = None
        self._helper_order: Order | EdgeOrder | None = None
        self._helper_found = Found()
        self._helper_click: Click | None = None  # the side that is selected in the view
        self._helper_edge: int | None = None  # or the edge
        self._helper_saved_pick: str | None = None
        self._helper_session: SolidFeatureSession | None = None
        self._helper_note = self._helper_sentence = ""
        self._helper_opened_at = 0.0
        self._helper_held: tuple[Order | EdgeOrder, object] | None = None  # an answer that waits until the user has finished typing elsewhere
        self._helper_wait = QTimer(self)
        self._helper_wait.setInterval(200)
        self._helper_wait.timeout.connect(self._show_held_answer)
        self._helper_idle = QTimer(self)
        self._helper_idle.setInterval(20_000)
        self._helper_idle.timeout.connect(self.helper_engine.stop_if_idle)
        self._helper_idle.start()

    #: In a lower window (pixels) an open sketch needs the room of the line
    LOW_WINDOW = 600

    def _fit_helper_line(self) -> None:
        """The line is always there, but for one case: a sketch is open, where it can do nothing, in a very low window."""
        self.helper_bar.setVisible(self.sketch_state != "editing" or self.height() >= self.LOW_WINDOW)

    # -- the sentence -------------------------------------------------------------------------------------------------------------------

    def _helper_says(self, text: str) -> None:
        self._status_label.setText(f"Helper: {text}")

    def ask_helper(self, sentence: str) -> bool:
        """Enter in the line. True when the AI was asked."""
        if self._helper_worker is not None:
            return False
        if self.sketch_state != "idle":
            if self.sketch_state == "feature" and self.feature_session is self._helper_session:
                self._helper_says("look at the preview, then press OK or Cancel in the panel.")
            else:
                self._helper_says("finish or cancel what is open first.")
            return False
        if not sentence.strip():
            self._helper_says("type what you want, for example: add a 5 mm hole in each corner.")
            return False
        self._close_helper_card()
        self._drop_held_answer()
        if self._last_build is None or self._last_build.shape is None:
            self._helper_says("there is no part yet. Draw a sketch and use Extrude first.")
            return False
        if not self.viewport.model_visible:
            self._helper_says("the part is hidden. Show it first (the tick beside Main in the Feature History), so that you see what changes.")
            return False
        if not self.helper_switch.on:
            if not self.helper_confirm(WARNING_TITLE, WARNING_TEXT):
                self._helper_says("it is still switched off. Nothing was sent to the AI.")
                return False
            self.helper_switch.turn_on()
        self._helper_says("thinking..." if self.helper_engine.running else "starting the AI, a few seconds...")
        self.helper_line.set_busy(True)
        self.act_sketch_escape.setEnabled(True)  # Esc cancels it, wherever the focus is
        worker = _Asking(self.helper_engine.ask, sentence, self._helper_unit(), self)
        build = self._last_build
        worker.answered.connect(lambda order: self._on_helper_answer(worker, order, build))
        worker.failed.connect(lambda text, no_model: self._on_helper_failed(worker, text, no_model))
        self._helper_worker = worker
        worker.start()
        return True

    def _helper_unit(self) -> str:
        return "in" if self.document.units.display_unit == Unit.INCH else "mm"

    def _ask_helper_question(self, title: str, text: str) -> bool:
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setText(text)
        yes = box.addButton("Switch It On" if title == WARNING_TITLE else "Open", QMessageBox.ButtonRole.AcceptRole)
        no = box.addButton("Not Now", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(no)  # the Enter that sent the sentence must not switch it on
        box.exec()
        return box.clickedButton() is yes

    def _helper_done(self, worker: _Asking) -> bool:
        """The thread is through; False when its answer is no longer wanted."""
        if worker is not self._helper_worker:
            return False
        self._helper_worker = None
        release_worker(worker)
        worker.deleteLater()
        self.helper_line.set_busy(False)
        return True

    def _on_helper_failed(self, worker: _Asking, text: str, no_model: bool) -> None:
        if not self._helper_done(worker):
            return
        self._helper_says(text)
        if no_model:
            if self.helper_confirm("Get the AI model?", "The AI model is not on this computer yet. It is a download of 1.6 to 5.8 GB. Open the window for it?"):
                LocalAiSettingsDialog(self).exec()
            self._helper_says("press Enter again when the AI model is on this computer.")

    def _on_helper_answer(self, worker: _Asking, order: Order | EdgeOrder, build: object) -> None:
        if not self._helper_done(worker):
            return
        self._helper_held = (order, build)
        self._show_held_answer()

    def _helper_is_on(self) -> bool:
        """It thinks, or its card is open: Esc belongs to it."""
        return self._helper_order is not None or self._helper_worker is not None or self._helper_held is not None

    def _drop_held_answer(self) -> None:
        self._helper_held = None
        self._helper_wait.stop()

    def _show_held_answer(self) -> None:
        """Not while the user types a size or a name somewhere else, or a window or menu is open: the card would take the keys away, and
        half a number would go into the part."""
        if self._helper_held is None:
            self._helper_wait.stop()
            return
        order, build = self._helper_held
        if build is not self._last_build or self.sketch_state != "idle" or order.unit != self._helper_unit():
            self._drop_held_answer()
            self._helper_says("the part has changed meanwhile, so the answer was dropped. Press Enter to ask again.")
            return
        if not self.viewport.model_visible:
            self._drop_held_answer()
            self._helper_says("the part is hidden now, so the answer was dropped. Show it and press Enter to ask again.")
            return
        if self._is_typing_elsewhere():
            if not self._helper_wait.isActive():
                self._helper_wait.start()
                self._helper_says("the answer is here. It is shown when you have finished what you are typing.")
            return
        self._drop_held_answer()
        self.show_helper_order(order)

    def _is_typing_elsewhere(self) -> bool:
        if QApplication.activeModalWidget() is not None or QApplication.activePopupWidget() is not None:
            return True
        there = QApplication.focusWidget()
        return isinstance(there, (QLineEdit, QAbstractSpinBox)) and there is not self.helper_line.edit

    def cancel_helper(self) -> None:
        """Esc in the line, Cancel in the line or on the card."""
        held = self._helper_held is not None
        self._drop_held_answer()
        if self._helper_worker is not None:
            worker, self._helper_worker = self._helper_worker, None
            self.helper_engine.stop()
            release_worker(worker, 0)  # (asking Windows about the graphics card cannot be interrupted, and the window must not wait for it)
            self.helper_line.set_busy(False)
            self.act_sketch_escape.setEnabled(self.sketch_state != "idle")
            self._helper_says("cancelled.")
        elif held:
            self.act_sketch_escape.setEnabled(self.sketch_state != "idle")
            self._helper_says("cancelled.")
        elif self._helper_order is not None:
            self._close_helper_card()
            self._helper_says("cancelled; the part is unchanged.")
        else:
            self.viewport.setFocus()

    # -- the card -----------------------------------------------------------------------------------------------------------------------

    def show_helper_order(self, order: Order | EdgeOrder) -> None:
        """Show what was understood. When nothing is missing the panel opens at once."""
        first = self._helper_order is None
        self._helper_order = order
        self.act_sketch_escape.setEnabled(True)  # Esc closes the card, wherever the focus is
        if order.refused:
            self.helper_card.show_refusal(order.sentence, order.refused)
            self._helper_says(order.refused)
        elif not self._refresh_helper_card():
            return
        if first:
            self.helper_dock.show()
            self.helper_dock.raise_()
        self.helper_dock.place()
        self.helper_card.focus_first()

    def _find_helper_places(self, order: Order | EdgeOrder) -> Found:
        shown = self._placement if self.on_bed else type(self._placement)()
        if isinstance(order, EdgeOrder):
            face = self._helper_click.face if self._helper_click is not None else None
            return find_edges(order, self._last_build.shape, face=face, edge=self._helper_edge, shown=shown)
        thin = self.print_panel.limits().wall_mm
        return find(order, self._last_build.shape, self._helper_click, lambda mm: said_size(mm, order.unit), shown=shown, thinnest_mm=thin)

    def _refresh_helper_card(self, wrong: dict[str, tuple[str, str]] | None = None) -> bool:
        """False when the card has done its work: the panel is open, or an error came up."""
        order = self._helper_order
        assert order is not None
        try:
            found = self._helper_found = self._find_helper_places(order)
        except Exception:
            log_handled_exception("The AI helper could not find the place")
            self._close_helper_card()
            self._helper_says("I could not find that place on the part (see the log). Use Hole and click it.")
            return False
        questions = order.questions()
        if found.question is not None:
            questions.append(found.question)
        if not questions and (found.centers or found.edges):
            self._open_helper_edges(order, found) if isinstance(order, EdgeOrder) else self._open_helper_holes(order, found)
            return False
        self.helper_card.show_order(order, questions, where=self._helper_where(order, found), notes=[*order.notes, *found.notes], wrong=wrong)
        self._light_up_helper(found)
        keys = {q.key for q in questions}
        if isinstance(order, EdgeOrder):
            self._wait_for_click("edge" if "edge" in keys or order.which is Which.HERE else "face" if "face" in keys else "")
        else:
            self._wait_for_click("face" if keys & {"face", "click"} or order.place is Place.HERE else "")
        self._helper_says(questions[0].text if questions else "")
        self._refresh_prompt()
        return True

    def _helper_prompt(self) -> str:
        """What the line under the view says while the card is open."""
        order = self._helper_order
        if order is None or order.refused:
            return ""
        question = next((q for q in [self._helper_found.question] if q is not None and q.key in ("face", "click", "edge")), None)
        return f"Helper: {question.text}" if question is not None else "Helper: answer the questions on the card, or click another side of the part."

    @staticmethod
    def _helper_where(order: Order | EdgeOrder, found: Found) -> str:
        if isinstance(order, EdgeOrder):
            n = len(found.lit_edges)
            return f"{n} edge{'s' if n != 1 else ''} of {found.side} (lit in the view)" if n and order.which is not Which.HERE else found.side
        if found.face is None:
            return ""
        what = {Place.EACH_CORNER: f"{len(found.lit)} corners of", Place.MIDDLE: "the middle of", Place.HERE: "where you clicked on", Place.ROW: "a row on", Place.FROM_ONE_EDGE: "on"}[order.place]
        return f"{what} {found.side} (lit in the view)"

    def _light_up_helper(self, found: Found) -> None:
        move = self._placement if self.on_bed else type(self._placement)()
        areas, mesh = _NO_AREAS, self._design_mesh
        if found.lit_edges and mesh is not None:
            pieces = mesh.edge_lines[np.isin(mesh.edge_ids, found.lit_edges)]
            self.viewport.set_lit_marks(_NO_AREAS, _NO_POINTS, [move.points(mesh.edge_points[piece]) for piece in pieces])
            return
        if found.face is not None and mesh is not None:
            areas = move.points(mesh.vertices[mesh.triangles[mesh.face_ids == found.face]])
        points = move.points(np.array(found.lit)) if found.lit else _NO_POINTS
        self.viewport.set_lit_marks(areas, points)

    def _wait_for_click(self, what: str) -> None:
        """While a side, a point or an edge has to be clicked, only a "face" or only an "edge" can be picked; "": both again."""
        if what:
            if self._helper_saved_pick is None:
                self._helper_saved_pick = self.viewport._selection_mode
            self.viewport.set_selection_mode(what)
        elif self._helper_saved_pick is not None:
            self.viewport.set_selection_mode(self._helper_saved_pick)
            self._helper_saved_pick = None

    def _close_helper_card(self) -> None:
        if self._helper_order is None:
            return
        self._helper_order, self._helper_found = None, Found()
        self._wait_for_click("")
        self.helper_dock.hide()
        self.act_sketch_escape.setEnabled(self.sketch_state != "idle")
        self._draw_print_marks()  # in place of what was lit
        self._refresh_prompt()
        if self.sketch_state == "idle":  # else the tool that was started gets the keys
            self.helper_line.edit.setFocus()

    def _on_helper_choice(self, question: Question, choice: int) -> None:
        if self._helper_order is None:
            return
        order, wrong = self._with_typed(self._helper_order, {f: b.text() for f, b in self.helper_card.boxes.items() if f != question.key})
        try:
            order = order.choose(question, choice)
        except ValueError as exc:
            wrong[question.key] = ("", str(exc))
        except (IndexError, StopIteration):
            log_handled_exception("The AI helper could not use an answer")
        self._helper_order = order
        self._after_helper_answer(wrong)

    def _on_helper_typed(self, texts: dict[str, str]) -> None:
        if self._helper_order is None:
            return
        self._helper_order, wrong = self._with_typed(self._helper_order, texts, all_of_them=True)
        self._after_helper_answer(wrong)

    @staticmethod
    def _with_typed(order: Order | EdgeOrder, texts: dict[str, str], *, all_of_them: bool = False) -> tuple[Order | EdgeOrder, dict[str, tuple[str, str]]]:
        """The boxes of the card, read. An empty box is only a fault when Enter was pressed and nothing at all was typed."""
        wrong = {}
        for field, text in texts.items():
            if not text.strip() and not (all_of_them and not any(t.strip() for t in texts.values())):
                continue
            try:
                order = order.typed(field, text)
            except ValueError as exc:
                wrong[field] = (text, str(exc))
        return order, wrong

    def _after_helper_answer(self, wrong: dict[str, tuple[str, str]]) -> None:
        if self._refresh_helper_card(wrong):
            self.helper_dock.place()
            self.helper_card.focus_first()

    # -- the part and the view ----------------------------------------------------------------------------------------------------------

    def _helper_selected(self, sel: SelectionInfo) -> None:
        """Something was clicked on the part while no tool is open."""
        if sel.kind == "face":
            point = sel.world_mm
            if point is not None and self.on_bed:
                point = self._placement.inverse().point(point)
            self._helper_click = Click(sel.entity_id, point)
        else:
            self._helper_click = None
        self._helper_edge = sel.entity_id if sel.kind == "edge" else None
        if self._helper_order is not None and not self._helper_order.refused and self._last_build is not None:
            order, wrong = self._with_typed(self._helper_order, {f: b.text() for f, b in self.helper_card.boxes.items()})
            asked = self._helper_found.question
            if isinstance(order, EdgeOrder):
                if asked is not None and asked.key == "edge" and self._helper_edge is not None:
                    order = replace(order, which=Which.HERE)  # it was asked to click the edge
            elif asked is not None and asked.key == "click" and self._helper_click is not None and order.place is Place.MIDDLE:
                order = order.with_place(Place.HERE)  # there is no material in the middle: it was asked to click another place
            self._helper_order = order
            self._after_helper_answer(wrong)

    def _helper_view_changed(self) -> None:
        """The part stands another way, so another side may be the top."""
        if self._helper_order is not None and not self._helper_order.refused:
            self._refresh_helper_card()

    def _helper_unselected(self) -> None:
        """Nothing is lit any more: a side or an edge that was clicked before does not count."""
        self._helper_click = self._helper_edge = None

    def _helper_part_changed(self) -> None:
        """The part was built again, or its unit was changed: what was found no longer holds."""
        self._helper_click = self._helper_edge = None
        if self._helper_order is not None:
            self._close_helper_card()
            self._helper_says("the part has changed. Press Enter in the line to ask again.")

    # -- the holes ----------------------------------------------------------------------------------------------------------------------

    def _open_helper_holes(self, order: Order, found: Found) -> bool:
        """The normal Hole panel, filled in, with its preview. OK is left to the user."""
        assert order.size is not None and order.depth is not None and found.face is not None
        self._close_helper_card()
        try:
            session = SolidFeatureSession(self.document, "hole")  # (never on circles of a sketch that is lying around)
            shape = session.pick_shape()
            if shape is None or not shape.IsSame(self._last_build.shape):
                raise ValueError("The Hole tool works on another body than the one that is shown")
            session.set_placement_face(found.face)
            for point in found.centers:
                session.add_center_world(point)
            if len(session.centers_uv()) != len(found.centers):
                raise ValueError("Two holes fall together")
            session.set_fields(hole_type=(order.rim or HoleType.SIMPLE.value))
            if order.screw:
                session.apply_preset(order.screw, "normal")
            else:
                session.set_fields(size="", fit="", diameter=order.size)  # (it starts as an M3 hole, which nobody asked for)
            if order.depth == THROUGH:
                session.set_fields(extent=ExtrudeExtent.THROUGH_ALL.value)
            else:
                session.set_fields(extent=ExtrudeExtent.BLIND.value, depth=order.depth)
            if order.rim == HoleType.COUNTERBORE.value:
                session.set_fields(cbore_diameter=order.rim_width, cbore_depth=order.rim_depth)
            elif order.rim:
                session.set_fields(csk_diameter=order.rim_width, csk_angle=order.rim_angle)
        except Exception:
            log_handled_exception("The AI helper could not open the Hole panel")
            self._helper_says("the holes could not be placed (see the log). Use Hole and click the places.")
            return False
        n = len(found.centers)
        return self._open_helper_panel(session, order, found, self._helper_sizes(order), f"{n} hole{'s' if n != 1 else ''}", "they are" if n != 1 else "it is")

    def _open_helper_edges(self, order: EdgeOrder, found: Found) -> bool:
        """The normal Fillet or Chamfer panel, filled in, with its preview. OK is left to the user."""
        assert order.size is not None and order.kind and found.edges
        self._close_helper_card()
        try:
            session = SolidFeatureSession(self.document, order.kind)
            shape = session.pick_shape()
            if shape is None or not shape.IsSame(self._last_build.shape):
                raise ValueError("The tool works on another body than the one that is shown")
            session.add_edges(found.edges)
            if session.edge_count() != len(found.edges):
                raise ValueError("Not all edges were found again")
            session.set_fields(**{"radius" if order.kind == FILLET else "distance": order.size})
        except Exception:
            log_handled_exception("The AI helper could not open the edge panel")
            self._helper_says(f"the edges could not be picked (see the log). Use {'Fillet' if order.kind == FILLET else 'Chamfer'} and click them.")
            return False
        n = len(found.edges)
        sizes = [f"{ROLE[order.kind]}: {said_size(order.size, order.unit)}"]
        return self._open_helper_panel(session, order, found, sizes, f"{n} edge{'s' if n != 1 else ''}", "they are" if n != 1 else "it is")

    def _open_helper_panel(self, session: SolidFeatureSession, order: Order | EdgeOrder, found: Found, sizes: list[str], what: str, are: str) -> bool:
        self._helper_session, self._helper_sentence = session, order.sentence
        where = self._helper_where(order, found).removesuffix(" (lit in the view)")
        self._helper_note = "\n".join([f'From "{order.sentence}": {where}.', *sizes, *order.notes, *found.notes])
        self._helper_opened_at = time.monotonic()
        if not self._enter_feature_mode(session, f"{session.feature.name} (from the helper)"):
            return False
        self._helper_opened_at = time.monotonic()  # (the preview takes a moment)
        self.helper_line.edit.setFocus()  # an Enter that comes now does nothing
        self._helper_says(f"{what} to look at. Press OK in the panel if {are} right.")
        return True

    @staticmethod
    def _helper_sizes(order: Order) -> list[str]:
        """Which words became which size, so that a wrong one is seen before OK."""
        out = []
        sizes = [(ROLES[f], getattr(order, f)) for f in ("size", "depth", "spacing", "rim_width", "rim_depth")]
        edges = [(f"distance from the {of} edge" if of else ROLES["edge"], mm) for of, mm in ((order.edge_of, order.edge), (order.edge2_of, order.edge2))]
        for role, mm in sizes + edges:
            meaning = "all the way through" if mm == THROUGH else role
            words = " ".join(order.sentence[m.start : m.end] for m in order.marks if m.meaning == meaning)
            if words and mm is not None and mm != EVENLY:
                out.append(f'"{words}": {meaning}' + ("" if mm == THROUGH else f", {said_size(float(mm), order.unit)}"))
        return out

    def _helper_enter_is_early(self, auto_repeat: bool) -> bool:
        """An Enter that was meant for the line or the card: a key held down, or pressed twice."""
        if self.feature_session is None or self.feature_session is not self._helper_session:
            return False
        return auto_repeat or time.monotonic() - self._helper_opened_at < ENTER_WAIT_S

    def _helper_label(self, session: SolidFeatureSession, label: str) -> str:
        """The name of the undo step: what was made, also when sizes were changed in the panel."""
        if session is not self._helper_session:
            return label
        unit = self._helper_unit()
        if " ".join(self.helper_line.edit.text().split()) == self._helper_sentence:
            self.helper_line.edit.clear()  # (not what was typed meanwhile)
        if session.kind != "hole":
            n, size = session.edge_count(), session.feature.radius if session.kind == FILLET else session.feature.distance
            return f"Helper: {n} edge{'s' if n != 1 else ''} {'rounded' if session.kind == FILLET else 'slanted'}, {said_size(size.mm, unit)}"
        n = session.hole_count()
        return f"Helper: {n} hole{'s' if n != 1 else ''}, {said_size(round(session.feature.diameter.mm, 2) if unit == "mm" else session.feature.diameter.mm, unit)}"

    # -- the end ------------------------------------------------------------------------------------------------------------------------

    def helper_switch_changed(self) -> None:
        if not self.helper_switch.on:
            self.cancel_helper() if self._helper_worker is not None else self._close_helper_card()
            self.helper_engine.stop()

    def _stop_helper(self) -> None:
        self._helper_idle.stop()
        self._drop_held_answer()
        worker, self._helper_worker = self._helper_worker, None
        self.helper_engine.stop()
        release_worker(worker)
