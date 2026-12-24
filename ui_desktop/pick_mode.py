"""Pointing at things: what each tool can pick, the small label at the mouse, stepping through things that overlap.

``CadMainWindow`` inherits ``PickModeMixin``. What lies under the mouse is found by ``cad_core/sketch/model_picking.py`` (the part)
and ``cad_core/sketch/areas.py`` (sketches); what it is called comes from ``cad_core/modeling/shape_facts.py``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QLineEdit, QMenu, QPlainTextEdit, QTextEdit, QWidget
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersGeneral import vtkContourTriangulator

from cad_core.modeling.edge_refs import pickable_edge_indices
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.shape_facts import BALL, CONE, FLAT, HOLE, RING, ROD, ROUND, ShapeFacts
from cad_core.sketch.areas import Area, area_at, closed_areas
from cad_core.sketch.entities import SketchCircle, SketchLine
from cad_core.sketch.model_picking import Hit
from cad_core.sketch.solver import Sketch
from cad_core.sketch.tool_state import SELECT
from cad_core.units import DocumentUnits, Unit
from ui_desktop.commands import key_words
from ui_desktop.crash_guard import log_handled_exception
from ui_desktop.pick_rules import FlatArea, PickRule
from ui_desktop.viewport import SelectionInfo

LINE, CIRCLE = "Line", "Circle/Arc"  # as ``inspect_edge`` names them
FLAT_FACE, ROUND_WALL = "a flat face", "the wall of a hole or the side of a rod"
#: What the tools of the "tool" state need; one that is missing here takes any face or edge
TOOL_NEEDS = {
    "mirror": FLAT_FACE, "plane": FLAT_FACE, "text": FLAT_FACE, "thread": ROUND_WALL, "shell": "a face",
    "linear_pattern": "a straight edge", "circular_pattern": "a straight or round edge",
}
#: Inside a closed shape its line is meant up to this share of the way to the middle, and its middle point up to this share of
#: the way to the line; between them is the area
_LINE_SHARE, _POINT_SHARE = 0.4, 0.15


def short_length(units: DocumentUnits, mm: float) -> str:
    """``6.5 mm``, without zeros nobody asked for."""
    text = f"{units.to_display(mm):.{2 if units.display_unit == Unit.MM else 3}f}".rstrip("0").rstrip(".")
    return f"{text} {units.display_unit.value}"


def short_area(units: DocumentUnits, mm2: float) -> str:
    return f"{mm2 * units.area_scale():.4g} {units.area_suffix().replace('^2', '²')}"


def flat_triangles(plane: SketchPlane, area: Area) -> np.ndarray:
    """An area as triangles in the world, (N, 3, 3), its holes left open."""
    points, polys = vtkPoints(), vtkCellArray()
    for ring in (area.outline, *area.holes):
        first = points.GetNumberOfPoints()
        polys.InsertNextCell(len(ring))
        for i, (u, v) in enumerate(ring):
            points.InsertNextPoint(u, v, 0.0)
            polys.InsertCellPoint(first + i)
    flat = vtkPolyData()
    flat.SetPoints(points)
    flat.SetLines(_closed(polys))
    cutter = vtkContourTriangulator()
    cutter.SetInputData(flat)
    cutter.Update()
    out = cutter.GetOutput()
    if out.GetNumberOfPolys() == 0:
        return np.zeros((0, 3, 3))
    uv = vtk_to_numpy(out.GetPoints().GetData())[:, :2].astype(np.float64)
    cells = vtk_to_numpy(out.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return np.asarray(plane.to_world(uv), dtype=np.float64)[cells]


def _closed(rings: vtkCellArray) -> vtkCellArray:
    lines = vtkCellArray()
    at = vtk_to_numpy(rings.GetConnectivityArray())
    starts = vtk_to_numpy(rings.GetOffsetsArray())
    for a, b in zip(starts[:-1], starts[1:]):
        lines.InsertNextCell(int(b - a) + 1)
        for i in [*at[a:b], at[a]]:
            lines.InsertCellPoint(int(i))
    return lines


def area_words(sketch: Sketch, area: Area, units: DocumentUnits) -> str:
    only = sketch.entities.get(area.ids[0]) if len(area.ids) == 1 else None
    if isinstance(only, SketchCircle):
        return f"Inside of the circle, {short_length(units, 2 * only.radius)}"
    return f"Closed area, {short_area(units, area.mm2)}"


class PickModeMixin:
    """Part of ``CadMainWindow`` (see the module docstring)."""

    def _init_pick_mode(self) -> None:
        self._facts: ShapeFacts | None = None
        self._facts_of = None
        self._real_edges: frozenset[int] | None = None
        self._flat_of: dict[str, tuple[str, list[FlatArea]]] = {}
        self._sketch_areas: list[Area] | None = None
        self._sketch_turn: tuple[tuple[float, float], list[str | Area], int] | None = None
        self._sketch_mouse: tuple[float, float] | None = None
        self._key_typed_at = 0.0
        self.last_pick_list: QMenu | None = None
        self.viewport.pick_rule = self._pick_rule
        self.inspector.words_for = self.pick_words
        self.viewport.hovered.connect(self._show_pick_label)
        self.viewport.pick_list_requested.connect(self.pick_list_display)

    # -- what can be picked --------------------------------------------------------------------------------------------

    def _shape_in_view(self):
        """The shape behind the mesh that is loaded in the view."""
        if self._pick_model_loaded:
            session = self.tool_session if self.sketch_state == "tool" else self.feature_session
            return session.pick_shape() if session is not None else None
        return self._last_build.shape if self._last_build is not None else None

    def _shape_facts(self) -> ShapeFacts | None:
        shape = self._shape_in_view()
        if shape is None:
            return None
        if self._facts is None or not shape.IsEqual(self._facts_of):
            self._facts, self._facts_of, self._real_edges = ShapeFacts(shape), shape, None
        return self._facts

    def _edges_in_view(self) -> frozenset[int]:
        """Every edge but the seams of round faces, which nobody means."""
        if self._real_edges is None:
            self._real_edges = frozenset(pickable_edge_indices(self._facts_of))
        return self._real_edges

    def _pick_rule(self) -> PickRule:
        try:
            return self._rule_now()
        except Exception:  # a part the kernel cannot describe can still be clicked
            log_handled_exception("Finding out what can be picked failed")
            return PickRule()

    def _rule_now(self) -> PickRule:
        facts = self._shape_facts()
        if facts is None:
            return PickRule(sketches=self.sketch_state == "idle")
        rims = tuple((r.edges, r.walls, r.inside) for r in facts.rims)
        real = self._edges_in_view()
        needs = self.pick_needs()

        def edge(index: int, curves: Sequence[str]) -> bool:
            info = facts.edge(index) if index in real else None
            return info is not None and info.curve_type in curves

        def usable(kind: str, i: int) -> bool:
            if needs is None:
                return False
            if needs == FLAT_FACE:
                return kind == "face" and facts.face(i).kind == FLAT
            if needs == ROUND_WALL:
                return kind == "face" and facts.face(i).kind in (HOLE, ROD)
            if needs == TOOL_NEEDS["linear_pattern"]:
                return kind == "edge" and edge(i, (LINE,))
            if needs == TOOL_NEEDS["circular_pattern"]:
                return kind == "edge" and edge(i, (LINE, CIRCLE))
            return kind == "face" or i in real

        session = self.feature_session
        if self.sketch_state == "feature" and session is not None and session.kind == "hole" and not self.hole_picking_face:
            place = session.placement
            return PickRule(lambda kind, i: place is not None and kind == "face" and i == place.face_index, needs or "")
        return PickRule(usable, needs or "", bool(needs), rims, self.sketch_state == "idle")

    def pick_needs(self) -> str | None:
        """What the open tool wants to be clicked ("a flat face"); "": anything; None: nothing."""
        state = self.sketch_state
        if state in ("pick_face", "lay_flat"):
            return FLAT_FACE
        if state == "tool" and self.tool_session is not None:
            return None if self.tool_session.kind == "move" else TOOL_NEEDS.get(self.tool_session.kind, "")
        if state == "feature" and self.feature_session is not None:
            kind = self.feature_session.kind
            if self.feature_picking_face or (kind == "hole" and self.hole_picking_face):
                return FLAT_FACE
            if kind == "hole":
                return "the face you picked"
            return "" if kind in ("fillet", "chamfer") else None
        return ""

    # -- what it is called ---------------------------------------------------------------------------------------------

    def pick_words(self, kind: str, index: int) -> str:
        """``Hole, 6.5 mm`` / ``Edge, 40 mm`` / ``Flat face``."""
        units = self.document.units
        if kind == "sketch":
            flat = self.viewport.flat_areas[index]
            return f"{flat.name}, {short_area(units, flat.area.mm2)}"
        facts = self._shape_facts()
        if facts is None:
            return ""
        if kind == "face":
            face = facts.face(index)
            r = face.radius_mm or 0.0
            return {
                FLAT: "Flat face",
                HOLE: f"Hole, {short_length(units, 2 * r)}",
                ROD: f"Round side, {short_length(units, 2 * r)}",
                ROUND: f"{'Round inside corner' if face.inside else 'Rounded side'}, R {short_length(units, r)}",
                CONE: "Slanted round face",
                BALL: f"Ball face, R {short_length(units, r)}",
                RING: f"Rounded rim, R {short_length(units, r)}",
            }.get(face.kind, "Curved face")
        info = facts.edge(index)
        if info is None:
            return "Edge"
        if info.curve_type == CIRCLE and info.radius_mm is not None:
            around = [facts.face(f) for f in facts.faces_of_edge[index]]
            size = short_length(units, 2 * info.radius_mm)
            if any(f.kind == HOLE and abs((f.radius_mm or 0.0) - info.radius_mm) < 1e-3 for f in around):
                return f"Rim of the hole, {size}"
            closed = max(abs(a - b) for a, b in zip(info.start_mm, info.end_mm)) < 1e-6
            return f"Round edge, {size}" if closed else f"Round edge, R {short_length(units, info.radius_mm)}"
        return f"{'Edge' if info.curve_type == LINE else 'Curved edge'}, {short_length(units, info.length_mm)}"

    def _pick_label(self, sel: SelectionInfo) -> str:
        if sel.kind == "none":
            needs = self.pick_needs()
            if not needs or sel.display_xy is None:
                return ""
            there = self.viewport.things_at(*sel.display_xy, strict=False)
            return f"Click {needs}" if there.sure else ""
        text = self.pick_words(sel.kind, sel.entity_id)
        session = self.feature_session
        if self.sketch_state == "feature" and session is not None and session.kind in ("fillet", "chamfer") and sel.kind == "face":
            text += ": all its edges"
        elif sel.kind == "edge" and sel.entity_id in self.viewport.picked_edges:
            text += ": click to remove"
        return text + self._turn_words(self.viewport.choice())

    def _turn_words(self, choice: tuple[int, int] | None) -> str:
        return "" if choice is None or choice[1] < 2 else f"   {choice[0]} of {choice[1]}, {self.next_key_text()}: next" if self.next_key_text() else f"   {choice[0]} of {choice[1]}"

    def next_key_text(self) -> str:
        return key_words(self.keymap.key("next_thing"))

    def _show_pick_label(self, sel: SelectionInfo) -> None:
        if self.sketch_state == "editing":  # the sketch has its own; it goes when the mouse has left the view
            if self.viewport.mouse_at is None and sel.display_xy is None:
                self._leave_sketch()
            return
        text = ""
        if sel.display_xy is not None:
            try:
                text = self._pick_label(sel)
            except Exception:
                log_handled_exception("Naming what is under the mouse failed")
        self.hover_tip_text = text
        if text:
            self.hover_tip.show_at(text, self.viewport.widget_point(*sel.display_xy))
        else:
            self.hover_tip.hide()

    def _leave_sketch(self) -> None:
        """The mouse is not on the sketch any more: nothing is lit up or named there."""
        self._sketch_mouse = None
        self.hover_tip_text = ""
        self.hover_tip.hide()
        self.sketch_overlay.set_hover_glyph(None)
        if self.sketch_tools.tool == SELECT and self.constraint_pick is None and self.sketch_session is not None:
            self.sketch_overlay.set_preview(self.sketch_session, self._select_preview(None), marker_half_mm=1.0)
            self.viewport.render()

    # -- things that overlap -------------------------------------------------------------------------------------------

    def next_under_mouse(self, step: int = 1) -> bool:
        """The next thing under the mouse, in the part or in the open sketch."""
        if self.sketch_state == "editing":
            return self._next_in_sketch(step)
        return self.viewport.next_thing(step)

    def note_key(self) -> None:
        self._key_typed_at = time.monotonic()

    def next_key_wanted(self, focus: QWidget | None) -> bool:
        """Is the "next" key meant for the part? In a number box only when the mouse was the last thing that was used; a text is
        never disturbed."""
        if QApplication.activePopupWidget() is not None or QApplication.activeModalWidget() is not None:
            return False
        if isinstance(focus, QComboBox) and focus.isEditable():
            return False
        if isinstance(focus, (QTextEdit, QPlainTextEdit)) or (isinstance(focus, QLineEdit) and not isinstance(focus.parent(), QAbstractSpinBox)):
            return False
        if self.sketch_state == "editing":
            return not isinstance(focus, (QLineEdit, QAbstractSpinBox)) and self._sketch_mouse is not None
        return self.viewport.mouse_at is not None and self.viewport.mouse_moved_at > self._key_typed_at

    def pick_list_display(self, x: float, y: float) -> None:
        """Right click (no drag) on the part: a short list of everything under the mouse."""
        menu = self.build_pick_list(x, y)
        if menu is not None:
            menu.exec(self.viewport.vtk_widget.mapToGlobal(self.viewport.widget_point(x, y)))
            self.viewport.stop_hover()

    def build_pick_list(self, x: float, y: float) -> QMenu | None:
        if self.sketch_state == "editing":
            return None
        hits = self.viewport.things_at(x, y).hits
        menu = QMenu(self)
        if not hits:
            needs = self.pick_needs()
            head = menu.addAction(f"Nothing to pick here. Click {needs}" if needs else "Nothing to pick here")
            head.setEnabled(False)
        else:
            menu.addAction("Pick").setEnabled(False)
        for hit in hits[:9]:
            act = menu.addAction(self.pick_words(hit.kind, hit.index))
            act.hovered.connect(lambda h=hit: self.viewport.point_out(h))
            act.triggered.connect(lambda _=False, h=hit: self.viewport.take(h, x, y))
        self.last_pick_list = menu
        return menu

    # -- finished sketches in the 3D view ------------------------------------------------------------------------------

    def _areas_of(self, feat) -> list[FlatArea]:
        """The closed areas of a finished sketch, found again only when it changed."""
        key = repr(feat.to_dict())
        if feat.id not in self._flat_of or self._flat_of[feat.id][0] != key:
            try:
                areas = [FlatArea(feat.id, feat.name, feat.plane, a, flat_triangles(feat.plane, a)) for a in closed_areas(feat.sketch)]
            except Exception:
                log_handled_exception("Finding the closed areas of a sketch failed")
                areas = []
            self._flat_of[feat.id] = (key, areas)
        return self._flat_of[feat.id][1]

    def _sketch_picked(self, index: int) -> None:
        """A click inside a finished sketch: it is the chosen step, so Extrude and Revolve use it."""
        flat = self.viewport.flat_areas[index]
        item = self.feature_tree.item_for_feature(flat.feature_id)
        if item is not None:
            self.feature_tree.tree.setCurrentItem(item)
        self._on_feature_selected(flat.feature_id)
        self._status_label.setText(f"{flat.name} is chosen: Extrude and Revolve use it.")

    # -- the open sketch -----------------------------------------------------------------------------------------------

    def sketch_areas(self) -> list[Area]:
        if self._sketch_areas is None:
            self._sketch_areas = closed_areas(self.sketch_session.sketch) if self.sketch_session is not None else []
        return self._sketch_areas

    def sketch_targets(self, uv: tuple[float, float], tol: float) -> list[str | Area]:
        """What a Select click at ``uv`` can mean, the likeliest first: a point, a line, the closed area around it."""
        session = self.sketch_session
        assert session is not None
        area = area_at(self.sketch_areas(), uv)
        line_reach = tol if area is None else min(tol, _LINE_SHARE * area.half_width_mm)
        out: list[str | Area] = []
        point_reach = 0.6 * tol
        if area is not None:
            point_reach = min(point_reach, max(_POINT_SHARE * area.half_width_mm, 0.1 * tol))
        point = session.nearest_point(uv, point_reach)
        if point is not None:
            out.append(point[0])
        line = session.nearest_entity(uv, line_reach)
        if line is not None:
            out.append(line)
        around = sorted((a for a in self.sketch_areas() if a.holds(uv)), key=lambda a: a.mm2)
        out += around
        # what is a bit further away, or under something else: only with the "next" key
        far = session.nearest_point(uv, 0.6 * tol)
        near = sorted((d, e) for e in session.sketch.entities if (d := session.distance_to(e, uv)) <= tol)
        for more in ([far[0]] if far is not None else []) + [e for _d, e in near]:
            if more not in out:
                out.append(more)
        return out

    def sketch_target(self, uv: tuple[float, float], tol: float, x: float, y: float) -> str | Area | None:
        """What a Select click picks: the first of ``sketch_targets``, or the one chosen with the "next" key."""
        turn = self._sketch_turn
        if turn is not None and max(abs(turn[0][0] - x), abs(turn[0][1] - y)) <= 6.0 * self.viewport._pixel_ratio():
            return turn[1][turn[2]]
        self._sketch_turn = None
        targets = self.sketch_targets(uv, tol)
        return targets[0] if targets else None

    def _next_in_sketch(self, step: int) -> bool:
        if self._sketch_mouse is None or self.sketch_tools.tool != "select" or self.constraint_pick is not None:
            return False
        x, y = self._sketch_mouse
        uv = self.sketch_uv(x, y)
        if uv is None:
            return False
        self.sketch_target(uv, self._tolerance_mm(x, y), x, y)  # forgets one that was chosen somewhere else
        at, targets, k = self._sketch_turn or ((x, y), self.sketch_targets(uv, self._tolerance_mm(x, y)), 0)
        if len(targets) < 2:
            return False
        self._sketch_turn = (at, targets, (k + step) % len(targets))
        self.sketch_hover_display(x, y)
        return True

    def sketch_turn_words(self) -> str:
        turn = self._sketch_turn
        return "" if turn is None else self._turn_words((turn[2] + 1, len(turn[1])))

    def can_use_in_sketch(self, ref: str | None) -> bool:
        """Does the open modify tool take this? (Mirror needs a line.)"""
        return self.sketch_tools.tool != "mirror" or isinstance(self.sketch_session.sketch.entities.get(ref), SketchLine)

    # -- keys ----------------------------------------------------------------------------------------------------------

    def _pick_key(self, event) -> bool:
        """The "next" key, Space at first (from the window's event filter): True when it was used here. With Shift it goes back."""
        wanted, pressed = QKeySequence(self.keymap.key("next_thing")), event.keyCombination().toCombined()
        shift = int(Qt.KeyboardModifier.ShiftModifier.value)
        if wanted.isEmpty() or pressed not in (wanted[0].toCombined(), wanted[0].toCombined() | shift):
            if event.type() == QEvent.Type.KeyPress and event.key() not in (Qt.Key.Key_Shift, Qt.Key.Key_Control, Qt.Key.Key_Alt, Qt.Key.Key_Meta):
                self.note_key()
            return False
        if not self.next_key_wanted(QApplication.focusWidget()):
            return False
        if event.type() == QEvent.Type.ShortcutOverride:
            event.accept()
            return True
        return self.next_under_mouse(1 if pressed == wanted[0].toCombined() else -1)
