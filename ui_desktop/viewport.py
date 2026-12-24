"""Hardware-accelerated VTK 9.6 OpenGL 3D CAD viewport for PySide6."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import vtkmodules.qt

vtkmodules.qt.PyQtImpl = "PySide6"

import vtkmodules.vtkInteractionStyle  # noqa: F401,E402
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401,E402
from PySide6.QtCore import QEvent, QPoint, QTimer, Signal  # noqa: E402
from PySide6.QtWidgets import QVBoxLayout, QWidget  # noqa: E402
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor  # noqa: E402
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray  # noqa: E402
from vtkmodules.vtkCommonCore import vtkPoints  # noqa: E402
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData  # noqa: E402
from vtkmodules.vtkFiltersSources import vtkConeSource, vtkLineSource  # noqa: E402
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera  # noqa: E402
from vtkmodules.vtkRenderingAnnotation import vtkAxesActor  # noqa: E402
from vtkmodules.vtkRenderingCore import (  # noqa: E402
    vtkActor,
    vtkPolyDataMapper,
    vtkRenderer,
)
from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget  # noqa: E402

from cad_core.modeling.feature_edit import arrow_hit
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.model_picking import pick_edge, pick_face
from cad_core.sketch.picking import CameraState
from cad_core.tessellation import DisplayMesh
from cad_core.units import MM_PER_INCH, Unit


def fill_polyline_polydata(
    poly: vtkPolyData, polylines: list[np.ndarray], vertices: np.ndarray | None = None
) -> None:
    """Replace ``poly``'s contents with world polylines (each (N, 3), N >= 2) and optional vertex points."""
    pts = vtkPoints()
    lines = vtkCellArray()
    verts = vtkCellArray()
    idx = 0
    for pl in polylines:
        arr = np.asarray(pl, dtype=np.float64)
        if arr.ndim != 2 or len(arr) < 2:
            continue
        lines.InsertNextCell(len(arr))
        for p in arr:
            pts.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))
            lines.InsertCellPoint(idx)
            idx += 1
    if vertices is not None:
        for p in np.asarray(vertices, dtype=np.float64).reshape(-1, 3):
            pts.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))
            verts.InsertNextCell(1)
            verts.InsertCellPoint(idx)
            idx += 1
    poly.SetPoints(pts)
    poly.SetLines(lines)
    poly.SetVerts(verts)
    poly.Modified()


def fill_triangles_polydata(poly: vtkPolyData, corners: np.ndarray) -> None:
    """Replace ``poly``'s contents with loose triangles, (N, 3, 3)."""
    points, cells = vtkPoints(), vtkCellArray()
    n = len(corners)
    if n:
        points.SetData(numpy_to_vtk(np.ascontiguousarray(corners, dtype=np.float64).reshape(-1, 3), deep=True))
        threes = np.insert(np.arange(3 * n, dtype=np.int64).reshape(-1, 3), 0, 3, axis=1)
        cells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(np.ascontiguousarray(threes.ravel()), deep=True))
    poly.SetPoints(points)
    poly.SetPolys(cells)
    poly.Modified()


def fill_mesh_polydata(face_poly: vtkPolyData, edge_poly: vtkPolyData, mesh: DisplayMesh) -> None:
    """Upload a DisplayMesh's triangles (with a ``FaceId`` cell array) and B-Rep edges (``EdgeId``) to polydata."""
    # Upload faces
    if len(mesh.vertices) > 0 and len(mesh.triangles) > 0:
        v_vtk = vtkPoints()
        v_vtk.SetData(numpy_to_vtk(np.ascontiguousarray(mesh.vertices, dtype=np.float64), deep=True))
        face_poly.SetPoints(v_vtk)

        n_tri = len(mesh.triangles)
        cells = np.empty((n_tri, 4), dtype=np.int64)
        cells[:, 0] = 3
        cells[:, 1:] = mesh.triangles
        vtk_cells = vtkCellArray()
        vtk_cells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(np.ascontiguousarray(cells.ravel()), deep=True))
        face_poly.SetPolys(vtk_cells)

        fids_arr = numpy_to_vtk(np.ascontiguousarray(mesh.face_ids, dtype=np.int32), deep=True)
        fids_arr.SetName("FaceId")
        face_poly.GetCellData().AddArray(fids_arr)
    else:
        face_poly.SetPoints(vtkPoints())
        face_poly.SetPolys(vtkCellArray())

    face_poly.Modified()

    # Upload B-Rep edges
    if len(mesh.edge_points) > 0 and len(mesh.edge_lines) > 0:
        ep_vtk = vtkPoints()
        ep_vtk.SetData(numpy_to_vtk(np.ascontiguousarray(mesh.edge_points, dtype=np.float64), deep=True))
        edge_poly.SetPoints(ep_vtk)

        n_lines = len(mesh.edge_lines)
        lcells = np.empty((n_lines, 3), dtype=np.int64)
        lcells[:, 0] = 2
        lcells[:, 1:] = mesh.edge_lines
        vtk_lcells = vtkCellArray()
        vtk_lcells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(np.ascontiguousarray(lcells.ravel()), deep=True))
        edge_poly.SetLines(vtk_lcells)

        eids_arr = numpy_to_vtk(np.ascontiguousarray(mesh.edge_ids, dtype=np.int32), deep=True)
        eids_arr.SetName("EdgeId")
        edge_poly.GetCellData().AddArray(eids_arr)
    else:
        edge_poly.SetPoints(vtkPoints())
        edge_poly.SetLines(vtkCellArray())

    edge_poly.Modified()


#: Preview tint of the candidate model while a solid feature is edited, by operation
PREVIEW_TINTS: dict[str, tuple[float, float, float]] = {
    "add": (0.45, 0.80, 0.58),
    "cut": (0.93, 0.56, 0.42),
    "new_body": (0.72, 0.62, 0.95),
    "modify": (0.36, 0.78, 0.80),  # Phase 3B run 2: fillet / chamfer
}
#: Phase 3B run 2: edges picked for a fillet / chamfer (several at once) and the edge under the cursor
PICKED_EDGE_COLOR = (1.0, 0.30, 0.68)
HOVER_EDGE_COLOR = (1.0, 0.90, 0.25)
#: Mouse moves are coalesced: the hover pick runs at most once per this many ms
HOVER_PICK_MS = 30
#: Lines of an open tool (measured distance, pattern direction)
GUIDE_COLOR = (1.0, 0.82, 0.25)
MARK_COLOR = (0.93, 0.26, 0.21)  # places the print check found
BED_COLOR = (0.20, 0.42, 0.52)
BED_LINE_COLOR = (0.36, 0.58, 0.68)
BED_BELOW_MM = 0.02  # just under the part, or the two would flicker
LIT_COLOR = (1.0, 0.85, 0.1)  # the one that is selected in the list
#: An edge is picked within this many pixels: while only edges are picked, and while a click can also mean a face
EDGE_PICK_PX = 12.0
EDGE_OR_FACE_PICK_PX = 6.0
ARROW_COLOR = (1.0, 0.74, 0.15)
ARROW_HOVER_COLOR = (1.0, 0.95, 0.45)
ARROW_PICK_PX = 12.0


@dataclass(frozen=True, slots=True)
class SelectionInfo:
    """Emitted when the user picks an analytical B-Rep face or edge in the 3D viewport."""

    kind: str  # "face" | "edge" | "none"
    entity_id: int  # 0-based B-Rep face_index or edge_index (-1 if none)
    # Phase 3B run 2: where the click was (display pixels, VTK convention) and the picked world point (mm), when
    # known (hole centres are placed at the click)
    display_xy: tuple[float, float] | None = None
    world_mm: tuple[float, float, float] | None = None


class _CadInteractorStyle(vtkInteractorStyleTrackballCamera):
    """CAD navigation style: Left-click picks face/edge, Left/Right-drag orbits, Shift+drag/Middle-drag pans.

    In sketch mode the left button never orbits: a left click is forwarded as a sketch click and every
    mouse move as a sketch hover (display coordinates). The view stays normal to the sketch plane: right and
    middle drag pan (no orbit), the wheel zooms unless ``sketch_wheel_handler`` takes it (e.g. a polygon's
    side count), and a right click without a drag asks for the sketch context menu. A left drag
    (moved more than ``DRAG_THRESHOLD_PX``) is forwarded as press / drag / release instead of a click, and a
    double-click as ``sketch_double_clicked``. VTK's single-key bindings (wireframe, stereo, exit, ...) are
    off while sketching so typed HUD values and tool shortcuts never reach them.

    While a solid feature is edited (Phase 3B) the depth arrow can be grabbed: a left press on the arrow
    (``CadViewportWidget.arrow_hit_display``) is forwarded as ``arrow_pressed`` / ``arrow_dragged`` /
    ``arrow_released`` (display coordinates) instead of orbiting; a left drag anywhere else still orbits.

    Phase 3B run 2: while edges are picked for a fillet / chamfer (``CadViewportWidget.edge_hover_enabled``),
    mouse moves without a button pressed ask the viewport for a (coalesced) hover pick of the edge under the cursor.
    """

    DRAG_THRESHOLD_PX = 4.0

    def __init__(self, viewport: CadViewportWidget) -> None:
        super().__init__()
        self._vp = viewport
        self._press_pos: tuple[int, int] = (0, 0)
        self._left_down = False
        self._dragging = False
        self._right_press: tuple[int, int] | None = None
        self._arrow_drag = False
        self._arrow_last: tuple[float, float] = (0.0, 0.0)
        self.AddObserver("CharEvent", self._on_char)
        self.AddObserver("LeaveEvent", self._on_leave)
        self.AddObserver("MouseWheelForwardEvent", self._on_wheel_forward)
        self.AddObserver("MouseWheelBackwardEvent", self._on_wheel_backward)
        self.AddObserver("LeftButtonPressEvent", self._on_left_down)
        self.AddObserver("LeftButtonReleaseEvent", self._on_left_up)
        self.AddObserver("RightButtonPressEvent", self._on_right_down)
        self.AddObserver("RightButtonReleaseEvent", self._on_right_up)
        self.AddObserver("MiddleButtonPressEvent", self._on_middle_down)
        self.AddObserver("MiddleButtonReleaseEvent", self._on_middle_up)
        self.AddObserver("MouseMoveEvent", self._on_mouse_move)

    def _on_char(self, obj: object, event: str) -> None:
        if not self._vp.sketch_input_enabled:
            self.OnChar()

    def end_arrow_drag(self) -> None:
        """Finish an arrow drag whose release never arrived (left the view, lost focus): release where it was."""
        if self._arrow_drag:
            self._arrow_drag = False
            self._vp.arrow_released.emit(*self._arrow_last)

    def _on_leave(self, obj: object, event: str) -> None:
        self.end_arrow_drag()
        self.OnLeave()

    def _on_mouse_move(self, obj: object, event: str) -> None:
        if self._arrow_drag:
            x, y = self.GetInteractor().GetEventPosition()
            self._arrow_last = (float(x), float(y))
            self._vp.arrow_dragged.emit(float(x), float(y))
            return
        if self._vp.arrow_visible and not self._left_down:
            x, y = self.GetInteractor().GetEventPosition()
            self._vp.set_arrow_hover(self._vp.arrow_hit_display(float(x), float(y)))
        if self._vp.edge_hover_enabled and not self._left_down and self.GetState() == 0:
            x, y = self.GetInteractor().GetEventPosition()
            self._vp.queue_hover(float(x), float(y))
        if self._vp.sketch_input_enabled:
            inter = self.GetInteractor()
            x, y = inter.GetEventPosition()
            shift, ctrl = bool(inter.GetShiftKey()), bool(inter.GetControlKey())
            if self._left_down:
                if not self._dragging and math.hypot(x - self._press_pos[0], y - self._press_pos[1]) >= self.DRAG_THRESHOLD_PX:
                    self._dragging = True
                if self._dragging:
                    self._vp.sketch_dragged.emit(float(x), float(y), shift, ctrl)
                    return
            self._vp.sketch_hovered.emit(float(x), float(y), shift)
        self.OnMouseMove()

    def _on_left_down(self, obj: object, event: str) -> None:
        self.end_arrow_drag()  # a drag whose release was lost ends before anything new starts
        inter = self.GetInteractor()
        self._press_pos = inter.GetEventPosition()
        self._dragging = False
        if self._vp.sketch_input_enabled:
            x, y = self._press_pos
            if inter.GetRepeatCount() > 0:  # second press of a double-click: no click / drag follows
                self._left_down = False
                self._vp.sketch_double_clicked.emit(float(x), float(y))
                return
            self._left_down = True
            self._vp.sketch_pressed.emit(float(x), float(y), bool(inter.GetShiftKey()), bool(inter.GetControlKey()))
            return
        x, y = self._press_pos
        if self._vp.arrow_hit_display(float(x), float(y)):
            # a drag that starts on the depth arrow drags the arrow (no orbit, no pick)
            self._arrow_drag = True
            self._arrow_last = (float(x), float(y))
            self._vp.arrow_pressed.emit(float(x), float(y))
            return
        self._left_down = True
        self.OnLeftButtonDown()

    def _on_left_up(self, obj: object, event: str) -> None:
        inter = self.GetInteractor()
        pos = inter.GetEventPosition()
        if self._arrow_drag:
            self._arrow_drag = False
            self._vp.arrow_released.emit(float(pos[0]), float(pos[1]))
            return
        if self._vp.sketch_input_enabled:
            if self._left_down:
                self._left_down = False
                shift, ctrl = bool(inter.GetShiftKey()), bool(inter.GetControlKey())
                if self._dragging:
                    self._dragging = False
                    self._vp.sketch_released.emit(float(pos[0]), float(pos[1]), shift, ctrl)
                else:
                    self._vp.sketch_clicked.emit(float(pos[0]), float(pos[1]), shift, ctrl)
            return
        self.OnLeftButtonUp()
        if self._left_down:
            self._left_down = False
            dx = pos[0] - self._press_pos[0]
            dy = pos[1] - self._press_pos[1]
            if math.hypot(dx, dy) < 4.0:
                self._vp._handle_pick(pos[0], pos[1])

    def _on_wheel_forward(self, obj: object, event: str) -> None:
        handler = self._vp.sketch_wheel_handler
        if self._vp.sketch_input_enabled and handler is not None and handler(1):
            return
        self.OnMouseWheelForward()

    def _on_wheel_backward(self, obj: object, event: str) -> None:
        handler = self._vp.sketch_wheel_handler
        if self._vp.sketch_input_enabled and handler is not None and handler(-1):
            return
        self.OnMouseWheelBackward()

    def _on_right_down(self, obj: object, event: str) -> None:
        inter = self.GetInteractor()
        if self._vp.sketch_input_enabled:
            # the sketch view stays normal to the plane: right-drag pans; a click opens the context menu
            self._right_press = inter.GetEventPosition()
            self.StartPan()
            return
        if inter.GetShiftKey():
            self.StartPan()
        else:
            self.StartRotate()

    def _on_right_up(self, obj: object, event: str) -> None:
        self.EndPan()
        self.EndRotate()
        press, self._right_press = self._right_press, None
        if press is not None and self._vp.sketch_input_enabled:
            x, y = self.GetInteractor().GetEventPosition()
            if math.hypot(x - press[0], y - press[1]) < self.DRAG_THRESHOLD_PX:
                self._vp.sketch_context_requested.emit(float(x), float(y))

    def _on_middle_down(self, obj: object, event: str) -> None:
        inter = self.GetInteractor()
        if inter.GetControlKey():
            self.StartDolly()
        else:
            self.StartPan()

    def _on_middle_up(self, obj: object, event: str) -> None:
        self.EndPan()
        self.EndDolly()


class CadViewportWidget(QWidget):
    """Native hardware-accelerated OpenGL 3D CAD viewport."""

    entity_selected = Signal(object)  # emits SelectionInfo
    sketch_clicked = Signal(float, float, bool, bool)  # display x, y (VTK, origin bottom-left), shift, ctrl
    sketch_hovered = Signal(float, float, bool)  # display x, y, shift
    sketch_pressed = Signal(float, float, bool, bool)  # left press in sketch mode: x, y, shift, ctrl
    sketch_dragged = Signal(float, float, bool, bool)  # left-drag move (past the drag threshold)
    sketch_released = Signal(float, float, bool, bool)  # left release ending a drag
    sketch_double_clicked = Signal(float, float)  # display x, y
    sketch_context_requested = Signal(float, float)  # right click without a drag in sketch mode: x, y
    arrow_pressed = Signal(float, float)  # left press on the depth arrow (feature editing): display x, y
    arrow_dragged = Signal(float, float)  # mouse move while the arrow is held
    arrow_released = Signal(float, float)  # left release ending an arrow drag
    edge_hovered = Signal(int)  # Phase 3B run 2: edge under the cursor while picking edges (-1: none)
    selection_cleared = Signal()  # the face / edge selection highlight was removed

    def __init__(self, parent: QWidget | None = None, *, init_vtk: bool = True) -> None:
        super().__init__(parent)
        self._display_mesh: DisplayMesh | None = None
        self._display_mode: str = "shaded_edges"
        self._selection_mode: str = "auto"
        self._unit: Unit = Unit.MM
        self._initialized = False
        self.sketch_input_enabled = False
        # Sketch mode: (+1 / -1 wheel step) -> True when the step was used (then the view does not zoom)
        self.sketch_wheel_handler = None
        self._saved_camera: tuple | None = None
        self._sketch_plane: SketchPlane | None = None
        self.sketch_body_opacity = 0.25  # bodies while sketching ("Show bodies while sketching")
        self.show_bodies_while_sketching = True
        self.model_visible = True  # feature tree Hide / Show on the body

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.vtk_widget = QVTKRenderWindowInteractor(self)
        layout.addWidget(self.vtk_widget)

        self.renderer = vtkRenderer()
        self.renderer.SetBackground(0.11, 0.13, 0.16)
        self.renderer.SetBackground2(0.20, 0.24, 0.30)
        self.renderer.GradientBackgroundOn()
        self.vtk_widget.GetRenderWindow().AddRenderer(self.renderer)

        # Overlay layer drawn after the model with a cleared depth buffer and the same camera: sketch-mode
        # geometry stays visible even where it lies inside / under the solid.
        self.overlay_renderer = vtkRenderer()
        self.overlay_renderer.SetLayer(1)
        self.overlay_renderer.SetActiveCamera(self.renderer.GetActiveCamera())
        self.overlay_renderer.InteractiveOff()
        self.overlay_renderer.PreserveColorBufferOn()
        self.vtk_widget.GetRenderWindow().SetNumberOfLayers(2)
        self.vtk_widget.GetRenderWindow().AddRenderer(self.overlay_renderer)

        # Primary shaded B-Rep mesh actor
        self._face_poly = vtkPolyData()
        self._face_mapper = vtkPolyDataMapper()
        self._face_mapper.SetInputData(self._face_poly)
        self._face_mapper.ScalarVisibilityOff()
        self._face_actor = vtkActor()
        self._face_actor.SetMapper(self._face_mapper)
        fprop = self._face_actor.GetProperty()
        fprop.SetColor(0.62, 0.72, 0.84)
        fprop.SetAmbient(0.18)
        fprop.SetDiffuse(0.75)
        fprop.SetSpecular(0.32)
        fprop.SetSpecularPower(32.0)

        # Analytical B-Rep edge overlay actor
        self._edge_poly = vtkPolyData()
        self._edge_mapper = vtkPolyDataMapper()
        self._edge_mapper.SetInputData(self._edge_poly)
        self._edge_mapper.ScalarVisibilityOff()
        self._edge_actor = vtkActor()
        self._edge_actor.SetMapper(self._edge_mapper)
        eprop = self._edge_actor.GetProperty()
        eprop.SetColor(0.08, 0.10, 0.12)
        eprop.SetLineWidth(1.8)
        self._edge_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._edge_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-1, -1)

        # Face highlight actor (orange)
        self._hl_face_poly = vtkPolyData()
        self._hl_face_mapper = vtkPolyDataMapper()
        self._hl_face_mapper.SetInputData(self._hl_face_poly)
        self._hl_face_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._hl_face_mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2, -2)
        self._hl_face_actor = vtkActor()
        self._hl_face_actor.SetMapper(self._hl_face_mapper)
        self._hl_face_actor.GetProperty().SetColor(1.0, 0.55, 0.10)
        self._hl_face_actor.GetProperty().SetAmbient(0.35)
        self._hl_face_actor.GetProperty().SetDiffuse(0.8)
        self._hl_face_actor.VisibilityOff()

        # Edge highlight actor (cyan)
        self._hl_edge_poly = vtkPolyData()
        self._hl_edge_mapper = vtkPolyDataMapper()
        self._hl_edge_mapper.SetInputData(self._hl_edge_poly)
        self._hl_edge_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._hl_edge_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-3, -3)
        self._hl_edge_actor = vtkActor()
        self._hl_edge_actor.SetMapper(self._hl_edge_mapper)
        self._hl_edge_actor.GetProperty().SetColor(0.0, 0.90, 1.0)
        self._hl_edge_actor.GetProperty().SetLineWidth(4.0)
        self._hl_edge_actor.VisibilityOff()

        # XY Reference Grid
        self._grid_poly = vtkPolyData()
        self._grid_mapper = vtkPolyDataMapper()
        self._grid_mapper.SetInputData(self._grid_poly)
        self._grid_actor = vtkActor()
        self._grid_actor.SetMapper(self._grid_mapper)
        self._grid_actor.GetProperty().SetColor(0.30, 0.34, 0.40)
        self._grid_actor.GetProperty().SetOpacity(0.45)
        self._grid_actor.PickableOff()

        self.renderer.AddActor(self._grid_actor)
        self.renderer.AddActor(self._face_actor)
        self.renderer.AddActor(self._edge_actor)
        self.renderer.AddActor(self._hl_face_actor)
        self.renderer.AddActor(self._hl_edge_actor)

        # Finished sketches that no feature consumes yet (thin reference wires)
        self._ref_sketch_poly = vtkPolyData()
        self._ref_sketch_mapper = vtkPolyDataMapper()
        self._ref_sketch_mapper.SetInputData(self._ref_sketch_poly)
        self._ref_sketch_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._ref_sketch_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-2, -2)
        self._ref_sketch_actor = vtkActor()
        self._ref_sketch_actor.SetMapper(self._ref_sketch_mapper)
        # muted blue-grey: yellow is reserved for live sketch previews
        self._ref_sketch_actor.GetProperty().SetColor(0.70, 0.78, 0.90)
        self._ref_sketch_actor.GetProperty().SetLineWidth(1.4)
        self._ref_sketch_actor.PickableOff()
        self.renderer.AddActor(self._ref_sketch_actor)

        # Phase 3B: preview of a solid feature being edited (the candidate's whole model, tinted by operation);
        # the document's mesh stays loaded (and pickable) underneath and comes back when the preview ends.
        self._pv_face_poly = vtkPolyData()
        self._pv_face_mapper = vtkPolyDataMapper()
        self._pv_face_mapper.SetInputData(self._pv_face_poly)
        self._pv_face_mapper.ScalarVisibilityOff()
        self._pv_face_actor = vtkActor()
        self._pv_face_actor.SetMapper(self._pv_face_mapper)
        pprop = self._pv_face_actor.GetProperty()
        pprop.SetAmbient(0.2)
        pprop.SetDiffuse(0.75)
        pprop.SetSpecular(0.25)
        pprop.SetSpecularPower(24.0)
        self._pv_face_actor.PickableOff()
        self._pv_edge_poly = vtkPolyData()
        self._pv_edge_mapper = vtkPolyDataMapper()
        self._pv_edge_mapper.SetInputData(self._pv_edge_poly)
        self._pv_edge_mapper.ScalarVisibilityOff()
        self._pv_edge_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._pv_edge_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-1, -1)
        self._pv_edge_actor = vtkActor()
        self._pv_edge_actor.SetMapper(self._pv_edge_mapper)
        self._pv_edge_actor.GetProperty().SetColor(0.10, 0.12, 0.14)
        self._pv_edge_actor.GetProperty().SetLineWidth(1.5)
        self._pv_edge_actor.PickableOff()
        self._pv_face_actor.VisibilityOff()
        self._pv_edge_actor.VisibilityOff()
        self.renderer.AddActor(self._pv_face_actor)
        self.renderer.AddActor(self._pv_edge_actor)
        self.preview_active = False
        self.preview_operation = ""
        # Phase 3B run 2: the loaded (document / pick) model stays pickable under the preview. "" = no (the
        # Extrude / Revolve preview), "faces" = the model is hidden behind the preview but faces / edges can still
        # be clicked (hole placement), "edges" = also its edges are drawn over the preview (fillet / chamfer edge
        # picking: the result is shown tinted and every edge of the model you pick on stays visible on top).
        self.pick_model_mode = ""

        # Picked edges (several at once) and the edge under the cursor (fillet / chamfer)
        self._picked_edge_poly = vtkPolyData()
        self._picked_edge_mapper = vtkPolyDataMapper()
        self._picked_edge_mapper.SetInputData(self._picked_edge_poly)
        self._picked_edge_mapper.ScalarVisibilityOff()
        self._picked_edge_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._picked_edge_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-4, -4)
        self._picked_edge_actor = vtkActor()
        self._picked_edge_actor.SetMapper(self._picked_edge_mapper)
        self._picked_edge_actor.GetProperty().SetColor(*PICKED_EDGE_COLOR)
        self._picked_edge_actor.GetProperty().SetLineWidth(4.5)
        self._picked_edge_actor.PickableOff()
        self._picked_edge_actor.VisibilityOff()
        self._hover_edge_poly = vtkPolyData()
        self._hover_edge_mapper = vtkPolyDataMapper()
        self._hover_edge_mapper.SetInputData(self._hover_edge_poly)
        self._hover_edge_mapper.ScalarVisibilityOff()
        self._hover_edge_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._hover_edge_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-5, -5)
        self._hover_edge_actor = vtkActor()
        self._hover_edge_actor.SetMapper(self._hover_edge_mapper)
        self._hover_edge_actor.GetProperty().SetColor(*HOVER_EDGE_COLOR)
        self._hover_edge_actor.GetProperty().SetLineWidth(3.5)
        self._hover_edge_actor.PickableOff()
        self._hover_edge_actor.VisibilityOff()
        self.renderer.AddActor(self._picked_edge_actor)
        self.renderer.AddActor(self._hover_edge_actor)
        self.picked_edges: tuple[int, ...] = ()
        self.hover_edge: int | None = None
        self.edge_hover_enabled = False
        # edges the hover may highlight (None: every edge); e.g. no seams while picking fillet / chamfer edges
        self.hover_edge_filter: frozenset[int] | None = None
        self._hover_pos: tuple[float, float] | None = None
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(HOVER_PICK_MS)
        self._hover_timer.timeout.connect(self._flush_hover)

        # Depth arrow (extrude distance handle), drawn on the overlay layer so the solid never hides it
        self._arrow_line = vtkLineSource()
        self._arrow_cone = vtkConeSource()
        self._arrow_cone.SetResolution(24)
        self._arrow_line_actor = vtkActor()
        lm = vtkPolyDataMapper()
        lm.SetInputConnection(self._arrow_line.GetOutputPort())
        self._arrow_line_actor.SetMapper(lm)
        self._arrow_line_actor.GetProperty().SetLineWidth(4.0)
        self._arrow_cone_actor = vtkActor()
        cm = vtkPolyDataMapper()
        cm.SetInputConnection(self._arrow_cone.GetOutputPort())
        self._arrow_cone_actor.SetMapper(cm)
        for act in (self._arrow_line_actor, self._arrow_cone_actor):
            act.GetProperty().SetColor(*ARROW_COLOR)
            act.GetProperty().SetAmbient(0.5)
            act.PickableOff()
            act.VisibilityOff()
            self.overlay_renderer.AddActor(act)
        self.arrow_visible = False
        self.arrow_hovered = False
        self.arrow_start: tuple[float, float, float] | None = None
        self.arrow_end: tuple[float, float, float] | None = None

        # Lines of an open tool that run inside the body (measured distance, pattern direction): on the overlay layer
        self._guide_poly = vtkPolyData()
        guide_mapper = vtkPolyDataMapper()
        guide_mapper.SetInputData(self._guide_poly)
        self._guide_actor = vtkActor()
        self._guide_actor.SetMapper(guide_mapper)
        self._guide_actor.GetProperty().SetColor(*GUIDE_COLOR)
        self._guide_actor.GetProperty().SetLineWidth(3.0)
        self._guide_actor.GetProperty().SetPointSize(9.0)
        self._guide_actor.GetProperty().LightingOff()
        self._guide_actor.PickableOff()
        self._guide_actor.VisibilityOff()
        self.overlay_renderer.AddActor(self._guide_actor)

        self._make_print_marks()
        self._make_bed()
        self._rebuild_grid()

        self._style = _CadInteractorStyle(self)
        self.vtk_widget.installEventFilter(self)  # focus-out ends a stuck arrow drag
        self._interactor = self.vtk_widget.GetRenderWindow().GetInteractor()
        self._interactor.SetInteractorStyle(self._style)

        self._axes_widget: vtkOrientationMarkerWidget | None = None
        if init_vtk:
            self.initialize_interactor()

    def initialize_interactor(self) -> None:
        if self._initialized:
            return
        self._interactor.Initialize()
        axes = vtkAxesActor()
        axes.SetTotalLength(1.0, 1.0, 1.0)
        axes.SetShaftTypeToCylinder()
        widget = vtkOrientationMarkerWidget()
        widget.SetOrientationMarker(axes)
        widget.SetInteractor(self._interactor)
        widget.SetViewport(0.0, 0.0, 0.16, 0.16)
        widget.EnabledOn()
        widget.InteractiveOff()
        self._axes_widget = widget
        self._initialized = True
        self.set_view_preset("iso")

    def _grid_step(self) -> float:
        return 10.0 if self._unit == Unit.MM else MM_PER_INCH * 0.5

    def _rebuild_grid(self, half_extent_mm: float = 120.0) -> None:
        step = self._grid_step()
        n_steps = max(4, int(math.ceil(half_extent_mm / step)))
        extent = n_steps * step

        pts = vtkPoints()
        lines = vtkCellArray()
        idx = 0
        for i in range(-n_steps, n_steps + 1):
            coord = i * step
            pts.InsertNextPoint(coord, -extent, 0.0)
            pts.InsertNextPoint(coord, extent, 0.0)
            lines.InsertNextCell(2)
            lines.InsertCellPoint(idx)
            lines.InsertCellPoint(idx + 1)
            idx += 2

            pts.InsertNextPoint(-extent, coord, 0.0)
            pts.InsertNextPoint(extent, coord, 0.0)
            lines.InsertNextCell(2)
            lines.InsertCellPoint(idx)
            lines.InsertCellPoint(idx + 1)
            idx += 2

        self._grid_poly.SetPoints(pts)
        self._grid_poly.SetLines(lines)
        self._grid_poly.Modified()

    # ------------------------------------------------------------------
    # Sketch-mode support
    # ------------------------------------------------------------------

    def _pixel_ratio(self) -> float:
        return float(self.vtk_widget.devicePixelRatioF()) if hasattr(self.vtk_widget, "devicePixelRatioF") else 1.0

    def display_size(self) -> tuple[int, int]:
        """Viewport size in display (device) pixels, the space interactor event positions live in."""
        w, h = (int(v) for v in self.vtk_widget.GetRenderWindow().GetSize())
        if self._initialized and w > 0 and h > 0:
            return w, h
        ratio = self._pixel_ratio()
        return max(1, int(round(self.vtk_widget.width() * ratio))), max(1, int(round(self.vtk_widget.height() * ratio)))

    def widget_point(self, x: float, y: float) -> QPoint:
        """Widget pixel (origin top-left) of display pixel ``x, y``, for placing Qt widgets over the 3D view.

        On a scaled desktop (e.g. 1.45x) a widget pixel is larger than a display pixel."""
        w, h = self.display_size()
        across, down = self.vtk_widget.width() / w, self.vtk_widget.height() / h
        return QPoint(int(round(x * across)), int(round(self.vtk_widget.height() - 1 - y * down)))

    def camera_state(self) -> CameraState:
        """Snapshot of the active VTK camera for GUI-free ray picking (``cad_core.sketch.picking``)."""
        cam = self.renderer.GetActiveCamera()
        w, h = self.display_size()
        return CameraState(
            position=tuple(float(v) for v in cam.GetPosition()),  # type: ignore[arg-type]
            focal_point=tuple(float(v) for v in cam.GetFocalPoint()),  # type: ignore[arg-type]
            view_up=tuple(float(v) for v in cam.GetViewUp()),  # type: ignore[arg-type]
            width_px=w,
            height_px=h,
            parallel=bool(cam.GetParallelProjection()),
            parallel_scale=float(cam.GetParallelScale()),
            view_angle_deg=float(cam.GetViewAngle()),
        )

    def begin_sketch_view(self, plane: SketchPlane, center_uv: tuple[float, float], half_extent_mm: float) -> None:
        """Save the camera, then look straight at ``plane`` (parallel projection, plane +Y up)."""
        cam = self.renderer.GetActiveCamera()
        if self._saved_camera is None:
            self._saved_camera = (
                cam.GetPosition(),
                cam.GetFocalPoint(),
                cam.GetViewUp(),
                cam.GetParallelProjection(),
                cam.GetParallelScale(),
            )
        self._sketch_plane = plane
        self._aim_at_plane(plane, center_uv, max(float(half_extent_mm), 5.0))
        self._grid_actor.VisibilityOff()
        self.sketch_input_enabled = True
        self._apply_body_display()
        self.clear_selection()
        self._render()

    def _aim_at_plane(self, plane: SketchPlane, center_uv: tuple[float, float], half: float) -> None:
        cam = self.renderer.GetActiveCamera()
        pos, focal, up = plane.camera_pose(center_uv, distance=4.0 * half + 500.0)
        cam.SetFocalPoint(*focal)
        cam.SetPosition(*pos)
        cam.SetViewUp(*up)
        cam.OrthogonalizeViewUp()
        cam.ParallelProjectionOn()
        cam.SetParallelScale(half)
        self.renderer.ResetCameraClippingRange()

    def look_at_plane(self) -> bool:
        """Sketch mode "Look At": view straight down the sketch plane normal (plane +Y up), keeping the
        current zoom and the point at the centre of the view."""
        plane = self._sketch_plane
        if plane is None:
            return False
        cam = self.renderer.GetActiveCamera()
        u, v = (float(c) for c in np.asarray(plane.to_local(np.asarray([cam.GetFocalPoint()]))).reshape(-1)[:2])
        self._aim_at_plane(plane, (u, v), max(float(cam.GetParallelScale()), 1.0))
        self._render()
        return True

    def view_is_normal_to_sketch(self, tol: float = 1e-6) -> bool:
        plane = self._sketch_plane
        if plane is None:
            return False
        dop = np.asarray(self.renderer.GetActiveCamera().GetDirectionOfProjection(), dtype=float)
        return bool(np.allclose(dop, -np.asarray(plane.normal, dtype=float), atol=tol))

    def set_show_bodies_while_sketching(self, show: bool) -> None:
        self.show_bodies_while_sketching = bool(show)
        self._apply_body_display()
        self._render()

    def set_model_visible(self, visible: bool) -> None:
        """Hide / Show the body (a hidden body is not drawn and cannot be picked)."""
        self.model_visible = bool(visible)
        if not visible:
            self.clear_selection()
        self._apply_body_display()
        if self._display_mesh is not None:  # picked / hovered edges follow the body
            self._picked_edge_actor.SetVisibility(1 if visible and self.picked_edges else 0)
            self._hover_edge_actor.SetVisibility(1 if visible and self.hover_edge is not None else 0)
        self._render()

    @property
    def model_drawn(self) -> bool:
        """The body is loaded and its faces or edges are drawn right now."""
        return self.has_model and bool(self._face_actor.GetVisibility() or self._edge_actor.GetVisibility())

    def _apply_body_display(self) -> None:
        """Model visibility for the current mode: display mode, sketch dimming / hiding."""
        sketching = self.sketch_input_enabled
        faces_on = self._display_mode in ("shaded_edges", "shaded")
        edges_on = self._display_mode in ("shaded_edges", "wireframe")
        if self.pick_model_mode == "edges":
            edges_on = True  # fillet / chamfer edge picking: the edges are drawn (and pickable) in every mode
        if (sketching and not self.show_bodies_while_sketching) or not self.model_visible:
            faces_on = edges_on = False
        preview = self.preview_active and self.model_visible  # a hidden body stays hidden in the preview too
        self._pv_face_actor.SetVisibility(1 if preview and self._display_mode != "wireframe" else 0)
        self._pv_edge_actor.SetVisibility(1 if preview and self._display_mode != "shaded" else 0)
        if self.preview_active:  # the candidate's model replaces the document's on screen
            faces_on = False
            # fillet / chamfer edge picking: the pick model's edges stay on top of the tinted result
            edges_on = edges_on and self.pick_model_mode == "edges"
        self._face_actor.SetVisibility(1 if faces_on else 0)
        self._edge_actor.SetVisibility(1 if edges_on else 0)
        self._face_actor.GetProperty().SetOpacity(self.sketch_body_opacity if sketching else 1.0)
        self._edge_actor.GetProperty().SetOpacity(0.35 if sketching else 1.0)
        self._show_print_marks()

    def end_sketch_view(self) -> None:
        """Leave sketch mode: restore the saved camera, the world grid and the opaque model."""
        self.sketch_input_enabled = False
        self._sketch_plane = None
        cam = self.renderer.GetActiveCamera()
        if self._saved_camera is not None:
            pos, focal, up, parallel, scale = self._saved_camera
            cam.SetPosition(*pos)
            cam.SetFocalPoint(*focal)
            cam.SetViewUp(*up)
            cam.SetParallelProjection(parallel)
            cam.SetParallelScale(scale)
            self._saved_camera = None
        self._grid_actor.VisibilityOn()
        self._apply_body_display()
        self.renderer.ResetCameraClippingRange()
        self._render()

    def set_reference_sketches(self, polylines_world: list[np.ndarray]) -> None:
        """Show finished sketch curves (world (N, 3) polylines) as thin reference wires."""
        fill_polyline_polydata(self._ref_sketch_poly, polylines_world)
        self._render()

    # ------------------------------------------------------------------
    # The printer bed
    # ------------------------------------------------------------------

    def _make_bed(self) -> None:
        """A plate with lines on it, seen through from below; it takes the place of the grid."""
        self.bed: tuple[tuple[float, float, float], tuple[float, float]] | None = None
        self._bed_poly, self._bed_line_poly = vtkPolyData(), vtkPolyData()
        self._bed_actors = []
        for poly, color, opacity in ((self._bed_poly, BED_COLOR, 0.35), (self._bed_line_poly, BED_LINE_COLOR, 0.8)):
            mapper, actor = vtkPolyDataMapper(), vtkActor()
            mapper.SetInputData(poly)
            actor.SetMapper(mapper)
            prop = actor.GetProperty()
            prop.SetColor(*color)
            prop.SetOpacity(opacity)
            prop.LightingOff()
            actor.PickableOff()
            actor.VisibilityOff()
            self.renderer.AddActor(actor)
            self._bed_actors.append(actor)

    def set_bed(self, middle: tuple[float, float, float] | None, size: tuple[float, float] = (0.0, 0.0)) -> None:
        """Draw a bed of ``size`` mm (X, Y) whose top has its ``middle`` there, or none."""
        self.bed = None if middle is None else (middle, size)
        if middle is not None:
            half, z = 0.5 * np.array(size), middle[2] - BED_BELOW_MM
            corners = np.array([[middle[0] + a * half[0], middle[1] + b * half[1], z] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            fill_triangles_polydata(self._bed_poly, corners[[[0, 1, 2], [0, 2, 3]]])
            step = self._grid_step()
            lines = [corners[[0, 1, 2, 3, 0]]]
            for axis in (0, 1):
                n = int(half[axis] / step)
                for i in range(-n, n + 1):
                    line = np.array([middle, middle], dtype=np.float64)
                    line[:, axis] += i * step
                    line[:, 1 - axis] += (-half[1 - axis], half[1 - axis])
                    line[:, 2] = z
                    lines.append(line)
            fill_polyline_polydata(self._bed_line_poly, lines)
        for actor in self._bed_actors:
            actor.SetVisibility(1 if self.bed else 0)
        self._grid_actor.SetVisibility(0 if self.bed or self.sketch_input_enabled else 1)
        self._render()

    # ------------------------------------------------------------------
    # Print checks: places marked on the part
    # ------------------------------------------------------------------

    def _make_print_marks(self) -> None:
        """Red marks on the surface of the part, and the ones that are lit up, which show through the part."""

        def actor(renderer: vtkRenderer, colour: tuple[float, float, float], on_surface: bool) -> tuple[vtkPolyData, vtkActor]:
            poly, mapper, made = vtkPolyData(), vtkPolyDataMapper(), vtkActor()
            mapper.SetInputData(poly)
            if on_surface:
                mapper.SetResolveCoincidentTopologyToPolygonOffset()
                # just off the surface: more, and marks on steep or far faces show through the part
                mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0, -2)
                mapper.SetRelativeCoincidentTopologyPointOffsetParameter(-2)
            made.SetMapper(mapper)
            prop = made.GetProperty()
            prop.SetColor(*colour)
            prop.LightingOff()
            prop.SetPointSize(5.0)
            prop.SetLineWidth(2.0)
            made.PickableOff()
            made.VisibilityOff()
            renderer.AddActor(made)
            return poly, made

        self._mark_area_poly, self._mark_area_actor = actor(self.renderer, MARK_COLOR, True)
        self._mark_dot_poly, self._mark_dot_actor = actor(self.renderer, MARK_COLOR, True)
        self._lit_area_poly, self._lit_area_actor = actor(self.overlay_renderer, LIT_COLOR, False)
        self._lit_area_actor.GetProperty().SetOpacity(0.6)
        self._lit_dot_poly, self._lit_dot_actor = actor(self.overlay_renderer, LIT_COLOR, False)
        self._lit_line_poly, self._lit_line_actor = actor(self.overlay_renderer, LIT_COLOR, False)

    def set_print_marks(self, areas: np.ndarray, dots: np.ndarray) -> None:
        """Mark triangles ((N, 3, 3) mm) and points ((N, 3) mm) of the part; empty ones take the marks away."""
        fill_triangles_polydata(self._mark_area_poly, areas)
        fill_polyline_polydata(self._mark_dot_poly, [], dots)
        self._show_print_marks()
        self._render()

    def set_lit_marks(self, areas: np.ndarray, dots: np.ndarray, lines: Sequence[np.ndarray] = ()) -> None:
        """Light up one place, also through the part. ``lines``: drawn beside it, (N, 3) mm each."""
        fill_triangles_polydata(self._lit_area_poly, areas)
        fill_polyline_polydata(self._lit_dot_poly, [], dots)
        fill_polyline_polydata(self._lit_line_poly, list(lines))
        self._show_print_marks()
        self._render()

    def _show_print_marks(self) -> None:
        """The marks belong to the model as it is: they are gone while that is hidden, sketched on or previewed."""
        shown = self.model_visible and not self.preview_active and not self.sketch_input_enabled
        for poly, actor in (
            (self._mark_area_poly, self._mark_area_actor), (self._mark_dot_poly, self._mark_dot_actor),
            (self._lit_area_poly, self._lit_area_actor), (self._lit_dot_poly, self._lit_dot_actor),
            (self._lit_line_poly, self._lit_line_actor),
        ):
            actor.SetVisibility(1 if shown and poly.GetNumberOfPoints() else 0)

    def set_guide_lines(self, polylines_world: list[np.ndarray]) -> None:
        """Show an open tool's lines (world (N, 3) polylines) with their ends as dots, never hidden by the model."""
        ends = np.array([p for pl in polylines_world for p in (pl[0], pl[-1])], dtype=np.float64).reshape(-1, 3)
        fill_polyline_polydata(self._guide_poly, polylines_world, ends)
        self._guide_actor.SetVisibility(1 if polylines_world else 0)
        self._render()

    # ------------------------------------------------------------------
    # Solid feature editing (Phase 3B): preview mesh and depth arrow
    # ------------------------------------------------------------------

    def set_preview_mesh(self, mesh: DisplayMesh | None, operation: str = "add") -> None:
        """Show ``mesh`` (the candidate's whole model) instead of the document's, tinted by ``operation``
        ("add" / "cut" / "new_body"); None ends the preview and shows the document's mesh again."""
        if mesh is None:
            self.clear_preview()
            return
        fill_mesh_polydata(self._pv_face_poly, self._pv_edge_poly, mesh)
        self._pv_face_actor.GetProperty().SetColor(*PREVIEW_TINTS.get(operation, PREVIEW_TINTS["add"]))
        self.preview_active = True
        self.preview_operation = operation
        self.clear_selection()
        self._apply_body_display()
        self._render()

    def clear_preview(self) -> None:
        """End the preview: the document's mesh is drawn again (it was never replaced)."""
        self.preview_active = False
        self.preview_operation = ""
        for poly in (self._pv_face_poly, self._pv_edge_poly):
            poly.SetPoints(vtkPoints())
            poly.SetPolys(vtkCellArray())
            poly.SetLines(vtkCellArray())
            poly.Modified()
        self._apply_body_display()
        self._render()

    def set_arrow(self, start: tuple[float, float, float], end: tuple[float, float, float], head_mm: float) -> None:
        """Show the depth arrow from ``start`` to ``end`` (world mm) with a cone head ``head_mm`` long."""
        a = np.asarray(start, dtype=np.float64)
        b = np.asarray(end, dtype=np.float64)
        vec = b - a
        length = float(np.linalg.norm(vec))
        if length <= 1e-9:
            self.clear_arrow()
            return
        d = vec / length
        head = min(max(float(head_mm), 0.2), 0.6 * length)
        base = b - d * head
        self._arrow_line.SetPoint1(*a)
        self._arrow_line.SetPoint2(*base)
        self._arrow_cone.SetHeight(head)
        self._arrow_cone.SetRadius(0.35 * head)
        self._arrow_cone.SetDirection(*d)
        self._arrow_cone.SetCenter(*(base + d * head / 2.0))
        self._arrow_line.Modified()
        self._arrow_cone.Modified()
        self.arrow_start = (float(a[0]), float(a[1]), float(a[2]))
        self.arrow_end = (float(b[0]), float(b[1]), float(b[2]))
        self.arrow_visible = True
        self._arrow_line_actor.VisibilityOn()
        self._arrow_cone_actor.VisibilityOn()
        self._render()

    def clear_arrow(self) -> None:
        self.arrow_visible = False
        self.arrow_start = self.arrow_end = None
        self.set_arrow_hover(False)
        self._arrow_line_actor.VisibilityOff()
        self._arrow_cone_actor.VisibilityOff()
        self._render()

    def set_arrow_hover(self, hovered: bool) -> None:
        if hovered == self.arrow_hovered:
            return
        self.arrow_hovered = hovered
        color = ARROW_HOVER_COLOR if hovered else ARROW_COLOR
        for act in (self._arrow_line_actor, self._arrow_cone_actor):
            act.GetProperty().SetColor(*color)
        self._render()

    def arrow_hit_display(self, x: float, y: float) -> bool:
        """Is display pixel (x, y) (VTK convention) on the depth arrow?"""
        if not self.arrow_visible or self.arrow_start is None or self.arrow_end is None:
            return False
        return arrow_hit(self.camera_state(), self.arrow_start, self.arrow_end, (x, y), ARROW_PICK_PX)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt API)
        if obj is self.vtk_widget and event.type() in (QEvent.Type.FocusOut, QEvent.Type.Leave):
            self._style.end_arrow_drag()
        return super().eventFilter(obj, event)

    def render(self) -> None:
        self._render()

    def set_unit(self, unit: Unit) -> None:
        self._unit = unit
        self._rebuild_grid()
        if self.bed is not None:
            self.set_bed(*self.bed)
        self._render()

    def set_grid_visible(self, visible: bool) -> None:
        self._grid_actor.SetVisibility(1 if visible else 0)
        self._render()

    def set_display_mode(self, mode: str) -> None:
        if mode not in ("shaded_edges", "shaded", "wireframe"):
            return
        self._display_mode = mode
        self._face_actor.GetProperty().SetRepresentationToSurface()
        self._apply_body_display()
        self._render()

    def set_selection_mode(self, mode: str) -> None:
        if mode in {"auto", "face", "edge"}:
            self._selection_mode = mode

    def clear_selection(self) -> None:
        self._hl_face_actor.VisibilityOff()
        self._hl_edge_actor.VisibilityOff()
        self._render()
        self.selection_cleared.emit()

    @property
    def has_model(self) -> bool:
        """True when a body mesh is loaded (an empty part shows only the grid)."""
        return self._display_mesh is not None and self._face_poly.GetNumberOfPoints() > 0

    def clear_model(self) -> None:
        """Remove the displayed body (empty part): faces, edges and pick highlights."""
        self._display_mesh = None
        self.picked_edges = ()
        self.hover_edge = None
        self._picked_edge_actor.VisibilityOff()
        self._hover_edge_actor.VisibilityOff()
        for poly in (self._face_poly, self._edge_poly):
            poly.SetPoints(vtkPoints())
            poly.SetPolys(vtkCellArray())
            poly.SetLines(vtkCellArray())
            poly.GetCellData().Initialize()
            poly.Modified()
        self.clear_selection()

    def load_display_mesh(self, mesh: DisplayMesh, *, reset_camera: bool = False) -> None:
        """Upload a DisplayMesh (vertices, triangles, face_ids, B-Rep edges) to OpenGL."""
        self._display_mesh = mesh
        self.clear_selection()
        self.picked_edges = ()
        self.hover_edge = None
        self._picked_edge_actor.VisibilityOff()
        self._hover_edge_actor.VisibilityOff()

        fill_mesh_polydata(self._face_poly, self._edge_poly, mesh)

        if reset_camera:
            self.fit_all()
        else:
            self._render()

    def _pick_target_visible(self, actor: vtkActor) -> bool:
        """Can ``actor`` (the model's faces / edges) be picked? Drawn, or hidden only behind a preview that keeps the
        model pickable (``pick_model_mode``) while the model is shown and its display mode draws that part."""
        if actor.GetVisibility():
            return True
        if not (self.preview_active and self.pick_model_mode and self.model_visible):
            return False
        if actor is self._edge_actor:
            return self._display_mode in ("shaded_edges", "wireframe") or self.pick_model_mode == "edges"
        return True

    def pick_entity(
        self, x: float, y: float, *, edges: bool | None = None, faces: bool | None = None
    ) -> SelectionInfo:
        """The B-Rep edge (first) or face of the loaded model under display pixel (x, y), honouring the selection
        mode unless ``edges`` / ``faces`` say otherwise. No highlight, no signal. A model hidden behind a preview
        is still picked when ``pick_model_mode`` is set. An edge behind the model is only picked in wireframe."""
        mesh = self._display_mesh
        none = SelectionInfo(kind="none", entity_id=-1, display_xy=(float(x), float(y)))
        if mesh is None:
            return none
        want_edges = self._selection_mode in {"auto", "edge"} if edges is None else edges
        want_faces = self._selection_mode in {"auto", "face"} if faces is None else faces

        camera = self.camera_state()
        if want_edges and self._pick_target_visible(self._edge_actor):
            tol = (EDGE_PICK_PX if self._selection_mode == "edge" else EDGE_OR_FACE_PICK_PX) * self._pixel_ratio()
            hit = pick_edge(mesh, camera, x, y, tol, see_through=self._display_mode == "wireframe")
            if hit is not None:
                return SelectionInfo("edge", hit[0], (float(x), float(y)), hit[1])
        if want_faces and self._pick_target_visible(self._face_actor):
            hit = pick_face(mesh, camera, x, y)
            if hit is not None:
                return SelectionInfo("face", hit[0], (float(x), float(y)), hit[1])
        return none

    def _handle_pick(self, x: int, y: int) -> None:
        if self._display_mesh is None:
            self.entity_selected.emit(SelectionInfo(kind="none", entity_id=-1, display_xy=(float(x), float(y))))
            return
        sel = self.pick_entity(x, y)
        if sel.kind == "edge":
            self._highlight_edge(sel.entity_id)
        elif sel.kind == "face":
            self._highlight_face(sel.entity_id)
        else:
            self.clear_selection()
        self.entity_selected.emit(sel)

    # -- Phase 3B run 2: picked edges, hover pick ----------------------------------------------------------------

    @property
    def display_mesh(self) -> DisplayMesh | None:
        """The loaded model's mesh (the document's, or the pick model while a hole / fillet / chamfer is edited)."""
        return self._display_mesh

    def _edge_lines_polydata(self, poly: vtkPolyData, edge_ids: list[int] | tuple[int, ...]) -> bool:
        """Fill ``poly`` with the display lines of the given B-Rep edges of the loaded mesh; False when none."""
        mesh = self._display_mesh
        lines = np.zeros((0, 2), dtype=np.int64)
        if mesh is not None and len(edge_ids) and len(mesh.edge_lines):
            mask = np.isin(np.asarray(mesh.edge_ids), np.asarray(list(edge_ids), dtype=np.int64))
            lines = mesh.edge_lines[mask]
        if mesh is None or lines.size == 0:
            poly.SetPoints(vtkPoints())
            poly.SetLines(vtkCellArray())
            poly.Modified()
            return False
        pts = vtkPoints()
        pts.SetData(numpy_to_vtk(np.ascontiguousarray(mesh.edge_points, dtype=np.float64), deep=True))
        poly.SetPoints(pts)
        lcells = np.empty((len(lines), 3), dtype=np.int64)
        lcells[:, 0] = 2
        lcells[:, 1:] = lines
        cells = vtkCellArray()
        cells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(np.ascontiguousarray(lcells.ravel()), deep=True))
        poly.SetLines(cells)
        poly.Modified()
        return True

    def set_picked_edges(self, edge_ids: list[int] | tuple[int, ...]) -> None:
        """Highlight several B-Rep edges of the loaded model at once (the fillet / chamfer edge list)."""
        self.picked_edges = tuple(int(e) for e in edge_ids)
        filled = self._edge_lines_polydata(self._picked_edge_poly, self.picked_edges)
        self._picked_edge_actor.SetVisibility(1 if filled and self.model_visible else 0)
        self._render()

    def set_hover_edge(self, edge_id: int | None) -> None:
        """Pre-highlight the edge under the cursor (None: no hover)."""
        edge_id = None if edge_id is None or edge_id < 0 else int(edge_id)
        if edge_id == self.hover_edge:
            return
        filled = edge_id is not None and self._edge_lines_polydata(self._hover_edge_poly, [edge_id])
        self.hover_edge = edge_id if filled else None
        self._hover_edge_actor.SetVisibility(1 if filled and self.model_visible else 0)
        self._render()

    def set_edge_hover_enabled(self, enabled: bool) -> None:
        """Hover pre-highlight of edges on mouse move (only while edges are picked: picking on every move costs)."""
        self.edge_hover_enabled = bool(enabled)
        if not enabled:
            self.hover_edge_filter = None
            self._hover_timer.stop()
            self._hover_pos = None
            self.set_hover_edge(None)

    def queue_hover(self, x: float, y: float) -> None:
        """Remember the pointer and pick once the moves pause (coalesced: one pick per ``HOVER_PICK_MS``)."""
        self._hover_pos = (float(x), float(y))
        if not self._hover_timer.isActive():
            self._hover_timer.start()

    def _flush_hover(self) -> None:
        pos, self._hover_pos = self._hover_pos, None
        if pos is None or not self.edge_hover_enabled:
            return
        self.hover_at(*pos)

    def hover_at(self, x: float, y: float) -> int:
        """Pick the edge under display pixel (x, y) and pre-highlight it; returns its index (-1: none)."""
        sel = self.pick_entity(x, y, edges=True, faces=False)
        edge = sel.entity_id if sel.kind == "edge" else -1
        if edge >= 0 and self.hover_edge_filter is not None and edge not in self.hover_edge_filter:
            edge = -1  # an edge that cannot be picked (a seam): no pre-highlight
        changed = (None if edge < 0 else edge) != self.hover_edge
        self.set_hover_edge(edge)
        if changed:
            self.edge_hovered.emit(edge)
        return edge

    def clear_edge_highlights(self) -> None:
        """No picked-edge or hover highlight."""
        self.set_hover_edge(None)
        self.set_picked_edges(())

    def _highlight_face(self, face_id: int) -> None:
        assert self._display_mesh is not None
        mask = self._display_mesh.face_ids == face_id
        tris = self._display_mesh.triangles[mask]
        if tris.size == 0:
            self.clear_selection()
            return
        self._hl_edge_actor.VisibilityOff()
        pts = vtkPoints()
        pts.SetData(numpy_to_vtk(np.ascontiguousarray(self._display_mesh.vertices, dtype=np.float64), deep=True))
        self._hl_face_poly.SetPoints(pts)
        n_tri = len(tris)
        cells = np.empty((n_tri, 4), dtype=np.int64)
        cells[:, 0] = 3
        cells[:, 1:] = tris
        vtk_cells = vtkCellArray()
        vtk_cells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(np.ascontiguousarray(cells.ravel()), deep=True))
        self._hl_face_poly.SetPolys(vtk_cells)
        self._hl_face_poly.Modified()
        self._hl_face_actor.VisibilityOn()
        self._render()

    def _highlight_edge(self, edge_id: int) -> None:
        assert self._display_mesh is not None
        mask = self._display_mesh.edge_ids == edge_id
        lines = self._display_mesh.edge_lines[mask]
        if lines.size == 0:
            self.clear_selection()
            return
        self._hl_face_actor.VisibilityOff()
        pts = vtkPoints()
        pts.SetData(numpy_to_vtk(np.ascontiguousarray(self._display_mesh.edge_points, dtype=np.float64), deep=True))
        self._hl_edge_poly.SetPoints(pts)
        n_lines = len(lines)
        lcells = np.empty((n_lines, 3), dtype=np.int64)
        lcells[:, 0] = 2
        lcells[:, 1:] = lines
        vtk_lcells = vtkCellArray()
        vtk_lcells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(np.ascontiguousarray(lcells.ravel()), deep=True))
        self._hl_edge_poly.SetLines(vtk_lcells)
        self._hl_edge_poly.Modified()
        self._hl_edge_actor.VisibilityOn()
        self._render()

    def fit_all(self) -> None:
        if self.bed is not None and self.has_model:
            self.renderer.ResetCamera(self._face_actor.GetBounds())  # the part, not the whole bed around it
        else:
            self.renderer.ResetCamera()
        self.renderer.ResetCameraClippingRange()
        self._render()

    def set_view_preset(self, preset: str) -> None:
        cam = self.renderer.GetActiveCamera()
        presets: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
            "iso": ((1.0, -1.0, 0.85), (0.0, 0.0, 1.0)),
            "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
            "back": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            "right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            "left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
            "bottom": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
        }
        vec, up = presets.get(preset.lower(), presets["iso"])
        cam.SetFocalPoint(0.0, 0.0, 0.0)
        cam.SetPosition(*vec)
        cam.SetViewUp(*up)
        self.fit_all()

    def _render(self) -> None:
        if self._initialized:
            self.vtk_widget.GetRenderWindow().Render()

    def shutdown(self) -> None:
        self._hover_timer.stop()
        if self._axes_widget is not None:
            self._axes_widget.EnabledOff()
            self._axes_widget = None
        if self._initialized:
            self.vtk_widget.Finalize()
            self._initialized = False
