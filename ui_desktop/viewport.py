"""Hardware-accelerated VTK 9.6 OpenGL 3D CAD viewport for PySide6."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import vtkmodules.qt

vtkmodules.qt.PyQtImpl = "PySide6"

import vtkmodules.vtkInteractionStyle  # noqa: F401,E402
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401,E402
from PySide6.QtCore import QEvent, QPoint, QTimer, Signal  # noqa: E402
from PySide6.QtWidgets import QVBoxLayout, QWidget  # noqa: E402
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor  # noqa: E402
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray  # noqa: E402
from vtkmodules.vtkCommonCore import vtkPoints, vtkUnsignedCharArray  # noqa: E402
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData  # noqa: E402
from vtkmodules.vtkFiltersSources import vtkConeSource, vtkLineSource  # noqa: E402
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera  # noqa: E402
from vtkmodules.vtkRenderingCore import (  # noqa: E402
    vtkActor,
    vtkLightKit,
    vtkPolyDataMapper,
    vtkRenderer,
)

from cad_core.modeling.feature_edit import arrow_hit
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.model_picking import Hit, Under, pick_edge, pick_face, things_under
from cad_core.sketch.picking import CameraState, pick_on_plane, pixel_ray, world_to_display
from cad_core.tessellation import DisplayMesh
from cad_core.units import MM_PER_INCH, Unit
from ui_desktop import camera as cam_math
from ui_desktop import mouse
from ui_desktop.camera import Pose
from ui_desktop.pick_rules import FlatArea, PickRule
from ui_desktop.view_cube import Spot, ViewCube, spot_view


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


def smooth_normals(mesh: DisplayMesh) -> np.ndarray:
    """A normal for every vertex, so that a round face is shaded round. Faces share no vertices: edges stay sharp."""
    corners = mesh.vertices[mesh.triangles]
    across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])  # as long as the triangle is big
    at = mesh.triangles.ravel()
    out = np.column_stack([np.bincount(at, np.repeat(across[:, k], 3), len(mesh.vertices)) for k in range(3)])
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-300)[:, None]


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
        face_poly.GetPointData().SetNormals(numpy_to_vtk(np.ascontiguousarray(smooth_normals(mesh), dtype=np.float32), deep=True))

        fids_arr = numpy_to_vtk(np.ascontiguousarray(mesh.face_ids, dtype=np.int32), deep=True)
        fids_arr.SetName("FaceId")
        face_poly.GetCellData().AddArray(fids_arr)
    else:
        face_poly.SetPoints(vtkPoints())
        face_poly.SetPolys(vtkCellArray())
        face_poly.GetPointData().Initialize()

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


def _line_in_front(units: float) -> tuple[float, float]:
    """Offset of lines that lie on faces: a little in front (VTK adds this to its own 4 units). More, and the edges behind the
    part shine through it; the faces step back by their slope instead."""
    return 0.0, 4.0 - units


#: Preview tint of the candidate model while a solid feature is edited, by operation
PREVIEW_TINTS: dict[str, tuple[float, float, float]] = {
    "add": (0.45, 0.80, 0.58),
    "cut": (0.93, 0.56, 0.42),
    "new_body": (0.72, 0.62, 0.95),
    "modify": (0.36, 0.78, 0.80),  # Phase 3B run 2: fillet / chamfer
}
#: Phase 3B run 2: edges picked for a fillet / chamfer (several at once) and the edge under the cursor
#: One color for what is selected and one for what a click would take, on faces and on edges
SELECTED_COLOR = (1.0, 0.56, 0.12)
HOVER_COLOR = (0.35, 0.68, 1.0)
PICKED_EDGE_COLOR = SELECTED_COLOR
HOVER_EDGE_COLOR = HOVER_COLOR
PART_COLOR = (0.74, 0.77, 0.81)
EDGE_COLOR = (0.17, 0.20, 0.25)
#: A change of the view takes this long; a part that is slow to draw does not glide
GLIDE_MS = 260
WHEEL_MS = 130
SLOW_FRAME_MS = 90.0
#: After a slow hover pick (a part with very many triangles) the next one waits this many times as long
HOVER_REST = 3.0
#: What an empty view shows
EMPTY_HALF_MM = 60.0
GRID_COLOR = (120, 134, 154)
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
EDGE_OR_FACE_PICK_PX = 8.0
#: With nothing usable under the mouse, a face this near is taken
NEAR_FACE_PX = 5.0
#: The mouse may shake this far without losing the thing chosen with the "next" key
TURN_PX = 6.0
ARROW_COLOR = (1.0, 0.74, 0.15)
ARROW_HOVER_COLOR = (1.0, 0.95, 0.45)
ARROW_PICK_PX = 12.0


@dataclass(frozen=True, slots=True)
class SelectionInfo:
    """Emitted when the user picks an analytical B-Rep face or edge in the 3D viewport."""

    kind: str  # "face" | "edge" | "sketch" | "none"
    entity_id: int  # 0-based B-Rep face_index or edge_index (-1 if none); "sketch": which of ``flat_areas``
    # Phase 3B run 2: where the click was (display pixels, VTK convention) and the picked world point (mm), when
    # known (hole centres are placed at the click)
    display_xy: tuple[float, float] | None = None
    world_mm: tuple[float, float, float] | None = None


class _CadInteractorStyle(vtkInteractorStyleTrackballCamera):
    """CAD navigation style: a left click picks a face / edge; what a drag does is set by the mouse preset (``ui_desktop/mouse.py``).

    Orbiting turns around the spot under the mouse and keeps Z up on the screen, the wheel zooms toward the mouse (``ui_desktop/camera.py`` has the math); nothing of VTK's own
    camera handling is used. A press that does not move
    more than ``DRAG_THRESHOLD_PX`` is a click and leaves the view alone.

    In sketch mode the left button never orbits: a left click is forwarded as a sketch click and every
    mouse move as a sketch hover (display coordinates). The view stays normal to the sketch plane: right and
    middle drag pan (no orbit), the wheel zooms unless ``sketch_wheel_handler`` takes it (e.g. a polygon's
    side count), and a right click without a drag asks for the sketch context menu. A left drag
    (moved more than ``DRAG_THRESHOLD_PX``) is forwarded as press / drag / release instead of a click, and a
    double-click as ``sketch_double_clicked``.

    While a solid feature is edited (Phase 3B) the depth arrow can be grabbed: a left press on the arrow
    (``CadViewportWidget.arrow_hit_display``) is forwarded as ``arrow_pressed`` / ``arrow_dragged`` /
    ``arrow_released`` (display coordinates) instead of orbiting; a left drag anywhere else does what the preset says.

    Mouse moves without a button pressed ask the viewport for a (coalesced) hover pick of the edge or face under the cursor.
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
        # the view is being turned / shifted / zoomed by a drag: how, where the mouse was last, the point it holds on to
        self._nav: str | None = None
        self._nav_last: tuple[int, int] = (0, 0)
        self._nav_point: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._nav_moved = False
        self._nav_keep = False  # the drag may push the part out of the view: hold on to it
        self._cube_spot: Spot | None = None  # the left button went down on this part of the view cube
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
        self._vp.stop_hover()

    def _is_drag(self, x: float, y: float, start: tuple[float, float]) -> bool:
        """A hand shakes a little while it clicks; on a scaled screen that is more pixels."""
        return math.hypot(x - start[0], y - start[1]) >= self.DRAG_THRESHOLD_PX * self._vp._pixel_ratio()

    # -- turning, shifting and zooming with a drag ----------------------------------------------------------------

    def _start_drag(self, button: str) -> None:
        """A button went down: move the view as the preset says. While sketching a turn becomes a shift."""
        inter = self.GetInteractor()
        what = self._vp.mouse_preset.drag(button, bool(inter.GetShiftKey()), bool(inter.GetControlKey()))
        if self._vp.sketch_input_enabled and (what == mouse.ORBIT or button == mouse.RIGHT):
            what = mouse.PAN
        if what is None:
            self._start("")  # nothing moves, but a drag is no click either
        else:
            {mouse.ORBIT: self.StartRotate, mouse.PAN: self.StartPan, mouse.ZOOM: self.StartDolly}[what]()

    def _start(self, nav: str) -> None:
        self._vp.finish_glide()
        self._vp.hold_hover()  # what is lit up stays so for a click
        x, y = self.GetInteractor().GetEventPosition()
        self._nav, self._nav_last, self._nav_moved = nav, (x, y), False
        self._press_pos = (x, y)
        self._nav_keep = nav != "orbit"
        if nav == "orbit":
            self._nav_point, on_part = self._vp.orbit_pivot(x, y)
            self._nav_keep = not on_part
        elif nav:
            self._nav_point = self._vp.point_under(x, y)

    def StartRotate(self) -> None:  # noqa: N802 (VTK name)
        self._start("orbit")

    def StartPan(self) -> None:  # noqa: N802
        self._start("pan")

    def StartDolly(self) -> None:  # noqa: N802
        self._start("zoom")

    def EndRotate(self) -> None:  # noqa: N802
        self._nav = None

    EndPan = EndDolly = EndRotate

    def _navigate(self, x: int, y: int) -> None:
        if not self._nav_moved:
            if not self._is_drag(x, y, self._press_pos):
                return
            self._nav_moved, self._nav_last = True, (x, y)  # from here on: no jump of the first few pixels
            self._vp.stop_hover()
            return
        dx, dy = x - self._nav_last[0], y - self._nav_last[1]
        self._nav_last = (x, y)
        if self._nav and (dx or dy):
            self._vp.navigate(self._nav, dx, dy, self._nav_point, keep=self._nav_keep)

    def _on_mouse_move(self, obj: object, event: str) -> None:
        x, y = self.GetInteractor().GetEventPosition()
        if self._arrow_drag:
            self._arrow_last = (float(x), float(y))
            self._vp.arrow_dragged.emit(float(x), float(y))
            return
        if self._nav is not None:
            self._navigate(x, y)
            return
        if self._vp.sketch_input_enabled:
            if self._vp.gliding:
                return  # the sketch is not under the mouse yet
            inter = self.GetInteractor()
            shift, ctrl = bool(inter.GetShiftKey()), bool(inter.GetControlKey())
            if self._left_down:
                if not self._dragging and self._is_drag(x, y, self._press_pos):
                    self._dragging = True
                if self._dragging:
                    self._vp.sketch_dragged.emit(float(x), float(y), shift, ctrl)
                    return
            self._vp.sketch_hovered.emit(float(x), float(y), shift)
            return
        if self._vp.hover_cube(x, y):
            return
        if self._vp.arrow_visible:
            self._vp.set_arrow_hover(self._vp.arrow_hit_display(float(x), float(y)))
        self._vp.queue_hover(float(x), float(y))

    def _on_left_down(self, obj: object, event: str) -> None:
        self.end_arrow_drag()  # a drag whose release was lost ends before anything new starts
        self._vp.finish_glide()
        inter = self.GetInteractor()
        self._press_pos = inter.GetEventPosition()
        self._dragging = False
        self._cube_spot = None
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
        self._cube_spot = self._vp.cube_spot(x, y)
        if self._cube_spot is None and self._vp.arrow_hit_display(float(x), float(y)):
            # a drag that starts on the depth arrow drags the arrow (no orbit, no pick)
            self._arrow_drag = True
            self._arrow_last = (float(x), float(y))
            self._vp.arrow_pressed.emit(float(x), float(y))
            return
        self._left_down = True
        if self._cube_spot is not None:
            self.StartRotate()  # dragging the cube turns the view with every preset
        else:
            self._start_drag(mouse.LEFT)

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
        moved = self._nav_moved
        self.EndRotate()
        if self._left_down:
            self._left_down = False
            if moved:
                return
            if self._cube_spot is not None:
                self._vp.show_spot(self._cube_spot)
            else:
                self._vp._handle_pick(pos[0], pos[1])

    def _on_wheel_forward(self, obj: object, event: str) -> None:
        self._wheel(1)

    def _on_wheel_backward(self, obj: object, event: str) -> None:
        self._wheel(-1)

    def _wheel(self, step: int) -> None:
        self._vp.wheel(*self.GetInteractor().GetEventPosition(), float(step))

    def _on_right_down(self, obj: object, event: str) -> None:
        # the sketch view stays normal to the plane: right-drag pans; a click opens the context menu
        self._right_press = self.GetInteractor().GetEventPosition()
        self._start_drag(mouse.RIGHT)

    def _on_right_up(self, obj: object, event: str) -> None:
        self.EndPan()
        self.EndRotate()
        press, self._right_press = self._right_press, None
        if press is not None:
            x, y = self.GetInteractor().GetEventPosition()
            if not self._is_drag(x, y, press):
                asked = self._vp.sketch_context_requested if self._vp.sketch_input_enabled else self._vp.pick_list_requested
                asked.emit(float(x), float(y))

    def _on_middle_down(self, obj: object, event: str) -> None:
        if self.GetInteractor().GetRepeatCount() > 0:  # double click
            self._vp.fit_all()
            return
        self._start_drag(mouse.MIDDLE)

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
    hovered = Signal(object)  # SelectionInfo of what is lit up under the mouse now ("none": nothing)
    pick_list_requested = Signal(float, float)  # right click without a drag, not while sketching: x, y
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
        self._saved_camera: Pose | None = None
        self._sketch_plane: SketchPlane | None = None
        self.sketch_body_opacity = 0.25  # bodies while sketching ("Show bodies while sketching")
        self.show_bodies_while_sketching = True
        self.model_visible = True  # feature tree Hide / Show on the body

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.vtk_widget = QVTKRenderWindowInteractor(self)
        layout.addWidget(self.vtk_widget)
        self.vtk_widget._getPixelRatio = self._pixel_ratio  # VTK's own asks for the screen the mouse is on, also in the middle of a drag
        self.setMinimumSize(260, 180)  # the panels do not squeeze it away

        self.renderer = vtkRenderer()
        self.renderer.SetBackground(0.15, 0.17, 0.21)
        self.renderer.SetBackground2(0.27, 0.31, 0.37)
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
        # Soft light from several sides that moves with the eye: no side of the part is ever black
        self._light_kit = vtkLightKit()
        self._light_kit.SetKeyLightIntensity(0.78)
        self._light_kit.SetKeyLightAngle(40.0, -25.0)
        self._light_kit.SetKeyToFillRatio(2.2)
        self._light_kit.SetKeyToHeadRatio(2.4)
        self._light_kit.SetKeyToBackRatio(3.5)
        self._light_kit.SetKeyLightWarmth(0.52)
        self._light_kit.SetFillLightWarmth(0.47)
        self._light_kit.AddLightsToRenderer(self.renderer)
        self._widths: list[tuple[vtkActor, float]] = []  # line widths on an unscaled screen
        self._ratio = 0.0
        self.cube = ViewCube(self.vtk_widget.GetRenderWindow())
        self.renderer.AddObserver("StartEvent", self._before_drawing)

        # Primary shaded B-Rep mesh actor
        self._face_poly = vtkPolyData()
        self._face_mapper = vtkPolyDataMapper()
        self._face_mapper.SetInputData(self._face_poly)
        self._face_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._face_mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(1, 0)
        self._face_mapper.ScalarVisibilityOff()
        self._face_actor = vtkActor()
        self._face_actor.SetMapper(self._face_mapper)
        fprop = self._face_actor.GetProperty()
        fprop.SetColor(*PART_COLOR)
        fprop.SetAmbient(0.22)
        fprop.SetDiffuse(0.78)
        fprop.SetSpecular(0.10)
        fprop.SetSpecularPower(20.0)

        # Analytical B-Rep edge overlay actor
        self._edge_poly = vtkPolyData()
        self._edge_mapper = vtkPolyDataMapper()
        self._edge_mapper.SetInputData(self._edge_poly)
        self._edge_mapper.ScalarVisibilityOff()
        self._edge_actor = vtkActor()
        self._edge_actor.SetMapper(self._edge_mapper)
        eprop = self._edge_actor.GetProperty()
        eprop.SetColor(*EDGE_COLOR)
        eprop.SetLineWidth(1.6)
        self._edge_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._edge_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(*_line_in_front(0.4))

        # Face highlight actor
        self._hl_face_poly = vtkPolyData()
        self._hl_face_mapper = vtkPolyDataMapper()
        self._hl_face_mapper.SetInputData(self._hl_face_poly)
        self._hl_face_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._hl_face_mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(1, -0.2)
        self._hl_face_actor = vtkActor()
        self._hl_face_actor.SetMapper(self._hl_face_mapper)
        self._hl_face_actor.GetProperty().SetColor(*SELECTED_COLOR)
        self._hl_face_actor.GetProperty().SetAmbient(0.35)
        self._hl_face_actor.GetProperty().SetDiffuse(0.75)
        self._hl_face_actor.VisibilityOff()

        # The face under the mouse (a click would select it)
        self._hover_face_poly = vtkPolyData()
        hover_mapper = vtkPolyDataMapper()
        hover_mapper.SetInputData(self._hover_face_poly)
        hover_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        hover_mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(1, -0.1)
        self._hover_face_actor = vtkActor()
        self._hover_face_actor.SetMapper(hover_mapper)
        self._hover_face_actor.GetProperty().SetColor(*HOVER_COLOR)
        self._hover_face_actor.GetProperty().SetAmbient(0.35)
        self._hover_face_actor.GetProperty().SetDiffuse(0.75)
        self._hover_face_actor.PickableOff()
        self._hover_face_actor.VisibilityOff()
        self.hover_face: int | None = None
        self.hover_area: int | None = None
        self.selected_face: int | None = None

        # Edge highlight actor
        self._hl_edge_poly = vtkPolyData()
        self._hl_edge_mapper = vtkPolyDataMapper()
        self._hl_edge_mapper.SetInputData(self._hl_edge_poly)
        self._hl_edge_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._hl_edge_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(*_line_in_front(0.6))
        self._hl_edge_actor = vtkActor()
        self._hl_edge_actor.SetMapper(self._hl_edge_mapper)
        self._hl_edge_actor.GetProperty().SetColor(*SELECTED_COLOR)
        self._hl_edge_actor.GetProperty().SetLineWidth(4.0)
        self._hl_edge_actor.VisibilityOff()

        # XY Reference Grid
        self._grid_poly = vtkPolyData()
        self._grid_mapper = vtkPolyDataMapper()
        self._grid_mapper.SetInputData(self._grid_poly)
        self._grid_actor = vtkActor()
        self._grid_actor.SetMapper(self._grid_mapper)
        self._grid_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._grid_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0, 14)  # behind the faces of the part, which step back
        self._grid_actor.GetProperty().LightingOff()
        self._grid_actor.ForceTranslucentOn()  # it fades out toward its rim
        self._grid_actor.PickableOff()

        self.renderer.AddActor(self._grid_actor)
        self.renderer.AddActor(self._face_actor)
        self.renderer.AddActor(self._edge_actor)
        self.renderer.AddActor(self._hl_face_actor)
        self.renderer.AddActor(self._hl_edge_actor)
        self.renderer.AddActor(self._hover_face_actor)

        # Finished sketches that no feature consumes yet (thin reference wires)
        self._ref_sketch_poly = vtkPolyData()
        self._ref_sketch_mapper = vtkPolyDataMapper()
        self._ref_sketch_mapper.SetInputData(self._ref_sketch_poly)
        self._ref_sketch_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._ref_sketch_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(*_line_in_front(0.8))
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
        self._pv_face_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._pv_face_mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(1, 0)
        self._pv_face_mapper.ScalarVisibilityOff()
        self._pv_face_actor = vtkActor()
        self._pv_face_actor.SetMapper(self._pv_face_mapper)
        pprop = self._pv_face_actor.GetProperty()
        pprop.SetAmbient(0.25)
        pprop.SetDiffuse(0.75)
        pprop.SetSpecular(0.10)
        pprop.SetSpecularPower(20.0)
        self._pv_face_actor.PickableOff()
        self._pv_edge_poly = vtkPolyData()
        self._pv_edge_mapper = vtkPolyDataMapper()
        self._pv_edge_mapper.SetInputData(self._pv_edge_poly)
        self._pv_edge_mapper.ScalarVisibilityOff()
        self._pv_edge_mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self._pv_edge_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(*_line_in_front(0.4))
        self._pv_edge_actor = vtkActor()
        self._pv_edge_actor.SetMapper(self._pv_edge_mapper)
        self._pv_edge_actor.GetProperty().SetColor(*EDGE_COLOR)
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
        self._picked_edge_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(*_line_in_front(0.7))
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
        self._hover_edge_mapper.SetRelativeCoincidentTopologyLineOffsetParameters(*_line_in_front(0.8))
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
        # what the open tool can use, asked for every pick (None: everything), and the finished sketches that can be clicked
        self.pick_rule: Callable[[], PickRule] | None = None
        self.flat_areas: Sequence[FlatArea] = ()
        self._turn: tuple[tuple[float, float], Under, int] | None = None  # chosen with the "next" key: where, of what, which
        self.mouse_at: tuple[float, float] | None = None  # where the mouse was last, while it is over the view
        self.mouse_moved_at = 0.0
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(HOVER_PICK_MS)
        self._hover_timer.timeout.connect(self._flush_hover)
        self.sketch_box: Callable[[], tuple[np.ndarray, np.ndarray] | None] | None = None  # (low, high) corner of the open sketch
        self._under: tuple[tuple[int, int], tuple[float, float, float]] | None = None  # (mouse, point of the part under it)
        # a change of the view on its way
        self._glide: tuple[Pose, Pose, float] | None = None  # from, to, when it started
        self._glide_timer = QTimer(self)
        self._glide_timer.setInterval(8)
        self._glide_timer.timeout.connect(self._glide_on)
        self._glide_ms, self._glide_pace = float(GLIDE_MS), cam_math.eased
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(0)
        self._render_timer.timeout.connect(self._render)
        self.mouse_preset = mouse.preset(None)
        self.wheel_reversed = False
        self._wheel_rest = 0.0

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
        for lines in (
            self._edge_actor, self._hl_edge_actor, self._ref_sketch_actor, self._pv_edge_actor, self._picked_edge_actor, self._hover_edge_actor,
            self._arrow_line_actor, self._guide_actor, self._grid_actor,
        ):
            self._widths.append((lines, float(lines.GetProperty().GetLineWidth())))

        self._style = _CadInteractorStyle(self)
        self.vtk_widget.installEventFilter(self)  # focus-out ends a stuck arrow drag
        self._interactor = self.vtk_widget.GetRenderWindow().GetInteractor()
        self._interactor.SetInteractorStyle(self._style)

        self._apply(self._fitted(*self._preset("iso")))
        if init_vtk:
            self.initialize_interactor()

    def initialize_interactor(self) -> None:
        if self._initialized:
            return
        self._interactor.Initialize()
        self._initialized = True
        self.set_view_preset("iso", glide=False)

    def _grid_step(self) -> float:
        return 10.0 if self._unit == Unit.MM else MM_PER_INCH * 0.5

    def _part_box(self, preview: bool = True) -> tuple[np.ndarray, np.ndarray] | None:
        """(low, high) corner of the part, or of its ``preview`` while a step is edited."""
        poly = self._pv_face_poly if self.preview_active and preview else self._face_poly
        if poly.GetNumberOfPoints() == 0:
            return None
        x0, x1, y0, y1, z0, z1 = poly.GetBounds()
        return np.array([x0, y0, z0]), np.array([x1, y1, z1])

    def _view_box(self) -> tuple[np.ndarray, np.ndarray] | None:
        """What has to fit into the view: the part, and the sketch that is open (``sketch_box`` tells its size)."""
        boxes = [b for b in (self._part_box(), self.sketch_box() if self._sketch_plane is not None and self.sketch_box is not None else None) if b is not None]
        return (np.min([low for low, _high in boxes], axis=0), np.max([high for _low, high in boxes], axis=0)) if boxes else None

    def _rebuild_grid(self) -> None:
        """The grid lies under the part, on round numbers, and reaches a little past it. It fades out toward its rim."""
        box = self._part_box(preview=False)  # it does not jump while numbers are typed
        low, high = box if box is not None else (np.zeros(3), np.zeros(3))
        size = float(max(*(high - low)[:2], 0.5 * (high - low)[2]))
        step = self._grid_step()
        step *= 0.1 if 0.0 < size < 1.5 * step else 10.0 if size > 60.0 * step else 1.0
        middle = np.round(0.5 * (low + high)[:2] / step) * step
        reach = (max(4, math.ceil(0.9 * size / step)) + 2) * step
        n = round(reach / step)
        at = np.arange(-n, n + 1) * step
        z = float(low[2]) - 1e-3 * reach - BED_BELOW_MM
        a, b = np.meshgrid(at, at)  # a line has a point at every other line, so that it can fade
        points = np.zeros((2, len(at) ** 2, 3))
        for k, (x, y) in enumerate(((a, b), (b, a))):
            points[k] = np.column_stack((x.ravel() + middle[0], y.ravel() + middle[1], np.full(a.size, z)))
        points = points.reshape(-1, 3)
        gone = np.hypot(points[:, 0] - middle[0], points[:, 1] - middle[1]) / reach
        colors = np.empty((len(points), 4), dtype=np.uint8)
        colors[:, :3] = GRID_COLOR
        colors[:, 3] = np.round(150 * np.clip(1.0 - gone**2, 0.0, 1.0))
        rows = np.arange(len(points)).reshape(-1, len(at))
        cells = np.insert(rows, 0, len(at), axis=1).ravel().astype(np.int64)
        pts, lines = vtkPoints(), vtkCellArray()
        pts.SetData(numpy_to_vtk(points, deep=True))
        lines.ImportLegacyFormat(numpy_to_vtkIdTypeArray(cells, deep=True))
        self._grid_poly.SetPoints(pts)
        self._grid_poly.SetLines(lines)
        shades: vtkUnsignedCharArray = numpy_to_vtk(colors, deep=True)
        self._grid_poly.GetPointData().SetScalars(shades)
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
        """Snapshot of the active VTK camera for GUI-free ray picking (``cad_core.sketch.picking``); during a glide, where it
        will be."""
        w, h = self.display_size()
        if self._glide is not None:
            return self._glide[1].state(w, h)
        cam = self.renderer.GetActiveCamera()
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
        self.finish_glide()
        if self._saved_camera is None:
            self._saved_camera = self.pose()
        self.stop_hover()
        self.cube.show(False)
        self._sketch_plane = plane
        self._aim_at_plane(plane, center_uv, max(float(half_extent_mm), 5.0))
        self._grid_actor.VisibilityOff()
        self.sketch_input_enabled = True
        self._apply_body_display()
        self.clear_selection()
        self._render()

    def _aim_at_plane(self, plane: SketchPlane, center_uv: tuple[float, float], half: float) -> None:
        _pos, focal, up = plane.camera_pose(center_uv, distance=4.0 * half + 500.0)
        self.go_to(Pose(focal, plane.normal, up, half, parallel=True))

    def look_at_plane(self) -> bool:
        """Sketch mode "Look At": view straight down the sketch plane normal (plane +Y up), keeping the
        current zoom and the point at the centre of the view."""
        plane = self._sketch_plane
        if plane is None:
            return False
        self.finish_glide()
        now = self.pose()
        u, v = (float(c) for c in np.asarray(plane.to_local(np.asarray([now.focal]))).reshape(-1)[:2])
        self._aim_at_plane(plane, (u, v), max(now.half_mm, 1.0))
        self._render()
        return True

    def view_is_normal_to_sketch(self, tol: float = 1e-6) -> bool:
        plane = self._sketch_plane
        if plane is None:
            return False
        return bool(np.allclose(self.camera_state().basis()[0], -np.asarray(plane.normal, dtype=float), atol=tol))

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
        saved, self._saved_camera = self._saved_camera, None
        self.cube.show(True)
        self._grid_actor.VisibilityOn()
        self._apply_body_display()
        if saved is not None:
            self.go_to(saved)
        self._render()

    def set_flat_areas(self, areas: Sequence[FlatArea]) -> None:
        """The closed areas of the finished sketches: a click inside one picks its sketch."""
        self.flat_areas, self._turn = tuple(areas), None
        if self.hover_area is not None:
            self._show_hover_face(None)

    def set_reference_sketches(self, polylines_world: list[np.ndarray]) -> None:
        """Show finished sketch curves (world (N, 3) polylines) as thin reference wires."""
        fill_polyline_polydata(self._ref_sketch_poly, polylines_world)
        self._render()

    # ------------------------------------------------------------------
    # The printer bed
    # ------------------------------------------------------------------

    def _make_bed(self) -> None:
        """A plate with lines on it, seen through from below; it takes the place of the grid."""
        self.bed: tuple[tuple[float, float, float], tuple[float, float], bool] | None = None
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

    def set_bed(self, middle: tuple[float, float, float] | None, size: tuple[float, float] = (0.0, 0.0), is_round: bool = False) -> None:
        """Draw a bed of ``size`` mm (X, Y; both the width when it is round) whose top has its ``middle`` there, or none."""
        self.bed = None if middle is None else (middle, size, is_round)
        if middle is not None:
            half, z = 0.5 * np.array(size), middle[2] - BED_BELOW_MM
            turn = np.linspace(0.0, 2.0 * np.pi, 97)[:-1]
            edge = np.stack([np.cos(turn), np.sin(turn)], axis=1) if is_round else np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])
            corners = np.column_stack([np.array(middle[:2]) + edge * half, np.full(len(edge), z)])
            fan = np.arange(1, len(corners) - 1)
            fill_triangles_polydata(self._bed_poly, corners[np.stack([np.zeros_like(fan), fan, fan + 1], axis=1)])
            step = self._grid_step()
            lines = [np.vstack([corners, corners[:1]])]
            for axis in (0, 1):
                n = int(half[axis] / step)
                for i in range(-n, n + 1):
                    line = np.array([middle, middle], dtype=np.float64)
                    line[:, axis] += i * step
                    long = half[1 - axis] * (math.sqrt(max(1.0 - (i * step / half[axis]) ** 2, 0.0)) if is_round else 1.0)
                    line[:, 1 - axis] += (-long, long)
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
        if obj is self.vtk_widget and event.type() == QEvent.Type.Wheel:
            # here and not in VTK's widget: that one rounds a touch pad to whole notches
            at, delta = event.position(), event.angleDelta()
            ratio = self._pixel_ratio()
            self.wheel(round(at.x() * ratio), round((self.vtk_widget.height() - at.y() - 1) * ratio), (delta.y() or delta.x()) / 120.0)
            return True
        if obj is self.vtk_widget and event.type() in (QEvent.Type.FocusOut, QEvent.Type.Leave):
            self._style.end_arrow_drag()
            self.stop_hover()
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
        self.selected_face = None
        self._show_hover_face(None)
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
        self.hover_edge = self._turn = None
        self._picked_edge_actor.VisibilityOff()
        self._hover_edge_actor.VisibilityOff()
        for poly in (self._face_poly, self._edge_poly):
            poly.SetPoints(vtkPoints())
            poly.SetPolys(vtkCellArray())
            poly.SetLines(vtkCellArray())
            poly.GetCellData().Initialize()
            poly.Modified()
        self._under = None
        self._rebuild_grid()
        self.clear_selection()

    def load_display_mesh(self, mesh: DisplayMesh, *, reset_camera: bool = False) -> None:
        """Upload a DisplayMesh (vertices, triangles, face_ids, B-Rep edges) to OpenGL."""
        self._display_mesh = mesh
        self.clear_selection()
        self.picked_edges = ()
        self.hover_edge = self._turn = None
        self._picked_edge_actor.VisibilityOff()
        self._hover_edge_actor.VisibilityOff()

        fill_mesh_polydata(self._face_poly, self._edge_poly, mesh)
        self._under = None
        self._rebuild_grid()

        if reset_camera:
            self.fit_all(glide=False)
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

    def things_at(self, x: float, y: float, *, edges: bool | None = None, faces: bool | None = None, strict: bool = True) -> Under:
        """What can be picked at display pixel (x, y), the likeliest first, honouring the selection mode unless ``edges`` / ``faces``
        say otherwise. ``strict``: only what the open tool can use."""
        mesh = self._display_mesh
        rule = self.pick_rule() if self.pick_rule is not None and strict else PickRule()
        both = edges is None and faces is None
        want_edges = (self._selection_mode in {"auto", "edge"} if edges is None else edges) and self._pick_target_visible(self._edge_actor)
        want_faces = (self._selection_mode in {"auto", "face"} if faces is None else faces) and self._pick_target_visible(self._face_actor)
        camera, ratio = self.camera_state(), self._pixel_ratio()
        found = Under()
        if mesh is not None and (want_edges or want_faces):
            allowed = self.hover_edge_filter if strict else None
            found = things_under(
                mesh, camera, x, y, scale=ratio,
                edge_px=(EDGE_PICK_PX if self._selection_mode == "edge" else EDGE_OR_FACE_PICK_PX) * ratio,
                near_px=NEAR_FACE_PX * ratio if rule.near else 0.0, see_through=self._display_mode == "wireframe",
                usable=lambda kind, i: (kind == "face" or allowed is None or i in allowed) and rule.usable(kind, i),
                faces=want_faces, edges=want_edges, rims=rule.rims,
            )
        return self._with_sketches(found, camera, x, y) if both and self.flat_areas and rule.sketches else found

    def _with_sketches(self, found: Under, camera: CameraState, x: float, y: float) -> Under:
        """The finished sketches among the rest: before a face they lie on or in front of, after everything else when behind."""
        origin, way = pixel_ray(camera, x, y)
        mesh = self._display_mesh
        seen = pick_face(mesh, camera, x, y) if mesh is not None and self._pick_target_visible(self._face_actor) else None
        limit = float((np.asarray(seen[1]) - origin) @ way) + 0.05 if seen is not None else math.inf
        front: list[tuple[float, float, Hit]] = []
        behind: list[tuple[float, float, Hit]] = []
        for i, flat in enumerate(self.flat_areas):
            uv = pick_on_plane(camera, flat.plane, x, y)
            if uv is None or not flat.area.holds(uv):
                continue
            point = np.asarray(flat.plane.to_world(np.asarray(uv, dtype=np.float64)), dtype=np.float64).reshape(3)
            far = float((point - origin) @ way)
            (front if far <= limit else behind).append((round(far, 3), flat.area.mm2, Hit("sketch", i, cam_math._t3(point))))
        first = 1 if found.hits and found.sure and found.hits[0].kind == "edge" else 0
        ahead, back = ([h for _far, _size, h in sorted(part, key=lambda p: p[:2])] for part in (front, behind))
        return Under((*found.hits[:first], *ahead, *found.hits[first:], *back), found.sure + len(ahead))

    def pick_entity(
        self, x: float, y: float, *, edges: bool | None = None, faces: bool | None = None
    ) -> SelectionInfo:
        """The B-Rep edge or face of the loaded model under display pixel (x, y), honouring the selection
        mode unless ``edges`` / ``faces`` say otherwise. No highlight, no signal. A model hidden behind a preview
        is still picked when ``pick_model_mode`` is set. An edge behind the model is only picked in wireframe.
        The one chosen with ``next_thing`` stays chosen until the mouse goes somewhere else."""
        turn = self._turn_here(x, y) if edges is None and faces is None else None
        if turn is not None:
            return self._info(turn[1].hits[turn[2]], x, y)
        under = self.things_at(x, y, edges=edges, faces=faces)
        return self._info(under.hits[0] if under.sure else None, x, y)

    @staticmethod
    def _info(hit: Hit | None, x: float, y: float) -> SelectionInfo:
        at = (float(x), float(y))
        return SelectionInfo("none", -1, at) if hit is None else SelectionInfo(hit.kind, hit.index, at, hit.point)

    def _turn_here(self, x: float, y: float) -> tuple[tuple[float, float], Under, int] | None:
        turn = self._turn
        if turn is not None and math.dist(turn[0], (x, y)) > TURN_PX * self._pixel_ratio():
            self._turn = turn = None
        return turn

    def choice(self) -> tuple[int, int] | None:
        """(which, of how many) of what lies under the mouse is lit up; None when it was not chosen with ``next_thing``."""
        return None if self._turn is None else (self._turn[2] + 1, len(self._turn[1].hits))

    def next_thing(self, step: int = 1) -> bool:
        """Light up the next thing under the mouse, also one that is hidden; a click then takes it. False: there is no other."""
        if self.mouse_at is None or self.sketch_input_enabled or self.gliding:
            return False
        x, y = self.mouse_at
        turn = self._turn_here(x, y)
        at, under, k = turn if turn is not None else ((x, y), self.things_at(x, y), -1)
        if turn is None:
            k = 0 if under.sure else (-1 if step > 0 else 0)
        if len(under.hits) < (2 if under.sure else 1):
            return False
        self._turn = (at, under, (k + step) % len(under.hits))
        self._hover_timer.stop()
        self._hover_pos = None
        self.hover_at(x, y)
        return True

    def take(self, hit: Hit, x: float, y: float) -> None:
        """Pick this one (chosen from a list), as if it had been clicked."""
        self._take(self._info(hit, x, y), hidden=True)

    def _handle_pick(self, x: int, y: int) -> None:
        if self._display_mesh is None and not self.flat_areas:
            self.entity_selected.emit(SelectionInfo(kind="none", entity_id=-1, display_xy=(float(x), float(y))))
            return
        sel = self.pick_entity(x, y)
        if sel.kind == "none" and self.pick_rule is not None:
            # nothing the tool can use: it gets what is there, to say why not
            there = self.things_at(x, y, strict=False)
            sel = self._info(there.hits[0] if there.sure else None, x, y)
        self._take(sel, hidden=self._turn is not None)

    def _take(self, sel: SelectionInfo, *, hidden: bool = False) -> None:
        self._turn = None
        self._on_top((self._hl_face_actor, self._hl_edge_actor), hidden)
        if sel.kind == "edge":
            self._highlight_edge(sel.entity_id)
        elif sel.kind == "face":
            self._highlight_face(sel.entity_id)
        elif sel.kind == "sketch":
            self._highlight_area(sel.entity_id)
        else:
            self.clear_selection()
        self.hovered.emit(SelectionInfo("none", -1))  # its label has done its work
        self.entity_selected.emit(sel)

    def _on_top(self, actors: Sequence[vtkActor], top: bool) -> None:
        """Draw these over the part, so that something chosen behind it can be seen, or in their place."""
        here, there = (self.overlay_renderer, self.renderer) if top else (self.renderer, self.overlay_renderer)
        for actor in actors:
            if not here.HasViewProp(actor):
                there.RemoveActor(actor)
                here.AddActor(actor)
                if actor in (self._hover_face_actor, self._hl_face_actor):
                    actor.GetProperty().SetOpacity(0.6 if top else 1.0)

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
        poly.SetPoints(self._edge_poly.GetPoints())  # the ones on the graphics card already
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
        """Remember the pointer and pick once the moves pause (coalesced: one pick per ``HOVER_PICK_MS``, fewer when the part has
        so many triangles that a pick takes long)."""
        self._hover_pos = self.mouse_at = (float(x), float(y))
        self.mouse_moved_at = time.monotonic()
        if not self._hover_timer.isActive():
            self._hover_timer.start()

    def hold_hover(self) -> None:
        """Nothing new is looked for under the mouse for now."""
        self._hover_timer.stop()
        self._hover_pos = None

    def point_out(self, hit: Hit) -> None:
        """Light up one thing of a list, also when it is hidden."""
        if self._show_hover(self._info(hit, 0.0, 0.0), on_top=True):
            self._render()

    def stop_hover(self) -> None:
        """The mouse left the part, or is busy with something else: nothing is lit up as under it."""
        self._hover_timer.stop()
        self._hover_pos = self.mouse_at = self._turn = None
        if self.cube.set_hover(None) or self.hover_face is not None or self.hover_edge is not None or self.hover_area is not None:
            self._show_hover(SelectionInfo("none", -1))
            self._render()
        self.hovered.emit(SelectionInfo("none", -1))

    def _flush_hover(self) -> None:
        pos, self._hover_pos = self._hover_pos, None
        if pos is None or self.sketch_input_enabled or (self._display_mesh is None and not self.flat_areas):
            return
        self.mouse_at = pos
        start = time.perf_counter()
        self.hover_at(*pos)
        self._hover_timer.setInterval(max(HOVER_PICK_MS, round(HOVER_REST * 1000.0 * (time.perf_counter() - start))))

    def _show_hover(self, sel: SelectionInfo, *, on_top: bool = False) -> bool:
        """Light up what a click would pick (no drawing yet). True: something changed."""
        now = [sel.entity_id if sel.kind == kind else None for kind in ("face", "edge", "sketch")]
        if now == [self.hover_face, self.hover_edge, self.hover_area]:
            return False
        self.hover_face, self.hover_edge, self.hover_area = now
        self._on_top((self._hover_face_actor, self._hover_edge_actor), on_top or self._turn is not None)
        if sel.kind == "sketch":
            lit = self._fill_area(self._hover_face_poly, sel.entity_id)
        else:
            lit = sel.kind == "face" and sel.entity_id != self.selected_face and self._fill_face(self._hover_face_poly, sel.entity_id)
        self._hover_face_actor.SetVisibility(1 if lit else 0)
        lines = [sel.entity_id] if sel.kind == "edge" else self._rims_of(sel.entity_id) if lit and sel.kind == "face" else []
        filled = bool(lines) and self._edge_lines_polydata(self._hover_edge_poly, lines)
        self._hover_edge_actor.SetVisibility(1 if filled and self.model_visible else 0)
        return True

    def _rims_of(self, face: int) -> list[int]:
        """The rims of a hole or rod: seen from straight above there is nothing else of it to light up."""
        rims = self.pick_rule().rims if self.pick_rule is not None else ()
        return [e for ring, wall, _inside in rims if face in wall for e in ring]

    def _show_hover_face(self, face: int | None) -> None:
        self._show_hover(SelectionInfo("none", -1) if face is None else SelectionInfo("face", face))

    def hover_at(self, x: float, y: float) -> int:
        """Light up what a click at display pixel (x, y) would pick; returns the index of an edge (-1: no edge)."""
        sel = self.pick_entity(x, y)
        if sel.kind == "edge" and self.hover_edge_filter is not None and sel.entity_id not in self.hover_edge_filter:
            sel = self._info(None, x, y)  # an edge that cannot be picked (a seam): no pre-highlight
        edge = sel.entity_id if sel.kind == "edge" else -1
        changed = (None if edge < 0 else edge) != self.hover_edge
        if self._show_hover(sel):
            self._render()
        if changed:
            self.edge_hovered.emit(edge)
        self.hovered.emit(sel)
        return edge

    def clear_edge_highlights(self) -> None:
        """No picked-edge or hover highlight."""
        self.set_hover_edge(None)
        self.set_picked_edges(())

    def _highlight_face(self, face_id: int) -> None:
        assert self._display_mesh is not None
        if not self._fill_face(self._hl_face_poly, face_id):
            self.clear_selection()
            return
        rims = self._rims_of(face_id)
        self._hl_edge_actor.SetVisibility(1 if rims and self._edge_lines_polydata(self._hl_edge_poly, rims) else 0)
        self._hl_face_actor.VisibilityOn()
        self.selected_face = face_id
        self._show_hover_face(None)
        self._render()

    def _highlight_area(self, index: int) -> None:
        if not self._fill_area(self._hl_face_poly, index):
            self.clear_selection()
            return
        self._hl_edge_actor.VisibilityOff()
        self._hl_face_actor.VisibilityOn()
        self.selected_face = None
        self._show_hover_face(None)
        self._render()

    def _fill_area(self, poly: vtkPolyData, index: int) -> bool:
        """Fill ``poly`` with a closed area of a finished sketch."""
        if not 0 <= index < len(self.flat_areas):
            return False
        fill_triangles_polydata(poly, self.flat_areas[index].triangles)
        poly.GetPointData().Initialize()
        return True

    def _fill_face(self, poly: vtkPolyData, face_id: int) -> bool:
        """Fill ``poly`` with the triangles of a face of the loaded mesh; False when it has none."""
        if self._display_mesh is None:
            return False
        tris = self._display_mesh.triangles[self._display_mesh.face_ids == face_id]
        if tris.size == 0:
            return False
        poly.SetPoints(self._face_poly.GetPoints())
        poly.GetPointData().SetNormals(self._face_poly.GetPointData().GetNormals())
        n_tri = len(tris)
        cells = np.empty((n_tri, 4), dtype=np.int64)
        cells[:, 0] = 3
        cells[:, 1:] = tris
        vtk_cells = vtkCellArray()
        vtk_cells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(np.ascontiguousarray(cells.ravel()), deep=True))
        poly.SetPolys(vtk_cells)
        poly.Modified()
        return True

    def _highlight_edge(self, edge_id: int) -> None:
        assert self._display_mesh is not None
        if not self._edge_lines_polydata(self._hl_edge_poly, [edge_id]):
            self.clear_selection()
            return
        self._hl_face_actor.VisibilityOff()
        self.selected_face = None
        self._show_hover_face(None)
        self._hl_edge_actor.VisibilityOn()
        self._render()

    # ------------------------------------------------------------------
    # The view: where it stands and how it moves (the math is in ``ui_desktop/camera.py``)
    # ------------------------------------------------------------------

    def pose(self) -> Pose:
        """Where the view stands, or where a glide is taking it."""
        return self._glide[1] if self._glide is not None else Pose.of(self.camera_state())

    def _apply(self, pose: Pose) -> None:
        self._turn = None
        cam = self.renderer.GetActiveCamera()
        cam.SetFocalPoint(*pose.focal)
        cam.SetPosition(*pose.eye)
        cam.SetViewUp(*pose.up)
        cam.SetViewAngle(pose.angle_deg)
        cam.SetParallelProjection(pose.parallel)
        cam.SetParallelScale(pose.half_mm)
        self.renderer.ResetCameraClippingRange()

    @property
    def gliding(self) -> bool:
        return self._glide is not None

    def go_to(self, pose: Pose, glide: bool = True) -> None:
        """Change the view, gliding when there is someone to see it. ``camera_state`` and ``pose`` are those of the end at once."""
        self._under = None  # another point is under the mouse then
        self._glide_to(pose, GLIDE_MS if glide else 0, cam_math.eased)

    def _glide_to(self, pose: Pose, ms: float, pace: Callable[[float], float]) -> None:
        """From what is seen now, also in the middle of another glide."""
        self._glide = None
        if ms > 0 and self._initialized and self.isVisible():
            self._glide = (Pose.of(self.camera_state()), pose, time.perf_counter())
            self._glide_ms, self._glide_pace = ms, pace
            self._glide_timer.start()
            return
        self._glide_timer.stop()
        self._apply(pose)
        self._render()

    def _glide_on(self) -> None:
        if self._glide is None:
            self._glide_timer.stop()
            return
        start, end, since = self._glide
        now = time.perf_counter()
        share = 1000.0 * (now - since) / min(self._glide_ms, max(GLIDE_MS, 1))
        if share >= 1.0:
            self.finish_glide()
            return
        self._apply(cam_math.between(start, end, self._glide_pace(share)))
        self._render()
        if 1000.0 * (time.perf_counter() - now) > SLOW_FRAME_MS:
            self.finish_glide()

    def finish_glide(self) -> None:
        """Be where the glide was going."""
        if self._glide is not None:
            end, self._glide = self._glide[1], None
            self._glide_timer.stop()
            self._apply(end)
            self._render()

    def _aspect(self) -> float:
        w, h = self.display_size()
        return w / h

    @staticmethod
    def _preset(preset: str) -> tuple[cam_math.Vec3, cam_math.Vec3]:
        presets = {
            "iso": (-45.0, 31.0), "front": (-90.0, 0.0), "back": (90.0, 0.0), "right": (0.0, 0.0), "left": (180.0, 0.0),
            "top": (-90.0, 90.0), "bottom": (-90.0, -90.0),
        }
        return cam_math.upright(*presets.get(preset.lower(), presets["iso"]))

    def _fitted(self, back: cam_math.Vec3, up: cam_math.Vec3) -> Pose:
        """The view from that side with the whole part in it (not the bed around it); without a part, the sketches."""
        box = self._view_box()
        if box is None and self._ref_sketch_poly.GetNumberOfPoints():
            b = self._ref_sketch_poly.GetBounds()
            box = np.array(b[::2]), np.array(b[1::2])
        low, high = box if box is not None else (np.array([-EMPTY_HALF_MM, -EMPTY_HALF_MM, 0.0]), np.array([EMPTY_HALF_MM, EMPTY_HALF_MM, 0.0]))
        return cam_math.fit(back, up, tuple(low.tolist()), tuple(high.tolist()), self._aspect())

    def fit_all(self, _checked: bool = False, *, glide: bool = True) -> None:
        """The whole part in the view, from the side it is seen from now. While sketching the view stays flat."""
        now = self.pose()
        pose = self._fitted(now.back, now.up)
        self.go_to(replace(pose, parallel=True) if now.parallel else pose, glide)

    def set_view_preset(self, preset: str, *, glide: bool = True) -> None:
        self.go_to(self._fitted(*self._preset(preset)), glide)

    def show_spot(self, spot: Spot) -> None:
        """The view that belongs to a part of the view cube, with the whole part in it."""
        self.go_to(self._fitted(*spot_view(spot, self.pose())))

    def point_under(self, x: float, y: float) -> cam_math.Vec3:
        """What is under the mouse: a point of the part or of the sketch, else one as far away as the middle of the view."""
        if self._sketch_plane is not None:
            uv = pick_on_plane(self.camera_state(), self._sketch_plane, x, y)
            if uv is not None:
                return tuple(float(v) for v in np.asarray(self._sketch_plane.to_world(uv)).reshape(-1)[:3])  # type: ignore[return-value]
        elif self.model_drawn and self._display_mesh is not None:
            hit = pick_face(self._display_mesh, self.camera_state(), x, y)
            if hit is not None:
                return hit[1]
        pose, state = self.pose(), self.camera_state()
        origin, way = pixel_ray(state, x, y)
        far = float(np.dot(np.array(pose.focal) - origin, -np.array(pose.back))) / max(float(np.dot(way, -np.array(pose.back))), 1e-9)
        return tuple(float(v) for v in origin + far * way)  # type: ignore[return-value]

    def orbit_pivot(self, x: float, y: float) -> tuple[cam_math.Vec3, bool]:
        """What the view turns around, and whether it is a spot of the part: the one under the mouse. Beside the part, its middle, or
        the nearest corner of it that is in sight."""
        mesh, state = self._pivot_mesh(), self.camera_state()
        if mesh is not None:
            hit = pick_face(mesh, state, x, y)
            if hit is not None:
                return hit[1], True
        box = self._part_box()
        if box is None:
            return self.pose().focal, False
        middle = tuple(float(v) for v in 0.5 * (box[0] + box[1]))
        w, h = state.width_px, state.height_px
        u, v = world_to_display(state, middle)
        if mesh is None or (0 <= u <= w and 0 <= v <= h):
            return middle, False  # type: ignore[return-value]
        points = mesh.vertices[:: max(1, len(mesh.vertices) // 20000)]
        forward, right, up = state.basis()
        rel = points - np.asarray(state.position)
        depth = rel @ forward
        px = h / (2.0 * (state.parallel_scale if state.parallel else math.tan(math.radians(state.view_angle_deg) / 2.0) * np.maximum(depth, 1e-9)))
        across, high = w / 2.0 + rel @ right * px, h / 2.0 + rel @ up * px
        seen = (depth > 0.0) & (across >= 0) & (across <= w) & (high >= 0) & (high <= h)
        if not seen.any():
            return middle, False  # type: ignore[return-value]
        near = int(np.argmin(np.where(seen, np.hypot(across - x, high - y), np.inf)))
        return tuple(float(c) for c in points[near]), True  # type: ignore[return-value]

    def _pivot_mesh(self) -> DisplayMesh | None:
        """The part the view turns around, unless a sketch is drawn over it or it is hidden."""
        return self._display_mesh if self._sketch_plane is None and self.model_drawn and self.has_model else None

    def navigate(self, how: str, dx: float, dy: float, point: cam_math.Vec3, *, keep: bool = True) -> None:
        """One move of the mouse during a drag, in display pixels. ``keep``: hold on to the part at the rim of the view."""
        pose, ratio = self.pose(), self._pixel_ratio()
        if how == "orbit":
            pose = cam_math.orbit(pose, dx / ratio, dy / ratio, point)
        elif how == "pan":
            pose = cam_math.pan(pose, dx, dy, self.display_size()[1], point)
        else:
            pose = self._zoomed(pose, 1.01 ** (dy / ratio), point)
        self._under = None
        self._apply(self._kept(pose) if keep else pose)
        self._render_soon()

    def _kept(self, pose: Pose) -> Pose:
        """Never lose the part: a piece of it stays in the view. While sketching: of the part or the sketch, whatever is there."""
        box = self._part_box()
        if box is None or self._sketch_plane is not None:
            return pose
        return cam_math.keep_in_sight(pose, tuple(box[0].tolist()), tuple(box[1].tolist()), *self.display_size())

    def _render_soon(self) -> None:
        """Draw once for all the moves of the mouse that came in while the last picture was drawn."""
        if not self._render_timer.isActive():
            self._render_timer.start()

    def _zoomed(self, pose: Pose, factor: float, at: cam_math.Vec3) -> Pose:
        box = self._view_box()
        size = max(float(np.linalg.norm(box[1] - box[0])) if box is not None else 2.0 * EMPTY_HALF_MM, 1.0)
        most = 5.0 * size if self.bed is None else max(5.0 * size, 1.5 * max(self.bed[1]))
        return cam_math.zoom(pose, factor, at, least_mm=2e-3 * size, most_mm=max(most, pose.half_mm))

    def zoom_at(self, x: int, y: int, factor: float) -> None:
        """Nearer (``factor`` over 1) or farther; what is under display pixel (x, y) stays there."""
        if self._under is None or self._under[0] != (x, y):  # the next notches of the wheel hold on to the same point
            self._under = (x, y), self.point_under(x, y)
        self._glide_to(self._kept(self._zoomed(self.pose(), factor, self._under[1])), WHEEL_MS, cam_math.braked)

    def wheel(self, x: int, y: int, notches: float) -> None:
        """The wheel was turned (a touch pad sends small parts of a notch). A sketch tool may use whole notches for itself."""
        if self.sketch_input_enabled and self.sketch_wheel_handler is not None:
            total = self._wheel_rest + notches
            step = int(math.copysign(1, total)) if abs(total) >= 1.0 - 1e-9 else 0
            if self.sketch_wheel_handler(step):
                self._wheel_rest = total - step
                return
        self._wheel_rest = 0.0
        self.zoom_at(x, y, cam_math.ZOOM_STEP ** (-notches if self.wheel_reversed else notches))

    # -- the view cube ----------------------------------------------------------------------------------------------

    def cube_spot(self, x: float, y: float) -> Spot | None:
        return self.cube.spot(x, y, self.pose())

    def hover_cube(self, x: float, y: float) -> bool:
        """Light up what a click on the view cube would take; True when the mouse is on it."""
        spot = self.cube_spot(x, y)
        if spot is not None:
            self.hold_hover()
        if spot is not None and (self.hover_face is not None or self.hover_edge is not None):
            self.stop_hover()
        if self.cube.set_hover(spot):
            self._render()
        return spot is not None

    def _before_drawing(self, _renderer: object, _event: str) -> None:
        """The cube turns with the view and stays in its corner; lines are as wide on every screen."""
        w, h = self.display_size()
        ratio = self._pixel_ratio()
        self.cube.place(w, h, ratio)
        cam = self.renderer.GetActiveCamera()
        back = -np.asarray(cam.GetDirectionOfProjection())
        self.cube.turn(Pose((0.0, 0.0, 0.0), tuple(back.tolist()), cam.GetViewUp(), 1.0))
        if ratio != self._ratio:
            self._ratio = ratio
            for actor, width in self._widths:
                actor.GetProperty().SetLineWidth(width * ratio)

    def _render(self) -> None:
        if self._initialized:
            self.vtk_widget.GetRenderWindow().Render()

    def shutdown(self) -> None:
        self._hover_timer.stop()
        self._glide_timer.stop()
        self._render_timer.stop()
        self._glide = None
        if self._initialized:
            self.vtk_widget.Finalize()
            self._initialized = False
