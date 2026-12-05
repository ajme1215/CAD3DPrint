"""Hardware-accelerated VTK 9.6 OpenGL 3D CAD viewport for PySide6."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import vtkmodules.qt

vtkmodules.qt.PyQtImpl = "PySide6"

import vtkmodules.vtkInteractionStyle  # noqa: F401,E402
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401,E402
from PySide6.QtCore import Signal  # noqa: E402
from PySide6.QtWidgets import QVBoxLayout, QWidget  # noqa: E402
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor  # noqa: E402
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray  # noqa: E402
from vtkmodules.vtkCommonCore import vtkPoints  # noqa: E402
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData  # noqa: E402
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera  # noqa: E402
from vtkmodules.vtkRenderingAnnotation import vtkAxesActor  # noqa: E402
from vtkmodules.vtkRenderingCore import (  # noqa: E402
    vtkActor,
    vtkCellPicker,
    vtkPolyDataMapper,
    vtkRenderer,
)
from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget  # noqa: E402

from cad_core.tessellation import DisplayMesh
from cad_core.units import MM_PER_INCH, Unit


@dataclass(frozen=True, slots=True)
class SelectionInfo:
    """Emitted when the user picks an analytical B-Rep face or edge in the 3D viewport."""

    kind: str  # "face" | "edge" | "none"
    entity_id: int  # 0-based B-Rep face_index or edge_index (-1 if none)


class _CadInteractorStyle(vtkInteractorStyleTrackballCamera):
    """CAD navigation style: Left-click picks face/edge, Left/Right-drag orbits, Shift+drag/Middle-drag pans."""

    def __init__(self, viewport: CadViewportWidget) -> None:
        super().__init__()
        self._vp = viewport
        self._press_pos: tuple[int, int] = (0, 0)
        self._left_down = False
        self.AddObserver("LeftButtonPressEvent", self._on_left_down)
        self.AddObserver("LeftButtonReleaseEvent", self._on_left_up)
        self.AddObserver("RightButtonPressEvent", self._on_right_down)
        self.AddObserver("RightButtonReleaseEvent", self._on_right_up)
        self.AddObserver("MiddleButtonPressEvent", self._on_middle_down)
        self.AddObserver("MiddleButtonReleaseEvent", self._on_middle_up)

    def _on_left_down(self, obj: object, event: str) -> None:
        self._left_down = True
        self._press_pos = self.GetInteractor().GetEventPosition()
        self.OnLeftButtonDown()

    def _on_left_up(self, obj: object, event: str) -> None:
        pos = self.GetInteractor().GetEventPosition()
        self.OnLeftButtonUp()
        if self._left_down:
            self._left_down = False
            dx = pos[0] - self._press_pos[0]
            dy = pos[1] - self._press_pos[1]
            if math.hypot(dx, dy) < 4.0:
                self._vp._handle_pick(pos[0], pos[1])

    def _on_right_down(self, obj: object, event: str) -> None:
        inter = self.GetInteractor()
        if inter.GetShiftKey():
            self.StartPan()
        else:
            self.StartRotate()

    def _on_right_up(self, obj: object, event: str) -> None:
        self.EndPan()
        self.EndRotate()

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

    def __init__(self, parent: QWidget | None = None, *, init_vtk: bool = True) -> None:
        super().__init__(parent)
        self._display_mesh: DisplayMesh | None = None
        self._display_mode: str = "shaded_edges"
        self._selection_mode: str = "auto"
        self._unit: Unit = Unit.MM
        self._initialized = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.vtk_widget = QVTKRenderWindowInteractor(self)
        layout.addWidget(self.vtk_widget)

        self.renderer = vtkRenderer()
        self.renderer.SetBackground(0.11, 0.13, 0.16)
        self.renderer.SetBackground2(0.20, 0.24, 0.30)
        self.renderer.GradientBackgroundOn()
        self.vtk_widget.GetRenderWindow().AddRenderer(self.renderer)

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

        self._rebuild_grid()

        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.008)

        self._style = _CadInteractorStyle(self)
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

    def _rebuild_grid(self, half_extent_mm: float = 120.0) -> None:
        step = 10.0 if self._unit == Unit.MM else MM_PER_INCH * 0.5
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

    def set_unit(self, unit: Unit) -> None:
        self._unit = unit
        self._rebuild_grid()
        self._render()

    def set_grid_visible(self, visible: bool) -> None:
        self._grid_actor.SetVisibility(1 if visible else 0)
        self._render()

    def set_display_mode(self, mode: str) -> None:
        self._display_mode = mode
        if mode == "shaded_edges":
            self._face_actor.VisibilityOn()
            self._face_actor.GetProperty().SetRepresentationToSurface()
            self._edge_actor.VisibilityOn()
        elif mode == "shaded":
            self._face_actor.VisibilityOn()
            self._face_actor.GetProperty().SetRepresentationToSurface()
            self._edge_actor.VisibilityOff()
        elif mode == "wireframe":
            self._face_actor.VisibilityOff()
            self._edge_actor.VisibilityOn()
        self._render()

    def set_selection_mode(self, mode: str) -> None:
        if mode in {"auto", "face", "edge"}:
            self._selection_mode = mode

    def clear_selection(self) -> None:
        self._hl_face_actor.VisibilityOff()
        self._hl_edge_actor.VisibilityOff()
        self._render()

    def load_display_mesh(self, mesh: DisplayMesh, *, reset_camera: bool = False) -> None:
        """Upload a DisplayMesh (vertices, triangles, face_ids, B-Rep edges) to OpenGL."""
        self._display_mesh = mesh
        self.clear_selection()

        # Upload faces
        if len(mesh.vertices) > 0 and len(mesh.triangles) > 0:
            v_vtk = vtkPoints()
            v_vtk.SetData(numpy_to_vtk(np.ascontiguousarray(mesh.vertices, dtype=np.float64), deep=True))
            self._face_poly.SetPoints(v_vtk)

            n_tri = len(mesh.triangles)
            cells = np.empty((n_tri, 4), dtype=np.int64)
            cells[:, 0] = 3
            cells[:, 1:] = mesh.triangles
            vtk_cells = vtkCellArray()
            vtk_cells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(np.ascontiguousarray(cells.ravel()), deep=True))
            self._face_poly.SetPolys(vtk_cells)

            fids_arr = numpy_to_vtk(np.ascontiguousarray(mesh.face_ids, dtype=np.int32), deep=True)
            fids_arr.SetName("FaceId")
            self._face_poly.GetCellData().AddArray(fids_arr)
        else:
            self._face_poly.SetPoints(vtkPoints())
            self._face_poly.SetPolys(vtkCellArray())

        self._face_poly.Modified()

        # Upload B-Rep edges
        if len(mesh.edge_points) > 0 and len(mesh.edge_lines) > 0:
            ep_vtk = vtkPoints()
            ep_vtk.SetData(numpy_to_vtk(np.ascontiguousarray(mesh.edge_points, dtype=np.float64), deep=True))
            self._edge_poly.SetPoints(ep_vtk)

            n_lines = len(mesh.edge_lines)
            lcells = np.empty((n_lines, 3), dtype=np.int64)
            lcells[:, 0] = 2
            lcells[:, 1:] = mesh.edge_lines
            vtk_lcells = vtkCellArray()
            vtk_lcells.ImportLegacyFormat(numpy_to_vtkIdTypeArray(np.ascontiguousarray(lcells.ravel()), deep=True))
            self._edge_poly.SetLines(vtk_lcells)

            eids_arr = numpy_to_vtk(np.ascontiguousarray(mesh.edge_ids, dtype=np.int32), deep=True)
            eids_arr.SetName("EdgeId")
            self._edge_poly.GetCellData().AddArray(eids_arr)
        else:
            self._edge_poly.SetPoints(vtkPoints())
            self._edge_poly.SetLines(vtkCellArray())

        self._edge_poly.Modified()

        if reset_camera:
            self.fit_all()
        else:
            self._render()

    def _handle_pick(self, x: int, y: int) -> None:
        if self._display_mesh is None:
            return

        picked_edge_id: int | None = None
        picked_face_id: int | None = None

        if self._selection_mode in {"auto", "edge"} and self._edge_actor.GetVisibility():
            self._picker.InitializePickList()
            self._picker.AddPickList(self._edge_actor)
            self._picker.PickFromListOn()
            self._picker.SetTolerance(0.012)
            if self._picker.Pick(x, y, 0, self.renderer):
                cell_id = self._picker.GetCellId()
                if 0 <= cell_id < len(self._display_mesh.edge_ids):
                    picked_edge_id = int(self._display_mesh.edge_ids[cell_id])

        if picked_edge_id is None and self._selection_mode in {"auto", "face"} and self._face_actor.GetVisibility():
            self._picker.InitializePickList()
            self._picker.AddPickList(self._face_actor)
            self._picker.PickFromListOn()
            self._picker.SetTolerance(0.005)
            if self._picker.Pick(x, y, 0, self.renderer):
                cell_id = self._picker.GetCellId()
                if 0 <= cell_id < len(self._display_mesh.face_ids):
                    picked_face_id = int(self._display_mesh.face_ids[cell_id])

        self._picker.PickFromListOff()

        if picked_edge_id is not None:
            self._highlight_edge(picked_edge_id)
            self.entity_selected.emit(SelectionInfo(kind="edge", entity_id=picked_edge_id))
        elif picked_face_id is not None:
            self._highlight_face(picked_face_id)
            self.entity_selected.emit(SelectionInfo(kind="face", entity_id=picked_face_id))
        else:
            self.clear_selection()
            self.entity_selected.emit(SelectionInfo(kind="none", entity_id=-1))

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
        if self._axes_widget is not None:
            self._axes_widget.EnabledOff()
            self._axes_widget = None
        if self._initialized:
            self.vtk_widget.Finalize()
            self._initialized = False
