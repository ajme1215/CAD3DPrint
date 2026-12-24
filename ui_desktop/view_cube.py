"""The view cube in the corner of the 3D view: which part of it is under the mouse, and the view that belongs to it.

Its six faces, twelve edges and eight corners can be clicked. A spot is three numbers from -1, 0 and 1: (0, -1, 0) is the front,
(1, -1, 1) the corner at the right front top. Drawing is in ``ViewCube``; the rest is plain math.
"""

from __future__ import annotations

import math

import numpy as np
from vtkmodules.vtkCommonCore import vtkPoints, vtkUnsignedCharArray
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
from vtkmodules.vtkRenderingCore import vtkActor, vtkFollower, vtkPolyDataMapper, vtkRenderer
from vtkmodules.vtkRenderingFreeType import vtkVectorText

from cad_core.sketch.picking import CameraState, pixel_ray
from ui_desktop.camera import Pose, Vec3, angles_of, upright

Spot = tuple[int, int, int]

#: Side of the square the cube is drawn in, on an unscaled screen, and its distance from the corner of the view
CUBE_PX, CUBE_GAP_PX = 104, 8
#: The strip along each side of a face that means the edge or the corner (of half the side of the cube)
_RIM = 0.34
#: Half the height of what the little view shows; the cube goes from -1 to 1
_HALF = 2.05
NAMES: dict[Spot, str] = {
    (0, -1, 0): "FRONT", (0, 1, 0): "BACK", (1, 0, 0): "RIGHT", (-1, 0, 0): "LEFT", (0, 0, 1): "TOP", (0, 0, -1): "BOTTOM",
}
_SIDE_COLOR, _RIM_COLOR, _HOVER_COLOR = (206, 213, 222), (176, 186, 199), (92, 169, 255)
_TEXT_COLOR = (0.16, 0.20, 0.26)
_AXES = (((1.0, 0.36, 0.36), "X"), ((0.42, 0.80, 0.42), "Y"), ((0.42, 0.62, 1.0), "Z"))


def spot_view(spot: Spot, now: Pose) -> tuple[Vec3, Vec3]:
    """(back, up) of the view of ``spot``. From above or below the part is seen squarely, turned as little as possible from ``now``."""
    x, y, z = spot
    if x or y:
        return upright(math.degrees(math.atan2(y, x)), math.degrees(math.atan2(z, math.hypot(x, y))))
    turn, _tip = angles_of(now)
    return upright(90.0 * round(turn / 90.0), 90.0 * z)


def _face_axes(spot: Spot) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(out, right, up) of a face as its name is read."""
    out = np.array(spot, dtype=float)
    up = np.array([0.0, 0.0, 1.0]) if spot[2] == 0 else np.array([0.0, float(spot[2]), 0.0])
    return out, np.cross(up, out), up


def spot_at(back: Vec3, up: Vec3, x: float, y: float) -> Spot | None:
    """The part of the cube at ``x``, ``y`` (-1..1 over the little view, y up), seen from ``back``."""
    camera = CameraState(tuple(10.0 * b for b in back), (0.0, 0.0, 0.0), up, 100, 100, True, _HALF)  # type: ignore[arg-type]
    origin, way = pixel_ray(camera, 50.0 * (x + 1.0), 50.0 * (y + 1.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        one, two = (-1.0 - origin) / way, (1.0 - origin) / way
    first = np.where(np.abs(way) < 1e-12, np.where(np.abs(origin) <= 1.0, -np.inf, np.inf), np.minimum(one, two))
    last = np.where(np.abs(way) < 1e-12, np.where(np.abs(origin) <= 1.0, np.inf, -np.inf), np.maximum(one, two))
    if first.max() > last.min():
        return None
    p = origin + float(first.max()) * way
    return tuple(int(math.copysign(1, v)) if abs(v) > 1.0 - _RIM else 0 for v in p)  # type: ignore[return-value]


class ViewCube:
    """Draws the cube in its own small part of the window, turned like the view."""

    def __init__(self, window) -> None:  # noqa: ANN001  (a vtkRenderWindow)
        self.renderer = vtkRenderer()
        self.renderer.SetLayer(2)
        self.renderer.InteractiveOff()
        self.renderer.GetActiveCamera().ParallelProjectionOn()
        self.renderer.GetActiveCamera().SetParallelScale(_HALF)
        window.SetNumberOfLayers(3)
        window.AddRenderer(self.renderer)
        self.visible = True
        self.hover: Spot | None = None
        self._box = (0, 0, 1)  # left, bottom, side in display pixels
        self._cells: list[Spot] = []
        self._colors = vtkUnsignedCharArray()
        self._colors.SetNumberOfComponents(3)
        self._make_cube()
        self._make_names()
        self._make_axes()
        self._color()

    def _add(self, poly: vtkPolyData, color: tuple[float, float, float] | None = None, width: float = 1.0) -> vtkActor:
        mapper, actor = vtkPolyDataMapper(), vtkActor()
        mapper.SetInputData(poly)
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.LightingOff()
        prop.SetLineWidth(width)
        if color is not None:
            mapper.ScalarVisibilityOff()
            prop.SetColor(*color)
        self.renderer.AddActor(actor)
        return actor

    def _make_cube(self) -> None:
        points, cells = vtkPoints(), vtkCellArray()
        cuts = (-1.0, -1.0 + _RIM, 1.0 - _RIM, 1.0)
        for spot in NAMES:
            out, right, up = _face_axes(spot)
            for i in range(3):
                for j in range(3):
                    cells.InsertNextCell(4)
                    for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                        cells.InsertCellPoint(points.InsertNextPoint(*(out + cuts[a] * right + cuts[b] * up)))
                    self._cells.append(tuple(int(v) for v in out + (i - 1) * right + (j - 1) * up))  # type: ignore[arg-type]
        self._poly = vtkPolyData()
        self._poly.SetPoints(points)
        self._poly.SetPolys(cells)
        self._poly.GetCellData().SetScalars(self._colors)
        self._add(self._poly)

    def _make_names(self) -> None:
        for spot, name in NAMES.items():
            out, right, up = _face_axes(spot)
            text = vtkVectorText()
            text.SetText(name)
            text.Update()
            x0, x1, y0, y1, _z0, _z1 = text.GetOutput().GetBounds()
            size = min(1.12 / (x1 - x0), 0.32 / (y1 - y0))
            m = vtkTransform()
            m.SetMatrix([
                *(v for row in range(3) for v in (right[row], up[row], out[row], 1.004 * out[row])), 0.0, 0.0, 0.0, 1.0,
            ])
            m.Scale(size, size, size)
            m.Translate(-0.5 * (x0 + x1), -0.5 * (y0 + y1), 0.0)
            on_face = vtkTransformPolyDataFilter()
            on_face.SetTransform(m)
            on_face.SetInputConnection(text.GetOutputPort())
            on_face.Update()
            self._add(on_face.GetOutput(), _TEXT_COLOR)

    def _make_axes(self) -> None:
        """X, Y and Z along the edges of the cube that are seen from the front, a little outside it."""
        lines = (((-1.12, -1.12, -1.12), (1.3, -1.12, -1.12)), ((1.12, -1.12, -1.12), (1.12, 1.3, -1.12)), ((-1.12, -1.12, -1.12), (-1.12, -1.12, 1.3)))
        for i, (color, name) in enumerate(_AXES):
            start, end = (np.array(p) for p in lines[i])
            points, line = vtkPoints(), vtkCellArray()
            line.InsertNextCell(2)
            for p in (start, end):
                line.InsertCellPoint(points.InsertNextPoint(*p))
            poly = vtkPolyData()
            poly.SetPoints(points)
            poly.SetLines(line)
            self._add(poly, color, 2.5)
            self._add_letter(name, end + (0.24 * np.eye(3)[i]), color)

    def _add_letter(self, name: str, at: np.ndarray, color: tuple[float, float, float]) -> None:
        """A letter that always faces the user."""
        text = vtkVectorText()
        text.SetText(name)
        mapper, actor = vtkPolyDataMapper(), vtkFollower()
        mapper.SetInputConnection(text.GetOutputPort())
        actor.SetMapper(mapper)
        text.Update()
        x0, x1, y0, y1, *_z = text.GetOutput().GetBounds()
        actor.SetOrigin(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0)
        actor.SetPosition(*(at - np.array(actor.GetOrigin())))
        actor.SetScale(0.36)
        actor.SetCamera(self.renderer.GetActiveCamera())
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().LightingOff()
        self.renderer.AddActor(actor)

    def _color(self) -> None:
        self._colors.SetNumberOfTuples(len(self._cells))
        for i, spot in enumerate(self._cells):
            color = _HOVER_COLOR if spot == self.hover else _SIDE_COLOR if spot in NAMES else _RIM_COLOR
            self._colors.SetTuple3(i, *color)
        self._colors.Modified()
        self._poly.Modified()

    def show(self, on: bool) -> None:
        self.visible = on
        self.renderer.SetDraw(on)

    def place(self, width: int, height: int, ratio: float) -> None:
        """In the top right corner of a view of ``width`` x ``height`` display pixels."""
        side, gap = round(CUBE_PX * ratio), round(CUBE_GAP_PX * ratio)
        side = max(1, min(side, width - gap, height - gap))
        self._box = (width - gap - side, height - gap - side, side)
        left, bottom, _ = self._box
        self.renderer.SetViewport(left / width, bottom / height, (left + side) / width, (bottom + side) / height)

    def turn(self, pose: Pose) -> None:
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(0.0, 0.0, 0.0)
        camera.SetPosition(*(10.0 * b for b in pose.back))
        camera.SetViewUp(*pose.up)
        camera.SetClippingRange(1.0, 30.0)

    def inside(self, x: float, y: float) -> bool:
        left, bottom, side = self._box
        return self.visible and left <= x <= left + side and bottom <= y <= bottom + side

    def spot(self, x: float, y: float, pose: Pose) -> Spot | None:
        """The part of the cube under display pixel ``x``, ``y``."""
        if not self.inside(x, y):
            return None
        left, bottom, side = self._box
        return spot_at(pose.back, pose.up, 2.0 * (x - left) / side - 1.0, 2.0 * (y - bottom) / side - 1.0)

    def set_hover(self, spot: Spot | None) -> bool:
        """Light up a part; True when that changed something."""
        if spot == self.hover:
            return False
        self.hover = spot
        self._color()
        return True
