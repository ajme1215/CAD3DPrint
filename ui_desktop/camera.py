"""How the 3D view moves: orbit, zoom to the mouse, pan, fit and glide. Plain math on ``Pose``, without VTK or a window.

An upright pose keeps Z up on the screen. Orbiting turns it around Z and tips it between straight down and straight up, so the view
never tilts sideways.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from cad_core.sketch.picking import CameraState

Vec3 = tuple[float, float, float]

#: A drag over this many pixels (on an unscaled screen) turns the view half round
ORBIT_PX = 420.0
#: One notch of the wheel
ZOOM_STEP = 1.18
#: Room around the part when it is fitted into the view
FIT_MARGIN = 1.18
#: So much of the part (pixels) stays in the view, whatever is done with the mouse
KEEP_PX = 70.0
#: A glide between a normal and a flat (parallel) view goes through this view angle, which looks the same as flat
_NARROW_DEG = 1.0
VIEW_ANGLE_DEG = 30.0


def _t3(v: np.ndarray) -> Vec3:
    return (float(v[0]), float(v[1]), float(v[2]))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


@dataclass(frozen=True, slots=True)
class Pose:
    """``half_mm``: half the height of what is seen at the distance of ``focal``. ``parallel``: a flat view, as for sketching."""

    focal: Vec3
    back: Vec3  # unit vector from the focal point to the eye
    up: Vec3
    half_mm: float
    parallel: bool = False
    angle_deg: float = VIEW_ANGLE_DEG

    @property
    def distance(self) -> float:
        """From the eye to the focal point. A flat view looks the same from everywhere; far away nothing is behind the eye."""
        angle = _NARROW_DEG if self.parallel else self.angle_deg
        return self.half_mm / math.tan(math.radians(angle) / 2.0)

    @property
    def eye(self) -> Vec3:
        return _t3(np.array(self.focal) + self.distance * np.array(self.back))

    @property
    def right(self) -> np.ndarray:
        return np.cross(self.up, self.back)

    def state(self, width: int, height: int) -> CameraState:
        return CameraState(self.eye, self.focal, self.up, width, height, self.parallel, self.half_mm, self.angle_deg)

    @classmethod
    def of(cls, state: CameraState) -> Pose:
        """The pose of a camera as it stands."""
        forward, _right, up = state.basis()
        half = state.parallel_scale
        if not state.parallel:
            far = float(np.linalg.norm(np.subtract(state.focal_point, state.position)))
            half = far * math.tan(math.radians(state.view_angle_deg) / 2.0)
        angle = VIEW_ANGLE_DEG if state.parallel else state.view_angle_deg
        return cls(state.focal_point, _t3(-forward), _t3(up), float(half), state.parallel, angle)


def upright(turn_deg: float, tip_deg: float) -> tuple[Vec3, Vec3]:
    """(back, up) of the view from the side at ``turn_deg`` around Z (0: from +X, -90: from the front), ``tip_deg`` above the level."""
    a, e = math.radians(turn_deg), math.radians(max(-90.0, min(90.0, tip_deg)))
    ca, sa, ce, se = math.cos(a), math.sin(a), math.cos(e), math.sin(e)
    return (ce * ca, ce * sa, se), (-se * ca, -se * sa, ce)


def angles_of(pose: Pose) -> tuple[float, float]:
    """(turn, tip) of the upright view nearest to ``pose``. Straight from above or below, what is up on the screen says which way."""
    b, u = np.array(pose.back), np.array(pose.up)
    tip = math.degrees(math.asin(max(-1.0, min(1.0, float(b[2])))))
    way = b if math.hypot(b[0], b[1]) > 1e-6 else (-u if b[2] > 0 else u)
    return math.degrees(math.atan2(way[1], way[0])), tip


def is_upright(pose: Pose) -> bool:
    _back, up = upright(*angles_of(pose))
    return float(np.dot(up, pose.up)) > 1.0 - 1e-6


def orbit(pose: Pose, dx_px: float, dy_px: float, pivot: Vec3) -> Pose:
    """Turned by a drag of the mouse around ``pivot``, which stays where it is on the screen."""
    turn, tip = angles_of(pose)
    back, up = upright(turn - dx_px * 180.0 / ORBIT_PX, tip - dy_px * 180.0 / ORBIT_PX)
    was, now = (np.array([np.cross(u, b), u, b], dtype=float) for u, b in ((pose.up, pose.back), (up, back)))
    from_pivot = was @ (np.array(pose.focal) - np.array(pivot))  # as it is seen on the screen
    return replace(pose, focal=_t3(np.array(pivot) + from_pivot @ now), back=back, up=up)


def zoom(pose: Pose, factor: float, at: Vec3, *, least_mm: float, most_mm: float) -> Pose:
    """``factor`` times nearer (over 1) or farther. The point ``at`` stays under the mouse."""
    half = max(least_mm, min(most_mm, pose.half_mm / factor))
    share = half / pose.half_mm
    return replace(pose, focal=_t3(np.array(at) + share * (np.array(pose.focal) - np.array(at))), half_mm=half)


def pan(pose: Pose, dx_px: float, dy_px: float, height_px: int, at: Vec3) -> Pose:
    """Shifted so that ``at`` follows the mouse."""
    mm = 2.0 * pose.half_mm / max(height_px, 1)
    if not pose.parallel:
        mm *= max(0.0, float(np.dot(np.subtract(pose.eye, at), pose.back))) / pose.distance
    shift = -mm * (dx_px * pose.right + dy_px * np.array(pose.up))
    return replace(pose, focal=_t3(np.array(pose.focal) + shift))


def _outline(pose: Pose, low: Vec3, high: Vec3, height_px: int) -> np.ndarray | None:
    """The corners of the box on the screen, in pixels from the middle of the view, in order around it; None when all of it is
    behind the eye."""
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)
    seen = (corners - np.array(pose.eye)) @ np.column_stack([pose.right, pose.up, -np.array(pose.back)])
    near = 1e-3 * pose.distance
    points = [p for p in seen if p[2] >= near]
    for i in range(8):  # an edge of the box that runs past the eye is cut off just in front of it
        for bit in (1, 2, 4):
            a, b = seen[i], seen[i | bit]
            if not i & bit and (a[2] < near) != (b[2] < near):
                points.append(a + (near - a[2]) / (b[2] - a[2]) * (b - a))
    if not points:
        return None
    at = np.array(points)
    flat = at[:, :2] * (height_px / (2.0 * pose.half_mm) * (1.0 if pose.parallel else pose.distance / at[:, 2:]))
    order = sorted(set(map(tuple, flat.round(3).tolist())))
    halves: list[list[tuple[float, float]]] = []
    for run in (order, order[::-1]):  # Andrew's convex hull
        half: list[tuple[float, float]] = []
        for p in run:
            while len(half) > 1 and (half[-1][0] - half[-2][0]) * (p[1] - half[-2][1]) <= (half[-1][1] - half[-2][1]) * (p[0] - half[-2][0]):
                half.pop()
            half.append(p)
        halves.append(half)
    return np.array(halves[0][:-1] + halves[1][:-1] or order[:1])


def keep_in_sight(pose: Pose, low: Vec3, high: Vec3, width_px: int, height_px: int) -> Pose:
    """``pose``, shifted as little as needed so that a piece of the part (the box ``low`` .. ``high``) stays in the view."""
    half = np.array([width_px, height_px]) / 2.0
    inner = half - np.minimum(0.25 * half, KEEP_PX)
    middle = 0.5 * (np.array(low) + np.array(high))
    for _ in range(20):  # nearer things move faster on the screen, and a corner may need two directions: come closer in steps
        around = _outline(pose, low, high, height_px)
        if around is None:
            return fit(pose.back, pose.up, low, high, width_px / max(height_px, 1))
        sides = np.roll(around, -1, axis=0) - around
        ways = np.vstack([np.eye(2), np.column_stack([sides[:, 1], -sides[:, 0]])])
        long = np.linalg.norm(ways, axis=1)
        ways = ways[long > 1e-9] / long[long > 1e-9, None]
        at, reach = around @ ways.T, np.abs(ways) @ inner
        beyond, short = at.min(axis=0) - reach, at.max(axis=0) + reach  # over 0 / under 0: apart in this direction
        gap = np.where(beyond > 0.0, beyond, np.where(short < 0.0, short, 0.0))
        worst = int(np.argmax(np.abs(gap)))
        if abs(gap[worst]) < 0.5:
            return pose
        off = gap[worst] * ways[worst]
        mm = 2.0 * pose.half_mm / max(height_px, 1)
        if not pose.parallel:
            mm *= max(0.05, float(np.dot(np.array(pose.eye) - middle, pose.back)) / pose.distance)
        pose = replace(pose, focal=_t3(np.array(pose.focal) + mm * (off[0] * pose.right + off[1] * np.array(pose.up))))
    return pose


def fit(back: Vec3, up: Vec3, low: Vec3, high: Vec3, aspect: float, margin: float = FIT_MARGIN) -> Pose:
    """The nearest view that shows the whole box ``low`` .. ``high``. ``aspect``: width of the view / height."""
    middle = 0.5 * (np.array(low) + np.array(high))
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]) - middle
    tan = math.tan(math.radians(VIEW_ANGLE_DEG) / 2.0)
    across, high_up, near = np.abs(corners @ np.cross(up, back)), np.abs(corners @ np.array(up)), corners @ np.array(back)
    far = float(np.max(near + margin * np.maximum(across / max(aspect, 0.05), high_up) / tan))
    return Pose(_t3(middle), back, up, max(far * tan, 0.05))


def _turned(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """The turn matrix a share ``t`` of the way from ``a`` to ``b``, the short way round."""
    d = b @ a.T
    angle = math.acos(max(-1.0, min(1.0, (float(np.trace(d)) - 1.0) / 2.0)))
    if angle < 1e-9:
        return b
    if math.pi - angle < 1e-6:
        w, v = np.linalg.eigh((d + d.T) / 2.0)
        axis = v[:, int(np.argmax(w))]
    else:
        axis = np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]]) / (2.0 * math.sin(angle))
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    part = t * angle
    return (np.eye(3) + math.sin(part) * k + (1.0 - math.cos(part)) * k @ k) @ a


def between(a: Pose, b: Pose, t: float) -> Pose:
    """The pose a share ``t`` (0..1) of the way from ``a`` to ``b``. Between two upright poses Z stays up."""
    if t <= 0.0:
        return a
    if t >= 1.0:
        return b
    if is_upright(a) and is_upright(b):
        (turn_a, tip_a), (turn_b, tip_b) = angles_of(a), angles_of(b)
        round_ = (turn_b - turn_a + 180.0) % 360.0 - 180.0
        back, up = upright(turn_a + t * round_, tip_a + t * (tip_b - tip_a))
    else:
        ma, mb = (np.array([p.right, p.up, p.back], dtype=float).T for p in (a, b))
        m = _turned(ma, mb, t)
        back, up = _t3(_unit(m[:, 2])), _t3(_unit(m[:, 1]))
    half = math.exp((1.0 - t) * math.log(a.half_mm) + t * math.log(b.half_mm))
    angles = [_NARROW_DEG if p.parallel else p.angle_deg for p in (a, b)]
    angle = math.exp((1.0 - t) * math.log(angles[0]) + t * math.log(angles[1]))
    # as the zoom goes, so goes the shift: a zoom to the mouse keeps its point under the mouse all the way
    s = (a.half_mm - half) / (a.half_mm - b.half_mm) if abs(a.half_mm / b.half_mm - 1.0) > 1e-3 else t
    focal = _t3((1.0 - s) * np.array(a.focal) + s * np.array(b.focal))
    return Pose(focal, back, up, half, a.parallel and b.parallel, angle)


def eased(t: float) -> float:
    """Starts and stops softly."""
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def braked(t: float) -> float:
    """Starts at once and stops softly: for the wheel, where the next notch comes before the glide is over."""
    return 1.0 - (1.0 - max(0.0, min(1.0, t))) ** 3
