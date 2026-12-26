"""The small moving pictures of the tip cards, drawn in code: each shows what the tool does, from nothing done to done.

``paint(painter, picture, t)`` draws one moment on a field of ``SIZE``; ``t`` runs from 0 to 1. A tool without one shows its icon.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF, QTransform

SIZE = (132, 84)
INK, BLUE, GOLD, ORANGE, RED, GREEN = (QColor(c) for c in ("#D7E3F0", "#59C7FF", "#F2D15C", "#F08A24", "#F0706A", "#6CCB7F"))
FAINT = QColor("#5B6777")
TOP, LEFT, RIGHT = QColor("#C3CCD8"), QColor("#8C97A6"), QColor("#6E7988")
Point = tuple[float, float]


def ease(t: float, start: float = 0.12, end: float = 0.72) -> float:
    """0 .. 1 over the middle of the time; the rest is for looking at the start and at the result."""
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u * u * (3 - 2 * u)


def mix(a: float, b: float, k: float) -> float:
    return a + (b - a) * k


class Pen:
    """A painter with the few things the pictures need."""

    def __init__(self, painter: QPainter) -> None:
        self.p = painter

    def _pen(self, color: QColor, width: float, dashed: bool = False) -> None:
        pen = QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        if dashed:
            pen.setDashPattern([3, 3])
        self.p.setPen(pen)

    def line(self, points: Sequence[Point], color: QColor = INK, width: float = 2.0, *, dashed: bool = False, closed: bool = False,
             fill: QColor | None = None) -> None:
        shape = QPolygonF([QPointF(*q) for q in points])
        self._pen(color, width, dashed)
        self.p.setBrush(fill if fill is not None else Qt.BrushStyle.NoBrush)
        self.p.drawPolygon(shape) if closed or fill is not None else self.p.drawPolyline(shape)

    def oval(self, x: float, y: float, rx: float, ry: float | None = None, color: QColor = INK, width: float = 2.0, *, fill: QColor | None = None,
             dashed: bool = False) -> None:
        self._pen(color, width, dashed)
        self.p.setBrush(fill if fill is not None else Qt.BrushStyle.NoBrush)
        self.p.drawEllipse(QPointF(x, y), rx, rx if ry is None else ry)

    def dot(self, x: float, y: float, color: QColor = GOLD, r: float = 3.0) -> None:
        self.p.setPen(Qt.PenStyle.NoPen)
        self.p.setBrush(color)
        self.p.drawEllipse(QPointF(x, y), r, r)

    def text(self, x: float, y: float, words: str, color: QColor = INK, size: float = 9.0) -> None:
        font = QFont(self.p.font())
        font.setPixelSize(round(size * 1.3))
        font.setBold(True)
        self.p.setFont(font)
        self.p.setPen(color)
        self.p.drawText(QRectF(x - 40, y - 12, 80, 24), Qt.AlignmentFlag.AlignCenter, words)

    def mouse(self, x: float, y: float) -> None:
        self.line([(x + dx, y + dy) for dx, dy in ((0, 0), (0, 13), (3.4, 10), (5.6, 14.6), (7.8, 13.6), (5.6, 9.2), (9.6, 9.2))], QColor("#101418"), 1.0,
                  closed=True, fill=QColor("#FFFFFF"))

    def arrow(self, a: Point, b: Point, color: QColor = GOLD) -> None:
        self.line([a, b], color, 2.0)
        way = math.atan2(b[1] - a[1], b[0] - a[0])
        self.line([(b[0] - 7 * math.cos(way + s), b[1] - 7 * math.sin(way + s)) for s in (0.45,)] + [b] +
                  [(b[0] - 7 * math.cos(way - 0.45), b[1] - 7 * math.sin(way - 0.45))], color, 2.0)

    # -- solids, seen from a corner --

    def prism(self, floor: Sequence[Point], low: float, high: float, tint: QColor | None = None) -> None:
        """A shape on the ground (counterclockwise), pulled up from ``low`` to ``high``."""
        n = len(floor)
        for i in range(n):
            (x0, y0), (x1, y1) = floor[i], floor[(i + 1) % n]
            nx, ny = y1 - y0, x0 - x1
            if nx - ny <= 1e-9:  # looks away
                continue
            bright = 0.5 + 0.5 * nx / math.hypot(nx, ny)
            side = QColor(*(round(mix(a, b, bright)) for a, b in zip(LEFT.getRgb()[:3], RIGHT.getRgb()[:3])))
            self.line([iso(x0, y0, low), iso(x1, y1, low), iso(x1, y1, high), iso(x0, y0, high)], side, 0.8, fill=side)
        self.line([iso(x, y, high) for x, y in floor], QColor("#3A4452"), 1.0, fill=tint or TOP)

    def box(self, x: float, y: float, z: float, w: float, d: float, h: float, tint: QColor | None = None) -> None:
        self.prism([(x, y), (x + w, y), (x + w, y + d), (x, y + d)], z, z + h, tint)

    def flat(self, floor: Sequence[Point], z: float, color: QColor, alpha: int = 90, width: float = 1.5) -> None:
        inside = QColor(color)
        inside.setAlpha(alpha)
        self.line([iso(x, y, z) for x, y in floor], color, width, closed=True, fill=inside)


def iso(x: float, y: float, z: float) -> Point:
    """The ground runs -20 .. 20 both ways, the middle of it in the middle of the picture; z up."""
    return 66 + 1.0 * (x + y) * 0.94, 52 + (x - y) * 0.46 - z


def _ring(x: float, y: float, r: float, start: float = 0.0, end: float = 360.0, n: int = 32) -> list[Point]:
    return [(x + r * math.cos(math.radians(mix(start, end, i / n))), y + r * math.sin(math.radians(mix(start, end, i / n)))) for i in range(n + 1)]


def _along(points: Sequence[Point], k: float) -> list[Point]:
    """The first ``k`` (0 .. 1) of a path."""
    steps = [math.dist(a, b) for a, b in zip(points, points[1:])]
    left, out = k * sum(steps), [points[0]]
    for a, b, step in zip(points, points[1:], steps):
        if left <= step:
            f = left / step if step else 0.0
            return [*out, (mix(a[0], b[0], f), mix(a[1], b[1], f))]
        out.append(b)
        left -= step
    return out


def _draw_path(points: Sequence[Point], dots: Sequence[Point] = ()) -> Callable[[Pen, float], None]:
    def draw(p: Pen, t: float) -> None:
        done = _along(points, ease(t))
        for d in dots or points:
            if any(math.dist(d, q) < 1.0 for q in done):
                p.dot(*d)
        p.line(done, BLUE)
        p.mouse(*done[-1])
    return draw


def _spread(outline: Callable[[float], list[Point]], center: Point | None) -> Callable[[Pen, float], None]:
    def draw(p: Pen, t: float) -> None:
        points = outline(max(0.04, ease(t)))
        p.line(points, BLUE, closed=True)
        if center is not None:
            p.dot(*center)
        p.mouse(*points[0])
    return draw


def _box2(x0: float, y0: float, x1: float, y1: float) -> list[Point]:
    return [(x1, y1), (x0, y1), (x0, y0), (x1, y0)]


CORNER = [(30, 16), (30, 66), (104, 66)]


def _arc(p: Pen, t: float) -> None:
    k = ease(t)
    h = max(2.0, 34 * k)
    r = (h * h + 36 * 36) / (2 * h)
    span = math.degrees(math.asin(min(1.0, 36 / r)))
    span = 180 - span if h > 36 else span
    curve = _ring(66, 58 - h + r, r, -90 - span, -90 + span)
    p.line(curve, BLUE)
    p.dot(30, 58), p.dot(102, 58)
    p.mouse(66, 58 - h)


def _slot(k: float) -> list[Point]:
    r = 17 * k
    return _ring(92, 42, r, -90, 90, 12) + _ring(40, 42, r, 90, 270, 12)


def _trim(p: Pen, t: float) -> None:
    k = ease(t, 0.35, 0.6)
    p.line([(46, 10), (46, 74)]), p.line([(86, 10), (86, 74)]), p.line([(14, 42), (46, 42)]), p.line([(86, 42), (118, 42)])
    if k < 1:
        gone = QColor(RED)
        gone.setAlphaF(1 - k)
        p.line([(46, 42), (86, 42)], gone if t > 0.2 else INK, 2.6)
    p.mouse(66, 42)


def _extend(p: Pen, t: float) -> None:
    p.line([(108, 10), (108, 74)])
    p.line([(20, 42), (mix(60, 108, ease(t)), 42)], BLUE)
    p.mouse(mix(58, 106, ease(t)), 42)


def _corner(rounded: bool) -> Callable[[Pen, float], None]:
    def draw(p: Pen, t: float) -> None:
        r = 26 * ease(t)
        p.line(CORNER, FAINT, 1.2, dashed=True)
        bend = _ring(30 + r, 66 - r, r, 180, 90, 12) if rounded and r > 0.5 else [(30, 66 - r), (30 + r, 66)]
        p.line([CORNER[0], *bend, CORNER[2]], BLUE)
        p.mouse(30 + 0.3 * r, 66 - 0.3 * r)
    return draw


def _offset(p: Pen, t: float) -> None:
    d = 13 * ease(t)
    p.line(_box2(40, 28, 92, 58), INK, closed=True)
    p.line(_box2(40 - d, 28 - d, 92 + d, 58 + d), BLUE, closed=True)


def _mirror(p: Pen, t: float) -> None:
    k = ease(t)
    p.line([(66, 6), (66, 78)], GOLD, 1.4, dashed=True)
    shape = [(56, 20), (56, 64), (22, 64)]
    p.line(shape, INK, closed=True)
    p.line([(66 + (66 - x) * (2 * k - 1), y) for x, y in shape], BLUE, closed=True) if k > 0.5 else None


def _construction(p: Pen, t: float) -> None:
    done = t > 0.45
    p.oval(66, 42, 26)
    p.line([(20, 72), (112, 12)], GOLD if done else INK, 1.6 if done else 2.0, dashed=done)
    p.mouse(98, 21)


def _row(p: Pen, t: float) -> None:
    for i in range(4):
        if i == 0 or ease(t) > i / 4 + 0.05:
            p.oval(24 + 28 * i, 42, 9, color=INK if i == 0 else BLUE)


def _around(p: Pen, t: float) -> None:
    p.dot(66, 42)
    for i in range(6):
        if i == 0 or ease(t) > i / 6 + 0.05:
            a = math.radians(60 * i - 90)
            p.oval(66 + 28 * math.cos(a), 42 + 28 * math.sin(a), 7, color=INK if i == 0 else BLUE)


def _turning(fixed: Point | None, a: Point, wrong: float, right: float, length: float) -> Callable[[Pen, float], None]:
    """A line that turns from a wrong angle to the right one; ``fixed``: a second line from there at 20 degrees."""
    def draw(p: Pen, t: float) -> None:
        angle = math.radians(mix(wrong, right, ease(t)))
        dx, dy = 0.5 * length * math.cos(angle), 0.5 * length * math.sin(angle)
        if fixed is not None:
            fx, fy = 36 * math.cos(math.radians(-20)), 36 * math.sin(math.radians(-20))
            p.line([(fixed[0] - fx, fixed[1] - fy), (fixed[0] + fx, fixed[1] + fy)])
        p.line([(a[0] - dx, a[1] - dy), (a[0] + dx, a[1] + dy)], GREEN if t > 0.75 else BLUE, 2.4)
    return draw


def _coincident(p: Pen, t: float) -> None:
    k = ease(t)
    p.line([(20, 66), (66, 24)])
    p.line([(mix(84, 66, k), mix(40, 24, k)), (112, 66)], GREEN if t > 0.75 else BLUE)
    p.dot(66, 24), p.dot(mix(84, 66, k), mix(40, 24, k))


def _tangent(p: Pen, t: float) -> None:
    p.line([(14, 66), (118, 66)])
    p.oval(66, mix(30, 45, ease(t)), 20, color=GREEN if t > 0.75 else BLUE)


def _equal(p: Pen, t: float) -> None:
    p.line([(22, 28), (110, 28)])
    p.line([(22, 56), (mix(66, 110, ease(t)), 56)], GREEN if t > 0.75 else BLUE)


def _concentric(p: Pen, t: float) -> None:
    k = ease(t)
    p.oval(56, 42, 30), p.dot(56, 42)
    p.oval(mix(88, 56, k), mix(30, 42, k), 13, color=GREEN if t > 0.75 else BLUE)


def _midpoint(p: Pen, t: float) -> None:
    p.line([(20, 60), (112, 24)])
    k = mix(0.12, 0.5, ease(t))
    p.dot(mix(20, 112, k), mix(60, 24, k), GREEN if t > 0.75 else BLUE, 4.5)


def _fix(p: Pen, t: float) -> None:
    shake = 7 * math.sin(26 * t) * (1 - ease(t, 0.3, 0.5))
    p.line([(28, 58), (100 + shake, 26 + shake)])
    p.dot(100 + shake, 26 + shake, GREEN if t > 0.5 else BLUE, 4.5)
    if t > 0.5:
        p.line(_box2(92, 40, 108, 53), GREEN, 1.6, closed=True, fill=QColor("#234A32"))
        p.line([(96, 40), (96, 36), (104, 36), (104, 40)], GREEN, 1.6)


def _symmetric(p: Pen, t: float) -> None:
    k = ease(t)
    p.line([(66, 6), (66, 78)], GOLD, 1.4, dashed=True)
    p.dot(30, 42, INK, 4.5), p.dot(mix(84, 102, k), mix(62, 42, k), GREEN if t > 0.75 else BLUE, 4.5)


def _dimension(p: Pen, t: float) -> None:
    k = ease(t)
    p.line([(22, 58), (mix(80, 110, k), 58)], BLUE)
    end = mix(80, 110, k)
    p.line([(22, 52), (22, 26)], FAINT, 1.0), p.line([(end, 52), (end, 26)], FAINT, 1.0)
    p.arrow((60, 32), (23, 32)), p.arrow((60, 32), (end - 1, 32))
    p.text((22 + end) / 2, 20, "25" if t > 0.6 else "17.4", GOLD)


def _select(p: Pen, t: float) -> None:
    k = ease(t, 0.05, 0.5)
    p.oval(44, 42, 20)
    p.line([(80, 66), (112, 18)], ORANGE if t > 0.55 else INK, 3.2 if t > 0.55 else 2.0)
    p.mouse(mix(30, 96, k), mix(66, 43, k))


def _look_at(p: Pen, t: float) -> None:
    k = ease(t)
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    def place(u: float, v: float) -> Point:
        a, b = iso(20 * u, 20 * v, 0)
        return mix(a, 66 + 32 * u, k), mix(b - 8, 42 - 28 * v, k)
    p.line([place(*c) for c in corners], BLUE, 1.6, closed=True, fill=QColor(89, 199, 255, 40))
    p.line([place(u * 0.5, v * 0.5) for u, v in corners], INK, closed=True)


def _grid(p: Pen, t: float) -> None:
    for x in range(18, 120, 24):
        p.line([(x, 8), (x, 76)], FAINT, 0.8)
    for y in range(18, 76, 24):
        p.line([(8, y), (124, y)], FAINT, 0.8)
    x, y = mix(52, 82, ease(t, 0.1, 0.5)), mix(58, 36, ease(t, 0.1, 0.5))
    p.dot(66 + 24 * (x > 70), 66 - 24 * (y < 54), GOLD, 4)
    p.mouse(x, y)


SQUARE = [(-20, -20), (20, -20), (20, 20), (-20, 20)]
SMALL = [(-10, -10), (10, -10), (10, 10), (-10, 10)]


def _sketch(p: Pen, t: float) -> None:
    p.flat([(1.2 * x, 1.2 * y) for x, y in SQUARE], 0, BLUE, 35, 1.0)
    p.line([iso(x, y, 0) for x, y in _along([*SMALL, SMALL[0]], ease(t))], GOLD, 2.4)


def _sketch_face(p: Pen, t: float) -> None:
    p.box(-20, -20, -6, 40, 40, 16, QColor("#8FC4E8") if t > 0.2 else None)
    if t > 0.3:
        p.line([iso(x, y, 10) for x, y in _along([*SMALL, SMALL[0]], ease(t, 0.3, 0.8))], GOLD, 2.4)


def _extrude(p: Pen, t: float) -> None:
    h = 30 * ease(t)
    p.flat([(0.8 * x, 0.8 * y) for x, y in SQUARE], -8, GOLD)
    if h > 0.5:
        p.box(-16, -16, -8, 32, 32, h)
    x, y = iso(0, 0, -8 + h)
    p.arrow((x, y), (x, y - 14))


def _cut(p: Pen, t: float) -> None:
    p.box(-20, -20, -8, 40, 40, 18)
    k = ease(t)
    p.flat([(0.45 * x, 0.45 * y) for x, y in SQUARE], 34 - 24 * min(1.0, 2 * k), GOLD)
    if k > 0.5:
        p.line([iso(x, y, 10) for x, y in ((-9, -9), (9, -9), (9, 9), (-9, 9))], QColor("#1B2028"), 1.4, closed=True, fill=QColor("#2B323D"))
    x, y = iso(0, 0, 34 - 24 * min(1.0, 2 * k))
    p.arrow((x, y - 14), (x, y))


def _revolve(p: Pen, t: float) -> None:
    a = 360 * ease(t)
    for i in range(int(a // 12) + 1):
        c, s = math.cos(math.radians(12 * i)), math.sin(math.radians(12 * i))
        color = QColor(GOLD if i == 0 else LEFT if s < 0 else TOP)
        color.setAlpha(255 if i == 0 else 150)
        p.line([iso(r * c, r * s, z) for r, z in ((8, -10), (22, -10), (22, 0), (8, 14))], color, 1.4, closed=True)
    p.line([iso(0, 0, -18), iso(0, 0, 34)], GOLD, 1.4, dashed=True)


def _hole(p: Pen, t: float) -> None:
    p.box(-20, -20, -8, 40, 40, 18)
    r = 10 * ease(t)
    if r > 0.5:
        p.line([iso(x, y, 10) for x, y in _ring(0, 0, r)], QColor("#1B2028"), 1.4, fill=QColor("#2B323D"))
        p.line([iso(x, y, 4) for x, y in _ring(0, 0, r, 100, 170, 10)], LEFT, 1.2)


def _solid_corner(rounded: bool) -> Callable[[Pen, float], None]:
    def draw(p: Pen, t: float) -> None:
        r = 15 * ease(t)
        cut = _ring(20 - r, -20 + r, r, -90, 0, 10) if rounded and r > 0.5 else [(20 - r, -20), (20, -20 + r)]
        p.prism([(-20, -20), *cut, (20, 20), (-20, 20)], -10, 14)
        if r < 1:
            p.line([iso(20, -20, -10), iso(20, -20, 14)], ORANGE, 3)
    return draw


def _solid_mirror(p: Pen, t: float) -> None:
    p.box(-6, 10, -8, 16, 14, 18, QColor("#8FC4E8")) if ease(t) > 0.5 else None
    p.line([iso(-18, 1, -14), iso(18, 1, -14), iso(18, 1, 20), iso(-18, 1, 20)], GOLD, 1.2, fill=QColor(242, 209, 92, 45))
    p.box(-6, -24, -8, 16, 14, 18)


def _solid_row(p: Pen, t: float) -> None:
    for i in (2, 1, 0):
        if i == 0 or ease(t) > i / 3:
            p.box(-7, -30 + 22 * i, -6, 14, 14, 14, None if i == 0 else QColor("#8FC4E8"))


def _solid_around(p: Pen, t: float) -> None:
    p.prism(_ring(0, 0, 26)[:-1], -8, 0)
    for i in range(6):
        if i == 0 or ease(t) > i / 6:
            a = math.radians(60 * i)
            p.line([iso(x, y, 0) for x, y in _ring(17 * math.cos(a), 17 * math.sin(a), 4.5, n=16)], QColor("#1B2028"), 1, fill=QColor("#2B323D" if i == 0 else "#2F6FB0"))


def _shell(p: Pen, t: float) -> None:
    p.box(-20, -20, -10, 40, 40, 26)
    k = ease(t)
    if k > 0.05:
        a = 15.5
        rim = [(-a, -a), (a, -a), (a, a), (-a, a)]
        p.line([iso(x, y, 16) for x, y in rim], QColor("#2B323D"), 1, fill=QColor("#39424F"))
        d = 16 - 14 * k
        p.line([iso(-a, a, 16), iso(a, a, 16), iso(a, a, 16 - 0.6 * (16 - d)), iso(-a, a, d)], RIGHT, 0.8, fill=RIGHT)
        p.line([iso(-a, -a, 16), iso(-a, a, 16), iso(-a, a, d), iso(-a, -a, 16 - 0.6 * (16 - d))], LEFT, 0.8, fill=LEFT)


def _plane(p: Pen, t: float) -> None:
    p.box(-20, -20, -10, 40, 40, 10)
    h = 25 * ease(t)
    p.flat(SQUARE, h, GOLD, 80)
    p.arrow(iso(0, 0, 0), iso(0, 0, 1 + h)) if h > 8 else None


def _text(p: Pen, t: float) -> None:
    p.box(-22, -22, -8, 44, 44, 14)
    word = "ABC"[: 1 + min(2, int(3 * ease(t)))]
    o, x, y = iso(-19, -6, 6), iso(-18, -6, 6), iso(-19, -7, 6)
    path = QPainterPath()
    font = QFont(p.p.font())
    font.setPixelSize(18)
    font.setBold(True)
    path.addText(0, 0, font, word)
    p.p.setPen(Qt.PenStyle.NoPen)
    p.p.setBrush(QColor("#2F6FB0"))
    p.p.drawPath(QTransform(x[0] - o[0], x[1] - o[1], y[0] - o[0], y[1] - o[1], *o).map(path))


def _thread(p: Pen, t: float) -> None:
    p.prism(_ring(0, 0, 14)[:-1], -22, 26)
    for i in range(int(8 * ease(t))):
        z = -18 + 5.5 * i
        p.line([iso(x, y, z + 5.5 * j / 16) for j, (x, y) in enumerate(_ring(0, 0, 15, -145, 35, 16))], GOLD, 1.8)


def _move(p: Pen, t: float) -> None:
    d = 26 * ease(t)
    p.flat([(-22, -14), (2, -14), (2, 10), (-22, 10)], -4, FAINT, 30, 1.0)
    p.box(-22 + d, -14, -4, 24, 24, 18)
    p.arrow(iso(2, -20, -4), iso(8 + d, -20, -4))


def _measure(p: Pen, t: float) -> None:
    p.box(-20, -20, 2, 40, 40, 16)
    k = ease(t)
    a, b = iso(-20, -27, 2), iso(mix(-19, 20, k), -27, 2)
    p.arrow(b, a), p.arrow(a, b)
    if t > 0.65:
        p.text(27, 74, "40 mm", GOLD)


def _standing(start: float, end: float) -> Callable[[Pen, float], None]:
    def draw(p: Pen, t: float) -> None:
        a = math.radians(mix(start, end, ease(t)))
        shape = [(-24, -9), (24, -9), (10, 13), (-24, 13)]
        turned = [(x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)) for x, y in shape]
        low = min(y for _x, y in turned)
        p.line([(66 + x, 70 - (y - low)) for x, y in turned], INK, 1.6, closed=True, fill=LEFT)
        p.line([(14, 71), (118, 71)], BLUE, 2.6)
    return draw


def _bed(p: Pen, t: float) -> None:
    p.flat([(1.35 * x, 1.35 * y) for x, y in SQUARE], -2, BLUE, 50, 1.2)
    for i in (-15, 0, 15):
        p.line([iso(i, -27, -2), iso(i, 27, -2)], QColor("#3F6F86"), 0.8), p.line([iso(-27, i, -2), iso(30, i, -2)], QColor("#3F6F86"), 0.8)
    p.box(-10, -10, -2 + 20 * (1 - ease(t)), 20, 20, 18)


def _print_check(p: Pen, t: float) -> None:
    p.line([(48, 72), (48, 40), (24, 40), (24, 20), (108, 20), (108, 40), (84, 40), (84, 72)], INK, 1.6, closed=True, fill=LEFT)
    p.line([(14, 73), (118, 73)], BLUE, 2.4)
    if t > 0.45 and int(8 * t) % 2 == 0 or t > 0.8:
        p.line([(25, 41), (47, 41)], RED, 4), p.line([(85, 41), (107, 41)], RED, 4)


PICTURES: dict[str, Callable[[Pen, float], None]] = {
    "line": _draw_path([(24, 64), (106, 20)]),
    "polyline": _draw_path([(20, 66), (42, 22), (74, 54), (108, 18)]),
    "rectangle": _spread(lambda k: _box2(26, 16, 26 + 80 * k, 16 + 50 * k), (26, 16)),
    "center_rectangle": _spread(lambda k: _box2(66 - 38 * k, 42 - 26 * k, 66 + 38 * k, 42 + 26 * k), (66, 42)),
    "circle": _spread(lambda k: _ring(66, 42, 31 * k), (66, 42)),
    "polygon": _spread(lambda k: _ring(66, 42, 32 * k, 0, 360, 6)[:-1], (66, 42)),
    "ellipse": _spread(lambda k: [(66 + 1.35 * (x - 66), 42 + 0.75 * (y - 42)) for x, y in _ring(66, 42, 31 * k)], (66, 42)),
    "arc": _arc,
    "spline": _draw_path([(18 + 96 * i / 40, 42 - 26 * math.sin(2 * math.pi * i / 40)) for i in range(41)], [(18, 42), (42, 16), (66, 42), (90, 68), (114, 42)]),
    "slot": _spread(_slot, None),
    "trim": _trim, "extend": _extend, "fillet": _corner(True), "chamfer": _corner(False), "offset": _offset, "mirror": _mirror,
    "construction": _construction, "linear_pattern": _row, "circular_pattern": _around,
    "coincident": _coincident, "horizontal": _turning(None, (66, 42), -24, 0, 84), "vertical": _turning(None, (66, 42), 66, 90, 64),
    "parallel": _turning((66, 26), (66, 58), 14, -20, 72), "perpendicular": _turning((66, 52), (66, 34), 100, 70, 44),
    "tangent": _tangent, "equal": _equal, "concentric": _concentric, "midpoint": _midpoint, "fix": _fix, "symmetric": _symmetric,
    "dimension": _dimension, "select": _select, "look_at": _look_at, "grid_snap": _grid,
    "sketch": _sketch, "sketch_face": _sketch_face, "extrude": _extrude, "cut": _cut, "revolve": _revolve, "hole": _hole,
    "solid_fillet": _solid_corner(True), "solid_chamfer": _solid_corner(False), "mirror_body": _solid_mirror, "linear_pattern_body": _solid_row,
    "circular_pattern_body": _solid_around, "shell": _shell, "plane": _plane, "text": _text, "thread": _thread, "move": _move, "measure": _measure,
    "lay_flat": _standing(-57.5, 0), "as_drawn": _standing(0, -57.5), "bed": _bed, "print_check": _print_check,
}


def paint(painter: QPainter, picture: str, t: float) -> bool:
    """Draw one moment of ``picture``; False when there is none of that name."""
    draw = PICTURES.get(picture)
    if draw is None:
        return False
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    draw(Pen(painter), t)
    painter.restore()
    return True
