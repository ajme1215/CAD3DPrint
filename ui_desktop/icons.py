"""Line drawings for the tools that are not sketch commands, in the style of ``sketch_ui.command_icon`` (which uses these too).

A drawing is on a 24 x 24 field: pieces of path in plain ink or in the accent color. ``M x y`` starts a line, ``L x y`` goes on,
``Q cx cy x y`` curves, ``Z`` closes, ``O x y r`` is a circle.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen

INK = QColor("#D7E3F0")
ACCENT = QColor("#59C7FF")

#: key -> (ink, accent)
DRAWINGS: dict[str, tuple[str, str]] = {
    "sketch": ("M3 21 L3 17 L15 5 L19 9 L7 21 Z M12 8 L16 12", "M12 21 L21 21"),
    "sketch_face": ("M3 9 L12 5 L21 9 L12 13 Z M3 9 L3 16 L12 20 L21 16 L21 9 M12 13 L12 20", "M8 9 L12 7.2 L16 9 L12 10.8 Z"),
    "cut": ("M3 8 L8 8 L8 14 L16 14 L16 8 L21 8 L21 20 L3 20 Z", "M12 2 L12 10 M9 7.5 L12 10.5 L15 7.5"),
    "boolean": ("O 9 12 6", "O 15 12 6"),
    "measure": ("M2 15 L15 2 L22 9 L9 22 Z", "M6 11 L8.5 13.5 M9 8 L12 11 M12 5 L14.5 7.5"),
    "mirror_body": ("M9 5 L9 19 L2 19 Z", "M12 2 L12 6 M12 9 L12 13 M12 16 L12 20 M15 5 L15 19 L22 19 Z"),
    "linear_pattern_body": ("M2 9 L7 9 L7 15 L2 15 Z", "M9.5 9 L14.5 9 L14.5 15 L9.5 15 Z M17 9 L22 9 L22 15 L17 15 Z"),
    "circular_pattern_body": ("O 12 12 1.5 O 12 4.5 2.5", "O 18.5 8.2 2.5 O 18.5 15.8 2.5 O 12 19.5 2.5 O 5.5 15.8 2.5 O 5.5 8.2 2.5"),
    "shell": ("M3 4 L3 21 L21 21 L21 4", "M7 4 L7 17 L17 17 L17 4"),
    "plane": ("M2 19 L8 13 L22 13 L16 19 Z", "M2 11 L8 5 L22 5 L16 11 Z"),
    "text": ("M4 7 L4 4 L20 4 L20 7 M12 4 L12 17 M9 17 L15 17", "M4 21 L20 21"),
    "thread": ("M7 2 L17 2 L17 22 L7 22 Z", "M5 8 L19 5 M5 13 L19 10 M5 18 L19 15"),
    "move": ("O 12 12 2", "M12 2 L12 8 M9.5 4.5 L12 2 L14.5 4.5 M22 12 L16 12 M19.5 9.5 L22 12 L19.5 14.5 M12 22 L12 16 M9.5 19.5 L12 22 L14.5 19.5 "
                             "M2 12 L8 12 M4.5 9.5 L2 12 L4.5 14.5"),
    "print_check": ("M4 3 L20 3 L20 8 L14 8 L12 12 L10 8 L4 8 Z", "M5 17 L9 21 L19 14"),
    "lay_flat": ("M6 13 L14 5 L20 11 L12 19 Z", "M2 21 L22 21 M4 5 Q 4 12 8 16 M8 11.5 L8 16 L3.5 16"),
    "as_drawn": ("M7 6 L17 6 L17 18 L7 18 Z", "M2 21 L22 21"),
    "bed": ("M8 5 L16 5 L16 13 L8 13 Z", "M2 20 L6 15 L18 15 L22 20 Z"),
    "new": ("M5 2 L14 2 L19 7 L19 22 L5 22 Z M14 2 L14 7 L19 7", "M12 11 L12 18 M8.5 14.5 L15.5 14.5"),
    "open": ("M2 20 L2 5 L9 5 L11 8 L20 8 L20 11 M2 20 L6 11 L23 11 L19 20 Z", ""),
    "save": ("M3 3 L17 3 L21 7 L21 21 L3 21 Z M7 3 L7 9 L15 9 L15 3", "M7 21 L7 14 L17 14 L17 21"),
    "export": ("M4 14 L4 21 L20 21 L20 14", "M12 3 L12 15 M7.5 10.5 L12 15 L16.5 10.5"),
    "photo": ("M2 6 L7 6 L9 3 L15 3 L17 6 L22 6 L22 20 L2 20 Z", "O 12 12.5 4"),
    "studio": ("M3 3 L21 3 L21 21 L3 21 Z M3 16 L21 16 M13 16 L13 21", "M7 12 L7 7 L16 7 L16 12 Z"),
    "mesh_check": ("M12 2 L21 7 L21 17 L12 22 L3 17 L3 7 Z M3 7 L12 12 L21 7 M12 12 L12 22", ""),
    "fit": ("M3 8 L3 3 L8 3 M16 3 L21 3 L21 8 M21 16 L21 21 L16 21 M8 21 L3 21 L3 16", "M8 9 L16 9 L16 15 L8 15 Z"),
    "settings": ("M3 6 L21 6 M3 12 L21 12 M3 18 L21 18", "O 8 6 2.4 O 16 12 2.4 O 10 18 2.4"),
    "find": ("O 10 10 6.5", "M15 15 L21 21"),
    "keys": ("M2 6 L22 6 L22 18 L2 18 Z M8 14.5 L16 14.5", "M6 10 L6.5 10 M10 10 L10.5 10 M14 10 L14.5 10 M18 10 L18.5 10"),
    "panel": ("M3 4 L21 4 L21 20 L3 20 Z", "M15 4 L15 20 M17.5 8 L18.5 8 M17.5 12 L18.5 12"),
    "view": ("M2 12 Q 12 2 22 12 Q 12 22 2 12 Z", "O 12 12 3"),
    "origin": ("M5 19 L21 19 M5 19 L5 3", "M5 19 L14 10"),
    "body": ("M12 2 L21 7 L21 17 L12 22 L3 17 L3 7 Z M3 7 L12 12 L21 7 M12 12 L12 22", ""),
}


def _path(text: str, scale: float) -> QPainterPath:
    path = QPainterPath()
    words = text.split()
    i = 0
    while i < len(words):
        kind, first = words[i][0], words[i][1:]
        values = ([first] if first else []) + words[i + 1 :]
        n = {"M": 2, "L": 2, "Q": 4, "O": 3, "Z": 0}[kind]
        v = [scale * float(t) for t in values[:n]]
        i += 1 + n - (1 if first else 0)
        if kind == "M":
            path.moveTo(*v)
        elif kind == "L":
            path.lineTo(*v)
        elif kind == "Q":
            path.quadTo(*v)
        elif kind == "O":
            path.addEllipse(QPointF(v[0], v[1]), v[2], v[2])
        else:
            path.closeSubpath()
    return path


def draw(painter: QPainter, key: str, scale: float) -> None:
    for text, color in zip(DRAWINGS[key], (INK, ACCENT)):
        pen = QPen(color, 1.7 * scale)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.drawPath(_path(text, scale))
