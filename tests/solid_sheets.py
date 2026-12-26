"""Made-up sheets of solid parts, drawn the way one sketches them, for the tests of the solid part form.

No sheet shows a real sketch. ``SHEETS`` maps a name to ``(kind of part, drawing function)``. The same sheets can be shown
to the real local model; the tests themselves use a model double.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

PENCIL = (70, 70, 75)


def paper() -> np.ndarray:
    return np.full((1200, 1600, 3), 235, np.uint8)


def line(img, *points, closed=False, thick=4) -> None:
    cv2.polylines(img, [np.array(points, dtype=np.int32)], closed, PENCIL, thick, cv2.LINE_AA)


def arc(img, center, axes, start=0, end=360, thick=4) -> None:
    cv2.ellipse(img, center, axes, 0, start, end, PENCIL, thick, cv2.LINE_AA)


def text(img, words, at, size=1.6) -> None:
    cv2.putText(img, words, at, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, size, PENCIL, 3, cv2.LINE_AA)


def arrow(img, a, b, *, both=True) -> None:
    cv2.arrowedLine(img, a, b, PENCIL, 2, cv2.LINE_AA, tipLength=0.05)
    if both:
        cv2.arrowedLine(img, b, a, PENCIL, 2, cv2.LINE_AA, tipLength=0.05)


# ---- Round parts --------------------------------------------------------------------------------------


def _tube(img, cx, top, bottom, rx, ry) -> None:
    arc(img, (cx, top), (rx, ry))
    arc(img, (cx, bottom), (rx, ry), 0, 180)
    line(img, (cx - rx, top), (cx - rx, bottom))
    line(img, (cx + rx, top), (cx + rx, bottom))


def cylinder(img) -> None:
    _tube(img, 700, 350, 850, 220, 70)
    arrow(img, (1010, 350), (1010, 850))
    text(img, "45 mm", (1040, 620))
    arrow(img, (480, 1000), (920, 1000))
    text(img, "Dia 36 mm", (580, 1080))


def bushing(img) -> None:
    _tube(img, 750, 380, 820, 260, 90)
    arc(img, (750, 380), (120, 42))
    text(img, "Bushing", (620, 140), 2.0)
    arrow(img, (490, 1010), (1010, 1010))
    text(img, "OD 28 mm", (640, 1090))
    line(img, (790, 360), (1130, 200), thick=2)
    text(img, "ID 12 mm", (1140, 200))
    arrow(img, (1090, 380), (1090, 820))
    text(img, "20 mm", (1120, 620))


def bushing_front_and_side(img) -> None:
    arc(img, (430, 550), (230, 230))
    arc(img, (430, 550), (110, 110))
    line(img, (900, 320), (1300, 320), (1300, 780), (900, 780), closed=True)
    for y in (440, 660):
        for x in range(900, 1290, 40):
            line(img, (x, y), (x + 22, y), thick=2)
    text(img, "sleeve, all in mm", (520, 140))
    line(img, (590, 390), (700, 250), thick=2)
    text(img, "dia 40", (690, 240))
    line(img, (430, 550), (300, 900), thick=2)
    text(img, "dia 19", (220, 960))
    arrow(img, (900, 880), (1300, 880))
    text(img, "35", (1070, 960))


def cone(img) -> None:
    arc(img, (700, 850), (260, 80))
    line(img, (440, 850), (700, 280), (960, 850))
    line(img, (700, 280), (700, 850), thick=2)
    text(img, "Cone", (180, 200), 2.0)
    text(img, "50 mm", (715, 700))
    arrow(img, (440, 1000), (960, 1000))
    text(img, "Dia 40 mm", (580, 1080))


# ---- Parts with flat faces ----------------------------------------------------------------------------


def _block(img, x, y, w, h, dx, dy) -> None:
    line(img, (x, y), (x + w, y), (x + w, y + h), (x, y + h), closed=True)
    line(img, (x, y), (x + dx, y - dy), (x + w + dx, y - dy), (x + w, y))
    line(img, (x + w + dx, y - dy), (x + w + dx, y + h - dy), (x + w, y + h))


def box(img) -> None:
    _block(img, 400, 450, 500, 400, 220, 160)
    text(img, "50 mm", (570, 930))
    text(img, "40 mm", (220, 660))
    text(img, "30 mm", (1050, 830))


def box_with_hole(img) -> None:
    _block(img, 380, 520, 560, 330, 240, 170)
    arc(img, (780, 435), (90, 36))
    text(img, "Block w/ hole", (180, 180), 2.0)
    text(img, "60 mm", (590, 930))
    text(img, "25 mm", (190, 700))
    text(img, "45 mm", (1090, 830))
    line(img, (800, 420), (1050, 230), thick=2)
    text(img, "12 mm hole, 10 mm deep", (850, 210), 1.3)


def pyramid(img) -> None:
    apex, left, front, right, back = (700, 250), (400, 800), (780, 920), (1050, 760), (670, 660)
    line(img, left, front, right)
    line(img, apex, left)
    line(img, apex, front)
    line(img, apex, right)
    line(img, left, back, right, thick=2)
    text(img, "Pyramid, 4 sides", (180, 160), 2.0)
    text(img, "40 mm", (480, 960))
    text(img, "40 mm", (960, 900))
    text(img, "35 mm", (920, 500))


def pyramid_with_height(img) -> None:
    apex, left, front, right, back = (720, 240), (420, 820), (820, 930), (1090, 770), (690, 680)
    line(img, left, front, right)
    for p in (left, front, right):
        line(img, apex, p)
    line(img, left, back, right, thick=2)
    middle = (755, 805)
    for i in range(0, 20, 2):
        a, b = i / 20, (i + 1) / 20
        line(img, *((int(apex[0] + t * (middle[0] - apex[0])), int(apex[1] + t * (middle[1] - apex[1]))) for t in (a, b)), thick=2)
    text(img, "h = 2 in", (180, 420))
    line(img, (400, 420), (735, 560), thick=2)
    text(img, "base 1 1/2 in x 1 1/2 in", (420, 1060))


# ---- Bent bracket -------------------------------------------------------------------------------------


def bent_bracket(img) -> None:
    """Three views: from above, from the front and from the side (two legs of a bent strip)."""
    text(img, "Bent bracket", (640, 90), 1.8)
    line(img, (200, 200), (600, 200), (600, 440), (200, 440), closed=True)  # top
    line(img, (222, 200), (222, 440), thick=3)
    arc(img, (440, 320), (32, 32))
    text(img, "Top", (350, 180), 1.2)
    line(img, (200, 640), (222, 640), (222, 978), (600, 978), (600, 1000), (200, 1000), closed=True)  # front
    text(img, "Front", (330, 620), 1.2)
    line(img, (900, 640), (1140, 640), (1140, 1000), (900, 1000), closed=True)  # side
    line(img, (900, 978), (1140, 978), thick=3)
    arc(img, (1020, 780), (32, 32))
    text(img, "Side", (970, 620), 1.2)
    arrow(img, (200, 1060), (600, 1060))
    text(img, "50 mm", (330, 1130))
    arrow(img, (140, 640), (140, 1000))
    text(img, "45 mm", (10, 610))
    arrow(img, (900, 1060), (1140, 1060))
    text(img, "30 mm", (950, 1130))
    line(img, (590, 978), (690, 900), thick=2)
    text(img, "3 mm thick", (620, 880), 1.2)
    line(img, (465, 300), (700, 240), thick=2)
    text(img, "2x dia 8", (710, 250), 1.3)


def bent_bracket_in_3d(img) -> None:
    """One picture at an angle; how thick the strip is, is not written."""
    line(img, (420, 250), (450, 235), (450, 790), (1000, 790), (1000, 820), (420, 820), closed=True)
    line(img, (450, 235), (690, 110), (690, 665), (450, 790))
    line(img, (690, 665), (1240, 665), (1000, 790))
    line(img, (1240, 665), (1240, 695), (1000, 820))
    arc(img, (570, 380), (32, 45))
    arc(img, (860, 725), (60, 24))
    text(img, "L bracket", (1050, 160), 2.0)
    text(img, "60 mm", (620, 920))
    text(img, "55 mm", (220, 560))
    text(img, "25 mm", (1150, 800))


def _dia_sign(img, at, r=20) -> None:
    arc(img, at, (r, r), thick=3)
    line(img, (at[0] - r, at[1] + r + 6), (at[0] + r, at[1] - r - 6), thick=3)


def bent_bracket_in_inches(img) -> None:
    """Two views with the sign for a diameter; the strip width and the thickness are missing."""
    line(img, (300, 250), (330, 250), (330, 820), (900, 820), (900, 850), (300, 850), closed=True)
    text(img, "Side view", (480, 220), 1.3)
    arrow(img, (230, 250), (230, 850))
    text(img, '5"', (150, 560))
    arrow(img, (300, 920), (900, 920))
    text(img, '4 1/2"', (520, 1000))
    line(img, (1100, 250), (1400, 250), (1400, 850), (1100, 850), closed=True)
    line(img, (1100, 820), (1400, 820), thick=3)
    text(img, "Front view", (1130, 220), 1.3)
    arc(img, (1250, 420), (45, 45))
    arc(img, (1250, 640), (45, 45))
    line(img, (1285, 390), (1420, 130), thick=2)
    _dia_sign(img, (1340, 80))
    text(img, '3/8"', (1380, 100))


# ---- Flat parts and parts that cannot be built yet ------------------------------------------------------


def plate(img) -> None:
    line(img, (400, 300), (1200, 300), (1200, 800), (400, 800), closed=True)
    arc(img, (600, 550), (50, 50))
    text(img, "80 mm", (720, 900))
    text(img, "50 mm", (200, 570))
    text(img, "Dia 10", (680, 480))
    text(img, "5 mm thick", (1250, 500), 1.3)


def flat_l(img) -> None:
    line(img, (400, 250), (600, 250), (600, 750), (1150, 750), (1150, 950), (400, 950), closed=True)
    arc(img, (500, 350), (40, 40))
    arc(img, (1050, 850), (40, 40))
    text(img, "75 mm", (700, 1050))
    text(img, "70 mm", (210, 620))
    text(img, "20 mm", (420, 220), 1.3)
    text(img, "6 mm plate", (800, 500))


def flat_disc(img) -> None:
    arc(img, (700, 600), (300, 300))
    arc(img, (700, 600), (60, 60))
    text(img, "Dia 60 mm", (1050, 420))
    text(img, "hole 12 mm", (1050, 640))
    text(img, "4 mm thick", (1050, 860))


def bushing_with_rim(img) -> None:
    _tube(img, 720, 300, 760, 170, 55)
    arc(img, (720, 300), (90, 30))
    arc(img, (720, 760), (300, 90), 0, 180)
    arc(img, (720, 760), (300, 90), 180, 235)
    arc(img, (720, 760), (300, 90), 305, 360)
    line(img, (420, 760), (420, 830))
    line(img, (1020, 760), (1020, 830))
    arc(img, (720, 830), (300, 90), 0, 180)
    text(img, "Bushing with flange", (200, 130), 1.8)
    text(img, "30 mm", (1080, 600))
    text(img, "Rim dia 50 mm", (560, 1020))


def hex_bolt(img) -> None:
    line(img, (560, 250), (680, 210), (840, 210), (940, 250), (820, 300), (660, 300), closed=True)
    line(img, (560, 250), (560, 340), (660, 390), (820, 390), (940, 340), (940, 250))
    line(img, (660, 300), (660, 390))
    line(img, (820, 300), (820, 390))
    line(img, (690, 390), (690, 950))
    line(img, (800, 390), (800, 950))
    arc(img, (745, 950), (55, 18), 0, 180)
    text(img, "Hex pin", (150, 170), 2.0)
    text(img, "60 mm", (880, 700))
    text(img, "8 mm", (690, 1050))


def bent_rod(img) -> None:
    line(img, (400, 300), (400, 800))
    line(img, (450, 300), (450, 750))
    line(img, (500, 800), (1150, 800))
    line(img, (450 + 50, 850), (1150, 850))
    arc(img, (500, 750), (50, 50), 90, 180)
    arc(img, (500, 750), (100, 100), 90, 180)
    arc(img, (425, 300), (25, 10))
    arc(img, (1150, 825), (10, 25))
    text(img, "Hex key 5 mm", (700, 500), 1.8)


SHEETS: dict[str, tuple[str, Callable[[np.ndarray], None]]] = {
    "cylinder": ("cylinder", cylinder),
    "bushing": ("cylinder", bushing),
    "bushing front and side": ("cylinder", bushing_front_and_side),
    "box": ("box", box),
    "box with hole": ("box", box_with_hole),
    "bent bracket": ("bent_bracket", bent_bracket),
    "bent bracket in 3d": ("bent_bracket", bent_bracket_in_3d),
    "bent bracket in inches": ("bent_bracket", bent_bracket_in_inches),
    "cone": ("cone", cone),
    "pyramid": ("pyramid", pyramid),
    "pyramid with height": ("pyramid", pyramid_with_height),
    "plate": ("flat_part", plate),
    "flat L": ("flat_part", flat_l),
    "flat disc": ("flat_part", flat_disc),
    "bushing with rim": ("rim_or_head", bushing_with_rim),
    "hex bolt": ("rim_or_head", hex_bolt),
    "bent rod": ("other", bent_rod),
}


def draw_sheet(name: str) -> np.ndarray:
    img = paper()
    SHEETS[name][1](img)
    return img
