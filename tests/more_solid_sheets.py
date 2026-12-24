"""More made-up sheets of solid parts, and a way to make any sheet look like a quick photo of a rough sketch.

No sheet shows a real sketch. ``MORE_SHEETS`` has the same form as ``solid_sheets.SHEETS``. They are for trying the real
local model when a question to it is changed: compare how many sheets it names right before and after.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np

from solid_sheets import _dia_sign, _tube, arc, arrow, line, paper, text


def _dash(img, a, b, n=9, thick=2):
    for i in range(n):
        t, u = i / n, (i + 0.6) / n
        line(img, *((int(a[0] + s * (b[0] - a[0])), int(a[1] + s * (b[1] - a[1]))) for s in (t, u)), thick=thick)


def rim_side_and_end(img) -> None:
    """Side view with dashed bore, and three circles from the end."""
    text(img, "Flanged sleeve", (560, 100), 1.8)
    line(img, (250, 330), (330, 330), (330, 440), (800, 440), (800, 720), (330, 720), (330, 830), (250, 830), closed=True)
    for y in (510, 650):
        _dash(img, (250, y), (800, y), 12)
    for r in (250, 140, 70):
        arc(img, (1230, 580), (r, r))
    arrow(img, (250, 930), (800, 930))
    text(img, "44 mm", (460, 1000))
    arrow(img, (250, 280), (330, 280))
    text(img, "6 mm", (230, 240), 1.3)
    line(img, (1300, 580), (1420, 300), thick=2)
    text(img, "dia 14", (1390, 270), 1.3)
    line(img, (1130, 680), (980, 940), thick=2)
    text(img, "dia 26", (880, 990), 1.3)
    line(img, (1360, 790), (1420, 960), thick=2)
    text(img, "dia 48", (1340, 1010), 1.3)


def rim_on_top(img) -> None:
    """At an angle, rim up, no words at all."""
    arc(img, (700, 330), (300, 95))
    arc(img, (700, 330), (95, 32))
    line(img, (400, 330), (400, 410))
    line(img, (1000, 330), (1000, 410))
    arc(img, (700, 410), (300, 95), 0, 180)
    line(img, (530, 490), (530, 880))
    line(img, (870, 490), (870, 880))
    arc(img, (700, 880), (170, 55), 0, 180)
    arrow(img, (400, 180), (1000, 180))
    text(img, "52 mm", (620, 150))
    arrow(img, (530, 1000), (870, 1000))
    text(img, "31 mm", (620, 1080))
    arrow(img, (1120, 330), (1120, 935))
    text(img, "38 mm", (1150, 660))
    arrow(img, (320, 330), (320, 410))
    text(img, "7 mm", (130, 390))
    line(img, (740, 325), (1080, 90), thick=2)
    text(img, "hole 17 mm", (1090, 90), 1.3)


def rim_lying(img) -> None:
    """At an angle, axis level, the rim at the left; inches and diameter signs."""
    arc(img, (330, 600), (90, 280))
    arc(img, (330, 600), (30, 95))
    arc(img, (400, 600), (90, 280), 270, 450)
    line(img, (330, 320), (400, 320))
    line(img, (330, 880), (400, 880))
    line(img, (470, 430), (1100, 430))
    line(img, (470, 770), (1100, 770))
    arc(img, (1100, 600), (55, 170), 270, 450)
    text(img, "Bushing w/ rim", (640, 180), 1.8)
    arrow(img, (330, 980), (1155, 980))
    text(img, '3 1/4"', (680, 1060))
    line(img, (850, 430), (1000, 320), thick=2)
    _dia_sign(img, (1030, 290))
    text(img, '1 1/8"', (1070, 305))
    line(img, (330, 560), (130, 250), thick=2)
    _dia_sign(img, (60, 215))
    text(img, '5/8"', (95, 230))
    line(img, (360, 330), (420, 240), thick=2)
    _dia_sign(img, (330, 195))
    text(img, '2"', (365, 210))


def rim_section(img) -> None:
    """Cut in half, hatched, no picture from the end."""
    text(img, "shoulder bushing", (520, 100), 1.8)
    for s in (1, -1):
        y = lambda d: 600 - s * d
        line(img, (400, y(90)), (1100, y(90)), (1100, y(190)), (500, y(190)), (500, y(330)), (400, y(330)), closed=True)
        for x in range(420, 1090, 40):
            line(img, (x, y(95)), (min(x + 60, 1095), y(185)), thick=1)
    line(img, (400, 510), (400, 690))
    line(img, (1100, 510), (1100, 690))
    _dash(img, (330, 600), (1180, 600), 15)
    arrow(img, (400, 1000), (1100, 1000))
    text(img, "36", (720, 1070))
    arrow(img, (1190, 510), (1190, 690))
    text(img, "ID 9", (1210, 610))
    arrow(img, (1330, 410), (1330, 790))
    text(img, "OD 19", (1350, 610))
    arrow(img, (270, 270), (270, 930))
    text(img, "33", (170, 610))
    arrow(img, (400, 220), (500, 220))
    text(img, "5", (435, 200))
    text(img, "all mm", (1250, 1100), 1.4)


def hex_pin_two_views(img) -> None:
    text(img, "Pin with hex head", (500, 100), 1.8)
    line(img, (250, 380), (420, 380), (420, 780), (250, 780), closed=True)
    line(img, (250, 480), (420, 480))
    line(img, (250, 680), (420, 680))
    line(img, (420, 490), (1000, 490), (1000, 670), (420, 670))
    c = (1290, 580)
    corners = [math.radians(a) for a in range(30, 390, 60)]
    line(img, *((int(c[0] + 200 * math.cos(a)), int(c[1] + 200 * math.sin(a))) for a in corners), closed=True)
    arrow(img, (250, 880), (420, 880))
    text(img, "9 mm", (270, 950))
    arrow(img, (420, 880), (1000, 880))
    text(img, "32 mm", (640, 950))
    arrow(img, (1060, 490), (1060, 670))
    text(img, "11 mm", (1000, 460), 1.2)
    arrow(img, (1117, 860), (1463, 860))
    text(img, "21 mm", (1210, 930))


def round_head_pin(img) -> None:
    arc(img, (700, 260), (240, 75))
    line(img, (460, 260), (460, 350))
    line(img, (940, 260), (940, 350))
    arc(img, (700, 350), (240, 75), 0, 180)
    line(img, (600, 418), (600, 920))
    line(img, (800, 418), (800, 920))
    arc(img, (700, 920), (100, 32), 0, 180)
    text(img, "Rivet pin", (150, 150), 2.0)
    arrow(img, (460, 140), (940, 140))
    text(img, "24 mm", (620, 110))
    arrow(img, (1040, 260), (1040, 350))
    text(img, "4 mm", (1070, 320))
    arrow(img, (900, 425), (900, 950))
    text(img, "27 mm", (930, 720))
    arrow(img, (600, 1030), (800, 1030))
    text(img, "10 mm", (620, 1110))


def bracket_dia_sign(img, size='3/4"', legs=('6"', '5"')):
    """Two views in inches with a slashed circle in front of a fraction."""
    text(img, "inches", (700, 90), 1.4)
    line(img, (300, 250), (330, 250), (330, 820), (900, 820), (900, 850), (300, 850), closed=True)
    arrow(img, (230, 250), (230, 850))
    text(img, legs[0], (150, 560))
    arrow(img, (300, 920), (900, 920))
    text(img, legs[1], (560, 1000))
    line(img, (1100, 250), (1400, 250), (1400, 850), (1100, 850), closed=True)
    line(img, (1100, 820), (1400, 820), thick=3)
    arc(img, (1250, 480), (50, 50))
    line(img, (1285, 445), (1400, 160), thick=2)
    _dia_sign(img, (1330, 110), 22)
    text(img, size, (1362, 128), 1.5)


def bracket_dia_sign_2(img) -> None:
    bracket_dia_sign(img, '1/4"', ('3 1/2"', '2 3/4"'))


def bracket_dia_sign_3(img) -> None:
    bracket_dia_sign(img, '5/8"', ('8"', '7"'))


def block_dia_sign(img) -> None:
    from solid_sheets import _block
    _block(img, 380, 520, 560, 330, 240, 170)
    arc(img, (780, 435), (90, 36))
    text(img, '4"', (620, 930))
    text(img, '2 1/2"', (170, 700))
    text(img, '3"', (1090, 830))
    line(img, (800, 420), (1050, 230), thick=2)
    _dia_sign(img, (1080, 200), 22)
    text(img, '3/4" thru', (1115, 218), 1.5)


def tube_dia_sign(img) -> None:
    _tube(img, 750, 380, 820, 260, 90)
    arc(img, (750, 380), (120, 42))
    arrow(img, (490, 1010), (1010, 1010))
    _dia_sign(img, (640, 1075))
    text(img, '1 1/2"', (680, 1090))
    line(img, (790, 360), (1130, 200), thick=2)
    _dia_sign(img, (1160, 180))
    text(img, '1/2"', (1195, 200))
    arrow(img, (1090, 380), (1090, 820))
    text(img, '2 1/4"', (1120, 620))


def half_section(img) -> None:
    """Only one half of a rimmed bushing, cut: looks like an L."""
    line(img, (400, 300), (520, 300), (520, 560), (1050, 560), (1050, 700), (400, 700), closed=True)
    for x in range(420, 1040, 45): line(img, (x, 700), (x+50 if x<990 else 1045, 565 if x>=490 else 400), thick=1)
    _dash(img, (330, 860), (1130, 860), 14)
    text(img,"center line", (1140, 870), 1.0)
    arrow(img, (400, 1000), (1050, 1000))
    text(img,"34 mm", (660, 1070))
    arrow(img, (400, 240), (520, 240))
    text(img,"6 mm", (400, 210), 1.3)
    arrow(img, (1120, 560), (1120, 860))
    text(img,"R 13", (1140, 680), 1.3)
    arrow(img, (340, 300), (340, 860))
    text(img,"R 22", (200, 600), 1.3)
    arrow(img, (960, 700), (960, 860))
    text(img,"R 7", (975, 800), 1.2)


def rim_sloppy(img) -> None:
    """Lying, rim right, thin rim, hole hidden dashed."""
    arc(img, (1000, 600), (80, 300))
    arc(img, (950, 600), (80, 300), 90, 270)
    line(img, (950, 300), (1000, 300))
    line(img, (950, 900), (1000, 900))
    arc(img, (1000, 600), (30, 110))
    line(img, (400, 410), (890, 410))
    line(img, (400, 790), (890, 790))
    arc(img, (400, 600), (55, 190), 90, 270)
    arrow(img, (345, 1000), (1000, 1000))
    text(img,"40", (650, 1070))
    arrow(img, (280, 410), (280, 790))
    text(img,"24", (190, 610))
    arrow(img, (1180, 300), (1180, 900))
    text(img,"38", (1210, 610))
    line(img, (1010, 560), (1200, 180), thick=2)
    text(img,"15 hole", (1210, 170), 1.4)
    arrow(img, (950, 240), (1000, 240))
    text(img,"4", (960, 210), 1.3)


def rim_front_side(img) -> None:
    """Side view T on its side + front circles, no words."""
    line(img, (300, 300), (380, 300), (380, 450), (850, 450), (850, 750), (380, 750), (380, 900), (300, 900), closed=True)
    for r in (300, 150, 75): arc(img, (1240, 600), (int(r*.95), r))
    arrow(img, (300, 1000), (850, 1000))
    text(img,'2 1/2"', (520, 1070))
    arrow(img, (220, 300), (220, 900))
    text(img,'2 3/4"', (60, 600), 1.3)
    arrow(img, (920, 450), (920, 750))
    text(img,'1 3/8"', (800, 420), 1.2)
    line(img, (1290, 560), (1420, 220), thick=2)
    text(img,'5/8"', (1420, 200), 1.3)
    arrow(img, (300, 240), (380, 240))
    text(img,'1/4"', (300, 210), 1.2)


def rough_photo(img: np.ndarray, seed: int) -> np.ndarray:
    """The sheet with wobbly lines, turned a little, with shadows and noise; ruled paper for odd seeds."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]

    def field(amplitude: float, cells: int) -> np.ndarray:
        coarse = rng.normal(0, amplitude, (cells, cells)).astype(np.float32)
        return cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)

    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = cv2.remap(
        img, x + field(7, 14) + field(2, 50), y + field(7, 14) + field(2, 50), cv2.INTER_LINEAR, borderValue=(235,) * 3
    )
    if seed % 2:
        for row in range(70, h, 62):
            cv2.line(out, (0, row), (w, row), (222, 205, 190), 2, cv2.LINE_AA)
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-5, 5), 0.92)
    turn[:, 2] += rng.uniform(-25, 25, 2)
    photo = cv2.warpAffine(out, turn, (w, h), borderValue=(150, 160, 165)).astype(np.float32)
    light = cv2.resize(rng.uniform(0.3, 1.1, (3, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    photo = photo * (0.72 + 0.28 * np.clip(light, 0, 1.1))[..., None] + rng.normal(0, 5, photo.shape)
    return cv2.GaussianBlur(np.clip(photo, 0, 255).astype(np.uint8), (3, 3), 0)


MORE_SHEETS: dict[str, tuple[str, Callable[[np.ndarray], None]]] = {
    "rim, side and end": ("rim_or_head", rim_side_and_end),
    "rim on top": ("rim_or_head", rim_on_top),
    "rim, lying": ("rim_or_head", rim_lying),
    "rim, cut open": ("rim_or_head", rim_section),
    "rim, half cut": ("rim_or_head", half_section),
    "rim, rough": ("rim_or_head", rim_sloppy),
    "rim, front and side": ("rim_or_head", rim_front_side),
    "hex pin, two views": ("rim_or_head", hex_pin_two_views),
    "round head pin": ("rim_or_head", round_head_pin),
    "bracket with a diameter sign": ("bent_bracket", bracket_dia_sign),
    "bracket with a diameter sign 2": ("bent_bracket", bracket_dia_sign_2),
    "bracket with a diameter sign 3": ("bent_bracket", bracket_dia_sign_3),
    "block with a diameter sign": ("box", block_dia_sign),
    "tube with diameter signs": ("cylinder", tube_dia_sign),
}


def draw_more(name: str) -> np.ndarray:
    img = paper()
    MORE_SHEETS[name][1](img)
    return img
