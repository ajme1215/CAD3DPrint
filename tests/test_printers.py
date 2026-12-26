"""The list of printers, what a nozzle suggests, round beds, and by how much a part does not fit."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cad_core.tessellation import PrintMesh
from print_export.print_checks import Limits, bed_middle, too_big
from print_export.printers import CATALOG, MAKERS, Setup, by_key, suggested_hole_mm, suggested_wall_mm
from tests.test_print_checks import _box, _mesh, _side_view, _text


def _turned(mesh: PrintMesh, degrees: float) -> PrintMesh:
    a = math.radians(degrees)
    x, y, z = np.asarray(mesh.vertices, dtype=float).T
    return PrintMesh(np.stack([x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), z], axis=1), mesh.triangles)


def _found(size, turned=0.0, **limits):
    return too_big(_turned(_mesh(_box(*size)), turned), Limits(**limits))


# ---- The list ------------------------------------------------------------------------------------------


def test_every_printer_has_a_size_and_the_page_of_its_maker():
    hosts = {"Bambu Lab": "bambulab.com/", "Prusa": "prusa3d.com/", "Creality": "creality.com/", "Elegoo": "elegoo.com/", "Anycubic": "anycubic.com/"}
    assert tuple(hosts) == MAKERS
    for p in CATALOG:
        assert p.source.startswith("https://") and hosts[p.maker] in p.source.split("?")[0], p.name
        assert all(100 <= v <= 500 for v in (p.x_mm, p.y_mm, p.z_mm)), p.name
        assert not p.is_round or p.x_mm == p.y_mm
    assert {p.maker for p in CATALOG} == set(MAKERS)


def test_names_and_keys_are_there_once():
    assert len({p.key for p in CATALOG}) == len({p.name.casefold() for p in CATALOG}) == len(CATALOG)
    assert all(by_key(p.key) is p for p in CATALOG) and by_key("nothing") is None


@pytest.mark.parametrize("name, size", [
    ("Bambu Lab A1 mini", (180, 180, 180)), ("Bambu Lab P1S", (256, 256, 256)), ("Prusa MK4S", (250, 210, 220)),
    ("Prusa MINI+", (180, 180, 180)), ("Creality Ender-3 V3 KE", (220, 220, 240)), ("Elegoo Neptune 4 Pro", (225, 225, 265)),
    ("Anycubic Kobra 2 Pro", (220, 220, 250)),
])
def test_some_sizes_as_the_makers_give_them(name, size):
    p = next(p for p in CATALOG if p.name == name)
    assert (p.x_mm, p.y_mm, p.z_mm) == size


# ---- What a nozzle suggests ----------------------------------------------------------------------------


@pytest.mark.parametrize("nozzle, wall, hole", [(0.2, 0.4, 1.0), (0.4, 0.8, 1.5), (0.6, 1.2, 2.0), (0.8, 1.6, 2.5)])
def test_a_wider_nozzle_needs_thicker_walls_and_wider_holes(nozzle, wall, hole):
    assert suggested_wall_mm(nozzle) == pytest.approx(wall) and suggested_hole_mm(nozzle) == pytest.approx(hole)


def test_the_usual_nozzle_gives_the_limits_the_check_always_had():
    assert Setup().limits() == Limits()
    assert Setup.for_printer(CATALOG[0]).nozzle_mm == 0.4


# ---- Turning on the bed --------------------------------------------------------------------------------


@pytest.mark.parametrize("drawn", [0.5, 30.5, 33.3, 77.7])
def test_a_part_that_only_fits_at_one_angle_is_turned_there(drawn):
    """Whole degrees missed it: the bar fits for less than half a degree."""
    (found,) = _found((301.0, 10, 10), drawn)
    assert found.is_note, _text(found)
    size = np.ptp(_turned(_turned(_mesh(_box(301.0, 10, 10)), drawn), found.turn_deg).vertices, axis=0)
    assert size[0] <= 220.02 and size[1] <= 220.02


@pytest.mark.parametrize("size, over, words", [
    ((230, 30, 250.5), (0, 0, 0.5), "0.5 mm too tall"),
    ((300, 250, 40), (80, 30, 0), "80 mm too wide (X) and 30 mm too deep (Y)"),
    ((240, 240, 300), (20, 20, 50), "20 mm too wide (X), 20 mm too deep (Y) and 50 mm too tall"),
])
def test_it_says_by_how_much(size, over, words):
    (found,) = _found(size)
    assert found.over_mm == pytest.approx(over, abs=0.02) and words in _text(found)


def test_the_overshoot_is_the_least_one_of_all_ways_to_turn():
    """A 340 x 10 bar is 120 mm too long as drawn, and about 27.5 mm in both ways when it lies across the bed."""
    (found,) = _found((340, 10, 10), bed_z_mm=100)
    across = 350 * math.sqrt(0.5) - 220
    assert found.kind == "too_big" and found.over_mm == pytest.approx((across, across, 0), abs=0.05)
    assert "Turned about 45 degrees" in _text(found) and "27.5 mm too wide" in _text(found)


def test_making_it_that_much_smaller_is_enough():
    """What is said is rounded up."""
    (found,) = _found((220.03, 220.03, 10))
    assert "0.1 mm too wide" in _text(found)
    (found,) = _found((300, 250, 40), 12.0)
    x, y, _z = (math.ceil(v * 10) / 10 for v in found.over_mm)
    turned = np.asarray(_turned(_turned(_mesh(_box(300, 250, 40)), 12.0), found.turn_deg).vertices)
    size = np.ptp(turned, axis=0)
    room = Limits(bed_x_mm=size[0] - x, bed_y_mm=size[1] - y)
    assert room.bed_x_mm <= 220 and room.bed_y_mm <= 220


def _tilted(mesh: PrintMesh, degrees: float) -> PrintMesh:
    a = math.radians(degrees)
    x, y, z = np.asarray(mesh.vertices, dtype=float).T
    return PrintMesh(np.stack([x * math.cos(a) + z * math.sin(a), y, z * math.cos(a) - x * math.sin(a)], axis=1), mesh.triangles)


@pytest.mark.parametrize("tilt", [45, 20, -33.3])
def test_a_part_drawn_at_a_slant_fits_on_its_flat_side(tilt):
    """Only the X, Y and Z directions were tried: "does not fit" stood right above "On another side it fits the printer"."""
    (found,) = too_big(_tilted(_mesh(_box(200, 200, 5)), tilt), Limits(bed_z_mm=60))
    assert found.kind == "lay_down" and "Laid on another side it fits" in _text(found)


@pytest.mark.parametrize("drawn", [0.03, 0.04, -0.04, 0.2, 3.33, 41.7])
@pytest.mark.parametrize("size, bed", [((220, 200, 10), (220, 210)), ((209.9, 359.9, 10), (210, 360)), ((359.5, 209.9, 10), (210, 360))])
def test_the_angle_that_is_said_is_enough(size, bed, drawn):
    """It was rounded: "turned about 0 degrees", or the part turned that much was still over the edge."""
    (found,) = _found(size, drawn, bed_x_mm=bed[0], bed_y_mm=bed[1])
    said = float(_text(found).split("about ")[1].split()[0])
    assert found.is_note and said == abs(found.turn_deg) > 0
    now = np.ptp(_turned(_turned(_mesh(_box(*size)), drawn), found.turn_deg).vertices, axis=0)
    assert now[0] <= bed[0] + 0.011 and now[1] <= bed[1] + 0.011


def test_another_side_that_misses_by_less_is_named():
    (found,) = _found((300, 250, 40))
    assert max(found.other_mm) < 21 and "On another side" in _text(found)
    (found,) = _found((400, 400, 400))
    assert not any(found.other_mm) and "On another side" not in _text(found)


def test_a_part_that_fits_lying_says_what_is_wrong_standing():
    (found,) = _found((20, 20, 260))
    assert found.kind == "lay_down" and "10 mm too tall" in _text(found)


# ---- Round beds ----------------------------------------------------------------------------------------

ROUND = {"bed_x_mm": 200, "bed_y_mm": 200, "bed_z_mm": 300, "bed_round": True}


@pytest.mark.parametrize("size, fits", [((141, 141, 10), True), ((142, 142, 10), False), ((199, 10, 10), True), ((199.9, 10, 10), False)])
def test_the_corners_must_be_on_a_round_bed(size, fits):
    for turned in (0, 17, 45):
        assert (_found(size, turned, **ROUND) == []) is fits


def test_a_triangle_on_a_round_bed_is_not_measured_by_its_box():
    """The circle around its three corners is smaller than the one around its box, and not in the middle of that."""
    high = 170 * math.sqrt(3) / 2
    part = _mesh(_side_view([(0, 0), (170, 0), (85, high)], width=20))
    points = np.asarray(part.vertices)[:, [0, 2, 1]]  # lying on its side
    mesh = PrintMesh(points, part.triangles)
    assert too_big(mesh, Limits(**ROUND)) == []
    x, y = bed_middle(points, Limits(**ROUND))
    assert (x, y) == pytest.approx((85, high / 3), abs=0.01)
    assert bed_middle(points, Limits())[1] == pytest.approx(high / 2)


def test_too_big_for_a_round_bed():
    (found,) = _found((200, 150, 160), **ROUND)
    text = _text(found)
    assert found.kind == "too_big" and found.over_mm[0] == pytest.approx(50, abs=0.05) and not found.over_mm[1]
    assert "50 mm too wide for the round bed" in text and "a round bed 200 mm wide, and 300 mm in height" in text and "Turned" not in text
    assert max(found.other_mm) < 20 and "On another side it would only be" in text
    assert np.linalg.norm(found.lines[0][:, :2] - (100, 75), axis=1) == pytest.approx(100)
    assert np.ptp(np.vstack(found.lines), axis=0) == pytest.approx([200, 200, 300], abs=0.5)


def test_a_tall_part_lies_down_on_a_round_bed():
    (found,) = _found((30, 30, 310), bed_x_mm=320, bed_y_mm=320, bed_z_mm=300, bed_round=True)
    assert found.kind == "lay_down"


@pytest.mark.parametrize("seed", range(6))
def test_the_circle_around_random_points(seed):
    from print_export.print_checks import _circle_around

    points = np.random.default_rng(seed).normal(size=(200, 2)) * (30, 5 + 5 * seed)
    middle, radius = _circle_around(points)
    far = np.linalg.norm(points - middle, axis=1)
    assert far.max() == pytest.approx(radius) and (far > radius - 1e-6).sum() >= 2
    for step in np.random.default_rng(seed).normal(size=(200, 2)):  # no other middle is better
        assert np.linalg.norm(points - middle - 0.05 * step, axis=1).max() >= radius - 1e-9
