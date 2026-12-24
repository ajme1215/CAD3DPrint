"""Print checks: what is hard to print, found without crying wolf over ordinary good parts."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from cad_core import create_flanged_pulley_document, create_mounting_bracket_document, tessellate_shape
from cad_core.modeling.hole_standards import all_presets
from cad_core.modeling.features import (
    ChamferFeature,
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    FilletFeature,
    HoleFeature,
    HoleType,
    OperationType,
    SketchFeature,
)
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.tool_features import ShellFeature
from cad_core.sketch.solver import Sketch
from cad_core.tessellation import PrintMesh
from cad_core.units import Angle
from print_export.print_checks import Limits, problem_text, small_holes, steep_overhangs, thin_walls, too_big
from tests.test_kernel_review import PICKED, Part, face_pick, mm

LIMITS = Limits()
THROUGH = ExtrudeExtent.THROUGH_ALL


def _mesh(part) -> PrintMesh:
    if isinstance(part, Part):
        assert part.ok(), [s.message for s in part.built.feature_statuses]
        part = part.built.shape
    return tessellate_shape(part)[1]


def _text(problem) -> str:
    return problem_text(problem, lambda v: f"{round(v, 1):g} mm")


def _box(w=30, d=20, h=10) -> Part:
    p = Part()
    p.block(0, h, rects=[(0, 0, w, d)])
    return p


def _cut(p: Part, z, h, **shapes) -> Part:
    p.add(ExtrudeFeature, p.sketch(z, **shapes), mm(h), direction=ExtrudeDirection.REVERSE, operation=OperationType.CUT)
    return p


def _side_view(points, width=20) -> Part:
    """A part drawn from the front: x to the right, z up."""
    p = Part()
    s = Sketch(id="front", name="front")
    ids = [s.add_point(*q) for q in points]
    for a, b in zip(ids, ids[1:] + ids[:1]):
        s.add_line(a, b)
    p.doc.add_feature(SketchFeature(id="front", name="front", plane=SketchPlane.XZ(), sketch=s))
    p.doc.add_feature(ExtrudeFeature("e", "e", "front", mm(width)))
    return p


def _sideways_hole(dia) -> Part:
    p = _box(40, 20, 30)
    s = Sketch(id="h", name="h")
    s.add_circle(s.add_point(20, 15), dia / 2)
    p.doc.add_feature(SketchFeature(id="h", name="h", plane=SketchPlane.XZ(), sketch=s))
    p.doc.add_feature(ExtrudeFeature("c", "c", "h", mm(50), operation=OperationType.CUT, direction=ExtrudeDirection.SYMMETRIC))
    return p


def _hole_from_below(kind, dia, **sizes) -> Part:
    p = _box()
    sizes = {k: v if isinstance(v, Angle) else mm(v) for k, v in sizes.items()}
    p.add(HoleFeature, p.sketch(0, points=[(15, 10)]), mm(dia), extent=THROUGH, direction=ExtrudeDirection.NORMAL, hole_type=kind, **sizes)
    return p


def _bottom(cls, size) -> Part:
    p = _box()
    p.add(cls, mm(size), edge_selector=PICKED, edge_refs=[p.edge((15, 0, 0))])
    return p


def _ledge(out) -> Part:
    return _side_view([(0, 0), (10, 0), (10, 10), (10 + out, 10), (10 + out, 14), (0, 14)])


def _bridge(gap) -> Part:
    return _side_view([(0, 0), (5, 0), (5, 10), (5 + gap, 10), (5 + gap, 0), (10 + gap, 0), (10 + gap, 14), (0, 14)])


def _slope(degrees, high=10) -> Part:
    return _side_view([(0, 0), (10, 0), (10 + high * math.tan(math.radians(degrees)), high), (0, high)])


# ---- Steep overhangs -----------------------------------------------------------------------------------


@pytest.mark.parametrize("part", [
    lambda: _box(),
    lambda: _sideways_hole(3.4),
    lambda: _sideways_hole(8),
    lambda: _bottom(FilletFeature, 1),
    lambda: _bottom(FilletFeature, 3),
    lambda: _bottom(ChamferFeature, 4),
    lambda: _hole_from_below(HoleType.COUNTERSINK, 3.4, csk_diameter=6.92),
    lambda: _hole_from_below(HoleType.COUNTERBORE, 3.4, cbore_diameter=6.5, cbore_depth=3.3),
    lambda: _hole_from_below(HoleType.COUNTERBORE, 5.5, cbore_diameter=9.5, cbore_depth=5.4),
    lambda: BRepPrimAPI_MakeCone(5.0, 15.0, 10.0).Shape(),
    lambda: _ledge(1.5),
    lambda: _ledge(2),
    lambda: _bridge(8),
    lambda: _slope(45),
], ids=["box", "side hole 3.4", "side hole 8", "fillet 1", "fillet 3", "chamfer", "countersink", "counterbore M3", "counterbore M5",
        "cone 45", "ledge 1.5", "ledge 2", "bridge 8", "slope 45"])
def test_good_parts_have_no_overhang(part):
    assert steep_overhangs(_mesh(part()), LIMITS) == []


@pytest.mark.parametrize("part, words, size", [
    (lambda: _ledge(3), "sticks out", 3.0),
    (lambda: _slope(50), "sticks out", 10 * math.tan(math.radians(50))),
    (lambda: _bridge(12), "ceiling", 12.0),
    (lambda: _bridge(30), "ceiling", 30.0),
    (lambda: _side_view([(0, 0), (10, 0), (10, 20), (20, 20), (20, 10), (25, 10), (25, 25), (0, 25)]), "in the air", None),
    (lambda: _sideways_hole(22), "ceiling", None),
], ids=["ledge 3", "slope 50", "bridge 12", "bridge 30", "hook", "side hole 22"])
def test_places_that_need_support_are_found_once(part, words, size):
    found = steep_overhangs(_mesh(part()), LIMITS)
    assert any(words in _text(p) for p in found) and len(found) <= 2
    p = next(p for p in found if words in _text(p))
    if size is not None:
        assert p.size_mm == pytest.approx(size, abs=0.1)
    # the marks lie on the part, look down and are not on the plate
    corners = p.areas.reshape(-1, 3)
    assert len(corners) and corners[:, 2].min() >= 0.0 and corners[:, 2].max() > 0.05


def test_the_ceiling_inside_a_box_is_found():
    p = _box(40, 30, 20)
    index = p.face_index((20, 15, 0))
    p.add(ShellFeature, mm(2), picks=[face_pick(p.built.shape, index, p.built.face_refs)])
    (found,) = steep_overhangs(_mesh(p), LIMITS)
    assert found.size_mm == pytest.approx(26, abs=0.5) and "ceiling" in _text(found)


def test_a_ball_on_the_plate_and_a_pipe_on_its_side():
    assert steep_overhangs(_mesh(BRepPrimAPI_MakeSphere(10.0).Shape()), LIMITS)
    lying = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), 10.0, 30.0).Shape()
    assert steep_overhangs(_mesh(lying), LIMITS)


def test_the_sample_parts_have_a_handful_of_rows():
    assert len(steep_overhangs(_mesh(create_mounting_bracket_document().rebuild().shape), LIMITS)) == 2
    assert len(steep_overhangs(_mesh(create_flanged_pulley_document().rebuild().shape), LIMITS)) == 1


def test_the_height_and_place_of_a_part_do_not_matter():
    mesh = _mesh(_ledge(3))
    moved = PrintMesh(mesh.vertices + (100, -50, -37.5), mesh.triangles)
    assert [_text(p) for p in steep_overhangs(moved, LIMITS)] == [_text(p) for p in steep_overhangs(mesh, LIMITS)]


def test_the_angle_can_be_changed():
    mesh = _mesh(_slope(50))
    assert steep_overhangs(mesh, Limits(overhang_deg=55)) == []
    assert steep_overhangs(_mesh(_slope(40)), Limits(overhang_deg=30))


def _solid(x, y, z, w, d, h):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), w, d, h).Shape()


def _rod(x, y, z, radius, long, way):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(*way)), radius, long).Shape()


def _peg(dia, out):
    """A round peg straight out of a wall."""
    return BRepAlgoAPI_Fuse(_solid(0, 0, 0, 10, 40, 40), _rod(5, 20, 20, dia / 2, out + 5, (1, 0, 0))).Shape()


def _pocket(wide, deep):
    """A block with a square pocket in its front face."""
    return BRepAlgoAPI_Cut(_solid(0, 0, 0, 30, 20, 30), _solid(15 - wide / 2, -1, 10, wide, 1 + deep, 10)).Shape()


def _magnet_pocket(dia, deep):
    return BRepAlgoAPI_Cut(_solid(0, 0, 0, 30, 20, 30), _rod(15, -1, 15, dia / 2, 1 + deep, (0, 1, 0))).Shape()


def _pointer(base, long=20.0):
    """A wall with a flat pointed arrow sticking out of it, 4 mm thick."""
    p = Part()
    p.block(0, 20, rects=[(0, 0, 10, 40)])
    p.block(12, 4, outline=[(10, 20 - base / 2), (10 + long, 20), (10, 20 + base / 2)])
    return p


@pytest.mark.parametrize("dia, out", [(3, 10), (4, 10), (6, 10), (8, 20), (12, 30), (20, 60)])
def test_a_round_peg_sticks_out_and_is_no_ceiling(dia, out):
    """The corner of the end face at the bottom of the circle passed for something that holds the tip."""
    (found,) = steep_overhangs(_mesh(_peg(dia, out)), LIMITS)
    assert found.kind == "ledge" and found.size_mm == pytest.approx(out, abs=0.1)


@pytest.mark.parametrize("part", [
    *(lambda d=d: _pocket(8, d) for d in (1, 1.9, 3, 4.1, 10)), *(lambda d=d: _magnet_pocket(10, d) for d in (1, 3, 4, 10)),
])
def test_a_small_pocket_in_a_side_is_fine_however_deep(part):
    assert steep_overhangs(_mesh(part()), LIMITS) == []


@pytest.mark.parametrize("deep", [3, 4, 10])
def test_a_wide_pocket_in_a_side_is_a_ceiling_from_wall_to_wall(deep):
    (found,) = steep_overhangs(_mesh(_pocket(14, deep)), LIMITS)
    assert found.kind == "ceiling" and found.size_mm == pytest.approx(14, abs=0.2)


@pytest.mark.parametrize("base", [3, 4, 10, 30])
def test_a_pointed_ledge_is_as_long_as_it_is(base):
    (found,) = steep_overhangs(_mesh(_pointer(base)), LIMITS)
    assert found.kind == "ledge" and found.size_mm == pytest.approx(20, abs=0.1)


def test_a_point_or_an_edge_that_starts_in_the_air_is_found():
    """Its faces are not steep, but its first layer has nothing below it."""
    hook = _side_view([(0, 0), (5, 0), (5, 17), (8, 20), (17, 20), (20, 17), (20, 12), (22.5, 9.5), (25, 12), (25, 25), (0, 25)])
    assert any(f.kind == "air" and f.areas[:, :, 2].min() == pytest.approx(9.5) for f in steep_overhangs(_mesh(hook), LIMITS))
    lip = _side_view([(0, 0), (10, 0), (10, 10), (17, 10), (18, 9), (19, 10), (19, 14), (0, 14)])
    assert any(f.kind == "air" for f in steep_overhangs(_mesh(lip), LIMITS))


def test_a_slope_that_starts_on_a_floor_does_not_start_in_the_air():
    plate_ = _solid(-30, -30, 0, 60, 60, 5)
    for top, size in ((20.0, [15.0]), (6.5, [])):
        cone = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0, 0, 5), gp_Dir(0, 0, 1)), 5.0, top, (top - 5.0) / 1.5).Shape()
        found = steep_overhangs(_mesh(BRepAlgoAPI_Fuse(plate_, cone).Shape()), LIMITS)
        assert [(p.kind, round(p.size_mm, 1)) for p in found] == [("ledge", s) for s in size]
    # a leaning blade that hangs on a wall: the face above its lower edge looks up too, but nothing is under that edge
    blade = _side_view([(0, 0), (5, 0), (5, 28), (18, 28), (10, 20), (30, 30), (30, 35), (0, 35)])
    assert any(p.kind == "air" for p in steep_overhangs(_mesh(blade), LIMITS))


def _square_bar_on_its_edge(x, long):
    p = Part()
    s = Sketch(id="d", name="d")
    ids = [s.add_point(*q) for q in ((20, 15), (25, 20), (20, 25), (15, 20))]
    for a, b in zip(ids, ids[1:] + ids[:1]):
        s.add_line(a, b)
    p.doc.add_feature(SketchFeature(id="d", name="d", plane=SketchPlane.YZ(x), sketch=s))
    p.doc.add_feature(ExtrudeFeature("e", "e", "d", mm(long)))
    assert p.ok()
    return p.built.shape


def test_a_square_bar_on_its_edge():
    out = BRepAlgoAPI_Fuse(_solid(0, 0, 0, 10, 40, 40), _square_bar_on_its_edge(5, 25)).Shape()
    (found,) = steep_overhangs(_mesh(out), LIMITS)
    assert found.kind == "ledge" and found.size_mm == pytest.approx(20, abs=0.1)
    for lean in (-3, 3):
        a = math.radians(lean)
        points = _mesh(out).vertices.copy()
        free = points[:, 0] > 10.5
        points[free, 2] += (points[free, 0] - 10) * math.tan(a)
        (found,) = steep_overhangs(PrintMesh(points, _mesh(out).triangles), LIMITS)
        assert found.kind == "ledge" and found.size_mm == pytest.approx(20, abs=0.1), lean
    for gap, rows in ((8, 0), (14, 1)):
        walls = BRepAlgoAPI_Fuse(_solid(0, 0, 0, 10, 40, 40), _solid(10 + gap, 0, 0, 10, 40, 40)).Shape()
        between = BRepAlgoAPI_Fuse(walls, _square_bar_on_its_edge(5, gap + 10)).Shape()
        found = steep_overhangs(_mesh(between), LIMITS)
        assert [f.kind for f in found] == ["ceiling"] * rows


def test_a_short_knob_that_leans_down_is_fine():
    knob = _side_view([(0, 0), (10, 0), (10, 10), (11.5, 9.9), (11.5, 14), (0, 14)])
    assert steep_overhangs(_mesh(knob), LIMITS) == []


def test_the_slack_of_the_angle_is_small():
    assert steep_overhangs(_mesh(_slope(47)), LIMITS)


def test_an_angle_limit_of_89_still_finds_a_flat_ledge():
    assert len(steep_overhangs(_mesh(_ledge(20)), Limits(overhang_deg=89))) == 1


# ---- Too big -------------------------------------------------------------------------------------------


def _big(w, d, h, **limits):
    return too_big(_mesh(_box(w, d, h)), Limits(**limits))


@pytest.mark.parametrize("size", [(220, 220, 250), (10, 10, 10), (100, 219, 5)])
def test_a_part_that_fits_has_no_row(size):
    assert _big(*size) == []


def test_a_long_bar_fits_when_turned_and_that_is_only_a_note():
    (found,) = _big(300, 10, 10)
    assert found.is_note and "Fits if turned about 45 degrees" in _text(found)
    (found,) = _big(230, 150, 10, bed_x_mm=210, bed_y_mm=250)
    assert found.is_note and "90 degrees" in _text(found)


@pytest.mark.parametrize("drawn, says", [(30, "15 degrees counter-clockwise"), (50, "5 degrees clockwise"), (-40, "5 degrees clockwise"), (130, "5 degrees counter")])
def test_the_part_fits_when_turned_the_way_the_note_says(drawn, says):
    def turned(points, degrees):  # counter-clockwise, seen from above
        a = math.radians(degrees)
        x, y, z = points.T
        return np.stack([x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), z], axis=1)

    mesh = _mesh(_box(295, 10, 10))
    mesh = PrintMesh(turned(mesh.vertices, drawn), mesh.triangles)
    (found,) = too_big(mesh, LIMITS)
    assert says in _text(found) and found.is_note
    way = 1 if "counter" in _text(found) else -1
    size = np.ptp(turned(mesh.vertices, way * float(_text(found).split("about ")[1].split()[0])), axis=0)
    assert size[0] <= 220 and size[1] <= 220


@pytest.mark.parametrize("size", [(90, 40, 290), (40, 90, 290)])
def test_both_other_sides_are_tried(size):
    (found,) = _big(*size, bed_x_mm=300, bed_y_mm=100, bed_z_mm=50)
    assert found.kind == "lay_down"


def test_a_tall_part_fits_lying_down():
    (found,) = _big(20, 20, 260)
    assert not found.is_note and "another side it fits, if need be turned" in _text(found) and "260" in _text(found)


def test_a_part_that_fits_in_no_way_says_the_sizes_and_shows_the_printer():
    (found,) = _big(300, 250, 40)
    text = _text(found)
    assert "does not fit" in text and "300 mm x 250 mm x 40 mm" in text and "220 mm x 220 mm x 250 mm" in text
    box = np.vstack(found.lines)
    assert np.ptp(box, axis=0) == pytest.approx([220, 220, 250]) and box[:, 2].min() == pytest.approx(0)
    assert box.mean(axis=0)[:2] == pytest.approx([150, 125], abs=0.1)  # around the part


# ---- Thin walls ----------------------------------------------------------------------------------------


def _rib(thick) -> Part:
    p = _box(80, 20, 3)
    p.block(3, 20, rects=[(0, 10, 80, thick)])
    return p


def _tube(outer, inner) -> Part:
    p = Part()
    p.block(0, 20, circles=[(0, 0, outer)])
    return _cut(p, 20, 20, circles=[(0, 0, inner)])


def _wedge(degrees) -> Part:
    p = Part()
    p.block(0, 20, outline=[(0, 0), (20, -20 * math.tan(math.radians(degrees / 2))), (20, 20 * math.tan(math.radians(degrees / 2)))])
    return p


def _two_holes(between, turn=0.0) -> Part:
    a, half = math.radians(turn), 0.5 * (3 + between)
    x, y = half * math.cos(a), half * math.sin(a)
    return _cut(_box(), 10, 10, circles=[(15 + x, 10 + y, 1.5), (15 - x, 10 - y, 1.5)])


@pytest.mark.parametrize("part, thick", [
    (lambda: _rib(0.6), 0.6),
    (lambda: _rib(0.7), 0.7),
    (lambda: _tube(10, 9.5), 0.5),
    (lambda: _cut(_box(200, 200, 10), 10, 9.5, rects=[(90, 90, 20, 20)]), 0.5),
    (lambda: _two_holes(0.5), 0.5),
    (lambda: _cut(_box(), 10, 10, circles=[(1.9, 10, 1.5)]), 0.4),
    (lambda: _side_view([(0, 0), (30, 0), (30, 3), (15.9, 3), (15.35, 13), (14.65, 13), (14.1, 3), (0, 3)]), 0.7),
], ids=["rib 0.6", "rib 0.7", "tube", "pocket floor", "between holes", "hole to outside", "tapered rib"])
def test_a_thin_wall_is_one_row(part, thick):
    mesh = _mesh(part())
    (found,) = thin_walls(mesh, LIMITS)
    assert found.size_mm == pytest.approx(thick, abs=0.1) and "thick" in _text(found)
    low, high = mesh.vertices.min(axis=0) - 1e-6, mesh.vertices.max(axis=0) + 1e-6
    assert len(found.points) and np.all((found.points >= low) & (found.points <= high))


@pytest.mark.parametrize("part", [
    lambda: _box(),
    lambda: _rib(0.8),
    lambda: _tube(40, 39.2),
    lambda: _wedge(30),
    lambda: _bottom(FilletFeature, 3),
    lambda: _bottom(ChamferFeature, 3),
    lambda: _hole_from_below(HoleType.COUNTERSINK, 3.4, csk_diameter=6.92),
    lambda: _two_holes(0.9),
    lambda: BRepPrimAPI_MakeSphere(10.0).Shape(),
    lambda: BRepPrimAPI_MakeCone(5.0, 0.0, 20.0).Shape(),
], ids=["box", "rib 0.8", "round wall 0.8", "wedge 30", "fillet", "chamfer", "countersink", "holes 0.9 apart", "ball", "cone tip"])
def test_good_walls_have_no_row(part):
    assert thin_walls(_mesh(part()), LIMITS) == []


def test_a_very_sharp_edge_is_too_thin_and_listed():
    assert len(thin_walls(_mesh(_wedge(10)), LIMITS)) == 1


def test_only_the_thin_place_is_marked():
    """Marking whole triangles coloured a 200 x 200 mm plate for a pocket of 20 x 20 mm."""
    (found,) = thin_walls(_mesh(_cut(_box(200, 200, 10), 10, 9.5, rects=[(90, 90, 20, 20)])), LIMITS)
    assert found.points[:, :2].min() >= 90 - 1e-6 and found.points[:, :2].max() <= 110 + 1e-6
    assert np.ptp(found.points[:, 0]) > 15 and np.ptp(found.points[:, 1]) > 15  # all of the floor


def test_two_thin_places_are_two_rows():
    p = _cut(_box(60, 20, 10), 10, 9.5, rects=[(5, 5, 10, 10)])
    p = _cut(p, 10, 9.7, rects=[(40, 5, 10, 10)])
    found = thin_walls(_mesh(p), LIMITS)
    assert sorted(round(f.size_mm, 2) for f in found) == [0.3, 0.5]


@pytest.mark.parametrize("turn", [0, 7, 23, 41, 58, 73, 89])
def test_holes_close_together_are_found_whichever_way_they_lie(turn):
    assert len(thin_walls(_mesh(_two_holes(0.6, turn)), LIMITS)) == 1
    assert thin_walls(_mesh(_two_holes(0.9, turn)), LIMITS) == []


def test_a_wedge_of_20_degrees_is_no_wall():
    assert thin_walls(_mesh(_wedge(20)), LIMITS) == []


def test_a_wall_that_runs_out_to_nothing_is_not_0_mm_thick():
    (found,) = thin_walls(_mesh(_wedge(10)), LIMITS)
    assert " 0 mm" not in _text(found) and "less than 0.1 mm" in _text(found)


def test_a_thin_wall_in_a_very_fine_mesh_is_found():
    """Above 60,000 triangles only some of them are looked at."""
    ball = _round_mesh(260)
    assert len(ball.triangles) > 120_000
    wall = _mesh(_solid(100, 0, 0, 0.6, 30, 30))
    both = PrintMesh(np.vstack([ball.vertices, wall.vertices]), np.vstack([ball.triangles, wall.triangles + len(ball.vertices)]))
    # the wall as fine as the ball: four times as many triangles each round
    for _ in range(6):
        c = both.vertices[both.triangles]
        flat = c[:, :, 0].min(axis=1) > 90
        a, b, d = c[flat].transpose(1, 0, 2)
        ab, bd, da = (a + b) / 2, (b + d) / 2, (d + a) / 2
        new = np.concatenate([np.stack(t, axis=1) for t in ((a, ab, da), (ab, b, bd), (da, bd, d), (ab, bd, da))])
        n = len(both.vertices)
        both = PrintMesh(
            np.vstack([both.vertices, new.reshape(-1, 3)]),
            np.vstack([both.triangles[~flat], np.arange(3 * len(new)).reshape(-1, 3) + n]).astype(np.int32),
        )
    (found,) = thin_walls(both, LIMITS)
    assert found.size_mm == pytest.approx(0.6, abs=0.01) and np.ptp(found.points[:, 1]) > 25


def test_the_wall_limit_can_be_changed():
    assert thin_walls(_mesh(_rib(0.6)), Limits(wall_mm=0.4)) == []
    assert thin_walls(_mesh(_rib(1.5)), Limits(wall_mm=2.0))


# ---- Holes that close up -------------------------------------------------------------------------------


def _small(part, **limits):
    assert part.ok(), [st.message for st in part.built.feature_statuses]
    return small_holes(part.built.shape, tessellate_shape(part.built.shape)[0], Limits(**limits))


def _drilled(dia, at=((15, 10),), h=10, **kw) -> Part:
    p = _box(30, 20, h)
    p.add(HoleFeature, p.sketch(h, points=at), mm(dia), **{"extent": THROUGH, **kw})
    return p


def _outline_cut(draw) -> Part:
    """A pocket through the box, its outline drawn with lines and arcs."""
    p = _box()
    s = Sketch(id="o", name="o")
    draw(s)
    p.doc.add_feature(SketchFeature(id="o", name="o", plane=SketchPlane.XY(10), sketch=s))
    p.add(ExtrudeFeature, "o", mm(10), direction=ExtrudeDirection.REVERSE, operation=OperationType.CUT)
    return p


def _two_arcs(s: Sketch) -> None:
    c, a, b = s.add_point(10, 10), s.add_point(9.5, 10), s.add_point(10.5, 10)
    s.add_arc(c, a, b)
    s.add_arc(c, b, a)


def _slot(s: Sketch) -> None:
    a, b, c, d = (s.add_point(*q) for q in ((8, 9.5), (14, 9.5), (14, 10.5), (8, 10.5)))
    right, left = s.add_point(14, 10), s.add_point(8, 10)
    s.add_line(a, b)
    s.add_arc(right, b, c)
    s.add_line(c, d)
    s.add_arc(left, d, a)


def _bore() -> Part:
    p = Part()
    p.block(0, 10, rects=[(0, 0, 30, 20)], circles=[(10, 10, 0.5)])
    return p


@pytest.mark.parametrize("part", [
    lambda: _drilled(1),
    lambda: _drilled(1, extent=ExtrudeExtent.BLIND, depth=mm(5), drill_point=True),
    lambda: _drilled(1, hole_type=HoleType.COUNTERBORE, cbore_diameter=mm(4), cbore_depth=mm(3)),
    _bore,
    lambda: _tube(3, 0.5),
    lambda: _outline_cut(_two_arcs),
    lambda: _cut(_drilled(1), 8, 3, rects=[(10, 9.95, 10, 0.1)]),
], ids=["through", "blind", "counterbore", "circle in the sketch", "tube", "two arcs", "split by a slot"])
def test_a_small_hole_is_one_row(part):
    (found,) = _small(part())
    assert found.size_mm == pytest.approx(1.0) and found.count == 1
    assert "round hole" in _text(found) and "1 mm" in _text(found) and len(found.areas)


@pytest.mark.parametrize("part", [
    lambda: _drilled(1.5),
    lambda: _drilled(5),
    lambda: _outline_cut(_slot),
    lambda: _cut(_box(), 10, 10, circles=[(10, 0, 0.5)]),
], ids=["exactly on the limit", "big", "slot", "half open"])
def test_what_is_no_small_hole(part):
    assert _small(part()) == []


def test_a_pin_and_rounded_pocket_corners_are_no_holes():
    pin = _box()
    pin.block(10, 5, circles=[(10, 10, 0.5)])
    assert _small(pin) == []
    pocket = _cut(_box(), 10, 5, rects=[(5, 5, 10, 10)])
    corners = [pocket.edge(q) for q in ((5, 5, 7.5), (15, 5, 7.5), (15, 15, 7.5), (5, 15, 7.5))]
    pocket.add(FilletFeature, mm(0.5), edge_selector=PICKED, edge_refs=corners)
    assert _small(pocket) == []


def test_equal_holes_share_a_row():
    p = _drilled(1.2, at=((5, 5), (10, 5), (15, 5), (20, 5)))
    p.add(HoleFeature, p.sketch(10, points=[(10, 15)]), mm(1), extent=THROUGH)
    found = _small(p)
    assert [(round(f.size_mm, 3), f.count) for f in found] == [(1.0, 1), (1.2, 4)]
    assert "4 round holes" in _text(found[1])


def _part_of_a_circle(degrees):
    """A hole whose round wall is there for ``degrees``; the rest is open to a wide pocket."""
    half = math.radians(degrees) / 2
    x = 10 + 0.5 * math.cos(math.pi - half)  # the pocket starts here
    return _cut(_cut(_box(), 10, 10, circles=[(10, 10, 0.5)]), 10, 10, rects=[(x, 5, 5, 10)])


def test_a_hole_is_round_most_of_the_way():
    assert _small(_part_of_a_circle(300))
    assert _small(_part_of_a_circle(240)) == []


def test_a_hole_cut_half_from_above_and_half_from_below_is_one():
    p = _box()
    for z, way, turn in ((10, ExtrudeDirection.REVERSE, 0.0), (0, ExtrudeDirection.NORMAL, math.pi)):
        s = Sketch(id=f"half{z}", name="half")
        c = s.add_point(10, 10)
        a, b = (s.add_point(10 + 0.5 * math.cos(turn + t), 10 + 0.5 * math.sin(turn + t)) for t in (0.0, math.pi))
        s.add_arc(c, a, b)
        s.add_line(b, a)
        p.doc.add_feature(SketchFeature(id=s.id, name=s.id, plane=SketchPlane.XY(z), sketch=s))
        p.add(ExtrudeFeature, s.id, mm(10), direction=way, operation=OperationType.CUT)
    (found,) = _small(p)
    assert found.count == 1


def test_two_halves_whose_axes_point_opposite_ways_are_one_hole():
    up = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(10, 10, -1), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)), 0.5, 20.0, math.pi).Shape()
    down = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(10, 10, 19), gp_Dir(0, 0, -1), gp_Dir(1, 0, 0)), 0.5, 20.0, math.pi).Shape()
    shape = BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(_solid(0, 0, 0, 30, 20, 10), up).Shape(), down).Shape()
    (found,) = small_holes(shape, tessellate_shape(shape)[0], LIMITS)
    assert found.count == 1


def test_holes_that_read_the_same_share_a_row():
    p = _drilled(1.21, at=((5, 5),))
    p.add(HoleFeature, p.sketch(10, points=[(10, 15)]), mm(1.24), extent=THROUGH)
    (found,) = _small(p)
    assert found.count == 2


def test_two_holes_on_one_axis_in_two_walls_count_as_two():
    p = _side_view([(0, 0), (20, 0), (20, 20), (16, 20), (16, 4), (4, 4), (4, 20), (0, 20)])
    s = Sketch(id="h", name="h")
    s.add_circle(s.add_point(-10, 12), 0.5)
    p.doc.add_feature(SketchFeature(id="h", name="h", plane=SketchPlane.YZ(), sketch=s))
    p.doc.add_feature(ExtrudeFeature("c", "c", "h", mm(100), operation=OperationType.CUT, direction=ExtrudeDirection.SYMMETRIC))
    p.ok()
    if p.built.metrics.volume_mm3 > 4159.9:  # the front view may lie on the other side of the plane
        s.points[next(iter(s.points))].x = 10
    (found,) = _small(p)
    assert found.count == 2


def test_no_size_of_the_hole_wizard_is_called_too_small():
    for preset in all_presets():
        assert _small(_drilled(preset.diameter_mm)) == [], preset


def test_the_hole_limit_can_be_changed():
    assert _small(_drilled(2.5), hole_mm=3.0) and _small(_drilled(1), hole_mm=0.8) == []


def _round_mesh(n) -> PrintMesh:
    """A ball of about 2 n * n triangles."""
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    ball = np.stack([40 * np.sin(np.pi * u) * np.cos(2 * np.pi * v), 40 * np.sin(np.pi * u) * np.sin(2 * np.pi * v), 40 * np.cos(np.pi * u)], axis=2)
    i = np.arange((n - 1) * n).reshape(n - 1, n)[:, :-1].ravel()
    return PrintMesh(ball.reshape(-1, 3), np.vstack([np.stack([i, i + n, i + n + 1], 1), np.stack([i, i + n + 1, i + 1], 1)]).astype(np.int32))


def test_the_checks_are_fast_on_a_big_mesh():
    mesh = _round_mesh(330)
    assert len(mesh.triangles) > 200_000
    start = time.perf_counter()
    steep_overhangs(mesh, LIMITS)
    too_big(mesh, LIMITS)
    thin_walls(mesh, LIMITS)
    assert time.perf_counter() - start < 3.0


@pytest.mark.parametrize("dia", [0.3, 0.5, 0.7])
def test_a_thin_round_pin_is_thin(dia):
    """All its triangles are narrow, which is no reason to leave them out."""
    pin = BRepAlgoAPI_Fuse(_solid(-5, -5, 0, 10, 10, 3), _rod(0, 0, 2, dia / 2, 12, (0, 0, 1))).Shape()
    display, mesh = tessellate_shape(pin)
    for found in (thin_walls(mesh, LIMITS), thin_walls(mesh, LIMITS, pin, display)):
        assert [round(p.size_mm, 1) for p in found] == [dia]
