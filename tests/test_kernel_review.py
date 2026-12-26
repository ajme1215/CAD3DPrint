"""Found in the review of everything since ``main``: wrong or crashing shapes from the kernel, and problems it kept quiet about."""

from __future__ import annotations

import math
import time

import pytest

from cad_core.modeling.document import PartDocument
from cad_core.modeling.edge_refs import edge_ref_from_pick
from cad_core.modeling.face_picks import face_pick
from cad_core.modeling.features import (
    ChamferFeature,
    EdgeSelector,
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    FilletFeature,
    HoleFeature,
    HoleType,
    OperationType,
    SketchFeature,
)
from cad_core.modeling.measure import measure
from cad_core.modeling.operations import get_indexed_edges, get_indexed_faces, inspect_edge, inspect_face
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.tool_features import LinearPatternFeature, ShellFeature
from cad_core.sketch.solver import Sketch
from cad_core.tessellation import tessellate_shape
from cad_core.units import Angle, Length
from print_export.validator import validate_mesh
from tests.test_lost_work_review import _survives

mm = Length.from_mm
XY = SketchPlane.XY
PICKED = EdgeSelector.PICKED


class Part:
    """A part typed in a few words."""

    def __init__(self) -> None:
        self.doc = PartDocument(name="Part")

    def sketch(self, z: float, *, rects=(), circles=(), points=(), outline=()) -> str:
        sid = f"s{len(self.doc.features)}"
        s = Sketch(id=sid, name=sid)
        for r in rects:
            s.add_rectangle(*r)
        for x, y, r in circles:
            s.add_circle(s.add_point(x, y), r)
        for x, y in points:
            s.add_point(x, y)
        ids = [s.add_point(*p) for p in outline]
        for a, b in zip(ids, ids[1:] + ids[:1]):
            s.add_line(a, b)
        self.doc.add_feature(SketchFeature(id=sid, name=sid, plane=XY(z), sketch=s))
        return sid

    def add(self, cls, *args, **kw):
        n = len(self.doc.features)
        feature = cls(f"f{n}", f"{cls.__name__} {n}", *args, **kw)
        self.doc.add_feature(feature)
        return feature

    def block(self, z, h, **shapes):
        return self.add(ExtrudeFeature, self.sketch(z, **shapes), mm(h))

    def build(self):
        self.built = self.doc.rebuild()
        return self.built

    @property
    def said(self) -> str:
        return self.build().feature_statuses[-1].warning

    def ok(self) -> bool:
        return all(s.success for s in self.build().feature_statuses)

    def edge(self, middle):
        shape = self.build().shape
        for i in range(len(get_indexed_edges(shape))):
            e = inspect_edge(shape, i)
            if e.curve_type == "Line" and math.dist([(a + b) / 2 for a, b in zip(e.start_mm, e.end_mm)], middle) < 1e-4:
                return edge_ref_from_pick(shape, i, self.built.face_refs)
        raise AssertionError(f"no edge at {middle}")

    def face_index(self, middle) -> int:
        shape = self.build().shape
        return min(range(len(get_indexed_faces(shape))), key=lambda i: math.dist(inspect_face(shape, i).centroid_mm, middle))


def _holes(part: Part, z: float, at, dia=5.0, extent=ExtrudeExtent.THROUGH_ALL, **kw) -> HoleFeature:
    return part.add(HoleFeature, part.sketch(z, points=at), mm(dia), extent=extent, **kw)


# ---- Fillets -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("height, deep", [(8, 4), (10, 3)])
def test_a_fillet_as_big_as_the_material_under_a_notch_does_not_end_the_program(height, deep):
    r = height - deep
    out = _survives(
        "from tests.test_kernel_review import *\n"
        f"p = Part(); p.block(0, {height}, rects=[(0, 0, 30, 25)])\n"
        f"p.add(ExtrudeFeature, p.sketch({height}, rects=[(11, 19, 8, 20)]), mm({deep}), operation=OperationType.CUT, direction=ExtrudeDirection.REVERSE)\n"
        "ref = p.edge((15, 25, 0))\n"
        f"p.add(FilletFeature, mm({r}), edge_selector=PICKED, edge_refs=[ref])\n"
        "ok = p.ok(); m = validate_mesh(tessellate_shape(p.built.shape)[1])\n"
        "print(ok, m.is_print_ready, round(p.built.metrics.volume_mm3, 1))\n"
    )
    # the notch is 6 mm deep from the side, so the fillet runs into it over 8 of the 30 mm: only the volume is checked
    whole = 30 * 25 * height - 8 * 6 * deep - (1 - math.pi / 4) * r * r * 30
    assert out.split()[:2] == ["True", "True"] and float(out.split()[2]) == pytest.approx(whole, abs=1.0)


def test_a_full_round_edge_works():
    p = Part()
    p.block(0, 10, rects=[(0, 0, 30, 20)])
    p.add(FilletFeature, mm(5), edge_selector=PICKED, edge_refs=[p.edge((15, 0, 0)), p.edge((15, 0, 10))])
    assert p.ok() and p.built.metrics.volume_mm3 == pytest.approx(6000 - (1 - math.pi / 4) * 50 * 30, abs=0.01)
    assert validate_mesh(tessellate_shape(p.built.shape)[1]).is_print_ready


# ---- Shell ---------------------------------------------------------------------------------------------


def _open_below(p: Part, wall: float) -> None:
    index = p.face_index((25, 20, 0))
    p.add(ShellFeature, mm(wall), picks=[face_pick(p.built.shape, index, p.built.face_refs)])


def test_a_shell_never_gives_walls_that_are_not_where_the_solid_says():
    """The solid called itself fine and the mesh, which gets printed, was more than 2 % bigger."""
    p = Part()
    p.block(0, 20, rects=[(0, 0, 30, 25)])
    p.add(FilletFeature, mm(1), edge_selector=EdgeSelector.VERTICAL_EDGES)
    p.block(20, 5, rects=[(4, 4, 5, 6)])
    p.block(20, 6, circles=[(12, 10, 3)])
    _open_below(p, 1.5)
    if p.ok():  # it may also be refused
        mesh = validate_mesh(tessellate_shape(p.built.shape)[1])
        assert mesh.signed_volume_mm3 == pytest.approx(p.built.metrics.volume_mm3, rel=0.002)
    else:
        assert "Could not hollow the part" in p.built.feature_statuses[-1].message


def test_a_shell_over_a_block_that_runs_into_a_pin_works():
    p = Part()
    p.block(0, 20, rects=[(0, 0, 50, 30)])
    p.block(20, 8, rects=[(4, 4, 5, 6)])
    p.block(20, 3, circles=[(10, 8, 2)])
    _open_below(p, 1.5)
    assert p.ok(), p.built.feature_statuses[-1].message


def test_a_wall_far_too_thick_is_refused_at_once():
    """100 mm typed for a small part kept the window frozen for a minute and a half."""
    p = Part()
    p.block(0, 15, rects=[(0, 0, 50, 40)])
    _holes(p, 15, [(10, 10), (40, 30)])
    _open_below(p, 100.0)
    start = time.perf_counter()
    assert not p.ok() and "leave no room inside" in p.built.feature_statuses[-1].message
    assert time.perf_counter() - start < 5.0


def test_the_kernel_is_stopped_when_it_takes_too_long(monkeypatch):
    from cad_core.modeling import kernel_helper, shell_ops

    monkeypatch.setattr(kernel_helper, "LIMIT_S", 0.0)
    monkeypatch.setattr(shell_ops, "_remembered", type(shell_ops._remembered)())
    p = _plate(10)
    _open_below(p, 1.0)
    assert not p.ok() and "Could not hollow" in p.built.feature_statuses[-1].message
    monkeypatch.undo()
    shell_ops._remembered.clear()
    assert p.ok()


def test_many_copies_that_overlap_do_not_freeze_the_window():
    """One rebuild with these took the kernel half a minute."""
    p = _plate(10, 60)
    hole = _holes(p, 10, [(10, 6), (10, 14)], 4)
    p.add(LinearPatternFeature, mm(0.5), 40, sources=[hole.id])
    start = time.perf_counter()
    assert p.ok()
    assert time.perf_counter() - start < 6.0
    ends_and_middle = math.pi * 4 + 4 * 39 * 0.5  # each row is a slot, but for small teeth
    assert 12000 - p.built.metrics.volume_mm3 == pytest.approx(2 * 10 * ends_and_middle, rel=0.01)


def test_an_edge_where_two_blocks_only_touch_cannot_be_rounded():
    """The kernel crashed on it. It belongs to four faces."""
    p = Part()
    p.block(0, 10, rects=[(0, 0, 80, 50)])
    p.block(0, 10, rects=[(80, 50, 40, 40)])
    with pytest.raises(ValueError):
        p.edge((80, 50, 5))


# ---- Edges stay where they were picked -----------------------------------------------------------------


def _slotted() -> tuple[Part, Sketch]:
    p = Part()
    p.block(0, 10, rects=[(0, 0, 40, 20)])
    slot = p.add(
        ExtrudeFeature, p.sketch(10, outline=[(10, -1), (20, -1), (20, 21), (10, 21)]), mm(4),
        operation=OperationType.CUT, direction=ExtrudeDirection.REVERSE,
    )
    p.add(ChamferFeature, mm(1), edge_selector=PICKED, edge_refs=[p.edge((5, 0, 10))])
    assert p.ok() and p.built.metrics.volume_mm3 == pytest.approx(8000 - 800 - 5)
    return p, p.doc.get_feature(slot.sketch_id).sketch


def test_a_chamfer_does_not_jump_to_the_other_side_of_a_wider_slot():
    p, slot = _slotted()
    for point in slot.points.values():
        point.x = -1.0 if point.x == 10 else point.x
    assert not p.ok() or "edge" in p.said  # its piece of the edge is gone
    assert p.built.metrics.volume_mm3 == pytest.approx(8000 - 20 * 80)


def test_a_chamfer_beside_a_slot_follows_when_the_slot_moves():
    p, slot = _slotted()
    for point in slot.points.values():
        point.x += 15
    assert p.ok() and p.built.metrics.volume_mm3 == pytest.approx(8000 - 800 - 0.5 * 25)


# ---- Holes that do not come out as meant ---------------------------------------------------------------


def _plate(h: float, w: float = 40) -> Part:
    p = Part()
    p.block(0, h, rects=[(0, 0, w, 20)])
    return p


def test_a_drill_point_that_comes_out_below_is_said():
    p = _plate(10)
    hole = _holes(p, 10, [(20, 10)], 8, ExtrudeExtent.BLIND, depth=mm(9), drill_point=True)
    assert "goes all the way through" in p.said and "7.597" in p.said  # 10 less the 2.403 mm point
    hole.depth = mm(7.5)
    assert p.said == ""


@pytest.mark.parametrize("kind, sizes", [
    (HoleType.COUNTERBORE, {"cbore_diameter": 6.5, "cbore_depth": 3.3}),
    (HoleType.COUNTERSINK, {"csk_diameter": 11.0}),
])
def test_a_screw_head_that_would_fall_through_is_said(kind, sizes):
    p = _plate(3)
    _holes(p, 3, [(20, 10)], 3.4, hole_type=kind, **{k: mm(v) for k, v in sizes.items()})
    assert "nothing is left for the screw head to rest on" in p.said
    p.doc.get_feature("f1").distance = mm(8)
    p.doc.get_feature("s2").plane = XY(8)
    assert p.said == ""


def test_a_through_hole_that_starts_inside_the_part_is_said():
    p = Part()
    p.add(ExtrudeFeature, p.sketch(0, rects=[(0, 0, 40, 20)]), mm(10), direction=ExtrudeDirection.SYMMETRIC)
    _holes(p, 0, [(20, 10)])
    assert "not open at the start" in p.said


def test_copies_of_a_hole_that_do_not_fit_are_said():
    p = _plate(10)
    hole = _holes(p, 10, [(10, 10)])
    row = p.add(LinearPatternFeature, mm(14.5), 3, sources=[hole.id])
    assert "1 of 2 copied holes touches or crosses an edge" in p.said
    row.spacing = mm(12)
    assert p.said == ""


def test_a_copy_of_a_hole_under_a_higher_block_is_said():
    p = _plate(10, 60)
    p.block(10, 15, rects=[(40, 0, 20, 20)])
    hole = _holes(p, 10, [(10, 10)])
    p.add(LinearPatternFeature, mm(40), 2, sources=[hole.id])
    assert "1 of 1 copied holes is not open at the start" in p.said


def test_a_pattern_of_a_pattern_is_checked_too():
    p = _plate(10, 60)
    hole = _holes(p, 10, [(10, 5)], 4)
    row = p.add(LinearPatternFeature, mm(10), 2, sources=[hole.id])
    second = p.add(LinearPatternFeature, mm(9), 2, axis="Y", sources=[row.id])
    assert p.said == ""
    second.spacing = mm(14)
    assert "2 of 2 copied holes touch or cross an edge" in p.said


def test_holes_that_touch_each_other_are_said():
    p = _plate(10)
    _holes(p, 10, [(10, 10), (15, 10), (30, 10)])
    assert "Hole 1 and Hole 2 touch" in p.said and "Hole 3" not in p.said


# ---- Measure -------------------------------------------------------------------------------------------


def test_the_angle_of_a_bend_is_shown_from_both_sides():
    a = math.radians(120)
    c, s = 40 * math.cos(a), 40 * math.sin(a)
    p = Part()
    p.block(0, 10, outline=[(0, 0), (40, 0), (40, -5), (-10, -5), (c - 10, s)])
    shape = p.build().shape
    inner = get_indexed_faces(shape)[p.face_index((20, 0, 5))]
    outer = get_indexed_faces(shape)[p.face_index((c / 2 - 10, (s - 5) / 2, 5))]
    rows = {r.label: r.value for r in measure([inner, outer]).rows}
    lean = math.degrees(math.atan2(s + 5, c))
    assert sorted((rows["Angle"], rows["Angle on the other side"])) == pytest.approx(sorted((lean, 180 - lean)))
