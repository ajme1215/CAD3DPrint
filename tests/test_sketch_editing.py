"""Unit tests for the GUI-free draw-on-canvas, snapping, conversion-grouping and undo/redo helpers."""

import math

import pytest

from cad_core import Unit
from cad_core.units import Length
from sketch_ingest import (
    DimensionBinding,
    DimensionCallout,
    IngestResult,
    VectorArc,
    VectorCircle,
    VectorLine,
    VectorSpline,
    ingest_to_part_document,
)
from sketch_ingest import editing
from sketch_ingest.editing import (
    UNDO_LIMIT,
    DimensionRow,
    EditHistory,
    PxMmMapper,
    add_drawn_shape,
    build_drawn_primitives,
    capture_snapshot,
    collect_snap_endpoints_px,
    constrain_hv,
    convert_selection_grouped,
    delete_primitives,
    draw_points_required,
    plan_conversion_groups,
    preview_polylines_px,
    restore_snapshot,
    snap_draw_point,
    step_allows_hv,
    step_snaps_to_endpoints,
)

S = 0.25  # mm per px
H = 800  # image height px


def _blank_result() -> IngestResult:
    return IngestResult(mm_per_px=S, image_width_px=1000, image_height_px=H)


def _ids():
    used: set[str] = set()
    return lambda prefix: editing._next_primitive_id(prefix, used)


def _arc_contains_angle(arc: VectorArc, pt: tuple[float, float]) -> bool:
    cx, cy = arc.center_mm
    a0 = math.atan2(arc.start_mm[1] - cy, arc.start_mm[0] - cx)
    a1 = math.atan2(arc.end_mm[1] - cy, arc.end_mm[0] - cx)
    am = math.atan2(pt[1] - cy, pt[0] - cx)
    if arc.ccw:
        return (am - a0) % (2 * math.pi) < (a1 - a0) % (2 * math.pi)
    return (a0 - am) % (2 * math.pi) < (a0 - a1) % (2 * math.pi)


def test_px_mm_mapper_matches_vectorizer_convention_and_round_trips():
    m = PxMmMapper(mm_per_px=S, image_height_px=H)
    assert m.to_mm((100.0, 200.0)) == pytest.approx((100.0 * S, (H - 200.0) * S))
    assert m.to_px(m.to_mm((123.4, 567.8))) == pytest.approx((123.4, 567.8))
    assert m.length_to_mm(40.0) == pytest.approx(10.0)
    res = _blank_result()
    assert PxMmMapper.from_result(res) == m


def test_draw_tool_step_metadata():
    assert [draw_points_required(k) for k in ("line", "rectangle", "circle", "arc", "slot")] == [2, 2, 2, 3, 3]
    assert step_allows_hv("line", 1) and step_allows_hv("arc", 1) and step_allows_hv("slot", 1)
    assert not step_allows_hv("line", 0) and not step_allows_hv("rectangle", 1) and not step_allows_hv("arc", 2)
    assert step_snaps_to_endpoints("line", 0) and step_snaps_to_endpoints("arc", 1)
    assert not step_snaps_to_endpoints("circle", 1)  # rim point: only the radius matters
    assert not step_snaps_to_endpoints("slot", 2)  # width point


def test_build_line_rectangle_circle_in_mm_y_up():
    m = PxMmMapper(S, H)
    (ln,) = build_drawn_primitives("line", [(100, 700), (500, 700)], m, _ids())
    assert isinstance(ln, VectorLine)
    assert ln.start_mm == pytest.approx((25.0, 25.0)) and ln.end_mm == pytest.approx((125.0, 25.0))

    rect = build_drawn_primitives("rectangle", [(500, 300), (100, 700)], m, _ids())
    assert len(rect) == 4 and all(isinstance(p, VectorLine) for p in rect)
    for i, edge in enumerate(rect):  # closed chain of axis-aligned edges
        assert edge.end_mm == rect[(i + 1) % 4].start_mm
        assert edge.start_mm[0] == edge.end_mm[0] or edge.start_mm[1] == edge.end_mm[1]
    xs = {p.start_mm[0] for p in rect}
    ys = {p.start_mm[1] for p in rect}
    assert xs == {25.0, 125.0} and ys == {25.0, 125.0}

    (circ,) = build_drawn_primitives("circle", [(300, 500), (340, 530)], m, _ids())
    assert isinstance(circ, VectorCircle)
    assert circ.center_mm == pytest.approx((75.0, 75.0)) and circ.radius_mm == pytest.approx(50.0 * S)


def test_build_three_point_arc_passes_through_points_with_correct_direction():
    m = PxMmMapper(S, H)
    # Upper half circle in image px (y down): start left, end right, through the top
    (arc,) = build_drawn_primitives("arc", [(200, 400), (400, 400), (300, 300)], m, _ids())
    assert isinstance(arc, VectorArc)
    assert arc.center_mm == pytest.approx((75.0, 100.0))
    through_mm = m.to_mm((300, 300))
    assert _arc_contains_angle(arc, through_mm)
    assert not _arc_contains_angle(arc, m.to_mm((300, 500)))  # the bottom is not on the arc
    assert arc.ccw is False  # left -> top -> right is clockwise in Y-up millimeters
    # Same chord, bulging downward instead: direction flips
    (arc2,) = build_drawn_primitives("arc", [(200, 400), (400, 400), (300, 500)], m, _ids())
    assert arc2.ccw is True and _arc_contains_angle(arc2, m.to_mm((300, 500)))


def test_build_slot_is_closed_obround_of_requested_width():
    m = PxMmMapper(S, H)
    prims = build_drawn_primitives("slot", [(200, 400), (600, 400), (420, 360)], m, _ids())
    kinds = [type(p).__name__ for p in prims]
    assert kinds == ["VectorLine", "VectorArc", "VectorLine", "VectorArc"]
    l1, a1, l2, a2 = prims
    # Closed chain line -> cap -> line -> cap
    assert l1.end_mm == pytest.approx(a1.start_mm) and a1.end_mm == pytest.approx(l2.start_mm)
    assert l2.end_mm == pytest.approx(a2.start_mm) and a2.end_mm == pytest.approx(l1.start_mm)
    width_mm = abs(l1.start_mm[1] - l2.end_mm[1])
    assert width_mm == pytest.approx(2 * 40 * S)
    assert a1.center_mm == pytest.approx(m.to_mm((600, 400))) and a2.center_mm == pytest.approx(m.to_mm((200, 400)))
    # Caps bulge outward, away from the slot body
    assert _arc_contains_angle(a1, m.to_mm((640, 400))) and _arc_contains_angle(a2, m.to_mm((160, 400)))


@pytest.mark.parametrize(
    "kind, pts",
    [
        ("line", [(10, 10), (11, 10)]),
        ("rectangle", [(10, 10), (300, 11)]),
        ("circle", [(10, 10), (10, 11)]),
        ("arc", [(10, 10), (200, 10), (100, 10.5)]),  # collinear
        ("arc", [(10, 10), (10, 10), (100, 50)]),
        ("slot", [(10, 10), (10, 10), (50, 50)]),
        ("slot", [(10, 10), (200, 10), (100, 10.5)]),  # zero width
        ("line", [(10, 10)]),  # too few clicks
        ("hexagon", [(0, 0), (1, 1)]),
    ],
)
def test_degenerate_draws_are_rejected(kind, pts):
    with pytest.raises(ValueError):
        build_drawn_primitives(kind, pts, PxMmMapper(S, H), _ids())


def test_add_drawn_shape_assigns_unique_ids_and_is_deterministic():
    res = _blank_result()
    res.lines.append(VectorLine("line_1", (0.0, 0.0), (1.0, 0.0)))
    ids = add_drawn_shape(res, "rectangle", [(100, 700), (500, 300)])
    assert ids == ["line_2", "line_3", "line_4", "line_5"]
    assert add_drawn_shape(res, "circle", [(300, 500), (320, 500)]) == ["circle_1"]
    assert add_drawn_shape(res, "slot", [(150, 600), (250, 600), (200, 580)]) == ["line_6", "arc_1", "line_7", "arc_2"]
    assert len(res.lines) == 7 and len(res.circles) == 1 and len(res.arcs) == 2

    twin = _blank_result()
    twin.lines.append(VectorLine("line_1", (0.0, 0.0), (1.0, 0.0)))
    add_drawn_shape(twin, "rectangle", [(100, 700), (500, 300)])
    add_drawn_shape(twin, "circle", [(300, 500), (320, 500)])
    add_drawn_shape(twin, "slot", [(150, 600), (250, 600), (200, 580)])
    assert twin.lines == res.lines and twin.circles == res.circles and twin.arcs == res.arcs


def test_drawn_shapes_are_dimensionable_and_build_a_scaled_solid():
    res = _blank_result()
    rect_ids = add_drawn_shape(res, "rectangle", [(100, 700), (500, 300)])  # 100 x 100 mm drawn
    (hole_id,) = add_drawn_shape(res, "circle", [(300, 500), (320, 500)])  # d = 10 mm drawn
    slot_ids = add_drawn_shape(res, "slot", [(150, 400), (250, 400), (200, 385)])
    horiz = next(p for p in res.lines if p.id in rect_ids and p.start_mm[1] == p.end_mm[1])
    vert = next(p for p in res.lines if p.id in rect_ids and p.start_mm[0] == p.end_mm[0])
    res.callouts = [
        DimensionCallout("manual_1", "Assigned", 80.0, Unit.MM, (0, 0, 0, 0)),
        DimensionCallout("manual_2", "Assigned", 50.0, Unit.MM, (0, 0, 0, 0)),
        DimensionCallout("manual_3", "Assigned", 6.0, Unit.MM, (0, 0, 0, 0), prefix="diameter"),
    ]
    res.bindings = [
        DimensionBinding("manual_1", horiz.id, "horizontal_distance", name="manual_1"),
        DimensionBinding("manual_2", vert.id, "vertical_distance", name="manual_2"),
        DimensionBinding("manual_3", hole_id, "diameter", name="manual_3"),
    ]
    doc = ingest_to_part_document(res, part_name="Drawn Plate", extrude_depth=Length.from_mm(4.0))
    build = doc.rebuild()
    assert build.success and build.metrics is not None and build.metrics.is_valid
    bmin, bmax = build.metrics.bbox_min_mm, build.metrics.bbox_max_mm
    assert (bmax[0] - bmin[0]) == pytest.approx(80.0, abs=0.1)
    assert (bmax[1] - bmin[1]) == pytest.approx(50.0, abs=0.1)
    plate_volume = 80.0 * 50.0 * 4.0
    assert build.metrics.volume_mm3 < plate_volume - 0.9 * math.pi * 3.0**2 * 4.0  # hole and slot are cut
    assert len(slot_ids) == 4


def test_snap_endpoint_beats_hv_and_hv_applies_outside_tolerance():
    endpoints = [(100.0, 100.0), (300.0, 104.0)]
    # Within tolerance of an endpoint: endpoint wins even with Shift held
    pt, kind = snap_draw_point((296.0, 110.0), endpoints=endpoints, tolerance_px=10.0, anchor=(100.0, 100.0), constrain=True)
    assert pt == (300.0, 104.0) and kind == "endpoint"
    # Outside tolerance: Shift constrains to horizontal / vertical from the anchor
    pt, kind = snap_draw_point((260.0, 130.0), endpoints=endpoints, tolerance_px=10.0, anchor=(100.0, 100.0), constrain=True)
    assert pt == (260.0, 100.0) and kind == "hv"
    pt, kind = snap_draw_point((120.0, 300.0), endpoints=endpoints, tolerance_px=10.0, anchor=(100.0, 100.0), constrain=True)
    assert pt == (100.0, 300.0) and kind == "hv"
    # No Shift, no endpoint: raw point
    assert snap_draw_point((260.0, 130.0), endpoints=endpoints, tolerance_px=10.0) == ((260.0, 130.0), "")
    # Nearest endpoint wins; exact ties resolve to the first endpoint
    pt, _ = snap_draw_point((200.0, 102.0), endpoints=[(195.0, 102.0), (205.0, 102.0)], tolerance_px=10.0)
    assert pt == (195.0, 102.0)
    assert constrain_hv((0.0, 0.0), (5.0, -5.0)) == (5.0, 0.0)


def test_collect_snap_endpoints_uses_lines_arcs_and_open_splines_only():
    res = _blank_result()
    m = PxMmMapper.from_result(res)
    res.lines.append(VectorLine("line_1", m.to_mm((10, 20)), m.to_mm((30, 20))))
    res.arcs.append(VectorArc("arc_1", m.to_mm((50, 50)), m.to_mm((60, 50)), m.to_mm((50, 40)), ccw=True))
    res.circles.append(VectorCircle("circle_1", m.to_mm((80, 80)), 5.0))
    res.splines.append(VectorSpline("spline_1", (m.to_mm((1, 1)), m.to_mm((2, 3)), m.to_mm((5, 1))), closed=True))
    res.splines.append(VectorSpline("spline_2", (m.to_mm((90, 90)), m.to_mm((95, 99)), m.to_mm((99, 90)))))
    pts = collect_snap_endpoints_px(res)
    expected = [(10, 20), (30, 20), (60, 50), (50, 40), (90, 90), (99, 90)]
    assert len(pts) == len(expected)
    for got, want in zip(pts, expected):
        assert got == pytest.approx(want)


def test_preview_polylines_follow_each_tool():
    assert preview_polylines_px("line", [(0, 0)]) == []
    assert preview_polylines_px("line", [(0, 0), (10, 5)]) == [[(0.0, 0.0), (10.0, 5.0)]]
    (rect,) = preview_polylines_px("rectangle", [(0, 0), (10, 5)])
    assert rect[0] == rect[-1] and len(rect) == 5
    (circ,) = preview_polylines_px("circle", [(0, 0), (3, 4)])
    assert all(math.hypot(x, y) == pytest.approx(5.0) for x, y in circ)
    assert preview_polylines_px("arc", [(0, 0), (10, 0)]) == [[(0.0, 0.0), (10.0, 0.0)]]  # chord until 3rd point
    (arc,) = preview_polylines_px("arc", [(0, 0), (10, 0), (5, -5)])
    assert arc[0] == pytest.approx((0, 0)) and arc[-1] == pytest.approx((10, 0))
    assert min(y for _, y in arc) == pytest.approx(-5.0, abs=0.05) and max(y for _, y in arc) <= 1e-9
    (slot,) = preview_polylines_px("slot", [(0, 0), (20, 0), (10, 4)])
    assert slot[0] == pytest.approx(slot[-1])
    assert min(x for x, _ in slot) == pytest.approx(-4.0, abs=0.05) and max(x for x, _ in slot) == pytest.approx(24.0, abs=0.05)


def test_delete_primitives_prunes_bindings():
    res = _blank_result()
    res.lines = [VectorLine("line_1", (0, 0), (1, 0)), VectorLine("line_2", (1, 0), (1, 1))]
    res.circles = [VectorCircle("circle_1", (5, 5), 1.0)]
    res.bindings = [
        DimensionBinding("d1", "line_1", "line_length"),
        DimensionBinding("d2", "circle_1", "diameter"),
    ]
    assert delete_primitives(res, ["circle_1", "missing"]) == ["circle_1"]
    assert [p.id for p in res.lines] == ["line_1", "line_2"] and not res.circles
    assert [b.callout_id for b in res.bindings] == ["d1"]
    assert delete_primitives(res, ["nope"]) == []


def test_plan_conversion_groups_splits_only_disjoint_closed_shapes_for_circle():
    res = _blank_result()
    res.circles = [VectorCircle(f"circle_{i}", (20.0 * i, 0.0), 3.0) for i in range(1, 5)]
    res.splines = [VectorSpline("spline_1", ((100.0, 100.0), (104.0, 100.0), (102.0, 104.0)), closed=True)]
    res.lines = [VectorLine("line_1", (0.0, 50.0), (10.0, 50.0))]
    all_holes = ["circle_1", "circle_2", "circle_3", "circle_4", "spline_1"]
    assert plan_conversion_groups(res, all_holes, "circle") == [[h] for h in all_holes]
    assert plan_conversion_groups(res, all_holes, "slot") == [all_holes]  # other targets merge as before
    assert plan_conversion_groups(res, ["circle_1", "line_1"], "circle") == [["circle_1", "line_1"]]
    assert plan_conversion_groups(res, ["circle_2"], "circle") == [["circle_2"]]
    assert plan_conversion_groups(res, [], "circle") == []
    # Overlapping fragments of one hole are still merged into one fitted circle
    res.circles.append(VectorCircle("circle_9", (21.0, 0.5), 3.0))
    assert plan_conversion_groups(res, ["circle_1", "circle_9"], "circle") == [["circle_1", "circle_9"]]
    assert plan_conversion_groups(res, ["circle_2", "circle_9"], "circle") == [["circle_2"], ["circle_9"]]


def test_convert_selection_grouped_keeps_separate_holes_and_rolls_back_on_failure(monkeypatch):
    res = _blank_result()
    res.lines = [VectorLine("line_1", (0, 0), (100, 0))]
    res.circles = [VectorCircle(f"circle_{i}", (20.0 * i, 10.0), 2.5) for i in range(1, 4)]
    res.bindings = [DimensionBinding("d1", "circle_2", "diameter")]
    new_ids, id_map = convert_selection_grouped(res, ["circle_1", "circle_2", "circle_3"], "circle", diameter_mm=6.0)
    assert len(new_ids) == 3 and len(res.circles) == 3
    assert all(c.radius_mm == pytest.approx(3.0) for c in res.circles)
    assert set(id_map) == {"circle_1", "circle_2", "circle_3"} and set(id_map.values()) == set(new_ids)
    assert res.bindings[0].target_primitive_id == id_map["circle_2"]
    assert res.lines == [VectorLine("line_1", (0, 0), (100, 0))]

    # Failure on a later group restores the original state (all-or-nothing)
    before = capture_snapshot(res)
    real = editing.convert_selected_primitives
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("boom")
        return real(*args, **kwargs)

    monkeypatch.setattr(editing, "convert_selected_primitives", flaky)
    with pytest.raises(ValueError, match="boom"):
        convert_selection_grouped(res, [c.id for c in res.circles], "circle", diameter_mm=8.0)
    assert capture_snapshot(res) == before


def test_snapshots_are_deep_copies_and_restore_rows():
    res = _blank_result()
    res.lines = [VectorLine("line_1", (0, 0), (1, 0))]
    res.callouts = [DimensionCallout("dim_1", "80", 80.0, Unit.MM, (1, 2, 3, 4))]
    rows = [DimensionRow("dim_1", "80", "80.000", "mm", "horizontal_distance", "line_1", True, 0.42)]
    snap = capture_snapshot(res, rows, "Analyze")
    res.lines.append(VectorLine("line_2", (1, 0), (1, 1)))
    res.callouts.clear()
    assert len(snap.lines) == 1 and len(snap.callouts) == 1
    restored_rows = restore_snapshot(res, snap)
    assert [p.id for p in res.lines] == ["line_1"] and res.callouts[0].value == 80.0
    assert restored_rows == rows
    res.lines.clear()  # mutating the restored lists never reaches back into the snapshot
    assert len(snap.lines) == 1
    assert capture_snapshot(res, rows, "x") != snap and capture_snapshot(restore_and_get(res, snap), rows, "y") == snap


def restore_and_get(res: IngestResult, snap) -> IngestResult:
    restore_snapshot(res, snap)
    return res


def test_edit_history_undo_redo_branching_and_labels():
    res = _blank_result()
    hist = EditHistory(capture_snapshot(res, label="Analyze"))
    assert not hist.can_undo and not hist.can_redo
    add_drawn_shape(res, "line", [(0, 0), (100, 0)])
    assert hist.commit(capture_snapshot(res, label="Draw Line"))
    assert not hist.commit(capture_snapshot(res, label="no-op"))  # unchanged state is not a step
    add_drawn_shape(res, "circle", [(50, 50), (60, 50)])
    hist.commit(capture_snapshot(res, label="Draw Circle"))
    assert hist.undo_depth == 2 and hist.undo_label == "Draw Circle"

    restore_snapshot(res, hist.undo())
    assert len(res.lines) == 1 and not res.circles
    assert hist.redo_label == "Draw Circle" and hist.undo_label == "Draw Line"
    restore_snapshot(res, hist.redo())
    assert len(res.circles) == 1
    restore_snapshot(res, hist.undo())
    restore_snapshot(res, hist.undo())
    assert not res.lines and not res.circles and hist.undo() is None

    # A new edit after undo discards the redo branch
    hist.redo()
    hist.commit(capture_snapshot(_blank_result(), label="Delete"))
    assert not hist.can_redo and hist.redo() is None


def test_edit_history_is_capped_at_100_steps_dropping_the_oldest():
    assert UNDO_LIMIT == 100
    res = _blank_result()
    hist = EditHistory(capture_snapshot(res, label="start"))
    for i in range(150):
        res.lines.append(VectorLine(f"line_{i}", (float(i), 0.0), (float(i), 1.0)))
        hist.commit(capture_snapshot(res, label=f"step {i}"))
    assert hist.undo_depth == 100
    state = None
    for _ in range(100):
        state = hist.undo()
    assert state is not None and len(state.lines) == 50  # states 0..49 were dropped
    assert hist.undo() is None and hist.redo_depth == 100
    with pytest.raises(ValueError):
        EditHistory(limit=0)
