"""GUI-free tests for the sketch command registry (hand-test feedback item 11: discoverability)."""

import pytest

from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.commands import (
    CIRCLE,
    CONSTRAINT_COMMANDS,
    GROUPS,
    LINE,
    POINT,
    SKETCH_COMMANDS,
    ConstraintPick,
    describe_constraint,
    describe_ref,
    match_constraint,
    pretty_id,
    rich_tooltip,
    valid_constraints,
    valid_dimensions,
)
from cad_core.sketch.editor import CONSTRAINT_KINDS, ClickInfo, SketchEditSession
from cad_core.sketch.entities import SketchCircle, SketchLine
from cad_core.sketch.tool_state import SKETCH_TOOLS


def _session():
    """Two free slanted lines, two circles, and a rectangle (whose sides carry H / V)."""
    s = SketchEditSession(SketchPlane.XY())
    assert s.add_shape("line", [ClickInfo((0.0, 0.0)), ClickInfo((30.0, 11.0))]).ok
    assert s.add_shape("line", [ClickInfo((0.0, 40.0)), ClickInfo((13.0, 70.0))]).ok
    assert s.add_shape("circle", [ClickInfo((80.0, 10.0)), ClickInfo((88.0, 10.0))]).ok
    assert s.add_shape("circle", [ClickInfo((120.0, 10.0)), ClickInfo((125.0, 10.0))]).ok
    lines = [k for k, e in s.sketch.entities.items() if isinstance(e, SketchLine)]
    circles = [k for k, e in s.sketch.entities.items() if isinstance(e, SketchCircle)]
    return s, lines, circles


def test_registry_covers_every_tool_and_constraint_with_group_shortcut_and_howto():
    for key in SKETCH_TOOLS:
        assert key in SKETCH_COMMANDS, key
    for kind in CONSTRAINT_KINDS:
        assert SKETCH_COMMANDS[kind].group == "Constrain", kind
    assert set(CONSTRAINT_COMMANDS) == set(CONSTRAINT_KINDS)
    for c in SKETCH_COMMANDS.values():
        assert c.group in GROUPS and c.name and c.howto.endswith("."), c
    assert {c.group for c in SKETCH_COMMANDS.values()} == set(GROUPS)
    tip = rich_tooltip("line")
    assert "<b>Line</b>" in tip and "(L)" in tip and "start point" in tip
    assert "(" not in rich_tooltip("tangent").split("<br>")[0]  # no shortcut -> no "( )"


@pytest.mark.parametrize(
    "kind, cats, expected",
    [
        ("equal", [LINE], "partial"),
        ("equal", [LINE, LINE], "complete"),
        ("equal", [LINE, CIRCLE], "invalid"),
        ("equal", [POINT], "invalid"),
        ("coincident", [POINT, LINE], "complete"),
        ("coincident", [POINT, POINT], "complete"),
        ("coincident", [LINE, LINE], "invalid"),
        ("horizontal", [LINE], "complete"),
        ("horizontal", [POINT], "partial"),
        ("horizontal", [POINT, POINT], "complete"),
        ("perpendicular", [LINE, LINE, LINE], "invalid"),
        ("tangent", [LINE, CIRCLE], "complete"),
        ("tangent", [LINE, LINE], "invalid"),
        ("concentric", [CIRCLE, CIRCLE], "complete"),
        ("midpoint", [POINT, LINE], "complete"),
        ("midpoint", [LINE, LINE], "invalid"),
        ("symmetric", [POINT, POINT], "partial"),
        ("symmetric", [POINT, POINT, LINE], "complete"),
        ("symmetric", [LINE, LINE, LINE], "complete"),
        ("symmetric", [CIRCLE, CIRCLE, CIRCLE], "invalid"),
        ("fix", [POINT], "complete"),
    ],
)
def test_match_constraint_follows_the_editor_rules(kind, cats, expected):
    assert match_constraint(kind, cats) == expected


def test_constraint_pick_prompts_rejects_and_completes():
    s, lines, circles = _session()
    sk = s.sketch
    pick = ConstraintPick.start(sk, "equal")
    assert pick.prompt() == "Equal: select 2 lines or circles (0/2 selected)... Esc to cancel."
    assert pick.try_add(sk, lines[0]) == "added"
    assert pick.prompt() == "Equal: select 2 lines or circles (1/2 selected)... Esc to cancel."
    # a circle after a line does not fit Equal: ignored, with a hint, count unchanged
    assert pick.try_add(sk, circles[0]) == "rejected"
    assert "(1/2 selected)" in pick.prompt() and "can't use a circle" in pick.prompt()
    assert pick.try_add(sk, None) == "none"
    # picking the same line again removes it
    assert pick.try_add(sk, lines[0]) == "removed" and pick.refs == []
    pick.try_add(sk, lines[0])
    assert not pick.ready
    assert pick.try_add(sk, lines[1]) == "added"
    assert pick.complete and pick.ready
    assert "(2/2 selected)" in pick.prompt() and "Enter to apply" in pick.prompt()


def test_constraint_pick_keeps_only_the_preselection_that_fits():
    s, lines, circles = _session()
    pick = ConstraintPick.start(s.sketch, "concentric", [lines[0], circles[0]])
    assert pick.refs == [circles[0]] and pick.message == ""
    assert "(1/2 selected)" in pick.prompt()


def test_valid_constraints_and_dimensions_for_common_selections():
    s, lines, circles = _session()
    sk = s.sketch
    two_lines = valid_constraints(sk, lines[:2])
    for kind in ("parallel", "perpendicular", "equal"):
        assert kind in two_lines
    for kind in ("tangent", "concentric", "coincident", "midpoint"):
        assert kind not in two_lines
    assert [d.kind for d in valid_dimensions(sk, lines[:2])] == ["angle"]

    two_circles = valid_constraints(sk, circles)
    assert {"equal", "concentric", "tangent"} <= set(two_circles) and "parallel" not in two_circles
    assert valid_dimensions(sk, circles) == []
    assert "tangent" in valid_constraints(sk, [lines[0], circles[0]])

    free_pt = sk.entities[lines[1]].start_id
    point_line = valid_constraints(sk, [free_pt, lines[0]])
    assert {"coincident", "midpoint"} <= set(point_line) and "parallel" not in point_line
    assert [d.kind for d in valid_dimensions(sk, [free_pt, lines[0]])] == ["point_line_distance"]
    # a line's own endpoint has no distance to that line
    own = sk.entities[lines[0]].start_id
    assert valid_dimensions(sk, [own, lines[0]]) == []

    assert [d.kind for d in valid_dimensions(sk, [lines[0]])] == ["line_length"]
    assert [d.kind for d in valid_dimensions(sk, [circles[0]])] == ["diameter"]
    assert valid_constraints(sk, []) == []


def test_lines_already_horizontal_or_vertical_are_not_offered_h_or_v_again():
    s = SketchEditSession(SketchPlane.XY())
    assert s.add_shape("rectangle", [ClickInfo((0.0, 0.0)), ClickInfo((60.0, 30.0))]).ok
    sides = [k for k, e in s.sketch.entities.items() if isinstance(e, SketchLine)]
    offered = valid_constraints(s.sketch, sides[:2])
    assert "horizontal" not in offered and "vertical" not in offered
    assert "equal" in offered


def test_hover_names_for_geometry_and_constraint_glyphs():
    s, lines, circles = _session()
    sk = s.sketch
    assert pretty_id("line_3") == "Line 3" and pretty_id("pt_12") == "Point 12" and pretty_id("origin") == "Origin"
    text = describe_ref(sk, lines[0])
    assert text.startswith("Line") and "free to move" in text
    assert "fully constrained" in describe_ref(sk, lines[0], {lines[0]})
    assert describe_ref(sk, circles[0]).startswith("Circle")
    pid = sk.entities[lines[0]].end_id
    assert describe_ref(sk, pid).startswith("Point") and "(30, 11)" in describe_ref(sk, pid)

    assert s.add_constraint("parallel", lines[:2]).ok
    par = next(c for c in sk.constraints if type(c).__name__ == "ParallelConstraint")
    text = describe_constraint(sk, par)
    assert text.startswith("Parallel: ") and "∥" in text and text.count("Line") == 2
