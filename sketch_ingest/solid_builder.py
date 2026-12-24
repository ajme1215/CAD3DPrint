"""Builds the part the owner confirmed in the form, as an ordinary part with a history.

Every size of the form is a named sketch dimension or a feature value, so it can be changed later like any other part.
No AI here: the same sizes always give the same part.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from cad_core.modeling.document import PartDocument
from cad_core.modeling.features import (
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    HoleFeature,
    OperationType,
    SketchFeature,
)
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import FaceRef
from cad_core.modeling.sizes import SizeRef, name_size, type_size
from cad_core.sketch.constraints import (
    DiameterConstraint,
    EqualConstraint,
    HorizontalConstraint,
    HorizontalDistanceConstraint,
    HorizontalPointsConstraint,
    PointOnCircleConstraint,
    RadiusConstraint,
    VerticalConstraint,
    VerticalDistanceConstraint,
    VerticalPointsConstraint,
)
from cad_core.sketch.entities import SketchPoint
from cad_core.sketch.solver import Sketch
from cad_core.units import DocumentUnits, Length, Unit
from sketch_ingest.solid_parts import (
    BENT_BRACKET,
    BLIND_FROM_RIM,
    BOX,
    CONE,
    CYLINDER,
    HEX_CORNERS,
    NO_HOLE,
    PYRAMID,
    RIM_OR_HEAD,
    ROUND_RIM,
    THROUGH,
    WITH_RIM,
    SolidPart,
    hole_from_end,
    leg_hole_count,
    pointed_height,
    reasons_not_to_build_solid,
    whole_length,
)

ORIGIN_ID = "origin"  # the sketch editor's name for the origin


def build_solid_part(part: SolidPart, name: str = "") -> PartDocument:
    """The part, built; ``ValueError`` if a size is missing or does not fit, or if the kernel refuses it."""
    reasons = reasons_not_to_build_solid(part)
    if reasons or part.kind not in _BUILDERS:
        raise ValueError(" ".join(reasons) or f"There is no solid part to build for {part.kind!r}.")
    unit = Unit.INCH if part.unit == "in" else Unit.MM
    doc = PartDocument(name=name or "Sketched Part", units=DocumentUnits(display_unit=unit))
    _BUILDERS[part.kind](doc, part)
    build = doc.rebuild()
    failed = next((s.message for s in build.feature_statuses if not s.success and not s.skipped), "")
    if failed or not build.success:
        raise ValueError(failed or "The part could not be built.")
    return doc


def _mm(part: SolidPart, key: str) -> float:
    value = part.size(key)
    assert value is not None  # ``reasons_not_to_build_solid`` has checked it
    return value


def _new_sketch(sketch_id: str, name: str) -> Sketch:
    sketch = Sketch(id=sketch_id, name=name)
    sketch.add_point(0.0, 0.0, fixed=True, point_id=ORIGIN_ID)
    return sketch


def _build_cylinder(doc: PartDocument, part: SolidPart) -> None:
    sketch = _new_sketch("sk_base", "Round End")
    circle = sketch.add_circle(sketch.points[ORIGIN_ID], 0.5 * _mm(part, "outer_diameter"))
    sketch.add_constraint(
        DiameterConstraint("dim_outer", circle.id, Length.from_mm(_mm(part, "outer_diameter")), name="outer_diameter")
    )
    _extrude(doc, sketch, "Length", _mm(part, "length"))
    _hole_from_the_top(doc, part, _mm(part, "length"), None)


def _build_rim_or_head(doc: PartDocument, part: SolidPart) -> None:
    """The rim or head lies on the print bed and the round part goes up from it.

    The round part starts where its length is measured from: at the bottom, inside the rim, if the length is over
    everything, else on top of the rim. So the length in the history is the one from the sketch, also after changes.
    """
    rim = _new_sketch("sk_rim", "Rim or Head")
    if part.choices["rim_shape"] == ROUND_RIM:
        _round_outline(rim, "rim_diameter", _mm(part, "rim_diameter"))
    else:
        _hexagon(rim, "rim_diameter", _mm(part, "rim_diameter"), corners=part.choices["rim_shape"] == HEX_CORNERS)
    thickness, length = _mm(part, "rim_thickness"), _mm(part, "length")
    _add_extrude(doc, rim, "Rim or Head Thickness", thickness, "ext_rim", OperationType.NEW_BODY, SketchPlane.XY())
    body = _new_sketch("sk_body", "Round Part")
    _round_outline(body, "outer_diameter", _mm(part, "outer_diameter"))
    if part.choices["length_is"] == WITH_RIM:
        _add_extrude(doc, body, "Length", length, "ext_body", OperationType.ADD, SketchPlane.XY())
    else:
        on_rim = SketchPlane.XY(thickness)
        _add_extrude(
            doc, body, "Length", length, "ext_body", OperationType.ADD, on_rim, FaceRef("ext_rim", "end_cap", on_rim)
        )
    whole = whole_length(part)
    assert whole is not None  # ``reasons_not_to_build_solid`` has checked it
    if part.choices["hole"] == BLIND_FROM_RIM:
        bottom = SketchPlane((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
        _hole_in(doc, part, FaceRef("ext_rim", "start_cap", bottom), whole, None)
    else:
        _hole_in(doc, part, FaceRef("ext_body", "end_cap", SketchPlane.XY(whole)), whole, None)


def _round_outline(sketch: Sketch, key: str, diameter_mm: float) -> None:
    circle = sketch.add_circle(sketch.points[ORIGIN_ID], 0.5 * diameter_mm)
    sketch.add_constraint(DiameterConstraint(f"dim_{key}", circle.id, Length.from_mm(diameter_mm), name=key))


def _hexagon(sketch: Sketch, key: str, across_mm: float, *, corners: bool) -> None:
    """A hexagon around the origin with two level sides, sized from corner to corner or from flat side to flat side."""
    radius = 0.5 * across_mm if corners else 0.5 * across_mm / math.cos(math.pi / 6.0)
    around = sketch.add_circle(sketch.points[ORIGIN_ID], radius, construction=True)
    points = [
        sketch.add_point(radius * math.cos(k * math.pi / 3.0), radius * math.sin(k * math.pi / 3.0)) for k in range(6)
    ]
    sides = [sketch.add_line(points[k], points[(k + 1) % 6]) for k in range(6)]
    for k, point in enumerate(points):
        sketch.add_constraint(PointOnCircleConstraint(f"corner_{k}", point.id, around.id))
    for k, side in enumerate(sides[1:], start=1):
        sketch.add_constraint(EqualConstraint(f"same_side_{k}", sides[0].id, side.id))
    sketch.add_constraint(HorizontalConstraint("level", sides[1].id))
    size = Length.from_mm(across_mm)
    if corners:
        sketch.add_constraint(DiameterConstraint(f"dim_{key}", around.id, size, name=key))
    else:
        sketch.add_constraint(VerticalDistanceConstraint(f"dim_{key}", points[5].id, points[1].id, size, name=key))


def _build_box(doc: PartDocument, part: SolidPart) -> None:
    sketch = _new_sketch("sk_base", "Base")
    sketch.add_rectangle(0.0, 0.0, _mm(part, "width"), _mm(part, "depth"), width_name="width", height_name="depth")
    _extrude(doc, sketch, "Height", _mm(part, "height"))
    if part.choices["hole"] != NO_HOLE:
        _hole_from_the_top(doc, part, _mm(part, "height"), (_mm(part, "hole_from_left"), _mm(part, "hole_from_front")))


def _build_cone(doc: PartDocument, part: SolidPart) -> None:
    sketch = _new_sketch("sk_base", "Round Base")
    circle = sketch.add_circle(sketch.points[ORIGIN_ID], 0.5 * _mm(part, "base_diameter"))
    sketch.add_constraint(
        DiameterConstraint("dim_base", circle.id, Length.from_mm(_mm(part, "base_diameter")), name="base_diameter")
    )
    _extrude_to_the_tip(doc, sketch, part)


def _build_pyramid(doc: PartDocument, part: SolidPart) -> None:
    sketch = _new_sketch("sk_base", "Base")
    width, depth = _mm(part, "base_width"), _mm(part, "base_depth")
    sketch.add_rectangle(0.0, 0.0, width, depth, width_name="base_width", height_name="base_depth")
    _extrude_to_the_tip(doc, sketch, part)


def _extrude_to_the_tip(doc: PartDocument, sketch: Sketch, part: SolidPart) -> None:
    height = pointed_height(part)
    if height is None:
        raise ValueError("The height of the tip is not known")
    _extrude(doc, sketch, "Height to the Tip", height, ExtrudeExtent.TO_POINT)


def _extrude(
    doc: PartDocument, sketch: Sketch, name: str, distance_mm: float, extent: ExtrudeExtent = ExtrudeExtent.BLIND
) -> None:
    _add_extrude(doc, sketch, name, distance_mm, "ext_base", OperationType.NEW_BODY, SketchPlane.XY(), extent=extent)


def _add_extrude(
    doc: PartDocument, sketch: Sketch, name: str, distance_mm: float, feature_id: str, operation: OperationType,
    plane: SketchPlane, face_ref: FaceRef | None = None, extent: ExtrudeExtent = ExtrudeExtent.BLIND,
) -> None:
    doc.add_feature(SketchFeature(id=sketch.id, name=sketch.name, plane=plane, sketch=sketch, face_ref=face_ref))
    doc.add_feature(
        ExtrudeFeature(
            id=feature_id, name=name, sketch_id=sketch.id, distance=Length.from_mm(distance_mm),
            operation=operation, extent=extent,
        )
    )


def _hole_from_the_top(doc: PartDocument, part: SolidPart, top_mm: float, place: tuple[float, float] | None) -> None:
    _hole_in(doc, part, FaceRef("ext_base", "end_cap", SketchPlane.XY(top_mm)), top_mm, place)


def _hole_in(
    doc: PartDocument, part: SolidPart, face: FaceRef, through_mm: float, place: tuple[float, float] | None
) -> None:
    """The hole sits on ``face`` and follows it when the height is changed. ``place`` ``None``: on the axis."""
    if part.choices["hole"] == NO_HOLE:
        return
    sketch = _new_sketch("sk_hole", "Hole Position")
    diameter = _mm(part, "hole_diameter")
    if place is not None:
        _place_hole(sketch, diameter, place, ("hole_from_left", "hole_from_front"))
    else:
        sketch.add_circle(sketch.points[ORIGIN_ID], 0.5 * diameter, construction=True)
    doc.add_feature(
        SketchFeature(id=sketch.id, name=sketch.name, plane=face.fallback_plane, sketch=sketch, face_ref=face)
    )
    through = part.choices["hole"] == THROUGH
    doc.add_feature(
        HoleFeature(
            id="hole_1",
            name="Hole",
            sketch_id=sketch.id,
            diameter=Length.from_mm(diameter),
            depth=Length.from_mm(through_mm if through else _mm(part, "hole_depth")),
            extent=ExtrudeExtent.THROUGH_ALL if through else ExtrudeExtent.BLIND,
        )
    )


def _build_bent_bracket(doc: PartDocument, part: SolidPart) -> None:
    """The strip seen from its edge, an L with its outside corner at the origin, extruded by the strip width.

    The lying leg goes along X, the standing leg up along Z, the strip width along Y.
    """
    lying, standing, thick = _mm(part, "lying_leg"), _mm(part, "standing_leg"), _mm(part, "thickness")
    radius = _mm(part, "bend_radius")
    sketch = _new_sketch("sk_base", "Bent Strip from the Side")
    corner = sketch.points[ORIGIN_ID]
    end_low, end_high = sketch.add_point(lying, 0.0), sketch.add_point(lying, thick)
    top_in, top_out = sketch.add_point(thick, standing), sketch.add_point(0.0, standing)
    if radius > 0.0:
        bend = thick + radius
        middle = sketch.add_point(bend, bend)
        low, high = sketch.add_point(bend, 0.0), sketch.add_point(bend, thick)
        inner, outer = sketch.add_point(thick, bend), sketch.add_point(0.0, bend)
    else:
        low = outer = corner
        high = inner = sketch.add_point(thick, thick)
    level = [sketch.add_line(low, end_low), sketch.add_line(end_high, high), sketch.add_line(top_in, top_out)]
    upright = [sketch.add_line(end_low, end_high), sketch.add_line(inner, top_in), sketch.add_line(top_out, outer)]
    for i, line in enumerate(level):
        sketch.add_constraint(HorizontalConstraint(f"level_{i}", line.id))
    for i, line in enumerate(upright):
        sketch.add_constraint(VerticalConstraint(f"upright_{i}", line.id))

    def size(kind: type, key: str, a: SketchPoint, b: SketchPoint) -> None:
        sketch.add_constraint(kind(f"dim_{key}", a.id, b.id, Length.from_mm(_mm(part, key)), name=key))

    size(HorizontalDistanceConstraint, "lying_leg", corner, end_low)
    size(VerticalDistanceConstraint, "standing_leg", corner, top_out)
    size(VerticalDistanceConstraint, "thickness", end_low, end_high)
    if radius > 0.0:
        # Both arcs turn about one middle, straight above and beside the ends of the legs: the legs run into the bend
        # smoothly, and both are equally thick
        inside = sketch.add_arc(middle, inner, high, ccw=True)
        sketch.add_arc(middle, outer, low, ccw=True)
        for i, (a, b) in enumerate(((middle, low), (middle, high), (corner, outer))):
            sketch.add_constraint(VerticalPointsConstraint(f"above_{i}", a.id, b.id))
        for i, (a, b) in enumerate(((middle, inner), (middle, outer), (corner, low))):
            sketch.add_constraint(HorizontalPointsConstraint(f"beside_{i}", a.id, b.id))
        sketch.add_constraint(
            RadiusConstraint("dim_bend_radius", inside.id, Length.from_mm(radius), name="bend_radius")
        )
    else:
        sketch.add_constraint(EqualConstraint("same_thickness", upright[0].id, level[2].id))
    plane = SketchPlane.XZ()
    doc.add_feature(SketchFeature(id=sketch.id, name=sketch.name, plane=plane, sketch=sketch))
    doc.add_feature(
        ExtrudeFeature(
            id="ext_base", name="Strip Width", sketch_id=sketch.id, distance=Length.from_mm(_mm(part, "strip_width")),
            operation=OperationType.NEW_BODY, direction=ExtrudeDirection.REVERSE,
        )
    )
    # Holes start on the inner faces, so "through" ends at the outer face of the same leg
    _leg_holes(doc, part, "lying", SketchPlane.XY(thick), level[1].id, FaceRef(
        "ext_base", "side", SketchPlane((lying, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), entity_id=upright[0].id
    ))
    _leg_holes(doc, part, "standing", SketchPlane.YZ(thick), upright[1].id, FaceRef(
        "ext_base", "side", SketchPlane.XY(standing), entity_id=level[2].id
    ))


def _leg_holes(
    doc: PartDocument, part: SolidPart, leg: str, plane: SketchPlane, line_id: str, end_face: FaceRef
) -> None:
    """The holes of a leg: one feature for those measured from the corner, one for those measured from the end of the
    leg. The sketch of the second has its origin on the end face, so its holes follow when the leg gets longer."""
    numbers = range(1, leg_hole_count(part, leg) + 1)
    from_corner = [n for n in numbers if not hole_from_end(part, leg, n)]
    from_end = [n for n in numbers if hole_from_end(part, leg, n)]
    _some_leg_holes(doc, part, leg, from_corner, plane, line_id, None)
    _some_leg_holes(doc, part, leg, from_end, plane, line_id, end_face)
    if from_corner and from_end:  # two features, but one size in the form: a name keeps them the same
        name_size(doc, SizeRef(f"hole_{leg}", "diameter"), f"{leg}_hole")
        type_size(doc, SizeRef(f"hole_{leg}_end", "diameter"), f"{leg}_hole", "mm")


def _some_leg_holes(
    doc: PartDocument, part: SolidPart, leg: str, numbers: list[int], plane: SketchPlane, line_id: str, end_face: FaceRef | None
) -> None:
    if not numbers:
        return
    tag, words = ("_end", ", from the End") if end_face is not None else ("", "")
    sketch = _new_sketch(f"sk_{leg}{tag}_holes", f"Hole Positions, {leg.capitalize()} Leg{words}")
    diameter = _mm(part, f"{leg}_hole_diameter")
    for n in numbers:
        along, aside = f"{leg}_{n}_from_{'end' if end_face is not None else 'corner'}", f"{leg}_{n}_from_side"
        across_key, up_key = (along, aside) if leg == "lying" else (aside, along)
        _place_hole(
            sketch, diameter, (_mm(part, across_key), _mm(part, up_key)), (across_key, up_key),
            backwards=along if end_face is not None else "",
        )
    if end_face is not None:
        origin = end_face.fallback_plane.origin_mm
        plane = SketchPlane(
            (origin[0], 0.0, plane.origin_mm[2]) if leg == "lying" else (plane.origin_mm[0], 0.0, origin[2]),
            plane.normal, plane.x_dir, plane.name,
        )
    doc.add_feature(
        SketchFeature(
            id=sketch.id, name=sketch.name, plane=plane, sketch=sketch,
            face_ref=FaceRef("ext_base", "side", plane, entity_id=line_id), origin_ref=end_face,
        )
    )
    doc.add_feature(
        HoleFeature(
            id=f"hole_{leg}{tag}", name=f"Holes, {leg.capitalize()} Leg{words}", sketch_id=sketch.id,
            diameter=Length.from_mm(diameter), depth=Length.from_mm(_mm(part, "thickness")),
            extent=ExtrudeExtent.THROUGH_ALL,
        )
    )


def _place_hole(
    sketch: Sketch, diameter_mm: float, at: tuple[float, float], keys: tuple[str, str], *, backwards: str = ""
) -> None:
    """A hole position with its two distances from the origin as named dimensions. ``backwards``: the key of the distance
    that goes against the direction of the sketch, back from the end of the part."""
    center = sketch.add_point(*(-mm if key == backwards else mm for mm, key in zip(at, keys)))
    for kind, distance_mm, key in zip((HorizontalDistanceConstraint, VerticalDistanceConstraint), at, keys):
        ends = (center.id, ORIGIN_ID) if key == backwards else (ORIGIN_ID, center.id)
        sketch.add_constraint(kind(f"dim_{key}", *ends, Length.from_mm(distance_mm), name=key))
    sketch.add_circle(center, 0.5 * diameter_mm, construction=True)  # only its center places the hole


_BUILDERS: dict[str, Callable[[PartDocument, SolidPart], None]] = {
    BENT_BRACKET: _build_bent_bracket,
    BOX: _build_box,
    CONE: _build_cone,
    CYLINDER: _build_cylinder,
    PYRAMID: _build_pyramid,
    RIM_OR_HEAD: _build_rim_or_head,
}
