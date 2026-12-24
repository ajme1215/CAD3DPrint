"""Builds the part the owner confirmed in the form, as an ordinary part with a history.

Every size of the form is a named sketch dimension or a feature value, so it can be changed later like any other part.
No AI here: the same sizes always give the same part.
"""

from __future__ import annotations

from collections.abc import Callable

from cad_core.modeling.document import PartDocument
from cad_core.modeling.features import (
    ExtrudeExtent,
    ExtrudeFeature,
    HoleFeature,
    OperationType,
    SketchFeature,
)
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import FaceRef
from cad_core.sketch.constraints import DiameterConstraint, HorizontalDistanceConstraint, VerticalDistanceConstraint
from cad_core.sketch.solver import Sketch
from cad_core.units import DocumentUnits, Length, Unit
from sketch_ingest.solid_parts import BOX, CYLINDER, NO_HOLE, THROUGH, SolidPart, reasons_not_to_build_solid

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


def _build_box(doc: PartDocument, part: SolidPart) -> None:
    sketch = _new_sketch("sk_base", "Base")
    sketch.add_rectangle(0.0, 0.0, _mm(part, "width"), _mm(part, "depth"), width_name="width", height_name="depth")
    _extrude(doc, sketch, "Height", _mm(part, "height"))
    if part.choices["hole"] != NO_HOLE:
        _hole_from_the_top(doc, part, _mm(part, "height"), (_mm(part, "hole_from_left"), _mm(part, "hole_from_front")))


def _extrude(doc: PartDocument, sketch: Sketch, name: str, distance_mm: float) -> None:
    doc.add_feature(SketchFeature(id=sketch.id, name=sketch.name, plane=SketchPlane.XY(), sketch=sketch))
    doc.add_feature(
        ExtrudeFeature(
            id="ext_base", name=name, sketch_id=sketch.id, distance=Length.from_mm(distance_mm),
            operation=OperationType.NEW_BODY,
        )
    )


def _hole_from_the_top(doc: PartDocument, part: SolidPart, top_mm: float, place: tuple[float, float] | None) -> None:
    """The hole sits on the top face and follows it when the height is changed. ``place`` ``None``: on the axis."""
    if part.choices["hole"] == NO_HOLE:
        return
    sketch = _new_sketch("sk_hole", "Hole Position")
    diameter = _mm(part, "hole_diameter")
    center = sketch.points[ORIGIN_ID]
    if place is not None:
        center = sketch.add_point(*place)
        for kind, axis_mm, key in (
            (HorizontalDistanceConstraint, place[0], "hole_from_left"),
            (VerticalDistanceConstraint, place[1], "hole_from_front"),
        ):
            sketch.add_constraint(kind(f"dim_{key}", ORIGIN_ID, center.id, Length.from_mm(axis_mm), name=key))
    sketch.add_circle(center, 0.5 * diameter, construction=True)  # only its center places the hole
    plane = SketchPlane.XY(top_mm)
    doc.add_feature(
        SketchFeature(
            id=sketch.id, name=sketch.name, plane=plane, sketch=sketch, face_ref=FaceRef("ext_base", "end_cap", plane)
        )
    )
    through = part.choices["hole"] == THROUGH
    doc.add_feature(
        HoleFeature(
            id="hole_1",
            name="Hole",
            sketch_id=sketch.id,
            diameter=Length.from_mm(diameter),
            depth=Length.from_mm(top_mm if through else _mm(part, "hole_depth")),
            extent=ExtrudeExtent.THROUGH_ALL if through else ExtrudeExtent.BLIND,
        )
    )


_BUILDERS: dict[str, Callable[[PartDocument, SolidPart], None]] = {
    BOX: _build_box,
    CYLINDER: _build_cylinder,
}
