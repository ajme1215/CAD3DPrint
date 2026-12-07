"""Phase 3B solid operations: extrude extents (blind / through all / up to face), draft, revolve direction.

Interface skeleton: blind extrudes and plain revolves already work through the Phase 1 operations; the new modes
are implemented by slice S1 (see HANDOFF.md, Phase 3B).
"""

from __future__ import annotations

from OCP.TopoDS import TopoDS_Face, TopoDS_Shape

from cad_core.modeling.features import ExtrudeDirection, ExtrudeExtent
from cad_core.modeling.operations import extrude_faces, revolve_faces
from cad_core.modeling.planes import SketchPlane


def extrude_profile(
    faces: list[TopoDS_Face],
    plane: SketchPlane,
    *,
    distance_mm: float,
    direction: ExtrudeDirection = ExtrudeDirection.NORMAL,
    extent: ExtrudeExtent = ExtrudeExtent.BLIND,
    draft_deg: float = 0.0,
    target: TopoDS_Shape | None = None,
    up_to_plane: SketchPlane | None = None,
) -> TopoDS_Shape:
    """Extrude sketch faces into a tool solid (added to / cut from ``target`` by the caller).

    - ``BLIND``: ``distance_mm`` along the plane normal (``REVERSE``: against it; ``SYMMETRIC``: half each way).
    - ``THROUGH_ALL``: long enough to pass all of ``target`` (``SYMMETRIC`` = both ways; ``distance_mm`` ignored).
      Raises ``FeatureError`` when ``target`` is None.
    - ``UP_TO_FACE``: from the sketch plane up to ``up_to_plane`` (the extrusion is trimmed by that plane, so it
      reaches the face's plane even past the face's edges); the side is the one the plane lies on.
      ``SYMMETRIC`` is refused; a plane parallel to the sketch, on it, or not reached raises ``FeatureError``.
    - ``draft_deg``: taper of the side walls; positive narrows the profile away from the sketch plane, negative
      widens it (holes in the profile go the opposite way). 0 = straight walls.
    """
    if extent == ExtrudeExtent.BLIND and abs(draft_deg) <= 1e-9:
        return extrude_faces(faces, plane, distance_mm, direction)
    raise NotImplementedError(f"extrude_profile: extent={extent.value!r}, draft={draft_deg} (slice S1)")


def revolve_profile(
    faces: list[TopoDS_Face],
    plane: SketchPlane,
    axis_origin_2d: tuple[float, float],
    axis_dir_2d: tuple[float, float],
    angle_deg: float,
    direction: ExtrudeDirection = ExtrudeDirection.NORMAL,
) -> TopoDS_Shape:
    """Revolve sketch faces around a 2D axis on ``plane``.

    ``NORMAL``: +``angle_deg`` (right-hand rule about the axis direction); ``REVERSE``: the other way;
    ``SYMMETRIC``: half each way. A profile that crosses the axis raises ``FeatureError``.
    """
    if direction == ExtrudeDirection.NORMAL:
        return revolve_faces(faces, plane, axis_origin_2d, axis_dir_2d, angle_deg)
    raise NotImplementedError(f"revolve_profile: direction={direction.value!r} (slice S1)")
