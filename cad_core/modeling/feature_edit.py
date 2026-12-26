"""GUI-free editing of solid features (Phase 3B): the Extrude / Revolve / Hole / Fillet / Chamfer panel's model.

``SolidFeatureSession`` works on a copy of the document: every change of the candidate feature rebuilds the copy
(new feature: appended at the end; edited feature: replaced in place, same id, so downstream features rebuild) and
reports a ``PreviewResult`` (the candidate's status message, a warning, any downstream feature that newly fails,
the whole-model shape for the preview). Nothing touches the real document until ``commit``.

Helpers for the viewport: ``axis_choices`` (revolve axes of a sketch), ``drag_distance`` (the depth arrow: the
signed distance along an axis of the point closest to the view ray through a pixel), ``arrow_hit`` (is a pixel on
the arrow?), ``sketch_profile_anchor`` (where the arrow starts), ``describe_face_ref`` (labels of face links).

Phase 3B run 2 adds the kinds ``"hole"`` (on a sketch's hole centres, or placed by clicking on a face: the session
then also creates the position sketch, committed together with the hole as one undo step) and ``"fillet"`` /
``"chamfer"`` (on edges picked on the model as it is just before the feature: ``pick_build``; stored as
``EdgeRef``s). The run-2 rules:

- ``pick_build`` is the model just before the feature (a new feature reuses the document's current ``last_build``);
  its ``shape`` is what the viewport shows while the panel is open and every picked edge / face index refers to it.
  A fillet / chamfer / hole works on the body that model shows (an edited one keeps its body).
- Picked edges are stored as ``EdgeRef``s. An older index / selector based fillet / chamfer shows its current edges
  and becomes ``PICKED`` only when the user changes its edge set; going back to the same edges restores the stored
  feature exactly (so OK without a real change never alters the document).
- A hole type change fills the counterbore / countersink values (the recorded preset size's, else 2 x diameter /
  0.5 x depth / 90 deg) and clears the ones the new type does not use; ``preset_state`` tells the panel whether the
  values are still a preset's ("Custom" otherwise).
- ``update`` reports what is missing in words ("Pick the edges to round: click edges or a face", "Pick the face to
  put the holes on", "Click on the face where each hole goes") instead of a build error.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.TopoDS import TopoDS_Shape

import cad_core.modeling.edge_refs as _edge_refs_mod
from cad_core.modeling.document import BuildResult, FeatureBuildStatus, PartDocument
from cad_core.modeling.edge_refs import (
    EdgeRef,
    describe_edge_ref,
    edge_index_of,
    edge_faces,
    edge_ref_from_pick,
    face_edge_indices,
    resolve_edge_refs,
)
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.features import (
    ChamferFeature,
    CircularPatternFeature,
    EdgeSelector,
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    Feature,
    FilletFeature,
    HoleFeature,
    HoleType,
    LinearPatternFeature,
    MeasureFeature,
    MirrorFeature,
    OperationType,
    PlaneFeature,
    RevolveFeature,
    ShellFeature,
    SketchFeature,
    TextFeature,
    ThreadFeature,
    MoveFeature,
    feature_from_dict,
)
from cad_core.modeling.hole_ops import CENTER_MERGE_TOL_MM, default_direction, hole_centers
from cad_core.modeling.hole_standards import CSK_ANGLE_DEG, STANDARDS, preset_fields, preset_matches
from cad_core.modeling.operations import get_indexed_edges, select_edges
from cad_core.modeling.moved_parts import put_at
from cad_core.modeling.placement import Put
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import FaceRef, identify_faces
from cad_core.sketch.commands import pretty_id
from cad_core.sketch.editor import entity_polyline
from cad_core.sketch.entities import SketchLine
from cad_core.sketch.picking import CameraState, pixel_ray, world_to_display
from cad_core.sketch.solver import Sketch
from cad_core.sketch.wire_builder import sketch_to_faces
from cad_core.units import Angle, Length

_log = logging.getLogger(__name__)

SOLID_KINDS = ("extrude", "revolve", "hole", "fillet", "chamfer")
#: Kinds that work on picked edges
EDGE_KINDS = ("fillet", "chamfer")
DEFAULT_EXTRUDE_MM = 10.0
DEFAULT_REVOLVE_DEG = 360.0
MIN_DISTANCE_MM = 0.01
DEFAULT_FILLET_MM = 1.0
DEFAULT_CHAMFER_MM = 1.0
DEFAULT_HOLE_SIZE = "M3"
DEFAULT_HOLE_FIT = "normal"
DEFAULT_HOLE_DEPTH_MM = 10.0
#: A hole type change without a usable preset: counterbore / countersink diameter = this x the hole diameter, ...
DEFAULT_SEAT_DIAMETER_FACTOR = 2.0
#: ... and counterbore depth = this x the hole depth
DEFAULT_CBORE_DEPTH_FACTOR = 0.5
#: A length / angle typed within this of the stored one is the stored one (mm <-> in float round-off)
ROUND_OFF_TOL = 1e-9

#: ``update`` messages for what is still missing
MSG_PICK_EDGES = {
    "fillet": "Pick the edges to round: click edges or a face",
    "chamfer": "Pick the edges to chamfer: click edges or a face",
}
MSG_PICK_HOLE_FACE = "Pick the face to put the holes on"
MSG_PLACE_HOLES = "Click on the face where each hole goes"

#: kind -> (id prefix, name word, feature class)
_KIND_NAMING: dict[str, tuple[str, str, type]] = {
    "extrude": ("ext", "Extrude", ExtrudeFeature),
    "revolve": ("rev", "Revolve", RevolveFeature),
    "hole": ("hole", "Hole", HoleFeature),
    "fillet": ("fil", "Fillet", FilletFeature),
    "chamfer": ("cha", "Chamfer", ChamferFeature),
    # stage 2 tools (edited by ``tool_edit.ToolSession``)
    "measure": ("mea", "Measure", MeasureFeature),
    "mirror": ("mir", "Mirror", MirrorFeature),
    "linear_pattern": ("lin", "Linear Pattern", LinearPatternFeature),
    "circular_pattern": ("cir", "Circular Pattern", CircularPatternFeature),
    "shell": ("she", "Shell", ShellFeature),
    "plane": ("pln", "Plane", PlaneFeature),
    "text": ("txt", "Text", TextFeature),
    "thread": ("thr", "Thread", ThreadFeature),
    "move": ("mv", "Move", MoveFeature),
}

#: Face roles in words (see cad_core/modeling/references.py)
FACE_ROLE_LABELS: dict[str, str] = {
    "end_cap": "end cap",
    "start_cap": "start cap",
    "side": "side face",
    "revolve_start": "start face",
    "revolve_end": "end face",
    "plane": "plane",
    "fixed": "fixed plane",
}

Vec3 = tuple[float, float, float]


# ----------------------------------------------------------------------------------------------------------------
# Revolve axes
# ----------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AxisChoice:
    """One revolve axis offered for a sketch: the sketch X / Y axis (``axis_ref`` None) or a sketch line."""

    label: str
    axis_ref: str | None
    origin_2d: tuple[float, float]
    dir_2d: tuple[float, float]


def axis_choices(sketch_feature: SketchFeature) -> list[AxisChoice]:
    """Revolve axes of a sketch: "Sketch X axis", "Sketch Y axis", then its lines (construction lines first, since
    they are the usual axis; marked "(construction)"). Zero-length lines are left out."""
    out = [
        AxisChoice("Sketch X axis", None, (0.0, 0.0), (1.0, 0.0)),
        AxisChoice("Sketch Y axis", None, (0.0, 0.0), (0.0, 1.0)),
    ]
    sk = sketch_feature.sketch
    lines: list[tuple[bool, str, AxisChoice]] = []
    for eid, ent in sk.entities.items():
        if not isinstance(ent, SketchLine):
            continue
        a, b = sk.points[ent.start_id], sk.points[ent.end_id]
        dx, dy = b.x - a.x, b.y - a.y
        length = math.hypot(dx, dy)
        if length <= 1e-9:
            continue
        name = pretty_id(eid)
        if not name.startswith("Line"):
            name = f"Line ({name})"
        if ent.construction:
            name += " (construction)"
        lines.append((not ent.construction, eid, AxisChoice(name, eid, (a.x, a.y), (dx / length, dy / length))))
    lines.sort(key=lambda t: t[0])  # stable: construction lines first, then sketch order
    out.extend(c for _, _, c in lines)
    return out


def _profile_points(sketch_feature: SketchFeature) -> np.ndarray:
    sk = sketch_feature.sketch
    pts: list[tuple[float, float]] = []
    for eid, ent in sk.entities.items():
        if ent.construction:
            continue
        pts.extend(entity_polyline(sk, eid))
    return np.asarray(pts, dtype=np.float64).reshape(-1, 2)


def _profile_on_one_side(pts: np.ndarray, choice: AxisChoice, tol: float = 1e-6) -> bool:
    if len(pts) == 0:
        return False
    o = np.asarray(choice.origin_2d)
    d = np.asarray(choice.dir_2d)
    side = (pts[:, 0] - o[0]) * d[1] - (pts[:, 1] - o[1]) * d[0]
    return bool(side.min() >= -tol or side.max() <= tol) and bool(np.abs(side).max() > tol)


def best_axis_choice(sketch_feature: SketchFeature) -> AxisChoice:
    """The default revolve axis: the first construction line, then the sketch Y / X axis, then any other line,
    that the profile does not cross; the sketch Y axis when none fits."""
    choices = axis_choices(sketch_feature)
    pts = _profile_points(sketch_feature)
    construction = [c for c in choices if c.axis_ref is not None and c.label.endswith("(construction)")]
    others = [c for c in choices if c.axis_ref is not None and not c.label.endswith("(construction)")]
    for c in [*construction, choices[1], choices[0], *others]:
        if _profile_on_one_side(pts, c):
            return c
    return choices[1]


def axis_choice_of(feature: RevolveFeature, choices: Sequence[AxisChoice], *, allow_reversed: bool = False) -> int:
    """Index in ``choices`` of the revolve's current axis (its line, or the matching sketch axis); -1 if none.

    A sketch axis matches only in the same direction (a reversed axis turns a partial revolve the other way),
    unless ``allow_reversed``."""
    if feature.axis_ref is not None:
        for i, c in enumerate(choices):
            if c.axis_ref == feature.axis_ref:
                return i
        return -1
    o = np.asarray(feature.axis_origin_2d, dtype=np.float64)
    d = np.asarray(feature.axis_dir_2d, dtype=np.float64)
    n = float(np.linalg.norm(d))
    if n <= 1e-12:
        return -1
    d = d / n
    for i, c in enumerate(choices):
        if c.axis_ref is not None:
            continue
        cd = np.asarray(c.dir_2d)
        co = np.asarray(c.origin_2d)
        rel = o - co
        dot = float(np.dot(cd, d))
        same = abs((abs(dot) if allow_reversed else dot) - 1.0) < 1e-9
        if same and abs(float(rel[0] * cd[1] - rel[1] * cd[0])) < 1e-9:
            return i
    return -1


def describe_axis(feature: RevolveFeature, choices: Sequence[AxisChoice]) -> str:
    """The revolve axis in words: a choice label, "Sketch Y axis (reversed)", or the raw 2D axis."""
    idx = axis_choice_of(feature, choices)
    if idx >= 0:
        return choices[idx].label
    if feature.axis_ref:
        return f"{feature.axis_ref} (missing)"
    idx = axis_choice_of(feature, choices, allow_reversed=True)
    if idx >= 0:
        return f"{choices[idx].label} (reversed)"
    (ox, oy), (dx, dy) = feature.axis_origin_2d, feature.axis_dir_2d
    return f"through ({ox:.4g}, {oy:.4g}) along ({dx:.3g}, {dy:.3g})"


# ----------------------------------------------------------------------------------------------------------------
# Viewport helpers: depth arrow
# ----------------------------------------------------------------------------------------------------------------


def drag_distance(
    camera: CameraState, anchor_world: Sequence[float], axis_world: Sequence[float], display_xy: Sequence[float]
) -> float:
    """Signed distance along ``axis_world`` (from ``anchor_world``) of the point on the axis line closest to the
    view ray through display pixel ``display_xy`` (VTK convention). Works in parallel and perspective projection.

    Raises ``ValueError`` when the axis is (nearly) parallel to the view ray: the pixel says nothing about depth.
    """
    a = np.asarray(anchor_world, dtype=np.float64)
    u = np.asarray(axis_world, dtype=np.float64)
    u_len = float(np.linalg.norm(u))
    if u_len <= 1e-12:
        raise ValueError("Zero-length drag axis")
    u = u / u_len
    o, d = pixel_ray(camera, float(display_xy[0]), float(display_xy[1]))
    b = float(np.dot(u, d))
    denom = 1.0 - b * b
    if denom < 1e-6:
        raise ValueError("The drag axis points along the view direction")
    w0 = a - o
    return float((b * float(np.dot(d, w0)) - float(np.dot(u, w0))) / denom)


def arrow_hit(
    camera: CameraState,
    start_world: Sequence[float],
    end_world: Sequence[float],
    display_xy: Sequence[float],
    tol_px: float = 10.0,
) -> bool:
    """True when display pixel ``display_xy`` lies within ``tol_px`` of the arrow's on-screen segment."""
    try:
        p0 = np.asarray(world_to_display(camera, start_world))
        p1 = np.asarray(world_to_display(camera, end_world))
    except ValueError:
        return False
    q = np.asarray(display_xy, dtype=np.float64)
    seg = p1 - p0
    L2 = float(np.dot(seg, seg))
    t = 0.0 if L2 <= 1e-12 else min(max(float(np.dot(q - p0, seg)) / L2, 0.0), 1.0)
    return float(np.linalg.norm(q - (p0 + t * seg))) <= float(tol_px)


def arrow_tip_offset(direction: ExtrudeDirection, distance_mm: float) -> float:
    """Signed position of the arrow tip along the sketch normal: +d (normal), -d (reverse), +d/2 (symmetric)."""
    if direction == ExtrudeDirection.REVERSE:
        return -float(distance_mm)
    if direction == ExtrudeDirection.SYMMETRIC:
        return 0.5 * float(distance_mm)
    return float(distance_mm)


def distance_from_drag(direction: ExtrudeDirection, tip_offset: float) -> tuple[ExtrudeDirection, float]:
    """Inverse of ``arrow_tip_offset`` for a dragged tip: dragging through the sketch plane flips Normal / Reverse;
    Symmetric stays symmetric (twice the tip offset). The distance is at least ``MIN_DISTANCE_MM``."""
    if direction == ExtrudeDirection.SYMMETRIC:
        return direction, max(2.0 * abs(tip_offset), MIN_DISTANCE_MM)
    new_dir = ExtrudeDirection.NORMAL if tip_offset >= 0.0 else ExtrudeDirection.REVERSE
    return new_dir, max(abs(tip_offset), MIN_DISTANCE_MM)


def sketch_profile_anchor(doc: PartDocument, sketch_id: str) -> tuple[Vec3, Vec3]:
    """(anchor, normal) in world mm: the area centroid of the sketch's profile on its plane (falls back to the mean
    of its curve points, then the plane origin) and the plane's unit normal."""
    feat = doc.get_feature(sketch_id)
    if not isinstance(feat, SketchFeature):
        raise KeyError(f"Sketch {sketch_id!r} not found")
    plane = feat.plane
    uv: tuple[float, float] | None = None
    try:
        faces = sketch_to_faces(feat.sketch, plane)
        total = 0.0
        acc = np.zeros(3)
        for face in faces:
            fp = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, fp)
            m = float(fp.Mass())
            c = fp.CentreOfMass()
            acc += m * np.asarray([c.X(), c.Y(), c.Z()])
            total += m
        if total > 1e-12:
            u, v = plane.to_local(acc / total)
            uv = (float(u), float(v))
    except Exception:
        uv = None
    if uv is None:
        pts = _profile_points(feat)
        uv = (float(pts[:, 0].mean()), float(pts[:, 1].mean())) if len(pts) else (0.0, 0.0)
    return plane.to_3d_tuple(uv[0], uv[1]), tuple(float(c) for c in plane.normal)  # type: ignore[return-value]


# ----------------------------------------------------------------------------------------------------------------
# Face references in words
# ----------------------------------------------------------------------------------------------------------------


def describe_face_ref(doc: PartDocument, ref: FaceRef | None) -> str:
    """"Extrude 1 end cap (linked)" / "fixed plane (not linked)" / "" (no reference)."""
    if ref is None:
        return ""
    if not ref.is_linked:
        return "fixed plane (not linked)"
    feat = doc.get_feature(ref.feature_id)
    owner = feat.name if feat is not None else f"{ref.feature_id} (missing)"
    if ref.role == "plane":
        return f"{owner} (linked)"
    role = FACE_ROLE_LABELS.get(ref.role, ref.role)
    if ref.role == "side" and ref.entity_id:
        role += f" ({pretty_id(ref.entity_id)})"
    return f"{owner} {role} (linked)"


# ----------------------------------------------------------------------------------------------------------------
# The session
# ----------------------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class PreviewResult:
    """The outcome of one candidate rebuild (``SolidFeatureSession.update``)."""

    ok: bool
    message: str
    shape: TopoDS_Shape | None
    feature_status: FeatureBuildStatus | None
    warning: str = ""
    downstream_failures: list[str] = field(default_factory=list)
    build: BuildResult | None = None
    # downstream features that get a NEW build warning after this change ("Sketch 3: Not following its face ...")
    downstream_warnings: list[str] = field(default_factory=list)

    @property
    def warnings(self) -> list[str]:
        """The candidate's own warning (if any) followed by the downstream ones."""
        return ([self.warning] if self.warning else []) + list(self.downstream_warnings)


def next_feature_id(doc: PartDocument, kind: str) -> tuple[str, str]:
    """The next free (id, name): ``ext_N`` / "Extrude N", ``rev_N`` / "Revolve N", ``hole_N`` / "Hole N",
    ``fil_N`` / "Fillet N", ``cha_N`` / "Chamfer N"."""
    prefix, word, cls = _KIND_NAMING[kind]
    ids = {f.id for f in doc.features}
    names = {f.name for f in doc.features}
    n = sum(1 for f in doc.features if isinstance(f, cls)) + 1
    while f"{prefix}_{n}" in ids or f"{word} {n}" in names:
        n += 1
    return f"{prefix}_{n}", f"{word} {n}"


def _next_body_name(doc: PartDocument) -> str:
    used = {getattr(f, "body_name", "") for f in doc.features}
    n = 2
    while f"Body {n}" in used:
        n += 1
    return f"Body {n}"


def _on_face(sketch: SketchFeature) -> bool:
    """The sketch lies on a face of the body (outward normal), not on an origin or offset plane."""
    return sketch.face_ref is not None and sketch.face_ref.role != "plane"


def _copy_feature(feat: Feature) -> Feature:
    return feature_from_dict(feat.to_dict())


def kind_of(feat: Feature | None) -> str | None:
    """The session kind of a feature ("extrude", "revolve", "hole", "fillet", "chamfer"), None for others."""
    for kind, (_, _, cls) in _KIND_NAMING.items():
        if isinstance(feat, cls):
            return kind
    return None


def _next_sketch_id(doc: PartDocument, taken: Sequence[str] = ()) -> str:
    ids = {f.id for f in doc.features} | set(taken)
    n = sum(1 for f in doc.features if isinstance(f, SketchFeature)) + 1
    while f"sk_{n}" in ids:
        n += 1
    return f"sk_{n}"


@dataclass(slots=True)
class HolePlacement:
    """Click-to-place state of a new hole (no sketch picked): the face clicked on and the centres clicked on it.

    ``face_ref``: the face's linked reference (fallback plane = the face's plane), or ``FaceRef.fixed``;
    ``plane``: the face's plane (``SketchPlane.from_shape_face``); ``centers_uv``: hole centres in that plane;
    ``sketch_id`` / ``sketch_name``: of the position sketch the commit creates."""

    face_index: int
    face_ref: FaceRef
    plane: SketchPlane
    sketch_id: str
    sketch_name: str
    centers_uv: list[tuple[float, float]] = field(default_factory=list)


class SolidFeatureSession:
    """Create (on ``sketch_id``) or edit (``feature_id``) an Extrude / Revolve on a copy of ``doc``.

    Phase 3B run 2: also a Hole (on a sketch or placed by clicking), Fillet or Chamfer (on picked edges); panel
    helpers: ``pick_build``, the edge list (``toggle_edge`` / ``add_face_edges`` / ``remove_edge`` / ``clear_edges``
    / ``picked_edge_indices`` / ``edge_labels`` / ``edge_count``), hole placement (``set_placement_face`` /
    ``add_center_world`` / ``add_center_uv`` / ``remove_center`` / ``centers_uv`` / ``placement_sketch`` /
    ``placement_label``), ``hole_count`` / ``hole_centers_world``, ``apply_preset`` / ``preset_state`` and
    ``missing_input``."""

    def __init__(
        self,
        doc: PartDocument,
        kind: str,
        *,
        sketch_id: str | None = None,
        feature_id: str | None = None,
        edge_index: int | None = None,
    ) -> None:
        """``kind`` one of ``SOLID_KINDS``. Edit: ``feature_id``. New: ``sketch_id`` (extrude / revolve: required;
        hole: the sketch whose hole centres to use, or None to place the holes by clicking on a face, see
        ``set_placement_face``); fillet / chamfer: no sketch, ``edge_index`` (optional) = an edge of the current
        model (``pick_build``) to start with."""
        if kind not in SOLID_KINDS:
            raise ValueError(f"Unknown solid feature kind {kind!r} (expected one of {SOLID_KINDS})")
        self.kind = kind
        self._base: dict[str, Any] = doc.to_dict()
        self._doc_build = doc.last_build
        self.closed = False
        self.last_preview: PreviewResult | None = None
        self.placement: HolePlacement | None = None
        self._pick_build: BuildResult | None = None
        # run 2: picked edge reference -> its edge indices on the pick model; an older (index / selector) fillet's
        # edges as references (computed once)
        self._ref_cache: dict[EdgeRef, list[int]] = {}
        self._legacy_refs: list[EdgeRef] | None = None
        self._legacy_idx: list[int] | None = None
        self._legacy_edge_count = 0  # edges the older feature works on, seams included (the rebuild takes them)
        self._pre_call: Any = None  # the run-2 feature as it was before the current set_fields call
        self._pick_model_cache: tuple[TopoDS_Shape | None, dict[int, FaceRef]] | None = None
        self._pickable: list[int] | None = None
        self._edge_total: int | None = None  # edges of the pick shape
        base_doc = PartDocument.from_dict(self._base)
        self._main_body = "Main"
        if kind in ("hole", *EDGE_KINDS):
            self._init_run2(doc, base_doc, kind, sketch_id=sketch_id, feature_id=feature_id, edge_index=edge_index)
            return
        if feature_id is not None:
            old = base_doc.get_feature(feature_id)
            want = ExtrudeFeature if kind == "extrude" else RevolveFeature
            if not isinstance(old, want):
                raise KeyError(f"{feature_id!r} is not a {kind} feature")
            self.is_new = False
            self.index = base_doc.features.index(old)
            self.feature: Any = _copy_feature(old)
            self._original = old.to_dict()
            self._main_body = old.body_name if old.operation != OperationType.NEW_BODY else "Main"
            sk_of = base_doc.get_feature(old.sketch_id)
            self.baseline: dict[str, FeatureBuildStatus] = self._baseline_statuses(doc, base_doc)
        else:
            sk = base_doc.get_feature(sketch_id) if sketch_id is not None else None
            if not isinstance(sk, SketchFeature):
                raise KeyError(f"Sketch {sketch_id!r} not found")
            self.is_new = True
            self.index = len(base_doc.features)
            fid, name = next_feature_id(base_doc, kind)
            if kind == "extrude":
                self.feature = ExtrudeFeature(
                    id=fid,
                    name=name,
                    sketch_id=sk.id,
                    distance=Length.from_mm(DEFAULT_EXTRUDE_MM),
                    operation=OperationType.ADD,
                    direction=ExtrudeDirection.NORMAL,
                    extent=ExtrudeExtent.BLIND,
                )
            else:
                best = best_axis_choice(sk)
                self.feature = RevolveFeature(
                    id=fid,
                    name=name,
                    sketch_id=sk.id,
                    axis_origin_2d=best.origin_2d,
                    axis_dir_2d=best.dir_2d,
                    angle=Angle.from_degrees(DEFAULT_REVOLVE_DEG),
                    axis_ref=best.axis_ref,
                )
            self._original = None
            self.baseline = {}
            sk_of = sk
        # Face sketches have outward normals, so a cut goes into the body in Reverse: a new Cut defaults to it
        # until the user picks a direction (an edited feature keeps its stored direction).
        self._face_sketch = isinstance(sk_of, SketchFeature) and _on_face(sk_of)
        self.direction_chosen = not self.is_new
        self._auto_reversed = False
        self._was_symmetric = False  # Symmetric was left only for an extent that goes one way
        self._new_body_name = _next_body_name(base_doc)
        if not self.is_new and self.feature.operation == OperationType.NEW_BODY:
            self._new_body_name = self.feature.body_name

    def _init_run2(
        self,
        doc: PartDocument,
        base_doc: PartDocument,
        kind: str,
        *,
        sketch_id: str | None,
        feature_id: str | None,
        edge_index: int | None,
    ) -> None:
        """Constructor part for "hole" / "fillet" / "chamfer" (Phase 3B run 2)."""
        self._face_sketch = False
        self.direction_chosen = True
        self._auto_reversed = False
        self._was_symmetric = False  # Symmetric was left only for an extent that goes one way
        self._new_body_name = "Main"
        if feature_id is not None:
            old = base_doc.get_feature(feature_id)
            if kind_of(old) != kind:
                raise KeyError(f"{feature_id!r} is not a {kind} feature")
            assert old is not None
            self.is_new = False
            self.index = base_doc.features.index(old)
            self.feature = _copy_feature(old)
            self._original = old.to_dict()
            self._main_body = old.body_name
            self.baseline = self._baseline_statuses(doc, base_doc)
            return
        self.is_new = True
        self.index = len(base_doc.features)
        self._original = None
        self.baseline = {}
        fid, name = next_feature_id(base_doc, kind)
        if kind == "hole":
            sk = base_doc.get_feature(sketch_id) if sketch_id is not None else None
            if sketch_id is not None and not isinstance(sk, SketchFeature):
                raise KeyError(f"Sketch {sketch_id!r} not found")
            self.feature = HoleFeature(
                id=fid, name=name, sketch_id=sketch_id or "", diameter=Length.from_mm(3.4),
                depth=Length.from_mm(DEFAULT_HOLE_DEPTH_MM),
            )
            self.set_fields(**preset_fields(DEFAULT_HOLE_SIZE, DEFAULT_HOLE_FIT, HoleType.SIMPLE))
            self.feature.body_name = self._active_body_name()
            if isinstance(sk, SketchFeature):
                target = self.pick_build().bodies.get(self.feature.body_name)
                self.feature.direction = (
                    ExtrudeDirection.REVERSE if _on_face(sk) else default_direction(sk, target)
                )
            return
        cls = FilletFeature if kind == "fillet" else ChamferFeature
        value = Length.from_mm(DEFAULT_FILLET_MM if kind == "fillet" else DEFAULT_CHAMFER_MM)
        if cls is FilletFeature:
            self.feature = FilletFeature(id=fid, name=name, radius=value, edge_selector=EdgeSelector.PICKED)
        else:
            self.feature = ChamferFeature(id=fid, name=name, distance=value, edge_selector=EdgeSelector.PICKED)
        self.feature.body_name = self._active_body_name()
        if edge_index is not None:
            self.toggle_edge(edge_index)

    # -- queries ----------------------------------------------------------------------------------------------------

    @property
    def feature_id(self) -> str:
        return self.feature.id

    @property
    def sketch_id(self) -> str | None:
        """The input sketch (extrude / revolve / hole); None for fillet / chamfer and a hole still being placed."""
        sid = getattr(self.feature, "sketch_id", None)
        return sid or None

    @property
    def preview_operation(self) -> str:
        """Tint of the preview: the extrude / revolve operation value, "cut" for a hole, "modify" for a fillet /
        chamfer."""
        if self.kind == "hole":
            return "cut"
        if self.kind in EDGE_KINDS:
            return "modify"
        return self.feature.operation.value

    @property
    def dirty(self) -> bool:
        """The candidate differs from what the document has (a new feature is always a change)."""
        return self.is_new or self.feature.to_dict() != self._original

    def base_document(self) -> PartDocument:
        """A fresh copy of the document as it was when the session started."""
        return PartDocument.from_dict(self._base)

    def sketch_feature(self) -> SketchFeature:
        """The input sketch (for a hole placed by clicking: the position sketch the commit creates)."""
        placed = self.placement_sketch()
        if placed is not None and placed.id == self.sketch_id:
            return placed
        sk = self.base_document().get_feature(self.sketch_id or "")
        if not isinstance(sk, SketchFeature):
            raise KeyError(f"Sketch {self.feature.sketch_id!r} not found")
        return sk

    def axis_choices(self) -> list[AxisChoice]:
        return axis_choices(self.sketch_feature())

    # -- run 2: the model the user picks on ----------------------------------------------------------------------

    def pick_build(self) -> BuildResult:
        """The model as it is just before the feature (new: the whole document; edited: the features before it),
        on which edges / faces are picked. Cached for the session.

        A new feature reuses the document's ``last_build`` (as it was when the session started) when it is current
        (its feature ids are the document's, like ``_baseline_statuses`` checks); otherwise, and for an edited
        feature, ``features[:index]`` of the session's copy is rebuilt. Its ``shape`` is the active body; the
        viewport shows and picks on ``pick_shape()`` (the feature's own body, which an edited feature may have on
        another body than the active one).
        """
        if self._pick_build is None:
            ids = [str(fd.get("id")) for fd in self._base.get("features", [])]
            build = self._doc_build
            if (
                self.is_new
                and build is not None
                and [s.feature_id for s in build.feature_statuses] == ids
            ):
                self._pick_build = build
            else:
                work = self.base_document()
                del work.features[self.index :]
                self._pick_build = work.rebuild()
        return self._pick_build

    def _pick_model(self) -> tuple[TopoDS_Shape | None, dict[int, FaceRef]]:
        """(pick shape, its face references), computed once: the body the feature works on in ``pick_build`` (its
        ``body_name``; a new feature's is the shown one), else the build's shape."""
        if self._pick_model_cache is None:
            build = self.pick_build()
            shape, refs = build.shape, None
            body = build.bodies.get(getattr(self.feature, "body_name", "") or "")
            if body is not None and (shape is None or not body.IsSame(shape)):
                shape = body
                # the body's own face provenance, as the rebuild finds it (PartDocument._feature_edges)
                matchers = [m for ms in build.face_matchers.values() for m in ms]
                try:
                    refs = identify_faces(body, matchers) if matchers else {}
                except Exception:  # provenance must never break the panel: edges are still found by position
                    _log.warning("Feature panel: face provenance of body %r failed", self.feature.body_name, exc_info=True)
                    refs = {}
            if refs is None:
                refs = dict(build.face_refs) if shape is not None else {}
            self._pick_model_cache = (shape, refs)
        return self._pick_model_cache

    def pick_shape(self) -> TopoDS_Shape | None:
        """The shape the viewport shows and picks on while the panel is open (None when there is no model): the body
        the feature works on, as it is just before the feature (``pick_build``). Every edge / face index the session
        takes or returns (``toggle_edge``, ``add_face_edges``, ``picked_edge_indices``, ``set_placement_face``, the
        ``edge_index`` argument) is a ``get_indexed_edges`` / ``get_indexed_faces`` index of this shape."""
        return self._pick_model()[0]

    def pick_put(self, face_index: int) -> Put | None:
        """Where the Move steps have put what face ``face_index`` of ``pick_shape()`` belongs to."""
        build, (shape, refs) = self.pick_build(), self._pick_model()
        body = getattr(self.feature, "body_name", self._active_body_name())
        return None if shape is None else put_at(shape, face_index, refs, build.tools, build.places, build.along, body)

    def pick_face_refs(self) -> dict[int, FaceRef]:
        """Face index of ``pick_shape()`` -> its linked reference (faces whose producer is identified)."""
        return dict(self._pick_model()[1])

    def pickable_edge_indices(self) -> list[int]:
        """Edges of ``pick_shape()`` a fillet / chamfer can use (no seam / degenerated edges: a reference to one is
        never found again); a click on another edge is ignored."""
        if self._pickable is None:
            shape = self.pick_shape()
            if shape is None:
                self._pickable = []
            else:
                self._pickable = list(_edge_refs_mod.pickable_edge_indices(shape))
        return list(self._pickable)

    def _active_body_name(self) -> str:
        """The body the pick model shows (a new fillet / chamfer / hole works on it); "Main" when there is none."""
        build = self.pick_build()
        if build.shape is not None:
            for name, body in build.bodies.items():
                if body.IsSame(build.shape):
                    return name
        return "Main"

    def _feature_names(self) -> dict[str, str]:
        return {f.id: f.name for f in self.base_document().features}

    # -- run 2: picked edges (fillet / chamfer) ----------------------------------------------------------------
    #
    # The panel's edge list is the feature's ``edge_refs`` (an older index / selector feature: its current edges as
    # references, ``_list_refs``). Indices are always edges of ``pick_shape()``. A reference may name no edge of the
    # pick model (lost by an earlier change: listed "(not found)") or, by its face rule, more than one.

    def _edge_kind_feature(self) -> FilletFeature | ChamferFeature:
        if not isinstance(self.feature, (FilletFeature, ChamferFeature)):
            raise TypeError("edges apply to a fillet / chamfer")
        return self.feature

    def _ref_from_index(self, edge_index: int) -> EdgeRef | None:
        """The reference of pick-model edge ``edge_index``; None for an edge that cannot be referenced (a seam /
        degenerated edge, not in ``pickable_edge_indices``). ``IndexError`` for a bad index."""
        shape, refs = self._pick_model()
        if shape is None:
            raise IndexError("There is no model to pick edges on")
        if self._edge_total is None:
            self._edge_total = len(get_indexed_edges(shape))
        if not 0 <= edge_index < self._edge_total:
            raise IndexError(f"Edge index {edge_index} out of range (shape has {self._edge_total} edges)")
        if edge_index not in self.pickable_edge_indices():
            return None
        try:
            put = self.pick_put(edge_faces(shape, edge_index)[0]) if self.pick_build().along else None
            return edge_ref_from_pick(shape, edge_index, refs, put)
        except FeatureError:  # edge_ref_from_pick refuses an edge a reference can never find again
            return None

    def _ref_edge_indices(self, ref: EdgeRef) -> list[int]:
        """The pick-model edge indices one reference names (``resolve_edge_refs`` with the pick model's face
        provenance); cached per reference (the pick model never changes during the session)."""
        hit = self._ref_cache.get(ref)
        if hit is None:
            hit = []
            shape, refs = self._pick_model()
            if shape is not None:
                try:
                    res = resolve_edge_refs(shape, [ref], refs, self.pick_build().face_matchers, self.pick_build().places)
                    for edge in res.edges:
                        i = edge_index_of(shape, edge)
                        if i >= 0 and i not in hit:
                            hit.append(i)
                except Exception:  # a lookup problem only makes the edge "not found" in the panel
                    _log.warning("Feature panel: could not find a picked edge on the model", exc_info=True)
                    hit = []
            self._ref_cache[ref] = hit
        return list(hit)

    def _legacy_indices(self) -> list[int]:
        """Pick-model indices of the edges an older (index / selector based) fillet / chamfer works on, as the
        rebuild selects them (``operations.select_edges`` on its body). Computed from the stored feature. Only
        pickable edges are listed: a seam the old Inspector accepted (the rebuild still takes it) is left out of the
        list, the highlight and the edge-set comparison (``_edges_changed``), so it can never break the panel."""
        if self._legacy_idx is None:
            self._legacy_idx = []
            self._legacy_edge_count = 0
            orig = feature_from_dict(self._original) if self._original is not None else None
            shape = self.pick_shape()
            if isinstance(orig, (FilletFeature, ChamferFeature)) and shape is not None:
                body = self.pick_build().bodies.get(orig.body_name)
                if body is not None:
                    try:
                        edges = select_edges(
                            body,
                            orig.edge_selector,
                            explicit_indices=orig.edge_indices,
                            z_mm=orig.z_plane.mm if orig.z_plane is not None else None,
                        )
                    except Exception:
                        _log.warning("Feature panel: could not select the edges of %s", orig.id, exc_info=True)
                        edges = []
                    self._legacy_edge_count = len(edges)
                    usable = set(self.pickable_edge_indices())  # a seam the rebuild also takes is not listed
                    for edge in edges:
                        i = edge_index_of(shape, edge)
                        if i in usable and i not in self._legacy_idx:
                            self._legacy_idx.append(i)
        return list(self._legacy_idx)

    def _list_refs(self) -> list[EdgeRef]:
        """The panel's edge list: the picked references, or an older feature's current edges as references."""
        f = self.feature
        if not isinstance(f, (FilletFeature, ChamferFeature)):
            return []
        if f.edge_selector == EdgeSelector.PICKED:
            return list(f.edge_refs)
        if self._legacy_refs is None:
            refs = (self._ref_from_index(i) for i in self._legacy_indices())
            self._legacy_refs = [r for r in refs if r is not None]
        return list(self._legacy_refs)

    def _edge_feature(self) -> FilletFeature | ChamferFeature:
        """The fillet / chamfer, about to have its edge set changed: an older index / selector feature becomes
        ``PICKED`` here, with its current edges as references (so only a real edge change converts it)."""
        f = self._edge_kind_feature()
        if f.edge_selector != EdgeSelector.PICKED:
            refs = self._list_refs()
            f.edge_selector = EdgeSelector.PICKED
            f.edge_refs = refs
            f.edge_indices = []
            f.z_plane = None
        return f

    def _edges_changed(self) -> None:
        """After an edge-set change of an edited feature: when the edges are the stored feature's again (same pick-
        model edges, same references not found), put the stored edge fields back exactly, so it is not dirty."""
        if self.is_new or self._original is None:
            return
        f = self._edge_kind_feature()
        orig = feature_from_dict(self._original)
        if not isinstance(orig, (FilletFeature, ChamferFeature)):
            return
        cur = {r: self._ref_edge_indices(r) for r in f.edge_refs}
        cur_set = {i for hits in cur.values() for i in hits}
        cur_missing = sorted((repr(r) for r, hits in cur.items() if not hits))
        if orig.edge_selector == EdgeSelector.PICKED:
            want = {r: self._ref_edge_indices(r) for r in orig.edge_refs}
            want_set = {i for hits in want.values() for i in hits}
            want_missing = sorted((repr(r) for r, hits in want.items() if not hits))
            if cur_set == want_set and cur_missing == want_missing:
                f.edge_refs = list(orig.edge_refs)
        elif not cur_missing and cur_set == set(self._legacy_indices()):
            f.edge_selector = orig.edge_selector
            f.edge_indices = list(orig.edge_indices)
            f.z_plane = orig.z_plane
            f.edge_refs = []

    def _drop_edges(self, drop: set[int]) -> None:
        """Unpick the pick-model edges ``drop``; a reference that also names other edges is replaced by references
        to those other edges."""
        f = self._edge_feature()
        out: list[EdgeRef] = []
        for ref in f.edge_refs:
            hits = self._ref_edge_indices(ref)
            if not drop.intersection(hits):
                out.append(ref)
                continue
            out.extend(r for r in (self._ref_from_index(i) for i in hits if i not in drop) if r is not None)
        f.edge_refs = out

    def picked_edge_indices(self) -> list[int]:
        """Indices (``get_indexed_edges`` order of ``pick_shape()``) of the picked edges, for the highlight (list
        order, each edge once).

        ``resolve_edge_refs`` on the pick model with its face provenance (``pick_face_refs`` /
        ``BuildResult.face_matchers``); an older index / selector based feature shows the edges it currently works
        on."""
        f = self.feature
        if not isinstance(f, (FilletFeature, ChamferFeature)) or self.pick_shape() is None:
            return []
        if f.edge_selector != EdgeSelector.PICKED:
            return self._legacy_indices()
        out: list[int] = []
        for ref in f.edge_refs:
            for i in self._ref_edge_indices(ref):
                if i not in out:
                    out.append(i)
        return out

    def edge_count(self) -> int:
        """How many pick-model edges the fillet / chamfer works on (0 for other kinds)."""
        return len(self.picked_edge_indices())

    def toggle_edge(self, edge_index: int) -> bool:
        """Click on edge ``edge_index`` of ``pick_shape()``: add it (True) or, when already picked, remove it
        (False). Raises ``IndexError`` for a bad index. A seam / degenerated edge (not in
        ``pickable_edge_indices``) is ignored: False, nothing changes."""
        self._edge_kind_feature()
        ref = self._ref_from_index(edge_index)  # IndexError before anything changes
        if ref is None:
            return False  # a seam / degenerated edge: ignored
        added = edge_index not in self.picked_edge_indices()
        if added:
            self._edge_feature().edge_refs.append(ref)
        else:
            self._drop_edges({edge_index})
        self._edges_changed()
        return added

    def add_edges(self, indices: Iterable[int]) -> None:
        """Pick all of these edges of ``pick_shape()`` at once. ``ValueError`` if one of them cannot be used: then nothing changes."""
        have = set(self.picked_edge_indices())
        refs = [self._ref_from_index(i) for i in dict.fromkeys(indices) if i not in have]
        if any(r is None for r in refs):
            raise ValueError("One of these edges cannot be used")
        self._edge_feature().edge_refs.extend(r for r in refs if r is not None)
        self._edges_changed()

    def add_face_edges(self, face_index: int) -> int:
        """Click on face ``face_index`` of the pick model: add all its edges not picked yet; returns how many.

        A face whose edges are all picked already is a toggle: its edges are all unpicked and the result is minus
        their number (so a second click on a face undoes the first). Seam / degenerated edges are never added.
        Raises ``IndexError`` for a bad index."""
        self._edge_kind_feature()
        shape = self.pick_shape()
        if shape is None:
            return 0
        usable = set(self.pickable_edge_indices())
        face_edges = [ei for ei in face_edge_indices(shape, face_index) if ei in usable]
        have = set(self.picked_edge_indices())
        missing = [ei for ei in face_edges if ei not in have]
        if missing:
            new_refs = [r for r in (self._ref_from_index(ei) for ei in missing) if r is not None]
            if not new_refs:
                return 0
            self._edge_feature().edge_refs.extend(new_refs)
            self._edges_changed()
            return len(new_refs)
        if face_edges:
            self._drop_edges(set(face_edges))
            self._edges_changed()
            return -len(face_edges)
        return 0

    def remove_edge(self, i: int) -> None:
        """Remove the ``i``-th picked edge (the panel's edge list order, see ``edge_labels``). ``IndexError`` for a
        bad index (nothing changes)."""
        n = len(self._list_refs())
        if not -n <= i < n:
            raise IndexError(f"Edge list index {i} out of range ({n} edges)")
        del self._edge_feature().edge_refs[i]
        self._edges_changed()

    def clear_edges(self) -> None:
        """Unpick every edge (``update`` then asks for edges)."""
        self._edge_feature().edge_refs = []
        self._edges_changed()

    def edge_labels(self) -> list[str]:
        """The picked edges in words, in list order (see ``describe_edge_ref``); an edge that is not on the pick
        model (an earlier change removed it) ends in " (not found)"."""
        names = self._feature_names()
        out: list[str] = []
        for ref in self._list_refs():
            label = describe_edge_ref(ref, names)
            if not self._ref_edge_indices(ref):
                label += " (not found)"
            out.append(label)
        return out

    # -- run 2: hole placement by clicking on a face ----------------------------------------------------------

    def set_placement_face(self, face_index: int) -> HolePlacement:
        """New hole without a sketch: place the holes on face ``face_index`` of ``pick_build().shape`` (planar faces
        only: ``ValueError`` otherwise; ``IndexError`` for a bad index). Picking another face starts over (no
        centres). A new hole started on a sketch switches to click placement here (its sketch is no longer used).

        The position sketch follows the face: its ``face_ref`` is the face's linked reference with the picked plane
        as ``fallback_plane`` (like Sketch on Face), or ``FaceRef.fixed`` when the face's producer is unknown. The
        hole goes Reverse (face sketches have outward normals: into the body)."""
        if self.kind != "hole" or not self.is_new:
            raise TypeError("click placement applies to a new hole")
        shape, face_refs = self._pick_model()
        if shape is None:
            raise IndexError("There is no model to place holes on")
        plane = SketchPlane.from_shape_face(shape, face_index)
        ref = face_refs.get(face_index)
        ref = dataclasses.replace(ref, fallback_plane=plane) if ref is not None else FaceRef.fixed(plane, self.pick_put(face_index))
        sid = _next_sketch_id(self.base_document(), [self.feature.id])
        self.placement = HolePlacement(face_index, ref, plane, sid, self._placement_name())
        self.feature.sketch_id = sid
        self.feature.direction = ExtrudeDirection.REVERSE  # face sketches have outward normals: into the body
        return self.placement

    @property
    def click_placement(self) -> bool:
        """A new hole placed by clicking on a face (no sketch given, or a face picked since)."""
        return self.kind == "hole" and self.is_new and (self.placement is not None or not self.sketch_id)

    def _placement_name(self) -> str:
        """"<Hole N> positions", made unique among the document's feature names."""
        base = f"{self.feature.name} positions"
        names = {str(fd.get("name")) for fd in self._base.get("features", [])}
        name, n = base, 2
        while name in names:
            name = f"{base} ({n})"
            n += 1
        return name

    def add_center_uv(self, u: float, v: float) -> int:
        """Add a hole centre at (u, v) of the placement plane; returns its index. A centre within
        ``hole_ops.CENTER_MERGE_TOL_MM`` of one already placed is that hole (its index; nothing is added)."""
        if self.placement is None:
            raise RuntimeError("Pick the face to place the holes on first")
        for i, (cu, cv) in enumerate(self.placement.centers_uv):
            if abs(cu - float(u)) <= CENTER_MERGE_TOL_MM and abs(cv - float(v)) <= CENTER_MERGE_TOL_MM:
                return i
        self.placement.centers_uv.append((float(u), float(v)))
        return len(self.placement.centers_uv) - 1

    def add_center_world(self, point: Sequence[float]) -> int:
        """Add a hole centre at world ``point`` (projected onto the placement plane); returns its index."""
        if self.placement is None:
            raise RuntimeError("Pick the face to place the holes on first")
        u, v = self.placement.plane.to_local(np.asarray(point, dtype=np.float64))
        return self.add_center_uv(float(u), float(v))

    def remove_center(self, i: int) -> None:
        """Remove the ``i``-th placed centre (``IndexError`` for a bad index)."""
        if self.placement is None:
            raise RuntimeError("No holes placed")
        del self.placement.centers_uv[i]

    def centers_uv(self) -> list[tuple[float, float]]:
        """The placed hole centres in the placement plane (empty when no face is picked)."""
        return list(self.placement.centers_uv) if self.placement is not None else []

    def placement_sketch(self) -> SketchFeature | None:
        """The position sketch the commit creates (face-linked, one construction circle of the hole diameter per
        centre), or None when no face is picked.

        The circles take the hole diameter as it is now: the preview sketch follows diameter changes and the
        committed one has the diameter at the commit (cosmetic: only the circle centres place the holes). Its name is
        "<hole name> positions" (unique), its id the next free ``sk_N``."""
        pl = self.placement
        if pl is None:
            return None
        pl.sketch_name = self._placement_name()  # follows a renamed hole
        sk = Sketch(id=pl.sketch_id, name=pl.sketch_name)
        sk.add_point(0.0, 0.0, fixed=True, point_id="origin")
        r = 0.5 * max(float(self.feature.diameter.mm), MIN_DISTANCE_MM)
        for u, v in pl.centers_uv:
            sk.add_circle(sk.add_point(u, v), r, construction=True)
        return SketchFeature(id=pl.sketch_id, name=pl.sketch_name, plane=pl.plane, sketch=sk, face_ref=pl.face_ref)

    def placement_label(self) -> str:
        """The placement face in words ("Extrude 1 end cap (linked)" / "fixed plane (not linked)"), "" for none."""
        if self.placement is None:
            return ""
        return describe_face_ref(self.base_document(), self.placement.face_ref)

    def hole_centers_uv(self) -> list[tuple[float, float]]:
        """Centres of the holes in their sketch's coordinates: the placed ones, else the input sketch's
        (``hole_ops.hole_centers``); empty when there is none (or not a hole)."""
        if self.kind != "hole":
            return []
        if self.placement is not None:
            return self.centers_uv()
        try:
            return hole_centers(self.sketch_feature())
        except KeyError:
            return []

    def hole_centers_world(self) -> list[Vec3]:
        """The hole centres in world mm (on the sketch's plane as stored / the picked face's plane), e.g. for
        markers in the viewport."""
        uv = self.hole_centers_uv()
        if not uv:
            return []
        plane = self.sketch_feature().plane
        return [plane.to_3d_tuple(u, v) for u, v in uv]  # type: ignore[misc]

    def hole_count(self) -> int:
        """How many holes the candidate makes (placed centres, or the input sketch's hole centres)."""
        return len(self.hole_centers_uv())

    # -- run 2: hole presets and types ----------------------------------------------------------------------------

    def apply_preset(self, size: str, fit: str) -> None:
        """Fill the hole's dimensions from a preset (``hole_standards.preset_fields``) for its current type.

        When that preset has no counterbore / countersink for the current type (e.g. a tap drill) and the current
        ones no longer fit the new diameter, they are reset to the defaults (2 x diameter, 0.5 x depth, 90 deg)."""
        if self.kind != "hole":
            raise TypeError("presets apply to a hole")
        other_screw = size != self.feature.size
        fields = preset_fields(size, fit, self.feature.hole_type)
        self.set_fields(**fields)
        f = self.feature
        no_seat = other_screw and f.hole_type == HoleType.COUNTERBORE and "cbore_diameter" not in fields  # nor the one of the screw before
        if no_seat or not self._seat_valid(f, f.hole_type):
            for key, value in self._seat_defaults(f, f.hole_type).items():
                setattr(f, key, value)

    def preset_state(self) -> tuple[str, str] | None:
        """(size, fit), e.g. ("M3", "normal"), while the hole's dimensions are exactly that preset's
        (``hole_standards.preset_matches``); None ("Custom") otherwise or when it is not a hole."""
        f = self.feature
        if not isinstance(f, HoleFeature) or not preset_matches(f):
            return None
        return f.size, f.fit

    _SEAT_FIELDS = ("cbore_diameter", "cbore_depth", "csk_diameter", "csk_angle")

    @staticmethod
    def _seat_valid(f: HoleFeature, hole_type: HoleType) -> bool:
        """Do the counterbore / countersink values ``hole_type`` uses make sense with the hole's size?"""
        d = float(f.diameter.mm)
        blind = f.extent == ExtrudeExtent.BLIND
        if hole_type == HoleType.COUNTERBORE:
            if f.cbore_diameter is None or f.cbore_depth is None:
                return False
            depth = float(f.cbore_depth.mm)
            return f.cbore_diameter.mm > d and depth > 0.0 and (not blind or depth < f.depth.mm)
        if hole_type == HoleType.COUNTERSINK:
            if f.csk_diameter is None or not 0.0 < f.csk_angle.degrees < 180.0:
                return False
            if not f.csk_diameter.mm > d:
                return False
            cone = 0.5 * (f.csk_diameter.mm - d) / math.tan(math.radians(0.5 * f.csk_angle.degrees))
            return not blind or cone < f.depth.mm
        return True

    @staticmethod
    def _seat_defaults(f: HoleFeature, hole_type: HoleType) -> dict[str, Any]:
        """Defaults that always make a valid hole: 2 x diameter, 0.5 x depth, 90 deg (a countersink of 2 x diameter
        at 90 deg is diameter / 2 deep, so a very shallow blind hole gets a narrower one)."""
        d = float(f.diameter.mm)
        if hole_type == HoleType.COUNTERBORE:
            return {
                "cbore_diameter": Length.from_mm(DEFAULT_SEAT_DIAMETER_FACTOR * d),
                "cbore_depth": Length.from_mm(DEFAULT_CBORE_DEPTH_FACTOR * float(f.depth.mm)),
            }
        if hole_type == HoleType.COUNTERSINK:
            csk = DEFAULT_SEAT_DIAMETER_FACTOR * d
            if f.extent == ExtrudeExtent.BLIND:
                csk = min(csk, d + float(f.depth.mm))  # cone depth (csk - d) / 2 stays within half the depth
            return {"csk_diameter": Length.from_mm(csk), "csk_angle": Angle.from_degrees(CSK_ANGLE_DEG)}
        return {}

    def _hole_type_changed(self, old: HoleType, explicit: dict[str, Any]) -> None:
        """Fill the new type's counterbore / countersink values and clear the ones it does not use.

        Back to the stored hole's type with its size unchanged: the stored values. Otherwise the recorded preset
        size's values (``preset_fields`` of its size / fit), else (no preset, or values that do not fit the
        diameter) ``_seat_defaults``. A value given in the same ``set_fields`` call that differs from what was
        stored before the call is the user's and is kept."""
        f = self.feature
        new = f.hole_type
        if new == old:
            return
        values: dict[str, Any] = {
            "cbore_diameter": None,
            "cbore_depth": None,
            "csk_diameter": None,
            "csk_angle": f.csk_angle,
        }
        orig = feature_from_dict(self._original) if self._original is not None else None
        same_size = isinstance(orig, HoleFeature) and (
            (orig.diameter, orig.depth, orig.extent, orig.standard, orig.size, orig.fit)
            == (f.diameter, f.depth, f.extent, f.standard, f.size, f.fit)
        )
        if isinstance(orig, HoleFeature) and orig.hole_type == new and same_size:
            values = {k: getattr(orig, k) for k in self._SEAT_FIELDS}
        elif new != HoleType.SIMPLE:
            filled: dict[str, Any] = {}
            if f.standard in STANDARDS and f.size and f.fit:
                try:
                    pf = preset_fields(f.size, f.fit, new)
                except KeyError:
                    pf = {}
                for key in self._SEAT_FIELDS:
                    if key in pf:
                        filled[key] = Angle.from_degrees(pf[key]) if key == "csk_angle" else Length.from_mm(pf[key])
            values.update(filled)
            trial = dataclasses.replace(f, **values)
            if not self._seat_valid(trial, new):
                values.update(self._seat_defaults(f, new))
        for key in self._SEAT_FIELDS:
            if key in explicit and explicit[key] is not None and explicit[key] != getattr(self._pre_call, key, None):
                continue  # the user's own value, set together with the type
            setattr(f, key, values[key])

    @staticmethod
    def _baseline_statuses(doc: PartDocument, base_doc: PartDocument) -> dict[str, FeatureBuildStatus]:
        build = doc.last_build
        if build is None or [s.feature_id for s in build.feature_statuses] != [f.id for f in doc.features]:
            build = base_doc.rebuild()
        return {s.feature_id: s for s in build.feature_statuses}

    # -- edits ----------------------------------------------------------------------------------------------------

    def set_fields(self, **fields: Any) -> None:
        """Change candidate fields without rebuilding. Accepts plain values: ``distance`` (mm or Length), ``draft`` /
        ``angle`` (degrees or Angle), enums by value ("cut", "symmetric", "through_all", ...), ``up_to_face``
        (FaceRef or None), ``axis`` (an ``AxisChoice``; sets ``axis_ref`` and the 2D axis)."""
        f = self.feature
        if self.kind in ("hole", *EDGE_KINDS):
            self._set_run2_fields(fields)
            return
        for key, value in fields.items():
            if key == "axis":
                if not isinstance(f, RevolveFeature):
                    raise TypeError("axis applies to a revolve")
                choice: AxisChoice = value
                f.axis_ref = choice.axis_ref
                f.axis_origin_2d = (float(choice.origin_2d[0]), float(choice.origin_2d[1]))
                f.axis_dir_2d = (float(choice.dir_2d[0]), float(choice.dir_2d[1]))
            elif key == "distance":
                value = value if isinstance(value, Length) else Length.from_mm(float(value))
                f.distance = self._keep_stored(key, value)  # type: ignore[union-attr,assignment]
            elif key in ("draft", "angle"):
                setattr(f, key, value if isinstance(value, Angle) else Angle.from_degrees(float(value)))
            elif key == "operation":
                op = OperationType(value)
                if op != f.operation:
                    # a new body needs its own body name (the rebuild replaces the body named by the feature)
                    f.body_name = self._new_body_name if op == OperationType.NEW_BODY else self._main_body
                f.operation = op
            elif key == "direction":
                d = ExtrudeDirection(value)
                if d != f.direction:
                    self.direction_chosen = True
                    self._auto_reversed = False
                    self._was_symmetric = False
                f.direction = d
            elif key == "extent":
                if not isinstance(f, ExtrudeFeature):
                    raise TypeError("extent applies to an extrude")
                f.extent = ExtrudeExtent(value)
            elif key == "up_to_face":
                if not isinstance(f, ExtrudeFeature):
                    raise TypeError("up_to_face applies to an extrude")
                if value is not None and not isinstance(value, FaceRef):
                    raise TypeError("up_to_face must be a FaceRef or None")
                f.up_to_face = value
            elif key == "axis_ref":
                if not isinstance(f, RevolveFeature):
                    raise TypeError("axis_ref applies to a revolve")
                f.axis_ref = value
            elif key in ("axis_origin_2d", "axis_dir_2d"):
                setattr(f, key, (float(value[0]), float(value[1])))
            elif key in ("name", "suppressed", "body_name"):
                setattr(f, key, value)
            else:
                raise AttributeError(f"{type(f).__name__} has no editable field {key!r}")
        if isinstance(f, ExtrudeFeature):
            one_way = f.extent in (ExtrudeExtent.UP_TO_FACE, ExtrudeExtent.TO_POINT)
            if one_way and f.direction == ExtrudeDirection.SYMMETRIC:
                f.direction = ExtrudeDirection.NORMAL  # up to a face: the side is the face's; a point: one side
                self._was_symmetric = True
            elif not one_way and self._was_symmetric:
                f.direction = ExtrudeDirection.SYMMETRIC  # only the extent asked for one way
                self._was_symmetric = False
            if not self.direction_chosen and self._face_sketch:
                if f.operation == OperationType.CUT and f.direction == ExtrudeDirection.NORMAL:
                    f.direction = ExtrudeDirection.REVERSE  # into the body
                    self._auto_reversed = True
                elif f.operation != OperationType.CUT and self._auto_reversed:
                    f.direction = ExtrudeDirection.NORMAL
                    self._auto_reversed = False

    _LENGTH_FIELDS = ("diameter", "depth", "cbore_diameter", "cbore_depth", "csk_diameter", "radius", "distance")

    def _set_run2_fields(self, fields: dict[str, Any]) -> None:
        """``set_fields`` for hole / fillet / chamfer: lengths in mm (or Length; None clears an optional one),
        ``csk_angle`` in degrees (or Angle), enums by value, ``drill_point`` bool, ``standard`` / ``size`` / ``fit``
        / ``name`` / ``suppressed`` / ``body_name`` as is.

        A length / angle within float round-off (``ROUND_OFF_TOL``, relative) of the current or the stored value is
        taken as exactly that value (an mm -> in -> mm round trip never makes the feature dirty). A ``hole_type``
        change fills / clears the counterbore and countersink values (``_hole_type_changed``): read them back from
        ``feature`` afterwards."""
        f = self.feature
        old_type = f.hole_type if isinstance(f, HoleFeature) else None
        self._pre_call = _copy_feature(f)
        explicit: dict[str, Any] = {}
        for key, value in fields.items():
            if not hasattr(f, key) or key in ("id", "type", "edge_refs", "edge_indices", "edge_selector", "sketch_id"):
                raise AttributeError(f"{type(f).__name__} has no editable field {key!r}")
            if key in self._LENGTH_FIELDS:
                value = None if value is None else value if isinstance(value, Length) else Length.from_mm(float(value))
                value = self._keep_stored(key, value)
            elif key == "csk_angle":
                value = value if isinstance(value, Angle) else Angle.from_degrees(float(value))
                value = self._keep_stored(key, value)
            elif key == "hole_type":
                value = HoleType(value)
            elif key == "extent":
                value = ExtrudeExtent(value)
            elif key == "direction":
                value = ExtrudeDirection(value)
            elif key == "drill_point":
                value = bool(value)
            explicit[key] = value
            if key == "body_name" and value != f.body_name:
                # another body: another pick shape (edge indices / references are looked up again)
                self._pick_model_cache = None
                self._pickable = None
                self._edge_total = None
                self._ref_cache.clear()
                self._legacy_refs = None
                self._legacy_idx = None
            setattr(f, key, value)
        if isinstance(f, HoleFeature) and old_type is not None:
            self._hole_type_changed(old_type, explicit)

    def _keep_stored(self, key: str, value: Length | Angle | None) -> Length | Angle | None:
        """``value``, or the current / stored value of ``key`` when it equals ``value`` up to float round-off."""
        if value is None:
            return None
        attr = "degrees" if isinstance(value, Angle) else "mm"
        new = float(getattr(value, attr))
        stored = feature_from_dict(self._original) if self._original is not None else None
        for have in (getattr(self.feature, key, None), getattr(stored, key, None)):
            if type(have) is type(value):
                old = float(getattr(have, attr))
                if abs(new - old) <= ROUND_OFF_TOL * max(1.0, abs(old)):
                    return have
        return value

    def missing_input(self) -> str:
        """What the user still has to pick / place before the candidate can build, in words ("" when nothing):
        edges for a fillet / chamfer with an empty edge list, the face and then the centres for a hole placed by
        clicking. ``update`` reports it as its (not ok) message; the rest of the model is still previewed."""
        f = self.feature
        if isinstance(f, (FilletFeature, ChamferFeature)):
            if f.edge_selector == EdgeSelector.PICKED:
                empty = not f.edge_refs
            else:
                self._legacy_indices()
                empty = self._legacy_edge_count == 0  # an older feature on seams only still builds
            return MSG_PICK_EDGES[self.kind] if empty else ""
        if isinstance(f, HoleFeature) and self.is_new:
            if self.placement is None and not self.sketch_id:
                return MSG_PICK_HOLE_FACE
            if self.placement is not None and not self.placement.centers_uv:
                return MSG_PLACE_HOLES
        return ""

    def candidate_document(self) -> PartDocument:
        """A copy of the document with the candidate in place (appended when new; a hole placed by clicking also
        gets its position sketch inserted before it)."""
        work = self.base_document()
        cand = _copy_feature(self.feature)
        cand.suppressed = False  # a suppressed feature is previewed as if active (it stays suppressed on OK)
        if self.is_new:
            placed = self.placement_sketch()
            if placed is not None:
                work.features.append(placed)
            work.features.append(cand)
        else:
            work.features[self.index] = cand
        return work

    def update(self, **fields: Any) -> PreviewResult:
        """Apply ``fields`` (see ``set_fields``), rebuild the copy with the candidate and report the result.

        ``ok`` is the candidate's own success; downstream features that build in the document but fail after this
        change are listed in ``downstream_failures`` and in ``message``. Never raises for a failing build.
        """
        if fields:
            self.set_fields(**fields)
        f = self.feature
        if (
            isinstance(f, ExtrudeFeature)
            and f.extent == ExtrudeExtent.THROUGH_ALL
            and f.operation == OperationType.NEW_BODY
        ):
            res = PreviewResult(
                False, f"{f.name}: Through All needs an existing body to go through; choose Add or Cut.", None, None
            )
            self.last_preview = res
            return res
        work = self.candidate_document()
        try:
            build = work.rebuild()
        except Exception as exc:  # the rebuild catches feature errors itself; this is a last resort
            # (e.g. a cut that removes the whole body leaves an empty result the shape analysis rejects)
            res = PreviewResult(False, f"{self.feature.name}: the model could not be rebuilt ({exc})", None, None)
            self.last_preview = res
            return res
        statuses = {s.feature_id: s for s in build.feature_statuses}
        st = statuses.get(self.feature.id)
        ok = bool(st is not None and st.success and not st.skipped)
        parts: list[str] = []
        missing = self.missing_input()
        if missing:
            ok = False
            parts.append(missing)  # what to do next, instead of the build error it causes
        elif st is None:
            parts.append(f"{self.feature.name}: not built")
        elif st.skipped:
            parts.append(f"{self.feature.name} is suppressed")
        elif not st.success:
            parts.append(f"{self.feature.name}: {st.message}")
        warning = str(getattr(st, "warning", "") or "") if st is not None else ""
        downstream: list[str] = []
        downstream_warn: list[str] = []
        if not self.is_new:
            for feat in work.features[self.index + 1 :]:
                new_st = statuses.get(feat.id)
                old_st = self.baseline.get(feat.id)
                if new_st is None or new_st.skipped:
                    continue
                if new_st.success:
                    w_new = str(getattr(new_st, "warning", "") or "")
                    w_old = str(getattr(old_st, "warning", "") or "") if old_st is not None else ""
                    if w_new and w_new != w_old:
                        downstream_warn.append(f"{feat.name}: {w_new}")
                    continue
                if old_st is not None and not old_st.success and not old_st.skipped:
                    continue  # already failing before this change
                downstream.append(f"{feat.name} fails after this change: {new_st.message}")
        parts.extend(downstream)
        res = PreviewResult(
            ok=ok,
            message="\n".join(parts),
            shape=build.shape,
            feature_status=st,
            warning=warning,
            downstream_failures=downstream,
            build=build,
            downstream_warnings=downstream_warn,
        )
        self.last_preview = res
        return res

    # -- finish -----------------------------------------------------------------------------------------------------

    def commit(self, doc: PartDocument) -> tuple[str, str]:
        """Write the candidate into ``doc`` (appended when new, replaced in place when edited) and return
        (feature id, undo label): "Add Extrude 2" / "Edit Extrude 2". The caller rebuilds and records undo.
        A hole placed by clicking also adds its position sketch (before the hole; the same undo step).
        ``ValueError`` with the ``missing_input`` text (nothing written) while edges / a face / centres are missing."""
        if self.closed:
            raise RuntimeError("The feature session is closed")
        missing = self.missing_input()
        if missing:
            raise ValueError(missing)  # nothing to commit yet (no edges / no face / no centres)
        cand = _copy_feature(self.feature)
        if isinstance(cand, ExtrudeFeature) and cand.extent != ExtrudeExtent.UP_TO_FACE:
            cand.up_to_face = None  # no stale hidden reference
        if self.is_new:
            if doc.get_feature(cand.id) is not None:
                raise ValueError(f"Feature id {cand.id!r} already exists")
            placed = self.placement_sketch()
            if placed is not None:
                if doc.get_feature(placed.id) is not None:
                    raise ValueError(f"Feature id {placed.id!r} already exists")
                doc.add_feature(placed)
            doc.add_feature(cand)
            label = f"Add {cand.name}"
        else:
            old = doc.get_feature(cand.id)
            if old is None:
                raise KeyError(f"Feature {cand.id!r} is no longer in the document")
            doc.features[doc.features.index(old)] = cand
            label = f"Edit {cand.name}"
        self.closed = True
        return cand.id, label

    def cancel(self) -> None:
        """Drop the candidate (the document was never touched)."""
        self.closed = True
