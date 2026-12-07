"""GUI-free editing of solid features (Phase 3B): the Extrude / Revolve panel's model.

``SolidFeatureSession`` works on a copy of the document: every change of the candidate feature rebuilds the copy
(new feature: appended at the end; edited feature: replaced in place, same id, so downstream features rebuild) and
reports a ``PreviewResult`` (the candidate's status message, a warning, any downstream feature that newly fails,
the whole-model shape for the preview). Nothing touches the real document until ``commit``.

Helpers for the viewport: ``axis_choices`` (revolve axes of a sketch), ``drag_distance`` (the depth arrow: the
signed distance along an axis of the point closest to the view ray through a pixel), ``arrow_hit`` (is a pixel on
the arrow?), ``sketch_profile_anchor`` (where the arrow starts), ``describe_face_ref`` (labels of face links).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.TopoDS import TopoDS_Shape

from cad_core.modeling.document import BuildResult, FeatureBuildStatus, PartDocument
from cad_core.modeling.features import (
    ExtrudeDirection,
    ExtrudeExtent,
    ExtrudeFeature,
    Feature,
    OperationType,
    RevolveFeature,
    SketchFeature,
    feature_from_dict,
)
from cad_core.modeling.references import FaceRef
from cad_core.sketch.commands import pretty_id
from cad_core.sketch.editor import entity_polyline
from cad_core.sketch.entities import SketchLine
from cad_core.sketch.picking import CameraState, pixel_ray, world_to_display
from cad_core.sketch.wire_builder import sketch_to_faces
from cad_core.units import Angle, Length

SOLID_KINDS = ("extrude", "revolve")
DEFAULT_EXTRUDE_MM = 10.0
DEFAULT_REVOLVE_DEG = 360.0
MIN_DISTANCE_MM = 0.01

#: Face roles in words (see cad_core/modeling/references.py)
FACE_ROLE_LABELS: dict[str, str] = {
    "end_cap": "end cap",
    "start_cap": "start cap",
    "side": "side face",
    "revolve_start": "start face",
    "revolve_end": "end face",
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
    """The next free (id, name): ``ext_N`` / "Extrude N" or ``rev_N`` / "Revolve N"."""
    prefix, word, cls = ("ext", "Extrude", ExtrudeFeature) if kind == "extrude" else ("rev", "Revolve", RevolveFeature)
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


def _copy_feature(feat: Feature) -> Feature:
    return feature_from_dict(feat.to_dict())


class SolidFeatureSession:
    """Create (on ``sketch_id``) or edit (``feature_id``) an Extrude / Revolve on a copy of ``doc``."""

    def __init__(
        self,
        doc: PartDocument,
        kind: str,
        *,
        sketch_id: str | None = None,
        feature_id: str | None = None,
    ) -> None:
        if kind not in SOLID_KINDS:
            raise ValueError(f"Unknown solid feature kind {kind!r} (expected one of {SOLID_KINDS})")
        self.kind = kind
        self._base: dict[str, Any] = doc.to_dict()
        self.closed = False
        self.last_preview: PreviewResult | None = None
        base_doc = PartDocument.from_dict(self._base)
        self._main_body = "Main"
        if feature_id is not None:
            old = base_doc.get_feature(feature_id)
            want = ExtrudeFeature if kind == "extrude" else RevolveFeature
            if not isinstance(old, want):
                raise KeyError(f"{feature_id!r} is not a {kind} feature")
            self.is_new = False
            self.index = base_doc.features.index(old)
            self.feature: ExtrudeFeature | RevolveFeature = _copy_feature(old)  # type: ignore[assignment]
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
        self._face_sketch = isinstance(sk_of, SketchFeature) and sk_of.face_ref is not None
        self.direction_chosen = not self.is_new
        self._auto_reversed = False
        self._new_body_name = _next_body_name(base_doc)
        if not self.is_new and self.feature.operation == OperationType.NEW_BODY:
            self._new_body_name = self.feature.body_name

    # -- queries ----------------------------------------------------------------------------------------------------

    @property
    def feature_id(self) -> str:
        return self.feature.id

    @property
    def sketch_id(self) -> str:
        return self.feature.sketch_id

    @property
    def dirty(self) -> bool:
        """The candidate differs from what the document has (a new feature is always a change)."""
        return self.is_new or self.feature.to_dict() != self._original

    def base_document(self) -> PartDocument:
        """A fresh copy of the document as it was when the session started."""
        return PartDocument.from_dict(self._base)

    def sketch_feature(self) -> SketchFeature:
        sk = self.base_document().get_feature(self.feature.sketch_id)
        if not isinstance(sk, SketchFeature):
            raise KeyError(f"Sketch {self.feature.sketch_id!r} not found")
        return sk

    def axis_choices(self) -> list[AxisChoice]:
        return axis_choices(self.sketch_feature())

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
        for key, value in fields.items():
            if key == "axis":
                if not isinstance(f, RevolveFeature):
                    raise TypeError("axis applies to a revolve")
                choice: AxisChoice = value
                f.axis_ref = choice.axis_ref
                f.axis_origin_2d = (float(choice.origin_2d[0]), float(choice.origin_2d[1]))
                f.axis_dir_2d = (float(choice.dir_2d[0]), float(choice.dir_2d[1]))
            elif key == "distance":
                f.distance = value if isinstance(value, Length) else Length.from_mm(float(value))  # type: ignore[union-attr]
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
            if f.extent == ExtrudeExtent.UP_TO_FACE and f.direction == ExtrudeDirection.SYMMETRIC:
                f.direction = ExtrudeDirection.NORMAL  # up to a face: the side is the face's, never both
            if not self.direction_chosen and self._face_sketch:
                if f.operation == OperationType.CUT and f.direction == ExtrudeDirection.NORMAL:
                    f.direction = ExtrudeDirection.REVERSE  # into the body
                    self._auto_reversed = True
                elif f.operation != OperationType.CUT and self._auto_reversed:
                    f.direction = ExtrudeDirection.NORMAL
                    self._auto_reversed = False

    def candidate_document(self) -> PartDocument:
        """A copy of the document with the candidate in place (appended when new)."""
        work = self.base_document()
        cand = _copy_feature(self.feature)
        cand.suppressed = False  # a suppressed feature is previewed as if active (it stays suppressed on OK)
        if self.is_new:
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
        if st is None:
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
        (feature id, undo label): "Add Extrude 2" / "Edit Extrude 2". The caller rebuilds and records undo."""
        if self.closed:
            raise RuntimeError("The feature session is closed")
        cand = _copy_feature(self.feature)
        if isinstance(cand, ExtrudeFeature) and cand.extent != ExtrudeExtent.UP_TO_FACE:
            cand.up_to_face = None  # no stale hidden reference
        if self.is_new:
            if doc.get_feature(cand.id) is not None:
                raise ValueError(f"Feature id {cand.id!r} already exists")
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
