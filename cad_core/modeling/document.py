"""Parametric PartDocument managing the feature history tree and rebuilds."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from OCP.TopoDS import TopoDS_Face, TopoDS_Shape

from cad_core.modeling.features import (
    BooleanFeature,
    BooleanOp,
    ChamferFeature,
    ExtrudeExtent,
    ExtrudeFeature,
    Feature,
    FilletFeature,
    OperationType,
    RevolveFeature,
    SketchFeature,
    feature_from_dict,
)
from cad_core.modeling.operations import (
    ShapeMetrics,
    analyze_shape,
    apply_chamfer,
    apply_fillet,
    boolean_common,
    boolean_cut,
    boolean_fuse,
    select_edges,
)
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import (
    FaceMatcher,
    FaceRef,
    extrude_face_matchers,
    find_descriptor,
    identify_faces,
    resolve_plane,
    revolve_face_matchers,
)
from cad_core.modeling.solid_ops import extrude_profile, revolve_profile
from cad_core.sketch.entities import SketchLine
from cad_core.sketch.wire_builder import sketch_to_faces
from cad_core.units import Angle, DocumentUnits, Length

_log = logging.getLogger(__name__)

_FEATURE_KINDS: dict[type, str] = {
    SketchFeature: "sketch",
    ExtrudeFeature: "extrude",
    RevolveFeature: "revolve",
    FilletFeature: "fillet",
    ChamferFeature: "chamfer",
    BooleanFeature: "boolean",
}


def _feature_kind(feat: Any) -> str:
    return _FEATURE_KINDS.get(type(feat), "feature")


def _generic_failure_message(feat: Any, exc: BaseException) -> str:
    """Short plain message for an unexpected (non-``FeatureError``) failure; the details go to the log."""
    detail = str(exc).strip().strip("'\"") or type(exc).__name__
    if len(detail) > 120:
        detail = detail[:117] + "..."
    kind = _feature_kind(feat)
    if kind == "sketch":
        return f"Could not solve this sketch ({detail})"
    return f"OpenCascade could not build this {kind} ({detail})"


@dataclass(frozen=True, slots=True)
class FeatureBuildStatus:
    feature_id: str
    success: bool
    skipped: bool
    message: str
    elapsed_ms: float
    # Phase 3B: set when the feature built but not as asked, e.g. a sketch that cannot follow its face and uses the
    # last known plane (the same text is also appended to ``message``)
    warning: str = ""


@dataclass(slots=True)
class BuildResult:
    shape: TopoDS_Shape | None
    bodies: dict[str, TopoDS_Shape]
    metrics: ShapeMetrics | None
    feature_statuses: list[FeatureBuildStatus]
    total_elapsed_ms: float
    # Phase 3B: face index in ``shape`` -> the linked reference of the face (only faces whose producing feature
    # could be identified; see cad_core/modeling/references.py)
    face_refs: dict[int, FaceRef] = field(default_factory=dict)

    def face_ref(self, face_index: int) -> FaceRef | None:
        """The linked reference of face ``face_index`` of ``shape``, or None when it is not identified."""
        return self.face_refs.get(face_index)

    @property
    def success(self) -> bool:
        return self.shape is not None and all(s.success or s.skipped for s in self.feature_statuses)


@dataclass
class PartDocument:
    """Top-level parametric CAD part holding units, feature tree, and JSON I/O."""

    name: str = "Untitled Part"
    units: DocumentUnits = field(default_factory=DocumentUnits)
    features: list[Feature] = field(default_factory=list)
    last_build: BuildResult | None = None

    def add_feature(self, feature: Feature) -> Feature:
        self.features.append(feature)
        return feature

    def get_feature(self, feature_id: str) -> Feature | None:
        for f in self.features:
            if f.id == feature_id:
                return f
        return None

    def remove_feature(self, feature_id: str) -> bool:
        for i, f in enumerate(self.features):
            if f.id == feature_id:
                self.features.pop(i)
                return True
        return False

    def set_suppressed(self, feature_id: str, suppressed: bool) -> bool:
        feat = self.get_feature(feature_id)
        if feat is None:
            return False
        feat.suppressed = suppressed
        return True

    def update_sketch_dimension(self, sketch_id: str, dim_name_or_id: str, value: Length | Angle | float) -> bool:
        feat = self.get_feature(sketch_id)
        if not isinstance(feat, SketchFeature):
            return False
        return feat.sketch.set_dimension(dim_name_or_id, value)

    def rebuild(self) -> BuildResult:
        """Deterministically evaluate every feature in order from scratch.

        Phase 3B: sketches with a linked ``face_ref`` (and Up-to-Face extrudes) follow their face: the plane is
        re-derived from the producing feature's current parameters (``feat.plane`` is updated), falling back to the
        reference's last known plane with a warning when the producer is gone / later / suppressed / failed. After the
        build, ``BuildResult.face_refs`` names the producing feature of every identified planar face.
        """
        t0 = time.perf_counter()
        sketches: dict[str, SketchFeature] = {}
        bodies: dict[str, TopoDS_Shape] = {}
        active_body_name: str | None = None
        statuses: list[FeatureBuildStatus] = []
        index_of = {f.id: i for i, f in enumerate(self.features)}
        built_ok: set[str] = set()
        # extrude / revolve id -> descriptors of its faces (only features that built), in history order
        descriptors: dict[str, list[FaceMatcher]] = {}

        for idx, feat in enumerate(self.features):
            ft0 = time.perf_counter()
            if feat.suppressed:
                statuses.append(
                    FeatureBuildStatus(
                        feature_id=feat.id,
                        success=True,
                        skipped=True,
                        message="Suppressed",
                        elapsed_ms=(time.perf_counter() - ft0) * 1000.0,
                    )
                )
                continue

            warning = ""
            try:
                if isinstance(feat, SketchFeature):
                    if feat.face_ref is not None:
                        feat.plane, warning = self._resolve_face_ref(feat.face_ref, idx, index_of, built_ok, descriptors)
                    solve_res = feat.sketch.solve()
                    if not solve_res.is_valid:
                        raise FeatureError(solve_res.message)
                    sketches[feat.id] = feat
                    msg = f"Solved ({solve_res.status.value}, DOF={solve_res.dof})"

                elif isinstance(feat, ExtrudeFeature):
                    sk_feat = self._input_sketch(feat.sketch_id, sketches)
                    faces = self._profile_faces(sk_feat)
                    up_to_plane = None
                    if feat.extent == ExtrudeExtent.UP_TO_FACE:
                        if feat.up_to_face is None:
                            raise FeatureError("Up to Face: pick the face to extrude to")
                        up_to_plane, warning = self._resolve_face_ref(
                            feat.up_to_face, idx, index_of, built_ok, descriptors
                        )
                    tool_shape = extrude_profile(
                        faces,
                        sk_feat.plane,
                        distance_mm=feat.distance.mm,
                        direction=feat.direction,
                        extent=feat.extent,
                        draft_deg=feat.draft.degrees,
                        target=bodies.get(feat.body_name),
                        up_to_plane=up_to_plane,
                    )
                    active_body_name = self._apply_body_op(
                        bodies, feat.body_name, feat.operation, tool_shape
                    )
                    descriptors[feat.id] = self._safe_matchers(
                        feat,
                        lambda: extrude_face_matchers(
                            feat.id,
                            sk_feat.sketch,
                            sk_feat.plane,
                            faces,
                            distance_mm=feat.distance.mm,
                            direction=feat.direction,
                            extent=feat.extent,
                            draft_deg=feat.draft.degrees,
                            up_to_plane=up_to_plane,
                        ),
                    )
                    if feat.extent == ExtrudeExtent.THROUGH_ALL:
                        msg = f"Extruded through all ({feat.operation.value})"
                    elif feat.extent == ExtrudeExtent.UP_TO_FACE:
                        msg = f"Extruded up to face ({feat.operation.value})"
                    else:
                        msg = f"Extruded {feat.distance.mm:.3f} mm ({feat.operation.value})"

                elif isinstance(feat, RevolveFeature):
                    sk_feat = self._input_sketch(feat.sketch_id, sketches)
                    faces = self._profile_faces(sk_feat)
                    axis_origin_2d, axis_dir_2d = feat.axis_origin_2d, feat.axis_dir_2d
                    if feat.axis_ref:
                        axis_origin_2d, axis_dir_2d = self._axis_from_line(sk_feat, feat.axis_ref)
                    tool_shape = revolve_profile(
                        faces,
                        sk_feat.plane,
                        axis_origin_2d,
                        axis_dir_2d,
                        feat.angle.degrees,
                        feat.direction,
                    )
                    active_body_name = self._apply_body_op(
                        bodies, feat.body_name, feat.operation, tool_shape
                    )
                    descriptors[feat.id] = self._safe_matchers(
                        feat,
                        lambda: revolve_face_matchers(
                            feat.id,
                            sk_feat.plane,
                            faces,
                            axis_origin_2d,
                            axis_dir_2d,
                            feat.angle.degrees,
                            feat.direction,
                        ),
                    )
                    msg = f"Revolved {feat.angle.degrees:.2f} deg ({feat.operation.value})"

                elif isinstance(feat, FilletFeature):
                    target = bodies.get(feat.body_name)
                    if target is None:
                        raise FeatureError(f"Body '{feat.body_name}' not found")
                    edges = select_edges(
                        target,
                        feat.edge_selector,
                        explicit_indices=feat.edge_indices,
                        z_mm=feat.z_plane.mm if feat.z_plane is not None else None,
                    )
                    bodies[feat.body_name] = apply_fillet(target, edges, feat.radius.mm)
                    active_body_name = feat.body_name
                    msg = f"Filleted {len(edges)} edge(s) at R={feat.radius.mm:.3f} mm"

                elif isinstance(feat, ChamferFeature):
                    target = bodies.get(feat.body_name)
                    if target is None:
                        raise FeatureError(f"Body '{feat.body_name}' not found")
                    edges = select_edges(
                        target,
                        feat.edge_selector,
                        explicit_indices=feat.edge_indices,
                        z_mm=feat.z_plane.mm if feat.z_plane is not None else None,
                    )
                    bodies[feat.body_name] = apply_chamfer(target, edges, feat.distance.mm)
                    active_body_name = feat.body_name
                    msg = f"Chamfered {len(edges)} edge(s) at {feat.distance.mm:.3f} mm"

                elif isinstance(feat, BooleanFeature):
                    target = bodies.get(feat.target_body)
                    tool = bodies.get(feat.tool_body)
                    if target is None:
                        raise FeatureError(f"Target body '{feat.target_body}' not found")
                    if tool is None:
                        raise FeatureError(f"Tool body '{feat.tool_body}' not found")
                    if feat.op == BooleanOp.UNION:
                        bodies[feat.target_body] = boolean_fuse(target, tool)
                    elif feat.op == BooleanOp.DIFFERENCE:
                        bodies[feat.target_body] = boolean_cut(target, tool)
                    elif feat.op == BooleanOp.INTERSECTION:
                        bodies[feat.target_body] = boolean_common(target, tool)
                    if not feat.keep_tool and feat.tool_body != feat.target_body:
                        bodies.pop(feat.tool_body, None)
                    active_body_name = feat.target_body
                    msg = f"Boolean {feat.op.value} ({feat.target_body}, {feat.tool_body})"

                else:
                    raise TypeError(f"Unsupported feature type: {type(feat)}")

                built_ok.add(feat.id)
                statuses.append(
                    FeatureBuildStatus(
                        feature_id=feat.id,
                        success=True,
                        skipped=False,
                        message=f"{msg} - {warning}" if warning else msg,
                        elapsed_ms=(time.perf_counter() - ft0) * 1000.0,
                        warning=warning,
                    )
                )
            except Exception as exc:
                if isinstance(exc, FeatureError):
                    message = str(exc)
                else:
                    _log.warning("Rebuild: %s '%s' (%s) failed", _feature_kind(feat), feat.name, feat.id, exc_info=True)
                    message = _generic_failure_message(feat, exc)
                statuses.append(
                    FeatureBuildStatus(
                        feature_id=feat.id,
                        success=False,
                        skipped=False,
                        message=message,
                        elapsed_ms=(time.perf_counter() - ft0) * 1000.0,
                        warning=warning,
                    )
                )

        final_shape: TopoDS_Shape | None = None
        if active_body_name and active_body_name in bodies:
            final_shape = bodies[active_body_name]
        elif bodies:
            # Fuse remaining bodies if multiple exist
            all_b = list(bodies.values())
            final_shape = all_b[0]
            for b in all_b[1:]:
                final_shape = boolean_fuse(final_shape, b)

        metrics = analyze_shape(final_shape) if final_shape is not None else None
        face_refs: dict[int, FaceRef] = {}
        if final_shape is not None and descriptors:
            matchers = [m for fid in (f.id for f in self.features) for m in descriptors.get(fid, [])]
            try:
                face_refs = identify_faces(final_shape, matchers)
            except Exception:  # provenance must never break a rebuild
                _log.warning("Rebuild: face provenance failed", exc_info=True)
        result = BuildResult(
            shape=final_shape,
            bodies=bodies,
            metrics=metrics,
            feature_statuses=statuses,
            total_elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            face_refs=face_refs,
        )
        self.last_build = result
        return result

    # ------------------------------------------------------------------
    # Rebuild helpers (Phase 3B)
    # ------------------------------------------------------------------

    def _input_sketch(self, sketch_id: str, sketches: dict[str, SketchFeature]) -> SketchFeature:
        """The solved input sketch of an extrude / revolve, or a ``FeatureError`` naming it."""
        sk_feat = sketches.get(sketch_id)
        if sk_feat is None:
            ref = self.get_feature(sketch_id)
            name = ref.name if ref is not None else sketch_id
            raise FeatureError(f"Sketch '{name}' is missing, suppressed or failed")
        return sk_feat

    @staticmethod
    def _profile_faces(sk_feat: SketchFeature) -> list[TopoDS_Face]:
        """The sketch's closed profiles as planar faces; a sketch problem becomes a ``FeatureError``."""
        try:
            return sketch_to_faces(sk_feat.sketch, sk_feat.plane)
        except FeatureError:
            raise
        except ValueError as exc:
            raise FeatureError(f"Sketch '{sk_feat.name}': {exc}") from exc

    @staticmethod
    def _axis_from_line(sk_feat: SketchFeature, line_id: str) -> tuple[tuple[float, float], tuple[float, float]]:
        """Revolve axis (origin, direction) in sketch coordinates from a line of the solved sketch."""
        ent = sk_feat.sketch.entities.get(line_id)
        if ent is None:
            raise FeatureError(f"Revolve axis: line '{line_id}' is not in sketch '{sk_feat.name}'")
        if not isinstance(ent, SketchLine):
            raise FeatureError(f"Revolve axis: '{line_id}' in sketch '{sk_feat.name}' is not a line")
        p0 = sk_feat.sketch.points.get(ent.start_id)
        p1 = sk_feat.sketch.points.get(ent.end_id)
        if p0 is None or p1 is None:
            raise FeatureError(f"Revolve axis: line '{line_id}' in sketch '{sk_feat.name}' has a missing point")
        dx, dy = p1.x - p0.x, p1.y - p0.y
        if dx * dx + dy * dy <= 1e-18:
            raise FeatureError(f"Revolve axis: line '{line_id}' in sketch '{sk_feat.name}' has zero length")
        return (p0.x, p0.y), (dx, dy)

    @staticmethod
    def _safe_matchers(feat: Feature, make: Callable[[], list[FaceMatcher]]) -> list[FaceMatcher]:
        """Face descriptors of a built feature; a failure only loses its face references (logged)."""
        try:
            return make()
        except Exception:
            _log.warning("Rebuild: no face descriptors for '%s' (%s)", feat.name, feat.id, exc_info=True)
            return []

    def _resolve_face_ref(
        self,
        ref: FaceRef,
        idx: int,
        index_of: dict[str, int],
        built_ok: set[str],
        descriptors: dict[str, list[FaceMatcher]],
    ) -> tuple[SketchPlane, str]:
        """(plane, warning) for a face reference used by feature number ``idx`` of the tree.

        Linked: the producer's current descriptor plane (``resolve_plane``); the producer must come earlier in the
        tree and have built. Otherwise, and for ``FaceRef.fixed``, the reference's ``fallback_plane`` (a warning
        for a linked reference that cannot be followed).
        """
        if not ref.is_linked:
            return ref.fallback_plane, ""
        producer = self.get_feature(ref.feature_id)
        if producer is None:
            reason = f"the feature that made it ('{ref.feature_id}') was deleted"
        elif index_of.get(producer.id, idx) >= idx:
            reason = f"{producer.name} comes after it in the history"
        elif producer.suppressed:
            reason = f"{producer.name} is suppressed"
        elif producer.id not in built_ok:
            reason = f"{producer.name} failed"
        else:
            desc = find_descriptor(descriptors.get(producer.id, []), ref.role, ref.entity_id)
            if desc is not None:
                return resolve_plane(ref.fallback_plane, desc.plane), ""
            reason = f"{producer.name} no longer has that face"
        return ref.fallback_plane, f"Not following its face: {reason} - using the last known plane"

    @staticmethod
    def _apply_body_op(
        bodies: dict[str, TopoDS_Shape],
        body_name: str,
        operation: OperationType,
        tool_shape: TopoDS_Shape,
    ) -> str:
        existing = bodies.get(body_name)
        if operation == OperationType.NEW_BODY or existing is None:
            if operation == OperationType.CUT and existing is None:
                raise FeatureError(f"Cannot cut from non-existent body '{body_name}'")
            bodies[body_name] = tool_shape
        elif operation == OperationType.ADD:
            bodies[body_name] = boolean_fuse(existing, tool_shape)
        elif operation == OperationType.CUT:
            bodies[body_name] = boolean_cut(existing, tool_shape)
        return body_name

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "cad3dprint.project.v1",
            "name": self.name,
            "units": self.units.to_dict(),
            "features": [f.to_dict() for f in self.features],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PartDocument:
        return cls(
            name=str(data.get("name", "Untitled Part")),
            units=DocumentUnits.from_dict(data.get("units", {})),
            features=[feature_from_dict(fd) for fd in data.get("features", [])],
        )

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> PartDocument:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
