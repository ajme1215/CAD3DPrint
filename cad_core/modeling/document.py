"""Parametric PartDocument managing the feature history tree and rebuilds."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from OCP.TopoDS import TopoDS_Shape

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
from cad_core.modeling.references import FaceRef
from cad_core.modeling.solid_ops import extrude_profile, revolve_profile
from cad_core.sketch.wire_builder import sketch_to_faces
from cad_core.units import Angle, DocumentUnits, Length


@dataclass(frozen=True, slots=True)
class FeatureBuildStatus:
    feature_id: str
    success: bool
    skipped: bool
    message: str
    elapsed_ms: float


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
        """Deterministically evaluate every feature in order from scratch."""
        t0 = time.perf_counter()
        sketches: dict[str, SketchFeature] = {}
        bodies: dict[str, TopoDS_Shape] = {}
        active_body_name: str | None = None
        statuses: list[FeatureBuildStatus] = []

        for feat in self.features:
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

            try:
                if isinstance(feat, SketchFeature):
                    solve_res = feat.sketch.solve()
                    if not solve_res.is_valid:
                        raise ValueError(solve_res.message)
                    sketches[feat.id] = feat
                    msg = f"Solved ({solve_res.status.value}, DOF={solve_res.dof})"

                elif isinstance(feat, ExtrudeFeature):
                    sk_feat = sketches.get(feat.sketch_id)
                    if sk_feat is None:
                        raise KeyError(f"Sketch '{feat.sketch_id}' not found or suppressed")
                    faces = sketch_to_faces(sk_feat.sketch, sk_feat.plane)
                    up_to_plane = None
                    if feat.extent == ExtrudeExtent.UP_TO_FACE and feat.up_to_face is not None:
                        up_to_plane = feat.up_to_face.fallback_plane  # interface skeleton; S2 resolves links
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
                    msg = f"Extruded {feat.distance.mm:.3f} mm ({feat.operation.value})"

                elif isinstance(feat, RevolveFeature):
                    sk_feat = sketches.get(feat.sketch_id)
                    if sk_feat is None:
                        raise KeyError(f"Sketch '{feat.sketch_id}' not found or suppressed")
                    faces = sketch_to_faces(sk_feat.sketch, sk_feat.plane)
                    tool_shape = revolve_profile(
                        faces,
                        sk_feat.plane,
                        feat.axis_origin_2d,
                        feat.axis_dir_2d,
                        feat.angle.degrees,
                        feat.direction,
                    )
                    active_body_name = self._apply_body_op(
                        bodies, feat.body_name, feat.operation, tool_shape
                    )
                    msg = f"Revolved {feat.angle.degrees:.2f} deg ({feat.operation.value})"

                elif isinstance(feat, FilletFeature):
                    target = bodies.get(feat.body_name)
                    if target is None:
                        raise KeyError(f"Body '{feat.body_name}' not found")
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
                        raise KeyError(f"Body '{feat.body_name}' not found")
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
                        raise KeyError(f"Target body '{feat.target_body}' not found")
                    if tool is None:
                        raise KeyError(f"Tool body '{feat.tool_body}' not found")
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

                statuses.append(
                    FeatureBuildStatus(
                        feature_id=feat.id,
                        success=True,
                        skipped=False,
                        message=msg,
                        elapsed_ms=(time.perf_counter() - ft0) * 1000.0,
                    )
                )
            except Exception as exc:
                statuses.append(
                    FeatureBuildStatus(
                        feature_id=feat.id,
                        success=False,
                        skipped=False,
                        message=str(exc),
                        elapsed_ms=(time.perf_counter() - ft0) * 1000.0,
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
        result = BuildResult(
            shape=final_shape,
            bodies=bodies,
            metrics=metrics,
            feature_statuses=statuses,
            total_elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
        self.last_build = result
        return result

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
                raise ValueError(f"Cannot cut from non-existent body '{body_name}'")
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
