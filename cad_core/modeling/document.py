"""Parametric PartDocument managing the feature history tree and rebuilds."""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any, Callable

from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.TopoDS import TopoDS_Face, TopoDS_Shape

from cad_core.files import replacing
from cad_core.modeling.features import (
    BooleanFeature,
    BooleanOp,
    ChamferFeature,
    CircularPatternFeature,
    EdgeSelector,
    ExtrudeExtent,
    ExtrudeFeature,
    Feature,
    FilletFeature,
    HoleFeature,
    LinearPatternFeature,
    MeasureFeature,
    MirrorFeature,
    OperationType,
    PlaneFeature,
    RevolveFeature,
    ShellFeature,
    SketchFeature,
    TextFeature,
    MoveFeature,
    ThreadFeature,
    feature_from_dict,
)
from cad_core.modeling.operations import (
    ShapeMetrics,
    _volume,
    analyze_shape,
    apply_chamfer,
    apply_fillet,
    boolean_common,
    boolean_cut,
    boolean_fuse,
    get_indexed_faces,
    select_edges,
)
from cad_core.modeling.copy_ops import (
    CopyResult,
    ToolStep,
    axis_of,
    circular_moves,
    copy_body,
    copy_steps,
    linear_moves,
    mirror_move,
    move_of,
    moved,
    moved_step,
    reach_box,
    reach_mm,
)
from cad_core.modeling.edge_refs import EdgeRef, describe_edge_ref, resolve_edge_refs
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.face_picks import FacePick, find_face
from cad_core.modeling.hole_ops import build_hole, copied_misfits
from cad_core.modeling.measure import Measurement, measure
from cad_core.modeling.moved_parts import MovedParts, beside, change_picks, note_plane, plane_now, put_at, without_step
from cad_core.modeling.placement import Placement, Places, Put, carry, moved_since
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.references import (
    FaceMatcher,
    FaceRef,
    extrude_face_matchers,
    find_matcher,
    identify_faces,
    plane_matcher,
    revolve_face_matchers,
)
from cad_core.modeling.shell_ops import apply_shell
from cad_core.modeling.size_links import SizeLinks
from cad_core.modeling.solid_ops import extrude_profile, revolve_profile
from cad_core.modeling.text_ops import apply_text
from cad_core.modeling.thread_ops import apply_thread, beside_thread, follow_sketch
from cad_core.sketch.entities import SketchLine
from cad_core.sketch.wire_builder import sketch_to_faces
from cad_core.units import Angle, DocumentUnits, Length

_log = logging.getLogger(__name__)

#: Larger numbers (mm, degrees, counts) in a file are damage, not a part
MAX_NUMBER = 1e7

_FEATURE_KINDS: dict[type, str] = {
    SketchFeature: "sketch",
    ExtrudeFeature: "extrude",
    RevolveFeature: "revolve",
    FilletFeature: "fillet",
    ChamferFeature: "chamfer",
    BooleanFeature: "boolean",
    HoleFeature: "hole",
    MeasureFeature: "measurement",
    MoveFeature: "move",
    MirrorFeature: "mirror",
    LinearPatternFeature: "linear pattern",
    CircularPatternFeature: "circular pattern",
    ShellFeature: "shell",
    PlaneFeature: "plane",
    TextFeature: "text",
    ThreadFeature: "thread",
}


def _is_empty(shape: TopoDS_Shape | None) -> bool:
    """True for a null shape or one without any face (e.g. a cut that removed everything)."""
    return shape is None or shape.IsNull() or not get_indexed_faces(shape)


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
    # could be identified; see cad_core/modeling/references.py). Exposed as the ``face_refs`` property below: when
    # ``face_refs`` is not given, it is computed on first use from ``face_ref_source`` (rebuilds stay fast when no
    # one asks).
    face_refs: InitVar[dict[int, FaceRef] | None] = None
    face_ref_source: Callable[[], dict[int, FaceRef]] | None = field(default=None, repr=False, compare=False)
    # Phase 3B run 2: feature id -> the face matchers of every extrude / revolve that built (history order), so a
    # caller can move pick-time positions with their faces (``edge_refs.resolve_edge_refs`` on ``shape``)
    face_matchers: dict[str, list[FaceMatcher]] = field(default_factory=dict, repr=False, compare=False)
    # Stage 2: measure feature id -> its result (only the ones that could be measured)
    measurements: dict[str, Measurement] = field(default_factory=dict, repr=False, compare=False)
    # Stage 2: feature id -> the plane it uses (mirror, text) or makes (offset plane)
    tool_planes: dict[str, SketchPlane] = field(default_factory=dict, repr=False, compare=False)
    # Stage 2: pattern id -> (point, unit direction) of its axis
    tool_axes: dict[str, tuple[Any, Any]] = field(default_factory=dict, repr=False, compare=False)
    #: What the Move steps moved, and where to; and which of the steps each of them went along with
    places: Places = field(default_factory=dict, repr=False, compare=False)
    along: dict[str, tuple[str, ...]] = field(default_factory=dict, repr=False, compare=False)
    #: What each step added or cut, in history order
    tools: dict[str, list[TopoDS_Shape]] = field(default_factory=dict, repr=False, compare=False)
    #: The body that ``shape`` is
    body_name: str = "Main"
    _face_refs: dict[int, FaceRef] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self, face_refs: dict[int, FaceRef] | None) -> None:
        self._face_refs = dict(face_refs) if face_refs is not None else None
        if self._face_refs is None and self.face_ref_source is None:
            self._face_refs = {}

    def _get_face_refs(self) -> dict[int, FaceRef]:
        if self._face_refs is None:
            source, self.face_ref_source = self.face_ref_source, None
            try:
                self._face_refs = source() if source is not None else {}
            except Exception:  # provenance must never break a caller
                _log.warning("Face provenance failed", exc_info=True)
                self._face_refs = {}
        return self._face_refs

    def _set_face_refs(self, value: dict[int, FaceRef]) -> None:
        self._face_refs = dict(value)
        self.face_ref_source = None

    def face_ref(self, face_index: int) -> FaceRef | None:
        """The linked reference of face ``face_index`` of ``shape``, or None when it is not identified."""
        return self.face_refs.get(face_index)

    def put_at(self, face_index: int) -> Put | None:
        """What to remember with something picked on face ``face_index`` of ``shape``: where it has been moved to."""
        assert self.shape is not None
        return put_at(self.shape, face_index, self.face_refs, self.tools, self.places, self.along, self.body_name)

    @property
    def success(self) -> bool:
        return self.shape is not None and all(s.success or s.skipped for s in self.feature_statuses)


# ``face_refs`` is an init-only argument of the dataclass and a lazy property of the instances.
BuildResult.face_refs = property(  # type: ignore[assignment,method-assign]
    BuildResult._get_face_refs, BuildResult._set_face_refs, doc="Face index -> linked FaceRef (computed on first use)."
)


@dataclass
class PartDocument:
    """Top-level parametric CAD part holding units, feature tree, and JSON I/O."""

    name: str = "Untitled Part"
    units: DocumentUnits = field(default_factory=DocumentUnits)
    features: list[Feature] = field(default_factory=list)
    last_build: BuildResult | None = None
    #: Names of sizes and the formulas lengths follow. A rebuild never reads them: the features have plain lengths
    size_links: SizeLinks = field(default_factory=SizeLinks)
    #: The face the part stands on when it is printed (``lay_flat.standing``); None: as it is drawn. A rebuild never reads it
    lay_flat: FacePick | None = None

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
                self.size_links.forget_feature(feature_id)
                self._forget_standing_on(feature_id)
                self._forget_moves_of(feature_id)
                return True
        return False

    def _forget_moves_of(self, feature_id: str) -> None:
        """What was picked on a deleted step stays where it is on the part when a Move changes later."""
        build = self.last_build
        if build is None or not build.along:
            return
        instead = beside(feature_id, build.along, build.body_name)
        for feat in self.features:
            if isinstance(feat, SketchFeature) and feat.face_ref is not None and feat.plane_put is not None:
                if feat.plane_put.of == feature_id:
                    feat.plane, feat.plane_put = plane_now(feat, build.places), Put(instead, build.places.get(instead, Placement()))
            change_picks(feat, lambda pick: without_step(pick, feature_id, build.places, instead))

    def _forget_standing_on(self, feature_id: str) -> None:
        from cad_core.modeling.lay_flat import without_step  # local: lay_flat imports this module

        if self.lay_flat is not None:
            made_of = [f for f in self.features if hasattr(f, "body_name")]
            self.lay_flat = without_step(self.last_build, self.lay_flat, feature_id) if made_of else None  # nothing is left to stand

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
        measurements: dict[str, Measurement] = {}
        tool_planes: dict[str, SketchPlane] = {}
        tool_axes: dict[str, tuple[Any, Any]] = {}
        # what each feature that built added / cut, for mirrors and patterns of it
        steps: dict[str, list[ToolStep]] = {}
        went = MovedParts()  # what the Move steps moved, and where to
        places = went.places

        for idx, feat in enumerate(self.features):
            ft0 = time.perf_counter()
            if isinstance(feat, MoveFeature):  # also when it is switched off or fails: what is picked later then knows of it
                along = went.goes_along(feat)
                self._move_known(along, Placement(), places, descriptors, steps)
            if feat.suppressed:
                went.step_done(feat, built=False)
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
                    last_origin = feat.plane.origin_mm
                    if feat.face_ref is not None:
                        # unresolvable: keep the last resolved plane (``feat.plane``; the pick-time plane in a file
                        # that never resolved)
                        last_plane = plane_now(feat, places)
                        last_origin = last_plane.origin_mm
                        feat.plane, warning = self._follow_face_ref(
                            feat.face_ref, idx, index_of, built_ok, descriptors, places, last_plane, "the last known plane"
                        )
                        note_plane(feat, places)
                    if feat.origin_ref is not None:
                        feat.plane, note = self._measured_from(feat, last_origin, idx, index_of, built_ok, descriptors, places)
                        warning = "; ".join(w for w in (warning, note) if w)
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
                        up_to_plane, warning = self._follow_face_ref(
                            feat.up_to_face,
                            idx,
                            index_of,
                            built_ok,
                            descriptors,
                            places,
                            None,
                            "the plane it was picked on",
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
                    before = bodies.get(feat.body_name)
                    active_body_name = self._apply_body_op(
                        bodies, feat.body_name, feat.operation, tool_shape
                    )
                    if feat.operation == OperationType.ADD and before is not None:
                        if self._adds_nothing(before, bodies[feat.body_name]):
                            note = "It adds nothing: the body already fills its whole place"
                            warning = "; ".join(w for w in (warning, note) if w)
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
                            cut=feat.operation == OperationType.CUT,
                        ),
                    )
                    steps[feat.id] = [self._extrude_step(feat, sk_feat.plane, faces, tool_shape, bodies[feat.body_name])]
                    if feat.extent == ExtrudeExtent.THROUGH_ALL:
                        msg = f"Extruded through all ({feat.operation.value})"
                    elif feat.extent == ExtrudeExtent.UP_TO_FACE:
                        msg = f"Extruded up to face ({feat.operation.value})"
                    elif feat.extent == ExtrudeExtent.TO_POINT:
                        msg = f"Extruded to a point, {feat.distance.mm:.3f} mm high ({feat.operation.value})"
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
                            cut=feat.operation == OperationType.CUT,
                        ),
                    )
                    steps[feat.id] = [ToolStep(feat.operation == OperationType.CUT, tool_shape)]
                    msg = f"Revolved {feat.angle.degrees:.2f} deg ({feat.operation.value})"

                elif isinstance(feat, FilletFeature):
                    target = bodies.get(feat.body_name)
                    if target is None:
                        raise FeatureError(f"Body '{feat.body_name}' not found")
                    edges, warning, labels = self._feature_edges(feat, target, descriptors, places)
                    self._refuse_thread_edges(target, edges)
                    bodies[feat.body_name] = apply_fillet(target, edges, feat.radius.mm, labels)
                    active_body_name = feat.body_name
                    msg = f"Filleted {len(edges)} edge(s) at R={feat.radius.mm:.3f} mm"

                elif isinstance(feat, ChamferFeature):
                    target = bodies.get(feat.body_name)
                    if target is None:
                        raise FeatureError(f"Body '{feat.body_name}' not found")
                    edges, warning, labels = self._feature_edges(feat, target, descriptors, places)
                    self._refuse_thread_edges(target, edges)
                    bodies[feat.body_name] = apply_chamfer(target, edges, feat.distance.mm, labels)
                    active_body_name = feat.body_name
                    msg = f"Chamfered {len(edges)} edge(s) at {feat.distance.mm:.3f} mm"

                elif isinstance(feat, HoleFeature):
                    sk_feat = self._input_sketch(feat.sketch_id, sketches)
                    target = bodies.get(feat.body_name)
                    if target is None:
                        raise FeatureError("A hole needs a body to cut into: extrude or revolve a solid first")
                    hole = build_hole(sk_feat, feat, target, units=self.units)
                    result = boolean_cut(target, hole.tool)
                    if _is_empty(result):
                        what = f"The holes remove the whole body '{feat.body_name}' - nothing would be left"
                        raise FeatureError(f"{what}. {hole.warning}" if hole.warning else what)
                    bodies[feat.body_name] = result
                    active_body_name = feat.body_name
                    warning = hole.warning
                    steps[feat.id] = [self._hole_step(feat, sk_feat, hole.tool, target)]
                    msg = f"Cut {len(hole.centers_2d)} hole(s), diameter {feat.diameter.mm:.3f} mm"

                elif isinstance(feat, BooleanFeature):
                    target = bodies.get(feat.target_body)
                    tool = bodies.get(feat.tool_body)
                    if target is None:
                        raise FeatureError(f"Target body '{feat.target_body}' not found")
                    if tool is None:
                        raise FeatureError(f"Tool body '{feat.tool_body}' not found")
                    if feat.op == BooleanOp.UNION:
                        combined = boolean_fuse(target, tool)
                    elif feat.op == BooleanOp.DIFFERENCE:
                        combined = boolean_cut(target, tool)
                    else:
                        combined = boolean_common(target, tool)
                    if _is_empty(combined):
                        raise FeatureError(
                            f"Boolean {feat.op.value} leaves nothing of body '{feat.target_body}'"
                        )
                    bodies[feat.target_body] = combined
                    if not feat.keep_tool and feat.tool_body != feat.target_body:
                        bodies.pop(feat.tool_body, None)
                    active_body_name = feat.target_body
                    msg = f"Boolean {feat.op.value} ({feat.target_body}, {feat.tool_body})"

                elif isinstance(feat, MeasureFeature):
                    target = self._tool_body(feat, bodies)
                    if not feat.picks:
                        raise FeatureError("Nothing picked: click one or two edges / faces to measure")
                    face_refs = self._face_refs_on(target, descriptors, feat)
                    result = measure([self._find_pick(p, target, face_refs, descriptors, places) for p in feat.picks])
                    measurements[feat.id] = result
                    msg = result.format(self.units)

                elif isinstance(feat, MirrorFeature):
                    target = self._tool_body(feat, bodies)
                    plane, warning = self._follow_face_ref(
                        feat.plane, idx, index_of, built_ok, descriptors, places, None,
                        "the place it was picked at",
                    )
                    tool_planes[feat.id] = plane
                    threads = self._mirrored_threads(feat, self.features[:idx], built_ok)
                    copied = self._copy(feat, target, [mirror_move(plane)], steps)
                    if threads:
                        note = f"the mirrored copy of {', '.join(threads)} turns the wrong way (left-handed): no normal nut or screw fits it"
                        warning = "; ".join(w for w in (warning, note) if w)
                    bodies[feat.body_name] = copied.shape
                    active_body_name = feat.body_name
                    warning = "; ".join(w for w in (warning, copied.warning) if w)
                    msg = f"Mirrored {self._sources_text(feat.sources)}"

                elif isinstance(feat, LinearPatternFeature):
                    target = self._tool_body(feat, bodies)
                    point, way = self._pattern_axis(feat, target, descriptors, places, round_ok=False)
                    tool_axes[feat.id] = (point, way)
                    copied = self._copy(feat, target, linear_moves(way, feat.spacing.mm, feat.count), steps)
                    bodies[feat.body_name] = copied.shape
                    active_body_name = feat.body_name
                    warning = copied.warning
                    msg = f"{feat.count} x {self._sources_text(feat.sources)}, {feat.spacing.mm:.3f} mm apart"

                elif isinstance(feat, CircularPatternFeature):
                    target = self._tool_body(feat, bodies)
                    point, way = self._pattern_axis(feat, target, descriptors, places, round_ok=True)
                    tool_axes[feat.id] = (point, way)
                    copied = self._copy(
                        feat, target, circular_moves(point, way, feat.angle.degrees, feat.count), steps
                    )
                    bodies[feat.body_name] = copied.shape
                    active_body_name = feat.body_name
                    warning = copied.warning
                    msg = f"{feat.count} x {self._sources_text(feat.sources)} over {feat.angle.degrees:g} deg"

                elif isinstance(feat, ShellFeature):
                    target = self._tool_body(feat, bodies)
                    if not feat.picks:
                        raise FeatureError("Click the face(s) to leave open")
                    face_refs = self._face_refs_on(target, descriptors, feat)
                    details = [
                        f'"{f.name}"' for f in self.features[:idx]
                        if isinstance(f, (TextFeature, ThreadFeature)) and f.id in built_ok and f.body_name == feat.body_name
                    ]
                    if details:  # the kernel tries for half a minute and gives up
                        them = "it" if len(details) == 1 else "them"
                        raise FeatureError(
                            f"A part with text or a thread cannot be hollowed: Cancel, delete {', '.join(details)} in Feature History, "
                            f"add the Shell, then add {them} again"
                        )
                    open_faces = [self._find_pick(p, target, face_refs, descriptors, places) for p in feat.picks]
                    rounded_by = [
                        f.name for f in self.features[:idx]
                        if isinstance(f, (FilletFeature, ChamferFeature)) and f.id in built_ok
                        and f.body_name == feat.body_name
                    ]
                    bodies[feat.body_name] = apply_shell(
                        target, open_faces, feat.thickness.mm, rounded_by=rounded_by
                    )
                    active_body_name = feat.body_name
                    msg = f"Hollowed, walls {feat.thickness.mm:.3f} mm, {len(open_faces)} face(s) open"

                elif isinstance(feat, PlaneFeature):
                    base, warning = self._follow_face_ref(
                        feat.base, idx, index_of, built_ok, descriptors, places, None,
                        "the place it was picked at",
                    )
                    tool_planes[feat.id] = base.offset(feat.offset, name=feat.name)
                    descriptors[feat.id] = [plane_matcher(feat.id, tool_planes[feat.id])]
                    msg = f"Plane {feat.offset.mm:.3f} mm from its base"

                elif isinstance(feat, TextFeature):
                    target = self._tool_body(feat, bodies)
                    if feat.face is None:
                        raise FeatureError("Click the flat face for the text")
                    plane, warning = self._follow_face_ref(
                        feat.face, idx, index_of, built_ok, descriptors, places, None,
                        "the place it was picked at",
                    )
                    tool_planes[feat.id] = plane
                    lettered = apply_text(target, feat, plane)
                    bodies[feat.body_name] = lettered.shape
                    active_body_name = feat.body_name
                    steps[feat.id] = [ToolStep(feat.cut, lettered.tool)]
                    warning = "; ".join(w for w in (warning, lettered.warning) if w)
                    msg = f"Text {feat.depth.mm:.3f} mm {'deep' if feat.cut else 'high'}, letters {feat.height.mm:.3f} mm"

                elif isinstance(feat, ThreadFeature):
                    target = self._tool_body(feat, bodies)
                    place = follow_sketch(feat.face, sketches, places) if feat.face is not None else None
                    threaded = apply_thread(target, dataclasses.replace(feat, face=place))
                    bodies[feat.body_name] = threaded.shape
                    active_body_name = feat.body_name
                    steps[feat.id] = [ToolStep(cut, shape) for cut, shape in threaded.steps]
                    warning = threaded.warning
                    where = "in a hole" if threaded.inside else "on a rod"
                    msg = f"{feat.size} thread {where}, {threaded.length_mm:.3f} mm long, gap {feat.gap.mm:.3f} mm"

                elif isinstance(feat, MoveFeature):
                    target = self._tool_body(feat, bodies)
                    move = move_of(feat, target)
                    if not move.stays:
                        bodies[feat.body_name] = moved(target, move.trsf())
                        self._move_known(along, move, places, descriptors, steps)
                    active_body_name = feat.body_name
                    msg = self._move_text(feat)

                else:
                    raise TypeError(f"Unsupported feature type: {type(feat)}")

                built_ok.add(feat.id)
                went.step_done(feat, built=True)
                if feat.id in places and feat.id in descriptors:
                    descriptors[feat.id] = [m.moved(Placement(), places[feat.id]) for m in descriptors[feat.id]]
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
                went.step_done(feat, built=False)
                if isinstance(exc, ValueError):
                    # FeatureError and plain parameter validation ("Extrude distance must be positive, ..."): the
                    # message is meant for the user as is
                    if not isinstance(exc, FeatureError):
                        _log.debug("Rebuild: %s '%s' (%s): %s", _feature_kind(feat), feat.name, feat.id, exc)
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
            try:
                for b in all_b[1:]:
                    final_shape = boolean_fuse(final_shape, b)
            except Exception:  # never raise from a rebuild: show the first body
                _log.warning("Rebuild: could not fuse the bodies for display", exc_info=True)
                final_shape = all_b[0]
        if final_shape is not None and _is_empty(final_shape):
            final_shape = None  # an empty part: no shape, no metrics

        metrics: ShapeMetrics | None = None
        if final_shape is not None:
            try:
                metrics = analyze_shape(final_shape)
            except Exception:  # never raise from a rebuild
                _log.warning("Rebuild: could not measure the result", exc_info=True)
        source = None
        if final_shape is not None and descriptors:
            matchers = [m for fid in (f.id for f in self.features) for m in descriptors.get(fid, [])]
            shape_for_refs = final_shape

            def source() -> dict[int, FaceRef]:
                return identify_faces(shape_for_refs, matchers)

        result = BuildResult(
            shape=final_shape,
            bodies=bodies,
            metrics=metrics,
            feature_statuses=statuses,
            total_elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            face_ref_source=source,
            face_matchers=dict(descriptors),
            measurements=measurements,
            tool_planes=tool_planes,
            tool_axes=tool_axes,
            places=places,
            along=went.along,
            tools={f.id: [step.shape for step in steps[f.id]] for f in self.features if f.id in steps},
            body_name=active_body_name or "Main",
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
            faces = sketch_to_faces(sk_feat.sketch, sk_feat.plane)
        except FeatureError:
            raise
        except ValueError as exc:
            raise FeatureError(f"Sketch '{sk_feat.name}': {exc}") from exc
        if not all(BRepCheck_Analyzer(face).IsValid() for face in faces):
            raise FeatureError(f"Sketch '{sk_feat.name}': the outline cuts itself. Check its sizes")
        return faces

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

    def _feature_edges(
        self, feat: FilletFeature | ChamferFeature, target: TopoDS_Shape, descriptors: dict[str, list[FaceMatcher]], places: Places
    ) -> tuple[list[Any], str, list[str] | None]:
        """(edges of ``target``, warning, edge labels) a fillet / chamfer works on.

        ``PICKED``: its ``edge_refs`` found again on ``target`` (``resolve_edge_refs`` with the face provenance of
        ``target`` from the features built so far); missing edges are skipped with a warning, and none found is a
        ``FeatureError``. Other selectors: ``select_edges`` as before (indices / geometric predicates).

        The labels (``PICKED`` only, else None) name each edge in words, parallel to the edges, so a fillet / chamfer
        that OpenCascade refuses can say which picked edge is the problem.
        """
        if feat.edge_selector != EdgeSelector.PICKED:
            edges = select_edges(
                target,
                feat.edge_selector,
                explicit_indices=feat.edge_indices,
                z_mm=feat.z_plane.mm if feat.z_plane is not None else None,
            )
            return edges, "", None
        if not feat.edge_refs:
            raise FeatureError("No edges picked: click the edges to round / chamfer")
        face_refs = self._face_refs_on(target, descriptors, feat)
        res = resolve_edge_refs(target, feat.edge_refs, face_refs, descriptors, places)
        total = len(feat.edge_refs)
        if not res.edges:
            what = "The picked edge no longer exists" if total == 1 else f"None of the {total} picked edges exist anymore"
            raise FeatureError(f"{what} (an earlier change removed them): edit the feature and pick again")
        warning = ""
        if res.missing:
            warning = f"{len(res.missing)} of {total} picked edges not found - skipped"
        labels: list[str] | None = None
        if len(res.sources) == len(res.edges):
            names = {f.id: f.name for f in self.features}
            labels = [describe_edge_ref(feat.edge_refs[s], names) for s in res.sources]
        return res.edges, warning, labels

    def _face_refs_on(
        self, target: TopoDS_Shape, descriptors: dict[str, list[FaceMatcher]], feat: Feature
    ) -> dict[int, FaceRef]:
        """Face index of ``target`` -> its linked reference, from the features built so far."""
        built = [f.id for f in self.features if f.id in descriptors]
        matchers = [m for fid in built for m in descriptors[fid]]
        try:
            return identify_faces(target, matchers) if matchers else {}
        except Exception:  # provenance must never break a rebuild: rule 3 (geometry) still works
            _log.warning("Rebuild: face provenance failed for '%s' (%s)", feat.name, feat.id, exc_info=True)
            return {}

    # -- moves ------------------------------------------------------------------------------------------------

    @staticmethod
    def _move_known(
        keys: list[str], move: Placement, places: dict[str, Placement],
        descriptors: dict[str, list[FaceMatcher]], steps: dict[str, list[ToolStep]],
    ) -> None:
        """Take what is known of a body along with it."""
        for key in keys:
            place = places[key] = places[key].then(move)
            if key in descriptors:
                descriptors[key] = [m.moved(move, place) for m in descriptors[key]]
            if key in steps and not move.stays:
                steps[key] = [moved_step(s, move) for s in steps[key]]

    @staticmethod
    def _move_text(feat: MoveFeature) -> str:
        shift = [f"{axis} {mm:.3f} mm" for axis, mm in zip("XYZ", feat.shift_mm) if mm]
        turn = [f"{degrees:g} deg about {axis}" for axis, degrees in zip("XYZ", feat.turn_deg) if degrees]
        parts = (["Moved " + ", ".join(shift)] if shift else []) + (["turned " + ", ".join(turn)] if turn else [])
        text = "; ".join(parts) or "Not moved: every number is 0"
        return text[0].upper() + text[1:]

    # -- stage 2 tools ----------------------------------------------------------------------------------------

    @staticmethod
    def _tool_body(feat: Any, bodies: dict[str, TopoDS_Shape]) -> TopoDS_Shape:
        target = bodies.get(feat.body_name)
        if target is None:
            raise FeatureError("There is no body to work on: extrude or revolve a solid first")
        return target

    @staticmethod
    def _adds_nothing(before: TopoDS_Shape, after: TopoDS_Shape) -> bool:
        """Is a body the same size as before something was added to it?"""
        size = _volume(before)
        return _volume(after) - size <= max(1e-6, 1e-9 * size)

    @staticmethod
    def _extrude_step(
        feat: ExtrudeFeature, plane: SketchPlane, faces: list[TopoDS_Face], tool: TopoDS_Shape, target: TopoDS_Shape
    ) -> ToolStep:
        cut = feat.operation == OperationType.CUT
        if not cut or feat.extent != ExtrudeExtent.THROUGH_ALL or abs(feat.draft.degrees) > 1e-9:
            return ToolStep(cut, tool)
        direction = feat.direction
        return ToolStep(
            cut, tool,
            lambda: extrude_profile(
                faces, plane, distance_mm=0.0, direction=direction, extent=ExtrudeExtent.THROUGH_ALL,
                target=reach_box(target),
            ),
        )

    @staticmethod
    def _hole_step(feat: HoleFeature, sketch: SketchFeature, tool: TopoDS_Shape, target: TopoDS_Shape) -> ToolStep:
        def fit(body: TopoDS_Shape, move: Any) -> tuple[int, int, int]:
            return copied_misfits(sketch, feat, body, move)

        if feat.extent != ExtrudeExtent.THROUGH_ALL:
            return ToolStep(True, tool, fit=fit)
        long = dataclasses.replace(
            feat, extent=ExtrudeExtent.BLIND, depth=Length.from_mm(reach_mm(target)), drill_point=False
        )
        return ToolStep(True, tool, lambda: build_hole(sketch, long, target, check_fit=False).tool, fit)

    def _pattern_axis(
        self, feat: Any, target: TopoDS_Shape, descriptors: dict[str, list[FaceMatcher]], places: Places, *, round_ok: bool
    ) -> tuple[Any, Any]:
        """(point, unit direction) a pattern runs along / turns about, turned round when ``feat.reverse``."""
        edge = None
        if feat.axis == "edge" and feat.edge is not None:
            edge = self._find_pick(feat.edge, target, self._face_refs_on(target, descriptors, feat), descriptors, places)
        point, way = axis_of(feat.axis, edge, feat.edge, round_ok=round_ok, since=moved_since(feat.edge, places))
        return point, tuple(-c for c in way) if feat.reverse else way

    def _sources_text(self, sources: list[str]) -> str:
        names = [f.name for f in self.features if f.id in sources]
        return ", ".join(names) if sources else "the whole body"

    @staticmethod
    def _refuse_thread_edges(target: TopoDS_Shape, edges: list[Any]) -> None:
        if beside_thread(target, edges):  # the kernel cannot do it at any size
            raise FeatureError(
                "The rim of a thread cannot be rounded or chamfered: Cancel, delete the thread in Feature History, "
                "add this step, then add the thread again"
            )

    @staticmethod
    def _mirrored_threads(feat: MirrorFeature, before: list[Feature], built_ok: set[str]) -> list[str]:
        """Names of the threads a mirror copies, also as part of a pattern or of another mirror."""
        by_id = {f.id: f for f in before if f.id in built_ok and getattr(f, "body_name", None) == feat.body_name}
        todo, seen = list(feat.sources or by_id), set()
        while todo:
            fid = todo.pop()
            if fid in by_id and fid not in seen:
                seen.add(fid)
                todo += getattr(by_id[fid], "sources", [])
        return [f.name for f in before if f.id in seen and isinstance(f, ThreadFeature)]

    def _copy(
        self, feat: Any, target: TopoDS_Shape, moves: list[Any], steps: dict[str, list[ToolStep]]
    ) -> CopyResult:
        """The copies of a mirror / pattern: of its source features, or of the whole body when it has none."""
        if not feat.sources:
            return copy_body(target, moves)
        todo: list[ToolStep] = []
        for fid in [f.id for f in self.features if f.id in feat.sources] + [
            s for s in feat.sources if self.get_feature(s) is None
        ]:
            if fid not in steps:
                source = self.get_feature(fid)
                name = source.name if source is not None else fid
                if source is None:
                    reason = "was deleted"
                elif source.suppressed:
                    reason = "is suppressed"
                elif self.features.index(source) >= self.features.index(feat):
                    reason = "comes later in the history"
                else:
                    reason = "failed or cannot be copied (fillets and chamfers: choose Whole body)"
                raise FeatureError(f"Nothing to copy: {name} {reason}")
            todo.extend(steps[fid])
        result = copy_steps(target, todo, moves)
        steps[feat.id] = result.steps
        return result

    @staticmethod
    def _find_pick(
        pick: EdgeRef | FacePick,
        target: TopoDS_Shape,
        face_refs: dict[int, FaceRef],
        descriptors: dict[str, list[FaceMatcher]],
        places: Places,
    ) -> TopoDS_Shape:
        """The one edge / face of ``target`` a pick names; a ``FeatureError`` when it is gone or in several pieces."""
        if isinstance(pick, FacePick):
            index = find_face(target, pick, face_refs, places)
            if index is None:
                raise FeatureError("A picked face is not there any more: edit the feature and pick again")
            return get_indexed_faces(target)[index]
        edges = resolve_edge_refs(target, [pick], face_refs, descriptors, places).edges
        if len(edges) != 1:
            what = f"is in {len(edges)} pieces now" if edges else "is not there any more"
            raise FeatureError(f"A picked edge {what}: edit the feature and pick again")
        return edges[0]

    @staticmethod
    def _safe_matchers(feat: Feature, make: Callable[[], list[FaceMatcher]]) -> list[FaceMatcher]:
        """Face descriptors of a built feature; a failure only loses its face references (logged)."""
        try:
            return make()
        except Exception:
            _log.warning("Rebuild: no face descriptors for '%s' (%s)", feat.name, feat.id, exc_info=True)
            return []

    def _follow_face_ref(
        self,
        ref: FaceRef,
        idx: int,
        index_of: dict[str, int],
        built_ok: set[str],
        descriptors: dict[str, list[FaceMatcher]],
        places: Places,
        unresolved_plane: SketchPlane | None,
        unresolved_name: str,
    ) -> tuple[SketchPlane, str]:
        """``_resolve_face_ref`` with unexpected failures turned into a plain ``FeatureError`` (and logged)."""
        try:
            return self._resolve_face_ref(
                ref, idx, index_of, built_ok, descriptors, places, unresolved_plane, unresolved_name
            )
        except FeatureError:
            raise
        except Exception as exc:
            _log.warning("Rebuild: following face reference %r failed", ref, exc_info=True)
            detail = str(exc).strip().strip("'\"") or type(exc).__name__
            raise FeatureError(f"Could not follow its face ({detail[:120]})") from exc

    def _measured_from(
        self, feat: SketchFeature, last_origin: tuple[float, float, float], idx: int, index_of: dict[str, int],
        built_ok: set[str], descriptors: dict[str, list[FaceMatcher]], places: Places,
    ) -> tuple[SketchPlane, str]:
        """(plane, warning): the plane of ``feat`` with its origin moved, in the plane, onto the face of ``origin_ref``.

        ``last_origin`` lies on that face where it was in the last rebuild: it counts when the face is gone."""
        assert feat.origin_ref is not None
        last_place = dataclasses.replace(carry(feat.origin_ref, places).fallback_plane, origin_mm=last_origin)
        face, warning = self._follow_face_ref(
            feat.origin_ref, idx, index_of, built_ok, descriptors, places, last_place, "its last known place",
        )
        plane = feat.plane
        across = sum(a * b for a, b in zip(face.normal, plane.normal))
        way = [a - across * b for a, b in zip(face.normal, plane.normal)]  # the face's normal, laid into the plane
        slope = sum(a * b for a, b in zip(way, face.normal))
        if slope < 1e-6:
            raise FeatureError("The face its places are measured from is now level with the sketch")
        step = sum((f - o) * n for f, o, n in zip(face.origin_mm, plane.origin_mm, face.normal)) / slope
        origin = tuple(o + step * w for o, w in zip(plane.origin_mm, way))
        return SketchPlane(origin, plane.normal, plane.x_dir, plane.name), warning

    def _resolve_face_ref(
        self,
        ref: FaceRef,
        idx: int,
        index_of: dict[str, int],
        built_ok: set[str],
        descriptors: dict[str, list[FaceMatcher]],
        places: Places,
        unresolved_plane: SketchPlane | None = None,
        unresolved_name: str = "the last known plane",
    ) -> tuple[SketchPlane, str]:
        """(plane, warning) for a face reference used by feature number ``idx`` of the tree.

        Linked: the face where the producer's current parameters put it (``FaceMatcher.resolve``: the pick-time
        ``fallback_plane`` moved rigidly with the face); the producer must come earlier in the tree and have built.
        A linked reference that cannot be followed gives ``unresolved_plane`` (default ``fallback_plane``, at that place of
        what was moved) and a warning naming it ``unresolved_name``. ``FaceRef.fixed``: always ``fallback_plane``, no warning
        (on a body that was moved: that place on it).
        """
        if not ref.is_linked:
            return carry(ref, places).fallback_plane, ""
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
            matcher = find_matcher(descriptors.get(producer.id, []), ref.role, ref.entity_id)
            if matcher is not None:
                return matcher.follow(ref), ""
            reason = f"{producer.name} no longer has that face"
        plane = unresolved_plane if unresolved_plane is not None else carry(ref, places).fallback_plane
        return plane, f"Not following its face: {reason} - using {unresolved_name}"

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
            result = boolean_cut(existing, tool_shape)
            if _is_empty(result):
                raise FeatureError(f"The cut removes the whole body '{body_name}' - nothing would be left")
            bodies[body_name] = result
        return body_name

    def to_dict(self) -> dict[str, Any]:
        data = {
            "schema": "cad3dprint.project.v1",
            "name": self.name,
            "units": self.units.to_dict(),
            "features": [f.to_dict() for f in self.features],
        }
        if self.size_links:  # a part without names is saved as it always was
            data["sizes"] = self.size_links.to_dict()
        if self.lay_flat is not None:
            data["lay_flat"] = self.lay_flat.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PartDocument:
        return cls(
            name=str(data.get("name", "Untitled Part")),
            units=DocumentUnits.from_dict(data.get("units", {})),
            features=[feature_from_dict(fd) for fd in data.get("features", [])],
            size_links=SizeLinks.from_dict(data["sizes"]) if data.get("sizes") else SizeLinks(),
            lay_flat=FacePick.from_dict(data["lay_flat"]) if data.get("lay_flat") else None,
        )

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), indent=2, allow_nan=False)
        with replacing(out) as part, part.open("w", encoding="utf-8") as file:
            file.write(text)
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> PartDocument:
        def number(text: str) -> float:
            value = float(text)
            if not abs(value) < MAX_NUMBER:  # also NaN; the kernel crashes on these
                raise ValueError(f"The file is damaged: {text} is not a number a part can have")
            return value

        data = json.loads(
            Path(path).read_text(encoding="utf-8"), parse_float=number, parse_constant=number,
            parse_int=lambda text: int(number(text)),
        )
        return cls.from_dict(data)
