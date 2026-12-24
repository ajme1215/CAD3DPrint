"""Deterministic Phase 2 pipeline orchestration, SketchToCadBinder, and PartDocument builder."""

from __future__ import annotations

import math
import re
import statistics
from abc import ABC, abstractmethod
from pathlib import Path

from cad_core.modeling.document import PartDocument
from cad_core.modeling.features import ExtrudeDirection, ExtrudeFeature, OperationType, SketchFeature
from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.constraints import (
    DiameterConstraint,
    HorizontalConstraint,
    HorizontalDistanceConstraint,
    LineLengthConstraint,
    ParallelConstraint,
    PerpendicularConstraint,
    RadiusConstraint,
    VerticalConstraint,
    VerticalDistanceConstraint,
)
from cad_core.sketch.editor import entity_polyline
from cad_core.sketch.entities import SketchCircle, SketchLine, SketchPoint
from cad_core.sketch.solver import Sketch, SolveStatus
from cad_core.units import Length
from sketch_ingest.blueprint import BlueprintView
from sketch_ingest.contracts import (
    DimensionBinding,
    DimensionCallout,
    IngestResult,
    PreprocessedSketch,
    RawSketchImage,
    VectorArc,
    VectorCircle,
    VectorLine,
    VectorizationConfig,
)


class ImagePreprocessor(ABC):
    """Phase 2 ABC: deterministic thresholding, deskew, and morphological thinning."""

    @abstractmethod
    def preprocess(self, image: RawSketchImage) -> object:
        raise NotImplementedError


class PrimitiveVectorizer(ABC):
    """Phase 2 ABC: contour-based line, circle, arc, and spline vectorization."""

    @abstractmethod
    def vectorize(self, binary_image: object, config: VectorizationConfig) -> tuple[
        list[VectorLine], list[VectorCircle], list[VectorArc]
    ]:
        raise NotImplementedError


class DimensionOcrExtractor(ABC):
    """Phase 2 ABC: deterministic Tesseract OCR + spatial primitive binding."""

    @abstractmethod
    def extract(
        self,
        image: RawSketchImage,
        lines: list[VectorLine],
        circles: list[VectorCircle],
        arcs: list[VectorArc],
    ) -> tuple[list[DimensionCallout], list[DimensionBinding]]:
        raise NotImplementedError


class SketchIngestPipeline:
    """Orchestrator for deterministic OpenCV + Tesseract paper-sketch-to-CAD ingestion."""

    def __init__(
        self,
        preprocessor: ImagePreprocessor | None = None,
        vectorizer: PrimitiveVectorizer | None = None,
        ocr_extractor: DimensionOcrExtractor | None = None,
    ) -> None:
        if preprocessor is None:
            from sketch_ingest.preprocess import OpenCvPreprocessor

            preprocessor = OpenCvPreprocessor()
        if vectorizer is None:
            from sketch_ingest.vectorizer import OpenCvGeometryVectorizer

            vectorizer = OpenCvGeometryVectorizer()
        if ocr_extractor is None:
            from sketch_ingest.ocr_dimensions import TesseractDimensionExtractor

            ocr_extractor = TesseractDimensionExtractor()

        self.preprocessor = preprocessor
        self.vectorizer = vectorizer
        self.ocr_extractor = ocr_extractor

    def run_file(self, path: str | Path, config: VectorizationConfig | None = None) -> IngestResult:
        from sketch_ingest.preprocess import load_sketch_image

        img = load_sketch_image(path)
        return self.run(img, config=config)

    def run(self, image: RawSketchImage | str | Path, config: VectorizationConfig | None = None) -> IngestResult:
        from sketch_ingest.ocr_dimensions import (
            TesseractDimensionExtractor,
            calibrate_scale_from_bindings,
        )
        from sketch_ingest.preprocess import OpenCvPreprocessor, load_sketch_image
        from sketch_ingest.vectorizer import OpenCvGeometryVectorizer

        if isinstance(image, (str, Path)):
            image = load_sketch_image(image)

        cfg = config or VectorizationConfig()

        if isinstance(self.preprocessor, OpenCvPreprocessor):
            pre = self.preprocessor.preprocess(image, cfg)
        else:
            pre = self.preprocessor.preprocess(image)

        splines = []
        if isinstance(self.vectorizer, OpenCvGeometryVectorizer) and isinstance(pre, PreprocessedSketch):
            lines, circles, arcs, splines = self.vectorizer.vectorize_full(pre, cfg)
        else:
            lines, circles, arcs = self.vectorizer.vectorize(pre, cfg)

        warnings: list[str] = []
        tess_status = None
        if isinstance(self.ocr_extractor, TesseractDimensionExtractor) and isinstance(pre, PreprocessedSketch):
            callouts, bindings, tess_status, warnings = self.ocr_extractor.extract_from_preprocessed(
                pre, lines, circles, arcs, cfg
            )
        else:
            callouts, bindings = self.ocr_extractor.extract(image, lines, circles, arcs)

        mm_per_px = (
            image.calibration_mm_per_px
            if image.calibration_mm_per_px is not None
            else (25.4 / max(image.dpi, 1.0)) / max(pre.scale_factor if isinstance(pre, PreprocessedSketch) else 1.0, 1e-6)
        )

        # Auto-calibrate physical mm scale from high-confidence bound OCR dimensions
        if image.calibration_mm_per_px is None and bindings:
            lines, circles, arcs, splines, callouts, mm_per_px = calibrate_scale_from_bindings(
                lines, circles, arcs, splines, callouts, bindings, mm_per_px
            )

        return IngestResult(
            image=image,
            lines=lines,
            circles=circles,
            arcs=arcs,
            splines=splines,
            callouts=callouts,
            bindings=bindings,
            config=cfg,
            mm_per_px=mm_per_px,
            image_width_px=pre.width_px if isinstance(pre, PreprocessedSketch) else image.width_px,
            image_height_px=pre.height_px if isinstance(pre, PreprocessedSketch) else image.height_px,
            perspective_corrected=pre.perspective_corrected if isinstance(pre, PreprocessedSketch) else False,
            preprocessed=pre if isinstance(pre, PreprocessedSketch) else None,
            warnings=warnings,
            tesseract_status=tess_status,
        )


def _resolve_dimension_name(binding: DimensionBinding, used_names: set[str]) -> str:
    """Return a clean, unique parametric dimension name for PartDocument editing."""
    raw = (binding.name or "").strip()
    is_generic = (
        not raw
        or raw.startswith(("dim_", "dia_", "rad_", "manual_"))
        or bool(re.fullmatch(r"c_\d+", raw))
    )
    if not is_generic and raw not in used_names:
        used_names.add(raw)
        return raw

    if binding.kind == "horizontal_distance":
        base = "width"
    elif binding.kind == "vertical_distance":
        base = "height"
    elif binding.kind == "diameter":
        idx = 1
        while f"hole_{idx}_dia" in used_names:
            idx += 1
        cand = f"hole_{idx}_dia"
        used_names.add(cand)
        return cand
    elif binding.kind == "radius":
        idx = 1
        while f"arc_{idx}_rad" in used_names:
            idx += 1
        cand = f"arc_{idx}_rad"
        used_names.add(cand)
        return cand
    else:
        idx = 1
        while f"length_{idx}" in used_names:
            idx += 1
        cand = f"length_{idx}"
        used_names.add(cand)
        return cand

    cand = base
    suffix = 2
    while cand in used_names:
        cand = f"{base}_{suffix}"
        suffix += 1
    used_names.add(cand)
    return cand


IMPORT_MODES = ("drive", "proportional")


class SketchToCadBinder:
    """Deterministically binds an IngestResult into a solvable cad_core.sketch.Sketch.

    Two modes:

    * ``"proportional"`` (default for API callers): the drawing is pre-scaled per axis from the bound width /
      height (uniformly from the other bindings), then the dimensions are added as constraints and solved.
    * ``"drive"`` ("Dimensions drive geometry", the import dialog's default): the drawing keeps its own
      proportions (one uniform pre-scale) and the **solver** makes it match the dimensions -- H / V on the
      straight edges, shared corners, every assigned dimension a real named constraint. Holes are then placed
      at the same relative position inside the solved outline (kept clear of the walls), so an 80 x 50 plate
      comes out exactly 80 x 50 however the paper sketch was proportioned.
    """

    def bind(
        self,
        result: IngestResult,
        *,
        sketch_id: str = "ingested_sketch",
        name: str = "Ingested Sketch",
        safe_fallback: bool = True,
        mode: str = "proportional",
    ) -> Sketch:
        if mode not in IMPORT_MODES:
            raise ValueError(f"unknown import mode {mode!r} (expected one of {IMPORT_MODES})")
        drive = mode == "drive"
        sketch = Sketch(id=sketch_id, name=name)
        snap_tol = max(0.01, result.config.snap_tolerance_mm)
        ortho_tol_rad = math.radians(result.config.ortho_angle_tolerance_deg)
        corner_tol_rad = math.radians(result.config.corner_snap_tolerance_deg)
        parallel_tol_rad = math.radians(result.config.parallel_angle_tolerance_deg)

        # Pre-compute proportional X/Y scaling & (0, 0) origin normalization from confident bindings
        callout_by_id = {c.id: c for c in result.callouts}
        line_by_id = {l.id: l for l in result.lines}
        circ_by_id = {c.id: c for c in result.circles}
        arc_by_id = {a.id: a for a in result.arcs}

        # Pre-snap endpoint clusters cleanly before scaling so shared vertices never separate
        pre_clusters: list[tuple[float, float]] = []

        def _snap_raw_xy(xy: tuple[float, float]) -> tuple[float, float]:
            for cx, cy in pre_clusters:
                if math.hypot(cx - xy[0], cy - xy[1]) <= snap_tol:
                    return (cx, cy)
            pre_clusters.append((xy[0], xy[1]))
            return xy

        snapped_lines: list[tuple[VectorLine, tuple[float, float], tuple[float, float]]] = []
        for vl in result.lines:
            snapped_lines.append((vl, _snap_raw_xy(vl.start_mm), _snap_raw_xy(vl.end_mm)))
        snapped_arcs: list[tuple[VectorArc, tuple[float, float], tuple[float, float]]] = []
        for va in result.arcs:
            snapped_arcs.append((va, _snap_raw_xy(va.start_mm), _snap_raw_xy(va.end_mm)))

        sx_ratios: list[float] = []
        sy_ratios: list[float] = []
        u_ratios: list[float] = []
        max_target_mm = 0.0  # largest assigned dimension (drive mode: how far the solver may move points)
        bound_circle_target_radii: dict[str, float] = {}

        for b in result.bindings:
            c = callout_by_id.get(b.callout_id)
            if c is None:
                continue
            # a doubtful read, or one that does not fit the drawing ("Check value"), must not drive geometry
            if c.check_value or (c.needs_review and c.confidence < result.config.min_ocr_confidence):
                continue
            target_mm = Length.from_value(c.value, c.unit).mm
            if target_mm <= 1e-6:
                continue
            max_target_mm = max(max_target_mm, target_mm)
            tid = b.target_primitive_id
            if tid in line_by_id:
                ln = line_by_id[tid]
                dx = abs(ln.end_mm[0] - ln.start_mm[0])
                dy = abs(ln.end_mm[1] - ln.start_mm[1])
                elen = math.hypot(dx, dy)
                if b.kind == "horizontal_distance" or (b.kind == "line_length" and dx > 1e-4 and dy <= 0.15 * dx):
                    if dx > 1e-4:
                        sx_ratios.append(target_mm / dx)
                elif b.kind == "vertical_distance" or (b.kind == "line_length" and dy > 1e-4 and dx <= 0.15 * dy):
                    if dy > 1e-4:
                        sy_ratios.append(target_mm / dy)
                elif elen > 1e-4:
                    u_ratios.append(target_mm / elen)
            elif tid in circ_by_id:
                cr = circ_by_id[tid]
                t_rad = 0.5 * target_mm if b.kind == "diameter" else target_mm
                bound_circle_target_radii[tid] = t_rad
                measured = (2.0 * cr.radius_mm) if b.kind == "diameter" else cr.radius_mm
                if measured > 1e-4 and not c.needs_review:
                    # Only include holes in uniform fallback scale when unambiguous & explicit
                    if 0.15 <= (target_mm / measured) <= 6.5:
                        u_ratios.append(target_mm / measured)
            elif tid in arc_by_id:
                ar = arc_by_id[tid]
                rad = math.hypot(ar.start_mm[0] - ar.center_mm[0], ar.start_mm[1] - ar.center_mm[1])
                measured = (2.0 * rad) if b.kind == "diameter" else rad
                if measured > 1e-4:
                    u_ratios.append(target_mm / measured)

        if drive:
            # one uniform scale (the drawing keeps its proportions; the solver applies the dimensions), taken
            # from the outline's width / height when bound (geometric mean: about the right area), else the rest
            if sx_ratios and sy_ratios:
                sx = sy = math.sqrt(float(statistics.median(sx_ratios)) * float(statistics.median(sy_ratios)))
            elif sx_ratios or sy_ratios:
                sx = sy = float(statistics.median(sx_ratios or sy_ratios))
            else:
                sx = sy = float(statistics.median(u_ratios)) if u_ratios else 1.0
        elif sx_ratios and sy_ratios:
            sx = float(statistics.median(sx_ratios))
            sy = float(statistics.median(sy_ratios))
        elif sx_ratios:
            sx = sy = float(statistics.median(sx_ratios))
        elif sy_ratios:
            sx = sy = float(statistics.median(sy_ratios))
        elif u_ratios:
            sx = sy = float(statistics.median(u_ratios))
        else:
            sx = sy = 1.0

        sx = max(0.02, min(50.0, sx))
        sy = max(0.02, min(50.0, sy))

        all_pts: list[tuple[float, float]] = list(pre_clusters)
        for sp in result.splines:
            all_pts.extend(sp.control_points_mm)
        if not all_pts and result.circles:
            for vc in result.circles:
                all_pts.append((vc.center_mm[0] - vc.radius_mm, vc.center_mm[1] - vc.radius_mm))
        min_x = min(p[0] for p in all_pts) if all_pts else 0.0
        min_y = min(p[1] for p in all_pts) if all_pts else 0.0

        def _xform_xy(xy: tuple[float, float]) -> tuple[float, float]:
            return ((xy[0] - min_x) * sx, (xy[1] - min_y) * sy)

        created_pts: list[SketchPoint] = []
        eff_snap_tol = max(0.01, snap_tol * max(sx, sy, 1.0))

        def get_or_create_point(
            xy: tuple[float, float],
            *,
            allow_snap: bool = True,
            force_fixed: bool = False,
        ) -> SketchPoint:
            if allow_snap:
                for pt in created_pts:
                    if math.hypot(pt.x - xy[0], pt.y - xy[1]) <= eff_snap_tol:
                        return pt
            is_first = len(created_pts) == 0
            pt = sketch.add_point(xy[0], xy[1], fixed=(is_first or force_fixed))
            created_pts.append(pt)
            return pt

        entity_map: dict[str, str] = {}
        line_dirs: list[tuple[str, str, str, float, float, str]] = []  # (ent_id, s_id, e_id, ux, uy, orient_tag)
        auto_constraint_ids: set[str] = set()

        for vline, raw_s, raw_e in snapped_lines:
            p_start = get_or_create_point(_xform_xy(raw_s))
            p_end = get_or_create_point(_xform_xy(raw_e))
            if p_start.id == p_end.id:
                continue
            ent = sketch.add_line(p_start, p_end, construction=vline.construction, entity_id=vline.id)
            entity_map[vline.id] = ent.id

            dx = p_end.x - p_start.x
            dy = p_end.y - p_start.y
            length = math.hypot(dx, dy)
            raw_dx = raw_e[0] - raw_s[0]
            raw_dy = raw_e[1] - raw_s[1]
            if length > 1e-6 and not vline.construction:
                ux, uy = dx / length, dy / length
                orient_tag = "oblique"
                if result.config.auto_snap_orthogonal:
                    ang_scaled = abs(math.atan2(dy, dx))
                    ang_raw = abs(math.atan2(raw_dy, raw_dx))
                    is_h = (ang_scaled <= ortho_tol_rad or abs(ang_scaled - math.pi) <= ortho_tol_rad) or (
                        ang_raw <= ortho_tol_rad or abs(ang_raw - math.pi) <= ortho_tol_rad
                    )
                    is_v = (abs(ang_scaled - 0.5 * math.pi) <= ortho_tol_rad) or (
                        abs(ang_raw - 0.5 * math.pi) <= ortho_tol_rad
                    )
                    if is_h and not is_v:
                        cid = f"h_{vline.id}"
                        sketch.add_constraint(HorizontalConstraint(cid, ent.id))
                        auto_constraint_ids.add(cid)
                        orient_tag = "H"
                    elif is_v and not is_h:
                        cid = f"v_{vline.id}"
                        sketch.add_constraint(VerticalConstraint(cid, ent.id))
                        auto_constraint_ids.add(cid)
                        orient_tag = "V"
                line_dirs.append((ent.id, p_start.id, p_end.id, ux, uy, orient_tag))

        # O(N) non-redundant Perpendicular (adjacent shared-vertex non-H/V lines) & Parallel (bucketed)
        if result.config.auto_snap_orthogonal and len(line_dirs) >= 2:
            vert_lines: dict[str, list[tuple[str, float, float, str]]] = {}
            for item in line_dirs:
                eid, sid, eid_pt, ux, uy, tag = item
                vert_lines.setdefault(sid, []).append((eid, ux, uy, tag))
                vert_lines.setdefault(eid_pt, []).append((eid, ux, uy, tag))

            perp_added = 0
            seen_perp: set[tuple[str, str]] = set()
            for incident in vert_lines.values():
                if len(incident) != 2 or perp_added >= 8:
                    continue
                (id_a, ax, ay, tag_a), (id_b, bx, by, tag_b) = incident
                if tag_a in ("H", "V") or tag_b in ("H", "V") or id_a == id_b:
                    continue
                pair = (min(id_a, id_b), max(id_a, id_b))
                if pair in seen_perp:
                    continue
                dot = max(-1.0, min(1.0, ax * bx + ay * by))
                ang = math.acos(abs(dot))
                if abs(ang - 0.5 * math.pi) <= corner_tol_rad:
                    cid = f"perp_{pair[0]}_{pair[1]}"
                    sketch.add_constraint(PerpendicularConstraint(cid, id_a, id_b))
                    auto_constraint_ids.add(cid)
                    seen_perp.add(pair)
                    perp_added += 1

            if len(line_dirs) <= 16:
                angle_refs: list[tuple[str, float, float]] = []
                for eid, _, _, ux, uy, tag in line_dirs:
                    if tag in ("H", "V"):
                        continue
                    matched_ref = None
                    for ref_id, rx, ry in angle_refs:
                        dot = max(-1.0, min(1.0, ux * rx + uy * ry))
                        if math.acos(abs(dot)) <= parallel_tol_rad:
                            matched_ref = ref_id
                            break
                    if matched_ref is not None:
                        cid = f"par_{matched_ref}_{eid}"
                        sketch.add_constraint(ParallelConstraint(cid, matched_ref, eid))
                        auto_constraint_ids.add(cid)
                    else:
                        angle_refs.append((eid, ux, uy))

        bound_arc_ids = {
            b.target_primitive_id
            for b in result.bindings
            if b.kind in ("radius", "diameter")
        }

        r_scale = math.sqrt(sx * sy)
        # Compute unscaled and scaled outer profile bounds to keep resized interior holes safely inside walls
        raw_outer_pts = [p for _, rs, re_pt in snapped_lines for p in (rs, re_pt)]
        if raw_outer_pts:
            raw_ox0 = min(p[0] for p in raw_outer_pts)
            raw_oy0 = min(p[1] for p in raw_outer_pts)
            raw_ox1 = max(p[0] for p in raw_outer_pts)
            raw_oy1 = max(p[1] for p in raw_outer_pts)
            sc_ox0, sc_oy0 = _xform_xy((raw_ox0, raw_oy0))
            sc_ox1, sc_oy1 = _xform_xy((raw_ox1, raw_oy1))
        else:
            raw_ox0 = raw_oy0 = raw_ox1 = raw_oy1 = 0.0
            sc_ox0 = sc_oy0 = sc_ox1 = sc_oy1 = 0.0

        hole_fracs: dict[str, tuple[float, float]] = {}  # drive mode: hole center as a fraction of the outline box
        for vcirc in result.circles:
            init_r = bound_circle_target_radii.get(vcirc.id, vcirc.radius_mm * r_scale)
            if drive and raw_outer_pts and raw_ox1 - raw_ox0 > 1e-6 and raw_oy1 - raw_oy0 > 1e-6:
                fx = (vcirc.center_mm[0] - raw_ox0) / (raw_ox1 - raw_ox0)
                fy = (vcirc.center_mm[1] - raw_oy0) / (raw_oy1 - raw_oy0)
                if 0.0 < fx < 1.0 and 0.0 < fy < 1.0 and not vcirc.construction:
                    hole_fracs[vcirc.id] = (fx, fy)
            cx_s, cy_s = _xform_xy(vcirc.center_mm)
            if raw_outer_pts:
                was_inside = (raw_ox0 < vcirc.center_mm[0] < raw_ox1) and (raw_oy0 < vcirc.center_mm[1] < raw_oy1)
                margin = init_r + 0.5
                if was_inside and (sc_ox1 - sc_ox0) > 2.0 * margin and (sc_oy1 - sc_oy0) > 2.0 * margin:
                    cx_s = min(max(cx_s, sc_ox0 + margin), sc_ox1 - margin)
                    cy_s = min(max(cy_s, sc_oy0 + margin), sc_oy1 - margin)
            pc = get_or_create_point((cx_s, cy_s), allow_snap=False)
            ent_c = sketch.add_circle(pc, init_r, construction=vcirc.construction, entity_id=vcirc.id)
            entity_map[vcirc.id] = ent_c.id

        for varc, raw_s, raw_e in snapped_arcs:
            pc = get_or_create_point(
                _xform_xy(varc.center_mm),
                allow_snap=False,
                force_fixed=(varc.id not in bound_arc_ids),
            )
            ps = get_or_create_point(_xform_xy(raw_s))
            pe = get_or_create_point(_xform_xy(raw_e))
            ent_a = sketch.add_arc(pc, ps, pe, ccw=varc.ccw, construction=varc.construction, entity_id=varc.id)
            entity_map[varc.id] = ent_a.id

        for vspline in result.splines:
            if len(vspline.control_points_mm) < 2:
                continue
            cpts: list[SketchPoint] = []
            last_idx = len(vspline.control_points_mm) - 1
            for idx_pt, xy in enumerate(vspline.control_points_mm):
                is_endpoint = idx_pt == 0 or idx_pt == last_idx
                cpts.append(
                    get_or_create_point(
                        _xform_xy(xy),
                        allow_snap=is_endpoint,
                        force_fixed=(not is_endpoint),
                    )
                )
            ent_sp = sketch.add_spline(
                cpts,
                degree=vspline.degree,
                closed=vspline.closed,
                construction=vspline.construction,
                entity_id=vspline.id,
            )
            entity_map[vspline.id] = ent_sp.id

        # Bind dimensional constraints (deduplicated per target+kind, with semantic names)
        seen_target_kinds: set[tuple[str, str]] = set()
        seen_linear_axes: set[str] = set()
        used_dim_names: set[str] = set()

        for b_idx, binding in enumerate(result.bindings):
            callout = callout_by_id.get(binding.callout_id)
            if callout is None:
                continue
            if callout.check_value or (callout.needs_review and callout.confidence < result.config.min_ocr_confidence):
                continue
            target_id = entity_map.get(binding.target_primitive_id)
            if target_id is None:
                continue
            length = Length.from_value(callout.value, callout.unit)

            if callout.needs_review:
                measured_mm = 0.0
                ent_chk = sketch.entities.get(target_id)
                if ent_chk is not None:
                    if hasattr(ent_chk, "radius"):
                        r_val = float(ent_chk.radius)  # type: ignore[attr-defined]
                        measured_mm = 2.0 * r_val if binding.kind == "diameter" else r_val
                    elif hasattr(ent_chk, "center_id") and hasattr(ent_chk, "start_id"):
                        pc_ent = sketch.points[ent_chk.center_id]  # type: ignore[attr-defined]
                        ps_ent = sketch.points[ent_chk.start_id]  # type: ignore[attr-defined]
                        r_val = math.hypot(ps_ent.x - pc_ent.x, ps_ent.y - pc_ent.y)
                        measured_mm = 2.0 * r_val if binding.kind == "diameter" else r_val
                    elif hasattr(ent_chk, "start_id") and hasattr(ent_chk, "end_id"):
                        ps_ent = sketch.points[ent_chk.start_id]  # type: ignore[attr-defined]
                        pe_ent = sketch.points[ent_chk.end_id]  # type: ignore[attr-defined]
                        if binding.kind == "horizontal_distance":
                            measured_mm = abs(pe_ent.x - ps_ent.x)
                        elif binding.kind == "vertical_distance":
                            measured_mm = abs(pe_ent.y - ps_ent.y)
                        else:
                            measured_mm = math.hypot(pe_ent.x - ps_ent.x, pe_ent.y - ps_ent.y)
                if measured_mm > 1e-4:
                    ratio = length.mm / measured_mm
                    if ratio < 0.15 or ratio > 6.5:
                        continue

            if (target_id, binding.kind) in seen_target_kinds:
                continue
            seen_target_kinds.add((target_id, binding.kind))

            cid = f"dim_{b_idx}_{callout.id}"
            dim_name = _resolve_dimension_name(binding, used_dim_names)
            ent_target = sketch.entities.get(target_id)
            if ent_target is None:
                continue

            if binding.kind == "line_length":
                if not (hasattr(ent_target, "start_id") and hasattr(ent_target, "end_id")):
                    continue
                sketch.add_constraint(LineLengthConstraint(cid, target_id, length, name=dim_name))
            elif binding.kind == "horizontal_distance":
                if not (hasattr(ent_target, "start_id") and hasattr(ent_target, "end_id")):
                    continue
                # Avoid conflicting horizontal dimensions on opposite edges of the same sketch
                if "horizontal_distance" in seen_linear_axes:
                    continue
                seen_linear_axes.add("horizontal_distance")
                ps = sketch.points[ent_target.start_id]  # type: ignore[attr-defined]
                pe = sketch.points[ent_target.end_id]  # type: ignore[attr-defined]
                pa_id, pb_id = (ps.id, pe.id) if pe.x >= ps.x else (pe.id, ps.id)
                sketch.add_constraint(
                    HorizontalDistanceConstraint(cid, pa_id, pb_id, length, name=dim_name)
                )
            elif binding.kind == "vertical_distance":
                if not (hasattr(ent_target, "start_id") and hasattr(ent_target, "end_id")):
                    continue
                if "vertical_distance" in seen_linear_axes:
                    continue
                seen_linear_axes.add("vertical_distance")
                ps = sketch.points[ent_target.start_id]  # type: ignore[attr-defined]
                pe = sketch.points[ent_target.end_id]  # type: ignore[attr-defined]
                pa_id, pb_id = (ps.id, pe.id) if pe.y >= ps.y else (pe.id, ps.id)
                sketch.add_constraint(
                    VerticalDistanceConstraint(cid, pa_id, pb_id, length, name=dim_name)
                )
            elif binding.kind == "radius":
                if not (hasattr(ent_target, "radius") or hasattr(ent_target, "center_id")):
                    continue
                sketch.add_constraint(RadiusConstraint(cid, target_id, length, name=dim_name))
            elif binding.kind == "diameter":
                if not (hasattr(ent_target, "radius") or hasattr(ent_target, "center_id")):
                    continue
                sketch.add_constraint(DiameterConstraint(cid, target_id, length, name=dim_name))

        if safe_fallback and sketch.constraints:
            orig_pts = {pid: (pt.x, pt.y) for pid, pt in sketch.points.items()}
            orig_radii = {
                eid: ent.radius
                for eid, ent in sketch.entities.items()
                if hasattr(ent, "radius")
            }
            xs = [xy[0] for xy in orig_pts.values()] or [0.0]
            ys = [xy[1] for xy in orig_pts.values()] or [0.0]
            diag_mm = max(25.0, math.hypot(max(xs) - min(xs), max(ys) - min(ys)))
            max_allowed_shift = max(50.0, 0.75 * diag_mm)
            if drive:  # the dimensions are meant to reshape the drawing: allow moves on their scale
                max_allowed_shift = max(max_allowed_shift, 2.0 * max_target_mm)

            def _restore_orig() -> None:
                for pid, (ox, oy) in orig_pts.items():
                    sketch.points[pid].x = ox
                    sketch.points[pid].y = oy
                for eid, r in orig_radii.items():
                    sketch.entities[eid].radius = r  # type: ignore[attr-defined]

            def _solve_exploded() -> bool:
                for pid, (ox, oy) in orig_pts.items():
                    pt = sketch.points[pid]
                    if math.hypot(pt.x - ox, pt.y - oy) > max_allowed_shift:
                        return True
                for ent_c in sketch.entities.values():
                    if getattr(ent_c, "construction", False):
                        continue
                    if hasattr(ent_c, "radius"):
                        if float(ent_c.radius) < 0.25:  # type: ignore[attr-defined]
                            return True
                    elif hasattr(ent_c, "center_id") and hasattr(ent_c, "start_id"):
                        pc_c = sketch.points[ent_c.center_id]  # type: ignore[attr-defined]
                        ps_c = sketch.points[ent_c.start_id]  # type: ignore[attr-defined]
                        if math.hypot(ps_c.x - pc_c.x, ps_c.y - pc_c.y) < 0.25:
                            return True
                    elif hasattr(ent_c, "start_id") and hasattr(ent_c, "end_id"):
                        ps_c = sketch.points[ent_c.start_id]  # type: ignore[attr-defined]
                        pe_c = sketch.points[ent_c.end_id]  # type: ignore[attr-defined]
                        if math.hypot(pe_c.x - ps_c.x, pe_c.y - ps_c.y) < 0.5:
                            return True
                return False

            res = sketch.solve(max_nfev=200, fallback_on_diverge=True)
            if res.status == SolveStatus.CONFLICTING or _solve_exploded():
                # Retry keeping user/OCR dimensional constraints without auto-generated geometric constraints
                _restore_orig()
                sketch.constraints = [c for c in sketch.constraints if c.id not in auto_constraint_ids]
                res2 = sketch.solve(max_nfev=200, fallback_on_diverge=True)
                if res2.status == SolveStatus.CONFLICTING or _solve_exploded():
                    _restore_orig()
                    sketch.constraints = []
        elif drive and sketch.constraints:
            sketch.solve(max_nfev=200, fallback_on_diverge=True)

        if drive and hole_fracs:
            self._place_holes_in_outline(sketch, entity_map, hole_fracs)
        if drive:
            self._move_to_origin(sketch)
        return sketch

    @staticmethod
    def _move_to_origin(sketch: Sketch) -> None:
        """Drive mode: shift the solved sketch so its lower-left corner is (0, 0) (a pure translation keeps
        every constraint satisfied; fixed points move with it)."""
        if not sketch.points:
            return
        dx = min(p.x for p in sketch.points.values())
        dy = min(p.y for p in sketch.points.values())
        circles = [e for e in sketch.entities.values() if isinstance(e, SketchCircle)]
        for e in circles:
            c = sketch.points[e.center_id]
            dx = min(dx, c.x - float(e.radius))
            dy = min(dy, c.y - float(e.radius))
        # an arc (or ellipse / spline) can bulge past its defining points: use its drawn outline
        for eid, e in sketch.entities.items():
            if isinstance(e, (SketchLine, SketchCircle)):
                continue
            for x, y in entity_polyline(sketch, eid):
                dx, dy = min(dx, x), min(dy, y)
        for p in sketch.points.values():
            p.x -= dx
            p.y -= dy

    @staticmethod
    def _place_holes_in_outline(
        sketch: Sketch, entity_map: dict[str, str], hole_fracs: dict[str, tuple[float, float]]
    ) -> None:
        """Drive mode: put each hole at its drawn relative position inside the solved outline, clear of the
        walls (hole centers carry no constraints, so moving them keeps the sketch solved)."""
        outline = [
            sketch.points[pid]
            for ent in sketch.entities.values()
            if isinstance(ent, SketchLine) and not ent.construction
            for pid in (ent.start_id, ent.end_id)
        ]
        if not outline:
            return
        x0, x1 = min(p.x for p in outline), max(p.x for p in outline)
        y0, y1 = min(p.y for p in outline), max(p.y for p in outline)
        for raw_id, (fx, fy) in hole_fracs.items():
            ent = sketch.entities.get(entity_map.get(raw_id, ""))
            if not isinstance(ent, SketchCircle):
                continue
            c = sketch.points[ent.center_id]
            if c.fixed:
                continue
            margin = float(ent.radius) + 0.5
            cx, cy = x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)
            if x1 - x0 > 2.0 * margin:
                cx = min(max(cx, x0 + margin), x1 - margin)
            if y1 - y0 > 2.0 * margin:
                cy = min(max(cy, y0 + margin), y1 - margin)
            c.x, c.y = cx, cy


def directions_without_a_size(result: IngestResult) -> list[str]:
    """``"width"`` / ``"height"`` when no size is assigned that way: the scale would come from the photo's resolution."""
    usable = {c.id for c in result.callouts if not c.check_value and c.value > 0.0}
    lines = {ln.id: ln for ln in result.lines}
    circles = {c.id for c in result.circles}
    found: set[str] = set()
    for binding in result.bindings:
        if binding.callout_id not in usable:
            continue
        line = lines.get(binding.target_primitive_id)
        if line is None:
            if lines and binding.target_primitive_id in circles:
                continue  # the size of a hole says nothing about the outline
            found |= {"width", "height"}
            continue
        dx, dy = (abs(line.end_mm[i] - line.start_mm[i]) for i in (0, 1))
        found |= {word for word, along, across in (("width", dx, dy), ("height", dy, dx)) if along > 0.3 * across}
    return [word for word in ("width", "height") if word not in found]


def ingest_to_part_document(
    result: IngestResult,
    *,
    part_name: str = "Imported Sketch Part",
    extrude_depth: Length | None = None,
    mode: str = "proportional",
) -> PartDocument:
    """Convert an IngestResult into a parametric PartDocument ready for rebuild & 3D export.

    ``mode``: ``"drive"`` (dimensions drive the geometry through the solver) or ``"proportional"`` (pre-scale
    the drawing to the dimensions); see ``SketchToCadBinder``."""
    binder = SketchToCadBinder()
    sketch = binder.bind(result, sketch_id="sk_imported", name="Imported Paper Sketch", mode=mode)
    depth = extrude_depth or Length.from_mm(result.config.extrude_depth_mm)
    if depth.mm <= 0.0:
        raise ValueError("The thickness of the part is not known.")

    doc = PartDocument(name=part_name)
    doc.units.display_unit = result.config.default_unit
    doc.add_feature(SketchFeature(id="sk_imported", name="Imported Paper Sketch", plane=SketchPlane.XY(), sketch=sketch))
    doc.add_feature(
        ExtrudeFeature(
            id="ext_imported",
            name="Base Extrude",
            sketch_id="sk_imported",
            distance=depth,
            operation=OperationType.NEW_BODY,
        )
    )
    return doc


def add_notches(doc: PartDocument, view: BlueprintView, thickness_mm: float) -> None:
    """Cut the notches of a long part into its front face, each as its own editable sketch and cut.

    Without a notch depth nothing is cut: the depth is never guessed.
    """
    if view.notch_depth_mm is None or not view.notches:
        return
    if view.notch_depth_mm >= thickness_mm:
        raise ValueError("The notch depth must be less than the part thickness. Type both under Dimensions & Thickness.")
    for i, notch in enumerate(view.notches, start=1):
        sketch = Sketch(id=f"sk_notch_{i}", name=f"Notch {i} Sketch")
        sketch.add_rectangle(
            notch.start_mm, 0.0, notch.size_mm, view.profile.height_mm, width_name=f"notch_{i}_width", height_name=f"notch_{i}_height"
        )
        doc.add_feature(SketchFeature(id=sketch.id, name=sketch.name, plane=SketchPlane.XY(offset_z=thickness_mm), sketch=sketch))
        doc.add_feature(
            ExtrudeFeature(
                id=f"cut_notch_{i}",
                name=f"Notch {i}",
                sketch_id=sketch.id,
                distance=Length.from_mm(view.notch_depth_mm),
                operation=OperationType.CUT,
                direction=ExtrudeDirection.REVERSE,
            )
        )
