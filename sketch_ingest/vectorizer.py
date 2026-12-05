"""Deterministic curve-preserving OpenCV vectorization and geometric cleanup."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from sketch_ingest.contracts import (
    DimensionBinding,
    IngestResult,
    PreprocessedSketch,
    VectorArc,
    VectorCircle,
    VectorLine,
    VectorSpline,
    VectorizationConfig,
)
from sketch_ingest.pipeline import PrimitiveVectorizer


@dataclass(slots=True)
class _PxLine:
    start: np.ndarray  # (2,) float64 pixel coords
    end: np.ndarray    # (2,) float64 pixel coords


@dataclass(slots=True)
class _PxArc:
    center: np.ndarray
    start: np.ndarray
    mid: np.ndarray
    end: np.ndarray
    radius: float


@dataclass(slots=True)
class _PxSpline:
    points: np.ndarray  # (K, 2) float64 pixel coords


_PxSeg = _PxLine | _PxArc | _PxSpline


def fit_circle_kasa(pts: np.ndarray) -> tuple[float, float, float, float]:
    """Closed-form Kasa algebraic circle fit -> (cx, cy, radius, rms_rel)."""
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    a = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    sol, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    r_sq = cx * cx + cy * cy + c
    if r_sq <= 1e-6:
        return cx, cy, 0.0, 1e9
    r = math.sqrt(r_sq)
    dists = np.hypot(x - cx, y - cy)
    rms = float(np.sqrt(np.mean((dists - r) ** 2)))
    return cx, cy, r, rms / max(r, 1e-6)


def fit_circle_taubin(pts: np.ndarray) -> tuple[float, float, float, float]:
    """Deterministic Taubin algebraic circle fit -> (cx, cy, radius, rms_rel)."""
    if len(pts) < 3:
        return fit_circle_kasa(pts)
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    mx = float(np.mean(x))
    my = float(np.mean(y))
    xi = x - mx
    yi = y - my
    zi = xi * xi + yi * yi

    mxx = float(np.mean(xi * xi))
    myy = float(np.mean(yi * yi))
    mxy = float(np.mean(xi * yi))
    mxz = float(np.mean(xi * zi))
    myz = float(np.mean(yi * zi))
    mzz = float(np.mean(zi * zi))
    mz = mxx + myy

    cov_xy = mxx * myy - mxy * mxy
    var_z = mzz - mz * mz
    a3 = 4.0 * mz
    a2 = -3.0 * mz * mz - mzz
    a1 = var_z * mz + 4.0 * cov_xy * mz - mxz * mxz - myz * myz
    a0 = mxz * (mxz * myy - myz * mxy) + myz * (myz * mxx - mxz * mxy) - var_z * cov_xy
    a22 = a2 + a2
    a33 = a3 + a3 + a3

    x_root = 0.0
    y_new = 1e20
    for _ in range(99):
        y_old = y_new
        y_new = a0 + x_root * (a1 + x_root * (a2 + x_root * a3))
        if abs(y_new) > abs(y_old):
            x_root = 0.0
            break
        dy = a1 + x_root * (a22 + x_root * a33)
        if abs(dy) < 1e-18:
            break
        x_next = x_root - y_new / dy
        if abs((x_next - x_root) / (abs(x_next) + 1e-12)) < 1e-12:
            x_root = x_next
            break
        x_root = x_next

    det = x_root * x_root - x_root * mz + cov_xy
    if abs(det) < 1e-12:
        return fit_circle_kasa(pts)

    xc = 0.5 * (mxz * (myy - x_root) - myz * mxy) / det
    yc = 0.5 * (myz * (mxx - x_root) - mxz * mxy) / det
    r_sq = xc * xc + yc * yc + mz
    if not math.isfinite(r_sq) or r_sq <= 1e-6:
        return fit_circle_kasa(pts)

    cx = mx + xc
    cy = my + yc
    r = math.sqrt(r_sq)
    dists = np.hypot(x - cx, y - cy)
    rms = float(np.sqrt(np.mean((dists - r) ** 2)))
    return cx, cy, r, rms / max(r, 1e-6)


def _pca_line_fit(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a line to 2D points via SVD; return (point_on_line, unit_dir, max_perp_dev)."""
    mean = np.mean(pts, axis=0)
    centered = pts - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[0]
    norm = float(np.linalg.norm(direction))
    if norm > 1e-9:
        direction = direction / norm
    else:
        direction = np.array([1.0, 0.0], dtype=np.float64)
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    devs = np.abs(centered @ normal)
    return mean, direction, float(np.max(devs)) if devs.size else 0.0


def _resample_closed_contour(pts: np.ndarray, step_px: float = 2.5) -> np.ndarray:
    """Resample a closed 2D contour uniformly by arc length."""
    closed = np.vstack([pts, pts[0:1]]).astype(np.float64)
    diffs = np.diff(closed, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 4.0:
        return pts.astype(np.float64)
    n_samples = max(12, int(round(total / step_px)))
    s_grid = np.linspace(0.0, total, n_samples, endpoint=False)
    xs = np.interp(s_grid, cum, closed[:, 0])
    ys = np.interp(s_grid, cum, closed[:, 1])
    return np.column_stack([xs, ys])


def _detect_split_indices(pts: np.ndarray, cfg: VectorizationConfig) -> list[int]:
    """Find sharp corners and straight<->curved tangent transitions along a closed contour."""
    n = len(pts)
    if n < 12:
        return [0]

    k = max(3, min(7, n // 18))
    angles = np.zeros(n, dtype=np.float64)
    curvatures = np.zeros(n, dtype=np.float64)

    # Smooth high-frequency pen jitter along closed contour before corner/curvature analysis
    s_pts = pts.astype(np.float64).copy()
    if n >= 16:
        for _ in range(2):
            s_pts = (
                0.15 * np.roll(s_pts, 2, axis=0)
                + 0.20 * np.roll(s_pts, 1, axis=0)
                + 0.30 * s_pts
                + 0.20 * np.roll(s_pts, -1, axis=0)
                + 0.15 * np.roll(s_pts, -2, axis=0)
            )

    for i in range(n):
        p_prev = s_pts[(i - k) % n]
        p_curr = s_pts[i]
        p_next = s_pts[(i + k) % n]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        l1 = float(np.linalg.norm(v1))
        l2 = float(np.linalg.norm(v2))
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        dot = float(np.dot(v1, v2)) / (l1 * l2)
        cross = float(v1[0] * v2[1] - v1[1] * v2[0]) / (l1 * l2)
        ang = abs(math.atan2(cross, max(-1.0, min(1.0, dot))))
        angles[i] = ang
        curvatures[i] = ang / max(0.5 * (l1 + l2), 1.0)

    corner_thresh = math.radians(cfg.corner_angle_threshold_deg)
    min_sep = max(2 * k + 2, 10)
    splits: list[int] = []

    # 1. Sharp corners: local maxima above corner_thresh
    for i in range(n):
        if angles[i] < corner_thresh:
            continue
        window = [angles[(i + d) % n] for d in range(-min_sep // 2, min_sep // 2 + 1)]
        if angles[i] >= max(window) - 1e-9:
            if all(min((i - s) % n, (s - i) % n) > min_sep for s in splits):
                splits.append(i)

    # 2. Smooth curvature transitions (straight run <-> circular arc tangent point)
    win = 5
    smooth_curv = np.array(
        [np.mean([curvatures[(i + d) % n] for d in range(-win // 2, win // 2 + 1)]) for i in range(n)]
    )
    is_curved = smooth_curv > 0.0075  # ~ R < 133 px

    # Only check transitions if loop has BOTH straight and curved runs
    if np.any(is_curved) and np.any(~is_curved):
        run_min = max(4, k)
        for i in range(n):
            prev_state = is_curved[(i - 1) % n]
            curr_state = is_curved[i]
            if prev_state == curr_state:
                continue
            # Ensure sustained states before and after transition
            before_ok = all(is_curved[(i - 1 - d) % n] == prev_state for d in range(run_min))
            after_ok = all(is_curved[(i + d) % n] == curr_state for d in range(run_min))
            if before_ok and after_ok:
                if all(min((i - s) % n, (s - i) % n) > k for s in splits):
                    splits.append(i)

    splits.sort()
    return splits if len(splits) >= 2 else []


def _simplify_polyline_dp(
    pts: np.ndarray,
    epsilon_px: float,
    max_points: int,
    *,
    closed: bool = False,
) -> np.ndarray:
    """Simplify a 2D polyline via Douglas-Peucker and cap total control points."""
    if len(pts) <= max_points:
        return pts.astype(np.float64)

    arr = pts.reshape(-1, 1, 2).astype(np.float32)
    eps = max(0.5, float(epsilon_px))
    simplified = pts
    for _ in range(5):
        approx = cv2.approxPolyDP(arr, eps, closed).reshape(-1, 2)
        simplified = approx
        if len(simplified) <= max_points:
            break
        eps *= 1.6

    if len(simplified) > max_points:
        idx = np.linspace(0, len(simplified) - 1, max_points, dtype=int)
        simplified = simplified[idx]

    simplified = simplified.astype(np.float64)
    if not closed and len(simplified) >= 2:
        simplified[0] = pts[0]
        simplified[-1] = pts[-1]
    return simplified


def _classify_subchain(sub_pts: np.ndarray, cfg: VectorizationConfig) -> _PxSeg:
    """Classify an open point chain deterministically as Line, Circular Arc, or Spline."""
    p_start = sub_pts[0].copy()
    p_end = sub_pts[-1].copy()
    chord = float(np.linalg.norm(p_end - p_start))

    if len(sub_pts) <= 4 or chord < 1e-3:
        return _PxLine(start=p_start, end=p_end)

    _, _, max_dev = _pca_line_fit(sub_pts)
    if max_dev <= max(2.2, chord * cfg.straightness_ratio):
        return _PxLine(start=p_start, end=p_end)

    # Try circular arc fit
    cx, cy, r, rms_rel = fit_circle_kasa(sub_pts)
    if rms_rel <= cfg.arc_fit_tolerance and 4.0 <= r <= 12.0 * max(chord, 1.0):
        mid_pt = sub_pts[len(sub_pts) // 2].copy()
        center = np.array([cx, cy], dtype=np.float64)
        # Check sweep angle via start -> mid -> end
        a0 = math.atan2(p_start[1] - cy, p_start[0] - cx)
        am = math.atan2(mid_pt[1] - cy, mid_pt[0] - cx)
        a1 = math.atan2(p_end[1] - cy, p_end[0] - cx)
        d_ccw = (a1 - a0) % (2.0 * math.pi)
        dm_ccw = (am - a0) % (2.0 * math.pi)
        sweep = d_ccw if 0.0 < dm_ccw < d_ccw else (2.0 * math.pi - d_ccw)
        if math.radians(15.0) <= sweep <= math.radians(345.0):
            # Project start/mid/end onto fitted circle for exact radius consistency
            def _proj(p: np.ndarray) -> np.ndarray:
                v = p - center
                nrm = float(np.linalg.norm(v))
                return center + (v / max(nrm, 1e-9)) * r

            return _PxArc(
                center=center,
                start=_proj(p_start),
                mid=_proj(mid_pt),
                end=_proj(p_end),
                radius=r,
            )

    # Fallback: preserve intentional freeform curve as a simplified spline (<= 8 control pts)
    ctrl = _simplify_polyline_dp(sub_pts, epsilon_px=max(2.0, 0.015 * chord), max_points=8, closed=False)
    return _PxSpline(points=ctrl)


def _extract_closed_loops_px(structural_mask: np.ndarray) -> list[np.ndarray]:
    """Extract single-centerline closed pixel contours for outer boundary + inner holes."""
    if np.count_nonzero(structural_mask) == 0:
        return []

    closed_mask = cv2.morphologyEx(
        structural_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    dt = cv2.distanceTransform(closed_mask, cv2.DIST_L2, 5)
    fg_dt = dt[closed_mask > 0]
    half_w = int(round(float(np.median(fg_dt)))) if fg_dt.size > 0 else 2
    half_w = max(1, min(10, half_w))

    contours, hierarchy = cv2.findContours(closed_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None or not contours:
        return []
    hier = hierarchy[0]

    def _children_of(parent_idx: int) -> list[int]:
        res: list[int] = []
        child = int(hier[parent_idx][2])
        while child != -1:
            res.append(child)
            child = int(hier[child][0])
        return res

    loops: list[np.ndarray] = []
    h, w = closed_mask.shape[:2]
    ero_k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * half_w + 1, 2 * half_w + 1))

    for idx in range(len(contours)):
        if hier[idx][3] != -1:
            continue
        outer_cnt = contours[idx]
        outer_area = float(cv2.contourArea(outer_cnt))
        if outer_area < 100.0:
            continue

        direct_children = _children_of(idx)
        large_cavity = None
        for ch_idx in direct_children:
            if float(cv2.contourArea(contours[ch_idx])) >= 0.25 * outer_area:
                large_cavity = ch_idx
                break

        if large_cavity is not None:
            # Outline-drawn outer boundary: erode filled outer contour by half stroke width
            filled_outer = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(filled_outer, [outer_cnt], -1, 255, thickness=cv2.FILLED)
            eroded = cv2.erode(filled_outer, ero_k, iterations=1)
            mid_cnts, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if mid_cnts:
                best_outer = max(mid_cnts, key=cv2.contourArea).reshape(-1, 2)
                loops.append(best_outer)
            else:
                loops.append(outer_cnt.reshape(-1, 2))

            # Inner cutouts/holes inside the cavity
            for hole_idx in _children_of(large_cavity):
                hole_cnt = contours[hole_idx]
                hole_area = float(cv2.contourArea(hole_cnt))
                if hole_area < 36.0:
                    continue
                grandkids = _children_of(hole_idx)
                hole_cav_cnt = None
                best_gk_area = 0.0
                for gk in grandkids:
                    gk_area = float(cv2.contourArea(contours[gk]))
                    if gk_area >= 36.0 and gk_area > best_gk_area:
                        best_gk_area = gk_area
                        hole_cav_cnt = contours[gk]

                if hole_cav_cnt is None:
                    # Try bridging a small pen-lift gap on an interior hole in a tight padded ROI
                    hx, hy, hw, hh = cv2.boundingRect(hole_cnt)
                    pad = 8
                    rx0, ry0 = max(0, hx - pad), max(0, hy - pad)
                    rx1, ry1 = min(w, hx + hw + pad), min(h, hy + hh + pad)
                    roi_stroke = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
                    shifted_cnt = hole_cnt.copy()
                    shifted_cnt[:, :, 0] -= rx0
                    shifted_cnt[:, :, 1] -= ry0
                    cv2.drawContours(roi_stroke, [shifted_cnt], -1, 255, thickness=cv2.FILLED)
                    roi_stroke = cv2.bitwise_and(closed_mask[ry0:ry1, rx0:rx1], roi_stroke)
                    roi_closed = cv2.morphologyEx(
                        roi_stroke, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                    )
                    rcnts, rhier = cv2.findContours(roi_closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                    if rhier is not None:
                        for ri, rc in enumerate(rcnts):
                            if rhier[0][ri][3] != -1 and float(cv2.contourArea(rc)) >= 36.0:
                                recovered = rc.copy()
                                recovered[:, :, 0] += rx0
                                recovered[:, :, 1] += ry0
                                hole_cav_cnt = recovered
                                break

                if hole_cav_cnt is not None:
                    filled_cav = np.zeros((h, w), dtype=np.uint8)
                    cv2.drawContours(filled_cav, [hole_cav_cnt], -1, 255, thickness=cv2.FILLED)
                    cx, cy, cw, ch = cv2.boundingRect(hole_cav_cnt)
                    cav_area = float(np.count_nonzero(filled_cav))
                    k_open = max(3, min(7, int(round(0.14 * min(cw, ch))) | 1))
                    opened_cav = cv2.morphologyEx(
                        filled_cav, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
                    )
                    if float(np.count_nonzero(opened_cav)) >= 0.65 * max(cav_area, 1.0):
                        filled_cav = opened_cav
                    dilated = cv2.dilate(filled_cav, ero_k, iterations=1)
                    h_cnts, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    if h_cnts:
                        loops.append(max(h_cnts, key=cv2.contourArea).reshape(-1, 2))
                else:
                    hole_peri = float(cv2.arcLength(hole_cnt, True))
                    if hole_peri > 1e-6 and (hole_area / hole_peri) >= max(2.2, 1.5 * half_w):
                        loops.append(hole_cnt.reshape(-1, 2))
        else:
            # Solid filled silhouette — reject thin 1-stroke open ribbons (e.g., stray dimension bars)
            peri_o = float(cv2.arcLength(outer_cnt, True))
            if peri_o > 1e-6 and (outer_area / peri_o) < max(2.5, 1.8 * half_w):
                continue
            loops.append(outer_cnt.reshape(-1, 2))
            for ch_idx in direct_children:
                if float(cv2.contourArea(contours[ch_idx])) >= 36.0:
                    loops.append(contours[ch_idx].reshape(-1, 2))

    return loops


def _line_intersection(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> np.ndarray | None:
    d1 = p2 - p1
    d2 = p4 - p3
    denom = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(denom) < 1e-6:
        return None
    diff = p3 - p1
    t = float(diff[0] * d2[1] - diff[1] * d2[0]) / denom
    return p1 + t * d1


def _drop_corner_bevels(segs: list[_PxSeg]) -> list[_PxSeg]:
    """Remove tiny corner bevel segments flanked by two longer non-collinear lines."""
    if len(segs) < 4:
        return segs
    filtered: list[_PxSeg] = []
    for idx_s, seg in enumerate(segs):
        if isinstance(seg, _PxLine):
            slen = float(np.linalg.norm(seg.end - seg.start))
            prev_s = segs[(idx_s - 1) % len(segs)]
            next_s = segs[(idx_s + 1) % len(segs)]
            if isinstance(prev_s, _PxLine) and isinstance(next_s, _PxLine):
                plen = float(np.linalg.norm(prev_s.end - prev_s.start))
                nlen = float(np.linalg.norm(next_s.end - next_s.start))
                if slen < min(30.0, 0.28 * min(plen, nlen)):
                    continue
        filtered.append(seg)
    return filtered if len(filtered) >= 3 else segs


def _merge_collinear_lines(segs: list[_PxSeg], angle_tol_rad: float) -> list[_PxSeg]:
    """Merge consecutive collinear _PxLine segments around a closed loop."""
    if len(segs) < 2:
        return segs
    cos_thresh = math.cos(max(angle_tol_rad, math.radians(5.0)))
    merged: list[_PxSeg] = [segs[0]]
    for seg in segs[1:]:
        prev = merged[-1]
        if isinstance(prev, _PxLine) and isinstance(seg, _PxLine):
            v1 = prev.end - prev.start
            v2 = seg.end - seg.start
            l1 = float(np.linalg.norm(v1))
            l2 = float(np.linalg.norm(v2))
            if l1 > 1e-6 and l2 > 1e-6 and (float(np.dot(v1, v2)) / (l1 * l2)) >= cos_thresh:
                prev.end = seg.end.copy()
                continue
        merged.append(seg)
    if len(merged) >= 2 and isinstance(merged[0], _PxLine) and isinstance(merged[-1], _PxLine):
        v1 = merged[-1].end - merged[-1].start
        v2 = merged[0].end - merged[0].start
        l1 = float(np.linalg.norm(v1))
        l2 = float(np.linalg.norm(v2))
        if l1 > 1e-6 and l2 > 1e-6 and (float(np.dot(v1, v2)) / (l1 * l2)) >= cos_thresh:
            merged[0].start = merged[-1].start.copy()
            merged.pop()
    return merged


def _cleanup_loop_segments(segs: list[_PxSeg], cfg: VectorizationConfig, mm_per_px: float) -> list[_PxSeg]:
    """Snap near-H/V lines, merge collinear fragments, and close endpoints without flattening curves."""
    if not segs:
        return segs

    ortho_rad = math.radians(cfg.ortho_angle_tolerance_deg)
    merge_tol = max(ortho_rad, math.radians(10.0))
    snap_px = max(6.0, cfg.snap_tolerance_mm / max(mm_per_px, 1e-6))

    # -1. Flatten shallow micro-arcs / micro-splines produced by hand-drawn line wobble
    flattened: list[_PxSeg] = []
    n_orig = len(segs)
    for idx_s, seg in enumerate(segs):
        if isinstance(seg, _PxArc):
            chord_vec = seg.end - seg.start
            chord = float(np.linalg.norm(chord_vec))
            if chord > 1e-6:
                u = chord_vec / chord
                nrm_u = np.array([-u[1], u[0]], dtype=np.float64)
                sagitta = abs(float(np.dot(seg.mid - seg.start, nrm_u)))
                if sagitta <= max(3.5, chord * max(cfg.straightness_ratio, 0.045)):
                    flattened.append(_PxLine(start=seg.start.copy(), end=seg.end.copy()))
                    continue
            prev_is_line = isinstance(segs[(idx_s - 1) % n_orig], _PxLine)
            next_is_line = isinstance(segs[(idx_s + 1) % n_orig], _PxLine)
            if chord < 18.0 and prev_is_line and next_is_line:
                flattened.append(_PxLine(start=seg.start.copy(), end=seg.end.copy()))
                continue
        elif isinstance(seg, _PxSpline):
            p0, p1 = seg.points[0], seg.points[-1]
            chord_vec = p1 - p0
            chord = float(np.linalg.norm(chord_vec))
            if chord > 1e-6:
                u = chord_vec / chord
                nrm_u = np.array([-u[1], u[0]], dtype=np.float64)
                max_dev = max(abs(float(np.dot(pt - p0, nrm_u))) for pt in seg.points)
                if max_dev <= max(3.5, chord * max(cfg.straightness_ratio, 0.045)):
                    flattened.append(_PxLine(start=p0.copy(), end=p1.copy()))
                    continue
            prev_is_line = isinstance(segs[(idx_s - 1) % n_orig], _PxLine)
            next_is_line = isinstance(segs[(idx_s + 1) % n_orig], _PxLine)
            if chord < 18.0 and prev_is_line and next_is_line:
                flattened.append(_PxLine(start=p0.copy(), end=p1.copy()))
                continue
        flattened.append(seg)
    segs = flattened

    # 0. Iteratively collapse corner bevels and collinear line fragments
    for _ in range(3):
        prev_len = len(segs)
        segs = _drop_corner_bevels(segs)
        segs = _merge_collinear_lines(segs, merge_tol)
        if len(segs) == prev_len:
            break

    # 1. Orthogonal snapping on lines only
    if cfg.auto_snap_orthogonal:
        for seg in segs:
            if not isinstance(seg, _PxLine):
                continue
            mid = 0.5 * (seg.start + seg.end)
            vec = seg.end - seg.start
            length = float(np.linalg.norm(vec))
            if length < 1e-6:
                continue
            ang = math.atan2(vec[1], vec[0])
            if abs(ang) <= ortho_rad or abs(abs(ang) - math.pi) <= ortho_rad:
                seg.start[1] = mid[1]
                seg.end[1] = mid[1]
            elif abs(abs(ang) - 0.5 * math.pi) <= ortho_rad:
                seg.start[0] = mid[0]
                seg.end[0] = mid[0]

        # Re-merge consecutive horizontal/vertical segments created by snapping
        segs = _merge_collinear_lines(segs, merge_tol)

        # In a 4-edge quad where 3 edges are already H/V and the 4th is within 15 deg, snap it for clean 90 deg closure
        if len(segs) == 4 and all(isinstance(s, _PxLine) for s in segs):
            hv_flags = []
            for seg in segs:
                assert isinstance(seg, _PxLine)
                vec = seg.end - seg.start
                ang = abs(math.atan2(vec[1], vec[0]))
                is_h = ang <= math.radians(1.0) or abs(ang - math.pi) <= math.radians(1.0)
                is_v = abs(ang - 0.5 * math.pi) <= math.radians(1.0)
                hv_flags.append(is_h or is_v)
            if sum(hv_flags) == 3:
                bad_idx = hv_flags.index(False)
                seg = segs[bad_idx]
                assert isinstance(seg, _PxLine)
                mid = 0.5 * (seg.start + seg.end)
                vec = seg.end - seg.start
                ang = math.atan2(vec[1], vec[0])
                wide_rad = math.radians(15.0)
                if abs(ang) <= wide_rad or abs(abs(ang) - math.pi) <= wide_rad:
                    seg.start[1] = mid[1]
                    seg.end[1] = mid[1]
                elif abs(abs(ang) - 0.5 * math.pi) <= wide_rad:
                    seg.start[0] = mid[0]
                    seg.end[0] = mid[0]

        for _ in range(2):
            prev_len = len(segs)
            segs = _drop_corner_bevels(segs)
            segs = _merge_collinear_lines(segs, merge_tol)
            if len(segs) == prev_len:
                break

    # 2. Corner intersection & endpoint closure
    n = len(segs)
    if n >= 2:
        for i in range(n):
            a = segs[i]
            b = segs[(i + 1) % n]
            a_end = a.end if isinstance(a, (_PxLine, _PxArc)) else a.points[-1]
            b_start = b.start if isinstance(b, (_PxLine, _PxArc)) else b.points[0]

            if isinstance(a, _PxLine) and isinstance(b, _PxLine):
                inter = _line_intersection(a.start, a.end, b.start, b.end)
                if inter is not None and float(np.linalg.norm(inter - 0.5 * (a_end + b_start))) <= max(18.0, 4.0 * snap_px):
                    a.end = inter.copy()
                    b.start = inter.copy()
                    continue

            mid_pt = 0.5 * (a_end + b_start)
            if isinstance(a, _PxArc) and not isinstance(b, _PxArc):
                # Keep arc endpoint exact on arc's circle
                vec = mid_pt - a.center
                nrm = float(np.linalg.norm(vec))
                on_arc = a.center + (vec / max(nrm, 1e-9)) * a.radius
                a.end = on_arc.copy()
                if isinstance(b, _PxLine):
                    b.start = on_arc.copy()
                else:
                    b.points[0] = on_arc.copy()
            elif isinstance(b, _PxArc) and not isinstance(a, _PxArc):
                vec = mid_pt - b.center
                nrm = float(np.linalg.norm(vec))
                on_arc = b.center + (vec / max(nrm, 1e-9)) * b.radius
                b.start = on_arc.copy()
                if isinstance(a, _PxLine):
                    a.end = on_arc.copy()
                else:
                    a.points[-1] = on_arc.copy()
            else:
                if isinstance(a, (_PxLine, _PxArc)):
                    a.end = mid_pt.copy()
                else:
                    a.points[-1] = mid_pt.copy()
                if isinstance(b, (_PxLine, _PxArc)):
                    b.start = mid_pt.copy()
                else:
                    b.points[0] = mid_pt.copy()

    return segs


def _prune_hole_leader_ticks(raw_loop: np.ndarray) -> np.ndarray:
    """Prune short attached leader/arrow ticks from a closed interior hole contour."""
    pts_i32 = raw_loop.reshape(-1, 1, 2).astype(np.int32)
    x, y, bw, bh = cv2.boundingRect(pts_i32)
    if bw < 8 or bh < 8:
        return raw_loop
    raw_area = float(cv2.contourArea(pts_i32))
    if raw_area < 36.0:
        return raw_loop

    pad = 10
    w_loc = bw + 2 * pad
    h_loc = bh + 2 * pad
    local = np.zeros((h_loc, w_loc), dtype=np.uint8)
    shifted = pts_i32.copy()
    shifted[:, :, 0] -= (x - pad)
    shifted[:, :, 1] -= (y - pad)
    cv2.drawContours(local, [shifted], -1, 255, thickness=cv2.FILLED)

    k = max(3, min(9, int(round(0.15 * min(bw, bh))) | 1))
    opened = cv2.morphologyEx(local, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cnts, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return raw_loop
    best = max(cnts, key=cv2.contourArea)
    if float(cv2.contourArea(best)) >= 0.65 * raw_area and len(best) >= 5:
        out = best.reshape(-1, 2).copy()
        out[:, 0] += (x - pad)
        out[:, 1] += (y - pad)
        return out
    return raw_loop


def _classify_interior_hole_circle(
    raw_loop: np.ndarray,
    pts: np.ndarray,
    config: VectorizationConfig,
) -> tuple[float, float, float] | None:
    """Classify a closed interior loop as (cx, cy, radius_px) if circular/slightly oval."""
    work_loop = _prune_hole_leader_ticks(raw_loop)
    work_pts = _resample_closed_contour(work_loop, step_px=2.5) if len(work_loop) >= 5 else pts
    if len(work_pts) < 6:
        return None

    work_f32 = work_loop.reshape(-1, 1, 2).astype(np.float32)
    area = float(cv2.contourArea(work_f32))
    peri = float(cv2.arcLength(work_f32, True))
    if area < 36.0 or peri < 12.0:
        return None

    circularity = 4.0 * math.pi * area / (peri * peri + 1e-6)
    poly_v = len(cv2.approxPolyDP(work_f32, 0.025 * peri, True))
    cx, cy, r_kasa, rms_rel = fit_circle_kasa(work_pts)

    if len(work_f32) >= 5:
        (ex, ey), (ma, MA), _ = cv2.fitEllipse(work_f32)
        minor = float(min(ma, MA))
        major = float(max(ma, MA))
        if minor > 1e-3:
            oval_ratio = major / minor
            r_ell = 0.25 * (major + minor)
        else:
            oval_ratio = 99.0
            r_ell = r_kasa
            ex, ey = cx, cy
    else:
        x_min, y_min = np.min(work_pts, axis=0)
        x_max, y_max = np.max(work_pts, axis=0)
        bw = max(float(x_max - x_min), 1e-6)
        bh = max(float(y_max - y_min), 1e-6)
        oval_ratio = max(bw, bh) / min(bw, bh)
        ex, ey, r_ell = cx, cy, r_kasa

    # Guard against crisp 4-cornered rectangular cutouts
    if not (poly_v >= 5 or rms_rel <= 0.06 or (circularity >= 0.80 and rms_rel <= 0.11)):
        return None

    r_eff = r_kasa if rms_rel <= 0.08 else r_ell
    if r_eff < 4.0 or oval_ratio > config.hole_max_oval_ratio:
        return None

    max_oval_rms = max(config.hole_circle_fit_tolerance * 1.85, 0.26)
    is_circle = (rms_rel <= config.hole_circle_fit_tolerance) or (
        circularity >= config.hole_min_circularity and rms_rel <= max_oval_rms and poly_v >= 5
    )
    if not is_circle:
        return None

    if rms_rel <= 0.08:
        return (cx, cy, r_kasa)
    return (float(ex), float(ey), float(r_ell))


def _hough_fallback_for_hole_roi(
    mask_img: np.ndarray,
    bbox_px: tuple[int, int, int, int],
    config: VectorizationConfig,
) -> tuple[float, float, float] | None:
    """Deterministic cv2.HoughCircles fallback with stroke-overlap verification on a hole ROI."""
    img_h, img_w = mask_img.shape[:2]
    x0, y0, bw, bh = bbox_px
    if min(bw, bh) < 10:
        return None
    if (max(bw, bh) / max(min(bw, bh), 1)) > config.hole_max_oval_ratio * 1.35:
        return None

    pad = 12
    rx0 = max(0, x0 - pad)
    ry0 = max(0, y0 - pad)
    rx1 = min(img_w, x0 + bw + pad)
    ry1 = min(img_h, y0 + bh + pad)
    roi = mask_img[ry0:ry1, rx0:rx1]
    if roi.size == 0:
        return None

    blurred = cv2.GaussianBlur(roi, (5, 5), 1.2)
    min_r = max(5, int(0.28 * min(bw, bh)))
    max_r = max(min_r + 3, int(0.65 * max(bw, bh)))
    min_dist = max(12, min(bw, bh) // 2)
    detected = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dist,
        param1=100,
        param2=16,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if detected is None:
        return None

    roi_dil = cv2.dilate(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    rh, rw = roi_dil.shape[:2]
    angles = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    best_overlap = 0.0
    best_circle: tuple[float, float, float] | None = None
    for hx, hy, hr in detected[0]:
        if hr < 4.0:
            continue
        xs = np.round(hx + hr * cos_a).astype(int)
        ys = np.round(hy + hr * sin_a).astype(int)
        in_bounds = (xs >= 0) & (xs < rw) & (ys >= 0) & (ys < rh)
        if np.count_nonzero(in_bounds) < 24:
            continue
        hits = np.count_nonzero(roi_dil[ys[in_bounds], xs[in_bounds]] > 0)
        overlap = float(hits) / float(len(angles))
        if overlap >= 0.55 and overlap > best_overlap:
            best_overlap = overlap
            best_circle = (float(rx0 + hx), float(ry0 + hy), float(hr))

    return best_circle


class OpenCvGeometryVectorizer(PrimitiveVectorizer):
    """Deterministic OpenCV + numerical primitive vectorizer with curve preservation."""

    def vectorize_full(
        self,
        pre: PreprocessedSketch,
        config: VectorizationConfig,
    ) -> tuple[list[VectorLine], list[VectorCircle], list[VectorArc], list[VectorSpline]]:
        mm_per_px = (
            pre.source_image.calibration_mm_per_px
            if pre.source_image.calibration_mm_per_px is not None
            else (25.4 / max(pre.source_image.dpi, 1.0)) / max(pre.scale_factor, 1e-6)
        )
        img_h = float(pre.height_px)

        def to_cad_mm(pt_px: np.ndarray) -> tuple[float, float]:
            return (float(pt_px[0]) * mm_per_px, (img_h - float(pt_px[1])) * mm_per_px)

        loops_px = _extract_closed_loops_px(pre.structural_mask)

        # Compute loop areas & polygons to identify interior hole loops cleanly
        loop_polys: list[tuple[np.ndarray, float]] = []
        for raw_loop in loops_px:
            poly = raw_loop.reshape(-1, 1, 2).astype(np.float32)
            loop_polys.append((poly, float(cv2.contourArea(poly))))

        lines: list[VectorLine] = []
        circles: list[VectorCircle] = []
        arcs: list[VectorArc] = []
        splines: list[VectorSpline] = []

        l_idx = 0
        c_idx = 0
        a_idx = 0
        s_idx = 0
        interior_circle_px: list[tuple[float, float, float]] = []
        interior_loop_polys: list[np.ndarray] = []
        outer_loop_polys: list[np.ndarray] = []

        for idx_loop, raw_loop in enumerate(loops_px):
            pts = _resample_closed_contour(raw_loop, step_px=2.5)
            if len(pts) < 6:
                continue

            loop_area = loop_polys[idx_loop][1]
            centroid = np.mean(pts, axis=0)
            is_interior_hole = any(
                j != idx_loop
                and loop_polys[j][1] > max(4.0 * loop_area, 1.0)
                and cv2.pointPolygonTest(loop_polys[j][0], (float(centroid[0]), float(centroid[1])), False) >= 0
                for j in range(len(loop_polys))
            )

            if is_interior_hole:
                interior_loop_polys.append(loop_polys[idx_loop][0])
                circ_fit = _classify_interior_hole_circle(raw_loop, pts, config)
                raw_f32 = raw_loop.reshape(-1, 1, 2).astype(np.float32)
                bx, by, bw, bh = cv2.boundingRect(raw_f32)
                if circ_fit is None:
                    poly_v = len(cv2.approxPolyDP(raw_f32, 0.025 * cv2.arcLength(raw_f32, True), True))
                    if poly_v >= 5:
                        circ_fit = _hough_fallback_for_hole_roi(pre.structural_mask, (bx, by, bw, bh), config)
                if circ_fit is not None:
                    cx, cy, r_eff = circ_fit
                    is_dup = any(
                        math.hypot(cx - ox, cy - oy) <= max(r_eff, orad, 10.0)
                        for ox, oy, orad in interior_circle_px
                    )
                    if not is_dup:
                        interior_circle_px.append((cx, cy, r_eff))
                        c_idx += 1
                        circles.append(
                            VectorCircle(
                                id=f"circle_{c_idx}",
                                center_mm=to_cad_mm(np.array([cx, cy])),
                                radius_mm=float(r_eff * mm_per_px),
                            )
                        )
                    continue
            else:
                outer_loop_polys.append(loop_polys[idx_loop][0])
                x_min, y_min = np.min(pts, axis=0)
                x_max, y_max = np.max(pts, axis=0)
                aspect = float(x_max - x_min) / max(float(y_max - y_min), 1e-6)
                cx, cy, r, rms_rel = fit_circle_kasa(pts)
                if 0.80 <= aspect <= 1.25 and r >= 4.0 and rms_rel <= config.circle_fit_tolerance:
                    c_idx += 1
                    circles.append(
                        VectorCircle(
                            id=f"circle_{c_idx}",
                            center_mm=to_cad_mm(np.array([cx, cy])),
                            radius_mm=float(r * mm_per_px),
                        )
                    )
                    continue

            if loop_area < 120.0:
                continue

            # Split into sub-chains at sharp corners and tangent transitions
            splits = _detect_split_indices(pts, config)
            if len(splits) > 24:
                peri = float(cv2.arcLength(raw_loop.reshape(-1, 1, 2).astype(np.float32), True))
                denoised = cv2.approxPolyDP(
                    raw_loop.reshape(-1, 1, 2).astype(np.float32),
                    max(2.0, 0.004 * peri),
                    True,
                ).reshape(-1, 2)
                if len(denoised) >= 6:
                    pts = _resample_closed_contour(denoised, step_px=2.5)
                    splits = _detect_split_indices(pts, config)

            if not splits or len(splits) > 24:
                # Closed freeform loop without sharp corners (or overly noisy loop -> capped spline)
                s_idx += 1
                peri = float(cv2.arcLength(pts.reshape(-1, 1, 2).astype(np.float32), True))
                ctrl_px = _simplify_polyline_dp(pts, epsilon_px=max(2.5, 0.006 * peri), max_points=12, closed=True)
                ctrl = [to_cad_mm(p) for p in ctrl_px]
                splines.append(VectorSpline(id=f"spline_{s_idx}", control_points_mm=ctrl, closed=True))
                continue

            sub_segs: list[_PxSeg] = []
            n_pts = len(pts)
            for si in range(len(splits)):
                i0 = splits[si]
                i1 = splits[(si + 1) % len(splits)]
                if i1 > i0:
                    sub = pts[i0 : i1 + 1]
                else:
                    sub = np.vstack([pts[i0:], pts[: i1 + 1]])
                sub_segs.append(_classify_subchain(sub, config))

            cleaned_segs = _cleanup_loop_segments(sub_segs, config, mm_per_px)

            for seg in cleaned_segs:
                if isinstance(seg, _PxLine):
                    if float(np.linalg.norm(seg.end - seg.start)) < 2.0:
                        continue
                    l_idx += 1
                    lines.append(
                        VectorLine(
                            id=f"line_{l_idx}",
                            start_mm=to_cad_mm(seg.start),
                            end_mm=to_cad_mm(seg.end),
                        )
                    )
                elif isinstance(seg, _PxArc):
                    c_mm = to_cad_mm(seg.center)
                    s_mm = to_cad_mm(seg.start)
                    m_mm = to_cad_mm(seg.mid)
                    e_mm = to_cad_mm(seg.end)
                    # Determine exact CCW in CAD Y-up coordinates using midpoint
                    a0 = math.atan2(s_mm[1] - c_mm[1], s_mm[0] - c_mm[0])
                    am = math.atan2(m_mm[1] - c_mm[1], m_mm[0] - c_mm[0])
                    a1 = math.atan2(e_mm[1] - c_mm[1], e_mm[0] - c_mm[0])
                    d_ccw = (a1 - a0) % (2.0 * math.pi)
                    dm_ccw = (am - a0) % (2.0 * math.pi)
                    is_ccw = 0.0 < dm_ccw < d_ccw
                    a_idx += 1
                    arcs.append(
                        VectorArc(
                            id=f"arc_{a_idx}",
                            center_mm=c_mm,
                            start_mm=s_mm,
                            end_mm=e_mm,
                            ccw=is_ccw,
                        )
                    )
                elif isinstance(seg, _PxSpline):
                    s_idx += 1
                    splines.append(
                        VectorSpline(
                            id=f"spline_{s_idx}",
                            control_points_mm=[to_cad_mm(p) for p in seg.points],
                            closed=False,
                        )
                    )

        # Secondary pass: recover unclosed interior hole strokes (e.g., pen-lift gaps inside primary outer loop)
        if outer_loop_polys and np.count_nonzero(pre.structural_mask) > 0:
            sh, sw = pre.structural_mask.shape[:2]
            interior_zone = np.zeros((sh, sw), dtype=np.uint8)
            for op in outer_loop_polys:
                cv2.fillPoly(interior_zone, [op.reshape(-1, 2).astype(np.int32)], 255)
            interior_zone = cv2.erode(interior_zone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
            for ip in interior_loop_polys:
                cv2.drawContours(interior_zone, [ip.reshape(-1, 2).astype(np.int32)], -1, 0, thickness=cv2.FILLED)
                cv2.drawContours(interior_zone, [ip.reshape(-1, 2).astype(np.int32)], -1, 0, thickness=16)
            for tr in pre.text_regions:
                tx, ty, tw_r, th_r = tr.bbox_px
                cv2.rectangle(interior_zone, (max(0, tx), max(0, ty)), (min(sw, tx + tw_r), min(sh, ty + th_r)), 0, -1)

            rem_inside = cv2.bitwise_and(pre.structural_mask, interior_zone)
            if np.count_nonzero(rem_inside) > 36:
                # Cluster nearby fragmented interior hole strokes before hole classification / Hough fallback
                rem_dil = cv2.dilate(rem_inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
                n_grp, grp_labels, grp_stats, _ = cv2.connectedComponentsWithStats(rem_dil, connectivity=8)
                k_gap = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
                for lbl in range(1, n_grp):
                    bx = int(grp_stats[lbl, cv2.CC_STAT_LEFT])
                    by = int(grp_stats[lbl, cv2.CC_STAT_TOP])
                    bw = int(grp_stats[lbl, cv2.CC_STAT_WIDTH])
                    bh = int(grp_stats[lbl, cv2.CC_STAT_HEIGHT])
                    if min(bw, bh) < 12:
                        continue
                    if (max(bw, bh) / max(min(bw, bh), 1)) > config.hole_max_oval_ratio * 1.25:
                        continue

                    pad = 16
                    rx0, ry0 = max(0, bx - pad), max(0, by - pad)
                    rx1, ry1 = min(sw, bx + bw + pad), min(sh, by + bh + pad)
                    grp_mask = (grp_labels[ry0:ry1, rx0:rx1] == lbl).astype(np.uint8) * 255
                    comp_roi = cv2.bitwise_and(rem_inside[ry0:ry1, rx0:rx1], grp_mask)
                    if int(np.count_nonzero(comp_roi)) < 40:
                        continue
                    ys_r, xs_r = np.nonzero(comp_roi)
                    cbw = int(xs_r.max() - xs_r.min() + 1)
                    cbh = int(ys_r.max() - ys_r.min() + 1)
                    if min(cbw, cbh) < 12 or (max(cbw, cbh) / max(min(cbw, cbh), 1)) > config.hole_max_oval_ratio:
                        continue
                    closed_roi = cv2.morphologyEx(comp_roi, cv2.MORPH_CLOSE, k_gap)

                    cand_circ: tuple[float, float, float] | None = None
                    rcnts, rhier = cv2.findContours(closed_roi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                    if rhier is not None:
                        cavs = [rc for ri, rc in enumerate(rcnts) if rhier[0][ri][3] != -1 and cv2.contourArea(rc) >= 36.0]
                        if cavs:
                            best_cav = max(cavs, key=cv2.contourArea).reshape(-1, 2).copy()
                            best_cav[:, 0] += rx0
                            best_cav[:, 1] += ry0
                            pts_c = _resample_closed_contour(best_cav, step_px=2.5)
                            cand_circ = _classify_interior_hole_circle(best_cav, pts_c, config)
                    if cand_circ is None:
                        cand_circ = _hough_fallback_for_hole_roi(comp_roi, (0, 0, rx1 - rx0, ry1 - ry0), config)
                        if cand_circ is not None:
                            cand_circ = (cand_circ[0] + rx0, cand_circ[1] + ry0, cand_circ[2])

                    if cand_circ is not None:
                        cx, cy, r_eff = cand_circ
                        is_dup = any(
                            math.hypot(cx - ox, cy - oy) <= max(r_eff, orad, 10.0)
                            for ox, oy, orad in interior_circle_px
                        )
                        if not is_dup:
                            interior_circle_px.append((cx, cy, r_eff))
                            c_idx += 1
                            circles.append(
                                VectorCircle(
                                    id=f"circle_{c_idx}",
                                    center_mm=to_cad_mm(np.array([cx, cy])),
                                    radius_mm=float(r_eff * mm_per_px),
                                )
                            )

        return lines, circles, arcs, splines

    def vectorize(
        self,
        binary_image: object,
        config: VectorizationConfig,
    ) -> tuple[list[VectorLine], list[VectorCircle], list[VectorArc]]:
        assert isinstance(binary_image, PreprocessedSketch)
        lines, circles, arcs, _ = self.vectorize_full(binary_image, config)
        return lines, circles, arcs


def _sample_primitive_points_mm(prim: VectorLine | VectorCircle | VectorArc | VectorSpline) -> list[tuple[float, float]]:
    """Sample a vectorized primitive deterministically into 2D millimeter points."""
    if isinstance(prim, VectorLine):
        dx = prim.end_mm[0] - prim.start_mm[0]
        dy = prim.end_mm[1] - prim.start_mm[1]
        steps = max(4, min(32, int(math.hypot(dx, dy) / 2.0)))
        return [
            (prim.start_mm[0] + dx * (i / steps), prim.start_mm[1] + dy * (i / steps))
            for i in range(steps + 1)
        ]
    if isinstance(prim, VectorCircle):
        cx, cy = prim.center_mm
        r = prim.radius_mm
        return [
            (cx + r * math.cos(2.0 * math.pi * i / 36.0), cy + r * math.sin(2.0 * math.pi * i / 36.0))
            for i in range(36)
        ]
    if isinstance(prim, VectorArc):
        cx, cy = prim.center_mm
        r = math.hypot(prim.start_mm[0] - cx, prim.start_mm[1] - cy)
        a0 = math.atan2(prim.start_mm[1] - cy, prim.start_mm[0] - cx)
        a1 = math.atan2(prim.end_mm[1] - cy, prim.end_mm[0] - cx)
        sweep = (a1 - a0) % (2.0 * math.pi) if prim.ccw else -((a0 - a1) % (2.0 * math.pi))
        if abs(sweep) < 1e-6:
            sweep = 2.0 * math.pi if prim.ccw else -2.0 * math.pi
        steps = 24
        return [
            (cx + r * math.cos(a0 + sweep * (i / steps)), cy + r * math.sin(a0 + sweep * (i / steps)))
            for i in range(steps + 1)
        ]
    # VectorSpline
    pts = list(prim.control_points_mm)
    if prim.closed and len(pts) >= 2 and pts[0] != pts[-1]:
        pts.append(pts[0])
    if len(pts) < 2:
        return pts
    out: list[tuple[float, float]] = []
    for idx in range(len(pts) - 1):
        ax, ay = pts[idx]
        bx, by = pts[idx + 1]
        sub_n = 4
        for s_i in range(sub_n):
            t = s_i / sub_n
            out.append((ax + (bx - ax) * t, ay + (by - ay) * t))
    out.append(pts[-1])
    return out


def _order_selected_chains_mm(
    prims: list[VectorLine | VectorCircle | VectorArc | VectorSpline],
) -> list[tuple[float, float]]:
    """Order sampled point chains end-to-end by nearest endpoint for continuous Arc/Spline fits."""
    chains = [_sample_primitive_points_mm(p) for p in prims]
    chains = [c for c in chains if len(c) >= 2]
    if not chains:
        return []
    ordered = list(chains[0])
    remaining = chains[1:]
    while remaining:
        h_pt = ordered[0]
        t_pt = ordered[-1]
        best_idx = 0
        best_mode = "append"
        best_d = float("inf")
        for idx, ch in enumerate(remaining):
            d_ta = math.hypot(t_pt[0] - ch[0][0], t_pt[1] - ch[0][1])
            d_tb = math.hypot(t_pt[0] - ch[-1][0], t_pt[1] - ch[-1][1])
            d_ha = math.hypot(h_pt[0] - ch[-1][0], h_pt[1] - ch[-1][1])
            d_hb = math.hypot(h_pt[0] - ch[0][0], h_pt[1] - ch[0][1])
            cand = min(
                (d_ta, "append"),
                (d_tb, "append_rev"),
                (d_ha, "prepend"),
                (d_hb, "prepend_rev"),
                key=lambda x: x[0],
            )
            if cand[0] < best_d:
                best_d = cand[0]
                best_idx = idx
                best_mode = cand[1]
        nxt = remaining.pop(best_idx)
        if best_mode == "append":
            ordered.extend(nxt)
        elif best_mode == "append_rev":
            ordered.extend(reversed(nxt))
        elif best_mode == "prepend":
            ordered = list(nxt) + ordered
        else:
            ordered = list(reversed(nxt)) + ordered
    return ordered


def _circumcircle_3pts(
    p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]
) -> tuple[float, float, float] | None:
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    if not math.isfinite(r) or r <= 1e-6:
        return None
    return (ux, uy, r)


def _next_primitive_id(prefix: str, existing_ids: set[str]) -> str:
    idx = 1
    while f"{prefix}_{idx}" in existing_ids:
        idx += 1
    cand = f"{prefix}_{idx}"
    existing_ids.add(cand)
    return cand


def convert_selected_primitives(
    result: IngestResult,
    selected_ids: Sequence[str],
    target_shape: str,
    *,
    diameter_mm: float | None = None,
    width_mm: float | None = None,
    height_mm: float | None = None,
) -> list[str]:
    """Deterministically convert selected messy/fragmented primitives into a clean CAD shape."""
    shape = target_shape.strip().lower()
    if shape not in {"line", "circle", "arc", "rectangle", "slot", "spline"}:
        raise ValueError(f"Unsupported target shape conversion: {target_shape!r}")

    sel_set = set(selected_ids)
    if not sel_set:
        raise ValueError("No primitives selected for shape conversion.")

    selected_prims: list[VectorLine | VectorCircle | VectorArc | VectorSpline] = []
    for lst in (result.lines, result.circles, result.arcs, result.splines):
        for p in lst:
            if p.id in sel_set:
                selected_prims.append(p)

    if not selected_prims:
        raise ValueError("Selected primitive IDs were not found in IngestResult.")

    all_pts_list: list[tuple[float, float]] = []
    for p in selected_prims:
        all_pts_list.extend(_sample_primitive_points_mm(p))
    pts = np.asarray(all_pts_list, dtype=np.float64)
    if len(pts) < 2:
        raise ValueError("Insufficient geometry points to convert selection.")

    # Remove selected primitives from result containers
    result.lines = [p for p in result.lines if p.id not in sel_set]
    result.circles = [p for p in result.circles if p.id not in sel_set]
    result.arcs = [p for p in result.arcs if p.id not in sel_set]
    result.splines = [p for p in result.splines if p.id not in sel_set]

    existing_ids: set[str] = {
        *(p.id for p in result.lines),
        *(p.id for p in result.circles),
        *(p.id for p in result.arcs),
        *(p.id for p in result.splines),
    }

    x0, y0 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
    x1, y1 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
    bw = max(x1 - x0, 0.5)
    bh = max(y1 - y0, 0.5)
    bbox_cx, bbox_cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    new_ids: list[str] = []

    if shape == "line":
        mean, u_dir, _ = _pca_line_fit(pts)
        ts = (pts - mean) @ u_dir
        p_a = mean + float(np.min(ts)) * u_dir
        p_b = mean + float(np.max(ts)) * u_dir
        if result.config.auto_snap_orthogonal:
            ang = math.atan2(p_b[1] - p_a[1], p_b[0] - p_a[0])
            tol = math.radians(result.config.ortho_angle_tolerance_deg)
            mid_y = 0.5 * (p_a[1] + p_b[1])
            mid_x = 0.5 * (p_a[0] + p_b[0])
            if abs(ang) <= tol or abs(abs(ang) - math.pi) <= tol:
                p_a[1] = mid_y
                p_b[1] = mid_y
            elif abs(abs(ang) - 0.5 * math.pi) <= tol:
                p_a[0] = mid_x
                p_b[0] = mid_x
        nid = _next_primitive_id("line", existing_ids)
        result.lines.append(VectorLine(id=nid, start_mm=(float(p_a[0]), float(p_a[1])), end_mm=(float(p_b[0]), float(p_b[1]))))
        new_ids = [nid]

    elif shape == "circle":
        cx, cy, r, _ = fit_circle_taubin(pts)
        if not math.isfinite(r) or r <= 0.25 or r > 3.0 * max(bw, bh):
            cx, cy = bbox_cx, bbox_cy
            r = 0.25 * (bw + bh)
        if diameter_mm is not None and diameter_mm > 0.0:
            r = 0.5 * float(diameter_mm)
        nid = _next_primitive_id("circle", existing_ids)
        result.circles.append(VectorCircle(id=nid, center_mm=(float(cx), float(cy)), radius_mm=float(r)))
        new_ids = [nid]

    elif shape == "arc":
        chain = _order_selected_chains_mm(selected_prims) or all_pts_list
        c_arr = np.asarray(chain, dtype=np.float64)
        p_start = c_arr[0].copy()
        p_mid = c_arr[len(c_arr) // 2].copy()
        p_end = c_arr[-1].copy()
        if float(np.linalg.norm(p_end - p_start)) < 1e-3 and len(c_arr) >= 4:
            p_end = c_arr[-2].copy()
        chord = float(np.linalg.norm(p_end - p_start))

        cx, cy, r, _ = fit_circle_taubin(c_arr)
        if not math.isfinite(r) or r <= 0.25 or r > 6.0 * max(chord, bw, bh, 1.0):
            circ3 = _circumcircle_3pts(tuple(p_start), tuple(p_mid), tuple(p_end))
            if circ3 is None:
                v_ch = (p_end - p_start) / max(chord, 1e-6)
                n_ch = np.array([-v_ch[1], v_ch[0]])
                p_mid = 0.5 * (p_start + p_end) + max(0.15 * chord, 1.0) * n_ch
                circ3 = _circumcircle_3pts(tuple(p_start), tuple(p_mid), tuple(p_end))
            assert circ3 is not None
            cx, cy, r = circ3

        def _proj_pt(pt: np.ndarray) -> tuple[float, float]:
            v = pt - np.array([cx, cy], dtype=np.float64)
            nrm = float(np.linalg.norm(v))
            if nrm < 1e-9:
                return (float(cx + r), float(cy))
            res_p = np.array([cx, cy], dtype=np.float64) + (v / nrm) * r
            return (float(res_p[0]), float(res_p[1]))

        s_mm = _proj_pt(p_start)
        m_mm = _proj_pt(p_mid)
        e_mm = _proj_pt(p_end)
        a0 = math.atan2(s_mm[1] - cy, s_mm[0] - cx)
        am = math.atan2(m_mm[1] - cy, m_mm[0] - cx)
        a1 = math.atan2(e_mm[1] - cy, e_mm[0] - cx)
        d_ccw = (a1 - a0) % (2.0 * math.pi)
        dm_ccw = (am - a0) % (2.0 * math.pi)
        is_ccw = 0.0 < dm_ccw < d_ccw
        nid = _next_primitive_id("arc", existing_ids)
        result.arcs.append(VectorArc(id=nid, center_mm=(float(cx), float(cy)), start_mm=s_mm, end_mm=e_mm, ccw=is_ccw))
        new_ids = [nid]

    elif shape == "rectangle":
        w_val = float(width_mm) if (width_mm is not None and width_mm > 0.0) else max(bw, 1.0)
        h_val = float(height_mm) if (height_mm is not None and height_mm > 0.0) else max(bh, 1.0)
        rx0, rx1 = bbox_cx - 0.5 * w_val, bbox_cx + 0.5 * w_val
        ry0, ry1 = bbox_cy - 0.5 * h_val, bbox_cy + 0.5 * h_val
        corners = [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)]
        for ci in range(4):
            nid = _next_primitive_id("line", existing_ids)
            result.lines.append(VectorLine(id=nid, start_mm=corners[ci], end_mm=corners[(ci + 1) % 4]))
            new_ids.append(nid)

    elif shape == "slot":
        mean, u_vec, _ = _pca_line_fit(pts)
        if width_mm is not None and height_mm is not None and width_mm > 0.0 and height_mm > 0.0:
            if width_mm >= height_mm:
                u_vec = np.array([1.0, 0.0], dtype=np.float64)
                major_span, minor_span = float(width_mm), float(height_mm)
            else:
                u_vec = np.array([0.0, 1.0], dtype=np.float64)
                major_span, minor_span = float(height_mm), float(width_mm)
            center = np.array([bbox_cx, bbox_cy], dtype=np.float64)
        else:
            ang = abs(math.atan2(u_vec[1], u_vec[0]))
            snap_rad = math.radians(max(result.config.ortho_angle_tolerance_deg, 15.0))
            if ang <= snap_rad or abs(ang - math.pi) <= snap_rad:
                u_vec = np.array([1.0, 0.0], dtype=np.float64)
            elif abs(ang - 0.5 * math.pi) <= snap_rad:
                u_vec = np.array([0.0, 1.0], dtype=np.float64)
            perp = np.array([-u_vec[1], u_vec[0]], dtype=np.float64)
            rel = pts - mean
            t_u = rel @ u_vec
            t_v = rel @ perp
            center = mean + 0.5 * (float(np.min(t_u)) + float(np.max(t_u))) * u_vec + 0.5 * (
                float(np.min(t_v)) + float(np.max(t_v))
            ) * perp
            major_span = float(np.max(t_u) - np.min(t_u))
            minor_span = float(np.max(t_v) - np.min(t_v))
            if width_mm is not None and width_mm > 0.0:
                if abs(u_vec[0]) >= abs(u_vec[1]):
                    major_span = float(width_mm)
                else:
                    minor_span = float(width_mm)
            if height_mm is not None and height_mm > 0.0:
                if abs(u_vec[1]) > abs(u_vec[0]):
                    major_span = float(height_mm)
                else:
                    minor_span = float(height_mm)

        w_slot = max(minor_span, 1.0)
        l_slot = max(major_span, w_slot + 0.5)
        r_cap = 0.5 * w_slot
        half_straight = 0.5 * (l_slot - w_slot)
        c1 = center - half_straight * u_vec
        c2 = center + half_straight * u_vec
        n_right = np.array([u_vec[1], -u_vec[0]], dtype=np.float64)

        p1 = (float(c1[0] + r_cap * n_right[0]), float(c1[1] + r_cap * n_right[1]))
        p2 = (float(c2[0] + r_cap * n_right[0]), float(c2[1] + r_cap * n_right[1]))
        p3 = (float(c2[0] - r_cap * n_right[0]), float(c2[1] - r_cap * n_right[1]))
        p4 = (float(c1[0] - r_cap * n_right[0]), float(c1[1] - r_cap * n_right[1]))

        l1_id = _next_primitive_id("line", existing_ids)
        a1_id = _next_primitive_id("arc", existing_ids)
        l2_id = _next_primitive_id("line", existing_ids)
        a2_id = _next_primitive_id("arc", existing_ids)
        result.lines.append(VectorLine(id=l1_id, start_mm=p1, end_mm=p2))
        result.arcs.append(VectorArc(id=a1_id, center_mm=(float(c2[0]), float(c2[1])), start_mm=p2, end_mm=p3, ccw=True))
        result.lines.append(VectorLine(id=l2_id, start_mm=p3, end_mm=p4))
        result.arcs.append(VectorArc(id=a2_id, center_mm=(float(c1[0]), float(c1[1])), start_mm=p4, end_mm=p1, ccw=True))
        new_ids = [l1_id, a1_id, l2_id, a2_id]

    else:  # "spline"
        chain = _order_selected_chains_mm(selected_prims) or all_pts_list
        c_arr = np.asarray(chain, dtype=np.float64)
        total_len = float(np.sum(np.linalg.norm(np.diff(c_arr, axis=0), axis=1))) if len(c_arr) >= 2 else max(bw, bh)
        end_dist = float(np.linalg.norm(c_arr[0] - c_arr[-1]))
        is_closed = end_dist <= max(2.0, 0.08 * total_len) or all(
            isinstance(p, VectorCircle) or (isinstance(p, VectorSpline) and p.closed) for p in selected_prims
        )
        if len(c_arr) >= 5:
            sm = c_arr.copy()
            sm[1:-1] = 0.25 * c_arr[:-2] + 0.5 * c_arr[1:-1] + 0.25 * c_arr[2:]
            c_arr = sm
        ctrl = _simplify_polyline_dp(c_arr, epsilon_px=max(0.25, 0.012 * max(total_len, 1.0)), max_points=10, closed=is_closed)
        nid = _next_primitive_id("spline", existing_ids)
        result.splines.append(
            VectorSpline(
                id=nid,
                control_points_mm=[(float(p[0]), float(p[1])) for p in ctrl],
                closed=is_closed,
            )
        )
        new_ids = [nid]

    # Update bindings: prune removed targets or remap compatible single-target bindings
    updated_bindings: list[DimensionBinding] = []
    single_target = new_ids[0] if len(new_ids) == 1 else None
    for b in result.bindings:
        if b.target_primitive_id not in sel_set:
            updated_bindings.append(b)
        elif single_target is not None:
            if (
                (shape == "line" and b.kind in ("line_length", "horizontal_distance", "vertical_distance"))
                or (shape == "circle" and b.kind in ("diameter", "radius"))
                or (shape == "arc" and b.kind == "radius")
            ):
                updated_bindings.append(
                    DimensionBinding(
                        callout_id=b.callout_id,
                        target_primitive_id=single_target,
                        kind=b.kind,
                        name=b.name,
                    )
                )
    result.bindings = updated_bindings
    return new_ids
