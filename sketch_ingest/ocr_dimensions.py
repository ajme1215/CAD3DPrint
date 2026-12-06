"""Deterministic Tesseract OCR dimension extraction, parsing, and primitive binding."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from cad_core.units import Length, Unit
from sketch_ingest.contracts import (
    DimensionBinding,
    DimensionCallout,
    PreprocessedSketch,
    RawSketchImage,
    TesseractStatus,
    TextRegion,
    VectorArc,
    VectorCircle,
    VectorLine,
    VectorSpline,
    VectorizationConfig,
)
from sketch_ingest.pipeline import DimensionOcrExtractor


@dataclass(frozen=True, slots=True)
class ParsedDimension:
    """Structured result of deterministic dimension string parsing."""

    value: float
    unit: Unit
    prefix: str  # "", "diameter", "radius"
    multiplicity: int
    ambiguous: bool


def resolve_scoop_shim(exe_path: str) -> str:
    """Return the real executable behind a scoop shim, or ``exe_path`` unchanged.

    A scoop shim (``scoop\\shims\\tesseract.exe``) is a tiny launcher that starts the real program named in
    the sibling ``tesseract.shim`` file (``path = "C:\\...\\tesseract.exe"``). Every OCR call through the
    shim therefore costs two process launches; on machines where process creation is slow (real-time
    antivirus scanning, ~1 s per launch was measured) that doubles the OCR time. Calling the target
    directly avoids it. Anything unexpected (no ``.shim`` file, no ``path`` line, missing target) keeps
    the original path.
    """
    shim_file = Path(exe_path).with_suffix(".shim")
    try:
        if not shim_file.is_file():
            return exe_path
        for line in shim_file.read_text(encoding="utf-8", errors="replace").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip().lower() == "path":
                target = Path(value.strip().strip('"').strip("'"))
                if target.is_file():
                    return str(target)
                return exe_path
    except OSError:
        return exe_path
    return exe_path


def find_tesseract_executable(explicit_cmd: str | None = None) -> str | None:
    """Locate local Tesseract OCR binary on Windows without network calls.

    Discovered paths (not an explicit ``explicit_cmd``) that are scoop shims resolve to the real
    executable (``resolve_scoop_shim``) so each OCR call is a single process launch.
    """
    if explicit_cmd is not None:
        p = Path(explicit_cmd)
        if p.is_file():
            return str(p)
        resolved = shutil.which(explicit_cmd)
        return resolved

    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and Path(env_cmd).is_file():
        return env_cmd

    on_path = shutil.which("tesseract")
    if on_path:
        return resolve_scoop_shim(on_path)

    user_home = Path.home()
    local_app = Path(os.environ.get("LOCALAPPDATA", str(user_home / "AppData" / "Local")))
    candidates = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        local_app / "Programs" / "Tesseract-OCR" / "tesseract.exe",
        local_app / "Tesseract-OCR" / "tesseract.exe",
        user_home / "scoop" / "shims" / "tesseract.exe",
        user_home / "scoop" / "apps" / "tesseract" / "current" / "tesseract.exe",
        Path(r"C:\ProgramData\chocolatey\bin\tesseract.exe"),
    ]
    for cand in candidates:
        if cand.is_file():
            return resolve_scoop_shim(str(cand))
    return None


def _ensure_tessdata_prefix(tesseract_exe: str) -> str | None:
    """Ensure TESSDATA_PREFIX points to a valid tessdata directory if found."""
    existing = os.environ.get("TESSDATA_PREFIX")
    if existing and (Path(existing) / "eng.traineddata").is_file():
        return existing

    exe_path = Path(tesseract_exe)
    candidates = [
        exe_path.parent.parent / "persist" / "tesseract" / "tessdata",
        exe_path.parent / "tessdata",
        exe_path.parent.parent / "apps" / "tesseract" / "current" / "tessdata",
    ]
    for c in candidates:
        if (c / "eng.traineddata").is_file():
            os.environ["TESSDATA_PREFIX"] = str(c)
            return str(c)
    return None


def get_tesseract_status(explicit_cmd: str | None = None) -> TesseractStatus:
    """Check whether Tesseract OCR is installed and runnable."""
    exe = find_tesseract_executable(explicit_cmd)
    if exe is None:
        return TesseractStatus(
            available=False,
            executable_path=None,
            version=None,
            install_hint="winget install -e --id UB-Mannheim.TesseractOCR",
        )
    try:
        proc = subprocess.run(
            [exe, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        ver_line = (proc.stdout or proc.stderr or "").splitlines()[0].strip() if (proc.stdout or proc.stderr) else ""
        return TesseractStatus(
            available=proc.returncode == 0,
            executable_path=exe,
            version=ver_line or "tesseract",
        )
    except Exception:
        return TesseractStatus(
            available=False,
            executable_path=exe,
            version=None,
        )


def _parse_numeric_token(tok: str) -> float | None:
    tok = tok.strip()
    # Mixed fraction: e.g., "1-1/2" or "1 1/2"
    m_mix = re.fullmatch(r"(\d+)\s*[-\s]\s*(\d+)\s*/\s*(\d+)", tok)
    if m_mix:
        whole = int(m_mix.group(1))
        num = int(m_mix.group(2))
        den = int(m_mix.group(3))
        if den != 0:
            return whole + num / den
        return None
    # Simple fraction: e.g., "3/4"
    m_frac = re.fullmatch(r"(\d+)\s*/\s*(\d+)", tok)
    if m_frac:
        num = int(m_frac.group(1))
        den = int(m_frac.group(2))
        if den != 0:
            return num / den
        return None
    try:
        return float(tok)
    except ValueError:
        return None


def parse_dimension_text(raw_text: str, default_unit: Unit = Unit.MM) -> ParsedDimension | None:
    """Deterministically parse CAD dimension callouts such as '80 mm', '3/4\"', '2x Ø8.5', 'R20'."""
    if not raw_text or not raw_text.strip():
        return None

    text = raw_text.strip()
    ambiguous = False

    # Normalize common punctuation & OCR substitutions carefully
    cleaned = text.replace(",", ".").replace("×", "x").replace("''", '"').replace("”", '"').replace("“", '"')
    cleaned = cleaned.replace("⌀", "Ø").replace("ø", "Ø")

    # Normalize common hand-printed unit suffixes (e.g. 'mn', 'rn', 'MMe', 'MMDIA')
    unit_rewritten = re.sub(r"\b(?:MMe|mme|mn|rn|mni|Mh|mh)\b", "mm", cleaned)
    unit_rewritten = re.sub(r"(?<=\d)\s*(?:mm|MM)?\s*(?:DIA|dia|pi|pit)\b", " mm DIA", unit_rewritten)
    if unit_rewritten != cleaned:
        ambiguous = True
        cleaned = unit_rewritten

    # If a clear unit or DIA token is present, normalize common hand-print digit-letter confusions
    has_cad_unit = bool(re.search(r"\b(?:mm|millimeters?|in|inch|inches|DIA)\b|\"", cleaned, re.IGNORECASE))
    if has_cad_unit:
        hp_norm = cleaned
        hp_norm = re.sub(r"\b(?:[Il|1][Oo]|[Tt][Oo]|\([Oo]|[Il|]0)\b", "10", hp_norm)
        hp_norm = re.sub(r"\b(?:2[Oo]|[Zz][Oo])\b", "20", hp_norm)
        hp_norm = re.sub(r"\b(?:5[Oo]|[Ss][Oo0])\b", "50", hp_norm)
        hp_norm = re.sub(r"\b(?:8[Oo]|[Bb][Oo0])\b", "80", hp_norm)
        if hp_norm != cleaned:
            ambiguous = True
            cleaned = hp_norm

    # Replace 'O' or 'o' adjacent to digits with '0'
    cleaned_norm = re.sub(r"(?<=\d)[Oo]|[Oo](?=\d)", "0", cleaned)
    if cleaned_norm != cleaned:
        ambiguous = True
    cleaned = cleaned_norm

    # Extract multiplicity e.g. "2x", "4X"
    multiplicity = 1
    m_mult = re.match(r"^\s*(\d+)\s*[xX]\s*(.+)$", cleaned)
    if m_mult:
        multiplicity = max(1, int(m_mult.group(1)))
        cleaned = m_mult.group(2).strip()

    # Extract diameter / radius prefix or suffix ('10 mm DIA')
    prefix = ""
    if cleaned.startswith(("Ø", "ø")):
        prefix = "diameter"
        cleaned = cleaned[1:].strip()
    elif re.match(r"^(?:DIA|dia|D)\s*[:.]?\s*(?=\d)", cleaned):
        prefix = "diameter"
        cleaned = re.sub(r"^(?:DIA|dia|D)\s*[:.]?\s*", "", cleaned).strip()
    elif re.search(r"\b(?:DIA|dia)\b", cleaned):
        prefix = "diameter"
        cleaned = re.sub(r"\b(?:DIA|dia)\b", "", cleaned).strip()
    elif re.match(r"^[Rr]\s*(?=\d)", cleaned):
        prefix = "radius"
        cleaned = cleaned[1:].strip()

    # Main numeric + optional unit pattern
    m = re.search(
        r"(\d+\s*[-\s]\s*\d+\s*/\s*\d+|\d+\s*/\s*\d+|\d+(?:\.\d+)?)\s*(mm|millimeters?|in|inch|inches|\")?",
        cleaned,
        flags=re.IGNORECASE,
    )
    if not m:
        return None

    val = _parse_numeric_token(m.group(1))
    if val is None or val <= 0.0:
        return None

    unit_tok = m.group(2)
    if unit_tok is None:
        unit = default_unit
    elif unit_tok.lower().startswith("mm") or unit_tok.lower().startswith("milli"):
        unit = Unit.MM
    else:
        unit = Unit.INCH

    return ParsedDimension(
        value=val,
        unit=unit,
        prefix=prefix,
        multiplicity=multiplicity,
        ambiguous=ambiguous,
    )


def _point_to_segment_distance(pt: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    px, py = pt
    ax, ay = a
    bx, by = b
    vx, vy = bx - ax, by - ay
    denom = vx * vx + vy * vy
    if denom < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
    qx, qy = ax + t * vx, ay + t * vy
    return math.hypot(px - qx, py - qy)


def _prepare_ocr_crops(crop_gray: np.ndarray, rotation_k90: int = 0) -> list[np.ndarray]:
    if rotation_k90 == 1:
        crop_gray = cv2.rotate(crop_gray, cv2.ROTATE_90_CLOCKWISE)
    elif rotation_k90 == 3:
        crop_gray = cv2.rotate(crop_gray, cv2.ROTATE_90_COUNTERCLOCKWISE)

    ch, cw = crop_gray.shape[:2]
    results: list[np.ndarray] = []

    # Variant 1: Height-normalized (~48 px text height) + Otsu threshold (optimal for large hand-print)
    if ch > 64:
        sc = 48.0 / float(ch)
        res_norm = cv2.resize(crop_gray, (max(16, int(round(cw * sc))), 48), interpolation=cv2.INTER_AREA)
    else:
        res_norm = cv2.resize(crop_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    _, otsu = cv2.threshold(res_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results.append(cv2.copyMakeBorder(otsu, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255))

    # Variant 2: Direct 2x cubic + Otsu when crop is taller (preserves fine detail if normalization blurred thin letters)
    if ch > 64:
        up2 = cv2.resize(crop_gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        _, otsu2 = cv2.threshold(up2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        results.append(cv2.copyMakeBorder(otsu2, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255))

    return results


def _ocr_single_crop(
    crop_img: np.ndarray,
    tessdata_dir: str | None,
) -> list[tuple[str, float]]:
    tess_arg = f" --tessdata-dir {Path(tessdata_dir).as_posix()}" if tessdata_dir and " " not in tessdata_dir else ""
    candidates: list[tuple[str, float]] = []

    for psm in (7, 6):
        cfg = f"--psm {psm}{tess_arg}"
        data = pytesseract.image_to_data(crop_img, lang="eng", config=cfg, output_type=Output.DICT)
        words: list[str] = []
        confs: list[float] = []
        for txt, conf in zip(data.get("text", []), data.get("conf", [])):
            t = str(txt).strip()
            if not t:
                continue
            try:
                c = float(conf)
            except (TypeError, ValueError):
                c = -1.0
            if c >= 0.0:
                words.append(t)
                confs.append(c / 100.0)
        if words:
            joined = " ".join(words).strip()
            avg_c = float(sum(confs) / len(confs))
            candidates.append((joined, avg_c))
            if psm == 7 and avg_c >= 0.70 and any(ch.isdigit() for ch in joined):
                break

    return candidates


def bind_callouts_to_primitives(
    callouts: list[DimensionCallout],
    lines: list[VectorLine],
    circles: list[VectorCircle],
    arcs: list[VectorArc],
) -> list[DimensionBinding]:
    """Bind parsed OCR dimension callouts to the closest compatible geometric primitive."""
    bindings: list[DimensionBinding] = []

    for c in callouts:
        if c.center_mm is None:
            continue
        cx, cy = c.center_mm

        if c.prefix == "diameter":
            if circles:
                best_circ = min(circles, key=lambda cir: abs(math.hypot(cx - cir.center_mm[0], cy - cir.center_mm[1]) - cir.radius_mm))
                bindings.append(DimensionBinding(c.id, best_circ.id, "diameter", name=f"dia_{c.id}"))
                continue
            elif arcs:
                best_arc = min(arcs, key=lambda a: math.hypot(cx - a.center_mm[0], cy - a.center_mm[1]))
                bindings.append(DimensionBinding(c.id, best_arc.id, "radius", name=f"rad_{c.id}"))
                continue

        if c.prefix == "radius":
            if arcs:
                best_arc = min(arcs, key=lambda a: math.hypot(cx - a.center_mm[0], cy - a.center_mm[1]))
                bindings.append(DimensionBinding(c.id, best_arc.id, "radius", name=f"rad_{c.id}"))
                continue
            elif circles:
                best_circ = min(circles, key=lambda cir: math.hypot(cx - cir.center_mm[0], cy - cir.center_mm[1]))
                bindings.append(DimensionBinding(c.id, best_circ.id, "radius", name=f"rad_{c.id}"))
                continue

        # Linear dimension -> bind to nearest VectorLine
        if lines:
            best_line = min(lines, key=lambda ln: _point_to_segment_distance((cx, cy), ln.start_mm, ln.end_mm))
            dx = abs(best_line.end_mm[0] - best_line.start_mm[0])
            dy = abs(best_line.end_mm[1] - best_line.start_mm[1])
            if dy <= max(0.05 * dx, 0.5):
                kind = "horizontal_distance"
            elif dx <= max(0.05 * dy, 0.5):
                kind = "vertical_distance"
            else:
                kind = "line_length"
            bindings.append(DimensionBinding(c.id, best_line.id, kind, name=f"dim_{c.id}"))
        elif circles:
            best_circ = min(circles, key=lambda cir: math.hypot(cx - cir.center_mm[0], cy - cir.center_mm[1]))
            bindings.append(DimensionBinding(c.id, best_circ.id, "diameter", name=f"dia_{c.id}"))

    return bindings


def calibrate_scale_from_bindings(
    lines: list[VectorLine],
    circles: list[VectorCircle],
    arcs: list[VectorArc],
    splines: list[VectorSpline],
    callouts: list[DimensionCallout],
    bindings: list[DimensionBinding],
    current_mm_per_px: float,
) -> tuple[
    list[VectorLine],
    list[VectorCircle],
    list[VectorArc],
    list[VectorSpline],
    list[DimensionCallout],
    float,
]:
    """Scale pixel-derived geometry so bound primitives match OCR physical millimeters."""
    callout_map = {c.id: c for c in callouts}
    line_map = {l.id: l for l in lines}
    circ_map = {c.id: c for c in circles}
    arc_map = {a.id: a for a in arcs}

    ratios: list[float] = []
    for b in bindings:
        c = callout_map.get(b.callout_id)
        if c is None or c.needs_review:
            continue
        target_mm = Length.from_value(c.value, c.unit).mm
        measured_mm = 0.0
        if b.target_primitive_id in line_map:
            ln = line_map[b.target_primitive_id]
            if b.kind == "horizontal_distance":
                measured_mm = abs(ln.end_mm[0] - ln.start_mm[0])
            elif b.kind == "vertical_distance":
                measured_mm = abs(ln.end_mm[1] - ln.start_mm[1])
            else:
                measured_mm = math.hypot(ln.end_mm[0] - ln.start_mm[0], ln.end_mm[1] - ln.start_mm[1])
        elif b.target_primitive_id in circ_map:
            cr = circ_map[b.target_primitive_id]
            measured_mm = 2.0 * cr.radius_mm if b.kind == "diameter" else cr.radius_mm
        elif b.target_primitive_id in arc_map:
            ar = arc_map[b.target_primitive_id]
            r = math.hypot(ar.start_mm[0] - ar.center_mm[0], ar.start_mm[1] - ar.center_mm[1])
            measured_mm = 2.0 * r if b.kind == "diameter" else r

        if measured_mm > 1e-4:
            ratios.append(target_mm / measured_mm)

    if not ratios:
        return lines, circles, arcs, splines, callouts, current_mm_per_px

    # Filter extreme scale outliers when multiple callouts disagree (> 2.8x from median)
    arr_r = np.asarray(ratios, dtype=np.float64)
    med_r = float(np.median(arr_r))
    inliers = arr_r[(arr_r >= med_r / 2.8) & (arr_r <= med_r * 2.8)]
    scale = float(np.median(inliers)) if inliers.size > 0 else med_r
    if not math.isfinite(scale) or scale <= 1e-4:
        return lines, circles, arcs, splines, callouts, current_mm_per_px

    new_lines = [
        VectorLine(
            id=l.id,
            start_mm=(l.start_mm[0] * scale, l.start_mm[1] * scale),
            end_mm=(l.end_mm[0] * scale, l.end_mm[1] * scale),
            construction=l.construction,
        )
        for l in lines
    ]
    new_circles = [
        VectorCircle(
            id=cr.id,
            center_mm=(cr.center_mm[0] * scale, cr.center_mm[1] * scale),
            radius_mm=cr.radius_mm * scale,
            construction=cr.construction,
        )
        for cr in circles
    ]
    new_arcs = [
        VectorArc(
            id=a.id,
            center_mm=(a.center_mm[0] * scale, a.center_mm[1] * scale),
            start_mm=(a.start_mm[0] * scale, a.start_mm[1] * scale),
            end_mm=(a.end_mm[0] * scale, a.end_mm[1] * scale),
            ccw=a.ccw,
            construction=a.construction,
        )
        for a in arcs
    ]
    new_splines = [
        VectorSpline(
            id=sp.id,
            control_points_mm=[(p[0] * scale, p[1] * scale) for p in sp.control_points_mm],
            degree=sp.degree,
            closed=sp.closed,
            construction=sp.construction,
        )
        for sp in splines
    ]
    new_callouts = [
        DimensionCallout(
            id=c.id,
            raw_text=c.raw_text,
            value=c.value,
            unit=c.unit,
            bbox_px=c.bbox_px,
            confidence=c.confidence,
            prefix=c.prefix,
            multiplicity=c.multiplicity,
            needs_review=c.needs_review,
            center_mm=(c.center_mm[0] * scale, c.center_mm[1] * scale) if c.center_mm else None,
        )
        for c in callouts
    ]
    return new_lines, new_circles, new_arcs, new_splines, new_callouts, current_mm_per_px * scale


class TesseractDimensionExtractor(DimensionOcrExtractor):
    """Deterministic local Tesseract OCR extractor for sketch callout regions."""

    def extract_from_preprocessed(
        self,
        pre: PreprocessedSketch,
        lines: list[VectorLine],
        circles: list[VectorCircle],
        arcs: list[VectorArc],
        config: VectorizationConfig,
    ) -> tuple[list[DimensionCallout], list[DimensionBinding], TesseractStatus, list[str]]:
        status = get_tesseract_status(config.tesseract_cmd)
        warnings: list[str] = []

        if not status.available or status.executable_path is None:
            warnings.append(
                f"Tesseract OCR not found ({status.install_hint}). Enter dimensions manually in Review Dialog."
            )
            return [], [], status, warnings

        pytesseract.pytesseract.tesseract_cmd = status.executable_path
        tessdata_dir = _ensure_tessdata_prefix(status.executable_path)

        mm_per_px = (
            pre.source_image.calibration_mm_per_px
            if pre.source_image.calibration_mm_per_px is not None
            else (25.4 / max(pre.source_image.dpi, 1.0)) / max(pre.scale_factor, 1e-6)
        )
        img_h = float(pre.height_px)

        callouts: list[DimensionCallout] = []
        c_idx = 0

        for region in pre.text_regions:
            if region.crop_gray is None:
                continue
            crop = np.asarray(region.crop_gray, dtype=np.uint8)
            if crop.size == 0:
                continue

            bx, by, bw, bh = region.bbox_px
            if bw < 12 or bh < 10:
                continue

            is_vert = region.orientation_hint == "vertical" or bh > bw * 1.25
            rotations = [3, 1] if is_vert else [0]

            best_parsed: ParsedDimension | None = None
            best_raw = ""
            best_conf = -1.0
            best_score = -1.0

            def _scan_rotations(rot_list: list[int]) -> None:
                nonlocal best_parsed, best_raw, best_conf, best_score
                for rot in rot_list:
                    for prep_img in _prepare_ocr_crops(crop, rotation_k90=rot):
                        try:
                            candidates = _ocr_single_crop(prep_img, tessdata_dir)
                        except Exception as exc:
                            warnings.append(f"OCR skipped region {region.id}: {exc}")
                            continue
                        for raw_txt, conf in candidates:
                            parsed = parse_dimension_text(raw_txt, default_unit=config.default_unit)
                            if parsed is None:
                                continue
                            has_unit_or_prefix = bool(
                                parsed.prefix
                                or re.search(r"\b(?:mm|in|inch|DIA)\b|\"", raw_txt, re.IGNORECASE)
                            )
                            score = conf + (0.35 if has_unit_or_prefix else 0.0) - (0.15 if parsed.ambiguous else 0.0)
                            if score > best_score:
                                best_score = score
                                best_parsed = parsed
                                best_raw = raw_txt
                                best_conf = conf
                        if best_score >= 0.85:
                            return
                    if best_score >= 0.85:
                        return

            _scan_rotations(rotations)
            if best_parsed is None and is_vert:
                _scan_rotations([0])

            if best_parsed is None:
                continue

            c_idx += 1
            cx_px = bx + 0.5 * bw
            cy_px = by + 0.5 * bh
            center_mm = (cx_px * mm_per_px, (img_h - cy_px) * mm_per_px)
            needs_rev = best_parsed.ambiguous or (best_conf < config.min_ocr_confidence)

            callouts.append(
                DimensionCallout(
                    id=f"dim_{c_idx}",
                    raw_text=best_raw,
                    value=best_parsed.value,
                    unit=best_parsed.unit,
                    bbox_px=region.bbox_px,
                    confidence=best_conf,
                    prefix=best_parsed.prefix,
                    multiplicity=best_parsed.multiplicity,
                    needs_review=needs_rev,
                    center_mm=center_mm,
                )
            )

        bindings = bind_callouts_to_primitives(callouts, lines, circles, arcs)
        return callouts, bindings, status, warnings

    def extract(
        self,
        image: RawSketchImage,
        lines: list[VectorLine],
        circles: list[VectorCircle],
        arcs: list[VectorArc],
    ) -> tuple[list[DimensionCallout], list[DimensionBinding]]:
        return [], []
