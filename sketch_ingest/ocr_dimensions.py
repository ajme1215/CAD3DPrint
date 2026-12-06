"""Deterministic Tesseract OCR dimension extraction, parsing, and primitive binding.

Label reading (blobs, crop variants, batched Tesseract) lives in ``sketch_ingest.label_ocr``; this module turns
the reads into dimensions: parsing (``parse_dimension_text``), consolidation of the reads of one label,
placement-driven binding (``bind_labels``) and the sanity check against the drawn proportions
(``sanity_check_callouts``).
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cad_core.units import Length, Unit
from sketch_ingest.contracts import (
    DimensionBinding,
    DimensionCallout,
    PreprocessedSketch,
    RawSketchImage,
    TesseractStatus,
    VectorArc,
    VectorCircle,
    VectorLine,
    VectorSpline,
    VectorizationConfig,
)
from sketch_ingest.label_ocr import TesseractBatchRunner, read_label_blobs
from sketch_ingest.pipeline import DimensionOcrExtractor


@dataclass(frozen=True, slots=True)
class ParsedDimension:
    """Structured result of deterministic dimension string parsing."""

    value: float
    unit: Unit
    prefix: str  # "", "diameter", "radius"
    multiplicity: int
    ambiguous: bool
    has_unit: bool = False  # a unit (mm / cm / in / ") was written
    fixes: int = 0  # OCR letter -> digit fixes made in the number part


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


# OCR letter -> digit confusions. Applied ONLY inside the number part of a label (never to the unit or the
# DIA / R prefix), each one counted as a fix (the read becomes "ambiguous").
DIGIT_CONFUSIONS: dict[str, str] = {
    "O": "0", "o": "0", "Q": "0", "D": "0", "U": "0",
    "S": "5", "s": "5",
    "l": "1", "I": "1", "|": "1", "!": "1", "j": "1",
    "B": "8",
    "Z": "2", "z": "2",
    "G": "6", "b": "6",
    "g": "9", "q": "9",
    "T": "7",
}

# Unit at the end of a label. Longer spellings first; ``misread`` spellings are hand-print / OCR variants of mm.
_UNIT_RE = re.compile(
    r"(?P<u>millimet(?:er|re)s?|inch(?:es)?|rnm|mrn|min|m\s?m|mn|nm|rn|nn|cm|in|m|\"|'')\s*$",
    re.IGNORECASE,
)
# "DIA" after the number / unit ("10mm DIA", "10MMDIA"), incl. common misreads (D1A, DlA, OIA, O14, DI, pi).
_SUFFIX_DIA_RE = re.compile(r"(?:(?<=[A-Za-z\s.])|^)(?:[Dd]\s?[Il1|!i]\s?[Aa4]?|[O0]\s?[Il1|!i]\s?[Aa4]|pi[At]?)\s*$")
# A DIA token anywhere in a read (evidence for a hole label even when the number part is unreadable)
_DIA_ANY_RE = re.compile(r"(?:[Dd]\s?[Il1|!i]\s?[Aa4]|[O0]\s?[Il1|!i]\s?[Aa4]|DIA|[Øø⌀])")
# Leading multiplicity ("4x", "2 X") and diameter / radius prefixes ("Ø10", "DIA 10", "D10", "R5").
_MULT_RE = re.compile(r"^\s*(\d+)\s*[xX×]\s*(?=\S)")
_PREFIX_RE = re.compile(
    r"^\s*(?:(?P<dia>[Øø⌀Φφ])|(?P<dia_ocr>[@©])|(?P<dia_word>DIA|Dia|dia)(?![A-Za-z])\s*[:.]?|(?P<dia_d>D)(?=\s*\d)|"
    r"(?P<rad>[Rr])(?=\s*[\dOoIl|]))\s*"
)
_EDGE_JUNK = "~_-'`=+:;,\\/\"*^"


@dataclass(frozen=True, slots=True)
class LabelParts:
    """A label read split into its parts (``value`` is None for a unit / DIA fragment without a number)."""

    value: float | None
    unit: Unit
    prefix: str  # "", "diameter", "radius"
    multiplicity: int
    has_unit: bool
    unit_misread: bool  # "mn", "rn", ... read for mm
    has_dia_token: bool  # a DIA / Ø token anywhere
    suffix_dia: bool  # hand-print form "10 mm DIA"
    fixes: int  # letter -> digit substitutions (+ merged digit gaps) in the number part
    number_text: str  # the number part as read


def _clean_number(raw: str) -> tuple[float, int] | None:
    """Number part of a label -> (value, fixes). Letters are mapped with ``DIGIT_CONFUSIONS``; any other
    character makes the read invalid. Digits split by spaces are merged ("5 0" -> 50)."""
    s = raw.strip().strip(_EDGE_JUNK).rstrip(".").strip()
    if not s:
        return None
    fixes = 0
    out: list[str] = []
    for ch in s:
        if ch.isdigit() or ch in "./- ":
            out.append(ch)
        elif ch in DIGIT_CONFUSIONS:
            out.append(DIGIT_CONFUSIONS[ch])
            fixes += 1
        else:
            return None
    txt = "".join(out).strip()
    if "/" in txt:
        val = _parse_numeric_token(txt)
        return (val, fixes) if val is not None and val > 0 else None
    gaps = len(re.findall(r"[\s-]+", txt))
    if gaps > 1:
        return None  # "GS 5 0 QO": too many pieces to be one handwritten number
    compact = re.sub(r"[\s-]+", "", txt)
    if gaps:
        fixes += 1  # a gap inside the number was closed ("5 0" -> 50)
    if not re.fullmatch(r"\d{1,4}(?:\.\d+)?|\.\d+", compact):
        return None
    val = float(compact)
    return (val, fixes) if val > 0 else None


def split_label_text(raw_text: str, default_unit: Unit = Unit.MM) -> LabelParts | None:
    """Split a label read into multiplicity, prefix, number, unit and suffix DIA (see ``parse_dimension_text``).
    Returns parts with ``value=None`` for a fragment such as "DIA" or "mm"; None for unusable text.

    When the read does not parse, a trailing short word is taken for an unreadable unit / DIA ("50 we" is a
    hand-written "50 mm") and the rest is parsed once more; that counts as a fix."""
    parts = _split_label_text_once(raw_text, default_unit)
    if parts is not None or not raw_text:
        return parts
    head, sep, tail = raw_text.strip().rpartition(" ")
    if sep and head.strip() and re.fullmatch(r"[A-Za-z][A-Za-z.,']{0,4}", tail):
        retry = _split_label_text_once(head, default_unit)
        if retry is not None and retry.value is not None:
            return dataclasses.replace(retry, fixes=retry.fixes + 1)
    return None


def _split_label_text_once(raw_text: str, default_unit: Unit) -> LabelParts | None:
    if not raw_text or not raw_text.strip():
        return None
    text = raw_text.strip()
    text = text.replace(",", ".").replace("×", "x").replace("”", '"').replace("“", '"').replace("’’", '"')
    text = text.strip(_EDGE_JUNK.replace('"', "")).strip()

    suffix_dia = False
    m_dia = _SUFFIX_DIA_RE.search(text)
    if m_dia and m_dia.start() > 0:
        suffix_dia = True
        text = text[: m_dia.start()].rstrip()
    elif m_dia and m_dia.start() == 0 and len(text) >= 3:  # "DIA" (or "OIA", "D1A") on its own: a fragment
        return LabelParts(None, default_unit, "diameter", 1, False, False, True, True, 0, "")

    multiplicity = 1
    m_mult = _MULT_RE.match(text)
    if m_mult:
        multiplicity = max(1, int(m_mult.group(1)))
        text = text[m_mult.end() :]

    prefix = ""
    ocr_prefix = False
    m_pre = _PREFIX_RE.match(text)
    if m_pre:
        if m_pre.group("rad"):
            prefix = "radius"
        else:
            prefix = "diameter"
            ocr_prefix = bool(m_pre.group("dia_ocr"))
        text = text[m_pre.end() :]

    unit = default_unit
    has_unit = unit_misread = False
    scale = 1.0
    m_unit = _UNIT_RE.search(text)
    if m_unit:
        tok = re.sub(r"\s", "", m_unit.group("u")).lower()
        has_unit = True
        if tok in ("mm",) or tok.startswith("millimet"):
            unit = Unit.MM
        elif tok == "cm":
            unit, scale = Unit.MM, 10.0
        elif tok in ("in", '"', "''") or tok.startswith("inch"):
            unit = Unit.INCH
        else:
            unit, unit_misread = Unit.MM, True
        text = text[: m_unit.start()]

    number_text = text.strip()
    if not number_text:
        if has_unit or suffix_dia or prefix:
            return LabelParts(None, unit, prefix or ("diameter" if suffix_dia else ""), multiplicity, has_unit,
                              unit_misread, suffix_dia or prefix == "diameter", suffix_dia, 0, "")
        return None
    # "Ø10" read as "010": a leading zero on a whole number is the diameter sign
    if not prefix and re.fullmatch(r"0\d+", number_text.replace(" ", "")):
        prefix, ocr_prefix = "diameter", True
        number_text = number_text.replace(" ", "")[1:]
    cleaned = _clean_number(number_text)
    if cleaned is None:
        return None
    value, fixes = cleaned
    if suffix_dia:
        prefix = "diameter"
    return LabelParts(
        value=value * scale,
        unit=unit,
        prefix=prefix,
        multiplicity=multiplicity,
        has_unit=has_unit,
        unit_misread=unit_misread,
        has_dia_token=prefix == "diameter",
        suffix_dia=suffix_dia,
        fixes=fixes + (1 if ocr_prefix else 0),
        number_text=number_text,
    )


def parse_dimension_text(raw_text: str, default_unit: Unit = Unit.MM) -> ParsedDimension | None:
    """Deterministically parse CAD dimension callouts such as '80 mm', '3/4\"', '2x Ø8.5', 'R20', '10mm DIA'.

    The read is split into prefix (``Nx``, ``Ø`` / ``DIA`` / ``R``), number, unit (mm, cm -> mm, in / ``"``) and
    a trailing ``DIA``. OCR letter/digit confusions (O/Q -> 0, S -> 5, l/I -> 1, B -> 8, ...) are fixed only
    inside the number part, and digits split by spaces are merged ("5 0 mm" -> 50 mm). Any fix, a misread unit
    ("mn") or the hand-print suffix form ("10 MM DIA") makes the result ``ambiguous``."""
    parts = split_label_text(raw_text, default_unit)
    if parts is None or parts.value is None:
        return None
    return ParsedDimension(
        value=parts.value,
        unit=parts.unit,
        prefix=parts.prefix,
        multiplicity=parts.multiplicity,
        ambiguous=parts.fixes > 0 or parts.unit_misread or parts.suffix_dia,
        has_unit=parts.has_unit,
        fixes=parts.fixes,
    )


# ---------------------------------------------------------------------------------------------------------------
# Label consolidation (many reads of one blob -> one label)
# ---------------------------------------------------------------------------------------------------------------

UNIT_BONUS = 0.15  # a read with a recognized unit / prefix is more likely a real label
FIX_PENALTY = 0.08  # per letter -> digit fix
MISREAD_UNIT_PENALTY = 0.05
AGREEMENT_WEIGHT = 0.10  # x the summed confidence of the other reads agreeing on a value ...
AGREEMENT_CAP = 0.30  # ... up to this bonus
MIN_PROPOSING_CONF = 0.10  # a value needs at least one read this confident
UNITLESS_MIN_CONF = 0.60  # a bare number (no unit, no DIA / R) is kept only when read this confidently


@dataclass(slots=True)
class LabelReading:
    """The consolidated reading of one written label (or of a fragment such as "DIA" / "MM")."""

    bbox_px: tuple[int, int, int, int]
    glyph_h: float
    n_glyphs: int
    raw: str
    confidence: float
    value: float | None
    unit: Unit
    prefix: str
    multiplicity: int
    has_unit: bool
    ambiguous: bool
    candidates: list[float] = field(default_factory=list)
    clear_unit: bool = False  # a unit read as such (not only a misread such as "mn" / "m")


def consolidate_reads(reads: list[tuple[str, float]], default_unit: Unit = Unit.MM) -> LabelReading | None:
    """Pick the value of one label from all its reads: each read scores its Tesseract confidence, plus a bonus
    for a recognized unit / prefix, minus penalties for letter fixes and misread units; reads that agree on a
    value add a bonus weighted by their confidence. Returns a fragment (``value`` None) when only a unit / DIA was read."""
    scored: dict[float, list[tuple[float, str, float, LabelParts]]] = {}
    fragments: list[tuple[float, str, LabelParts]] = []
    dia_conf = 0.0
    for text, conf in reads:
        if _DIA_ANY_RE.search(text):
            dia_conf = max(dia_conf, conf)
        parts = split_label_text(text, default_unit)
        if parts is None:
            continue
        if parts.value is None:
            fragments.append((conf, text, parts))
            continue
        score = conf + (UNIT_BONUS if parts.has_unit or parts.prefix else 0.0)
        score -= FIX_PENALTY * parts.fixes + (MISREAD_UNIT_PENALTY if parts.unit_misread else 0.0)
        key = round(Length.from_value(parts.value, parts.unit).mm, 3)
        scored.setdefault(key, []).append((score, text, conf, parts))

    # a value only Tesseract's near-zero-confidence reads produced may vote, but not win
    scored = {k: g for k, g in scored.items() if max(x[2] for x in g) >= MIN_PROPOSING_CONF}
    if not scored:
        if not fragments:
            return None
        conf, text, parts = max(fragments, key=lambda f: f[0])
        return LabelReading((0, 0, 0, 0), 0.0, 0, text, conf, None, parts.unit, parts.prefix, 1, parts.has_unit,
                            False, [], parts.has_unit and not parts.unit_misread)

    def _rank(key: float) -> float:
        group = sorted(scored[key], key=lambda g: g[0], reverse=True)
        agree = sum(g[2] for g in group[1:])  # the other reads of this value, weighted by their confidence
        return group[0][0] + min(AGREEMENT_WEIGHT * agree, AGREEMENT_CAP)

    ranked = sorted(scored, key=_rank, reverse=True)
    best_group = scored[ranked[0]]
    score, text, conf, parts = max(best_group, key=lambda g: g[0])
    prefix = parts.prefix or ("diameter" if dia_conf >= 0.3 else "")
    has_unit = parts.has_unit or any(g[3].has_unit for g in best_group)
    unit = parts.unit if parts.has_unit else next((g[3].unit for g in best_group if g[3].has_unit), parts.unit)
    value = parts.value
    if unit != parts.unit and value is not None:
        # the unit is borrowed from another read of the same length: express the length in that unit
        value = Length.from_mm(ranked[0]).to(unit)
    ambiguous = parts.fixes > 0 or parts.unit_misread or parts.suffix_dia or (prefix == "diameter" and not parts.prefix)
    candidates = [Length.from_mm(k).to(unit) for k in ranked]
    clear_unit = any(g[3].has_unit and not g[3].unit_misread for g in best_group)
    return LabelReading((0, 0, 0, 0), 0.0, 0, text, conf, value, unit, prefix, parts.multiplicity, has_unit,
                        ambiguous, candidates, clear_unit)


def is_label_like(lb: LabelReading) -> bool:
    """Keep a reading as a dimension label: it has a DIA / Ø / R prefix or a clearly read unit, or it is a bare
    number of >= 2 digits read with confidence (a lone digit without unit is an arrow head, tick or stray mark
    far more often than a label; a unit only "misread" -- "m", "nn" -- counts as no unit)."""
    if lb.value is None:
        return False
    if lb.prefix or lb.clear_unit:
        return True
    digits = len(re.sub(r"\D", "", f"{lb.value:g}"))
    return digits >= 2 and lb.n_glyphs >= 2 and lb.confidence >= UNITLESS_MIN_CONF


def _bbox_gap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    dx = max(a[0] - (b[0] + b[2]), 0, b[0] - (a[0] + a[2]))
    dy = max(a[1] - (b[1] + b[3]), 0, b[1] - (a[1] + a[3]))
    return math.hypot(dx, dy)


def _union_bbox(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return (x0, y0, x1 - x0, y1 - y0)


def merge_label_fragments(labels: list[LabelReading]) -> list[LabelReading]:
    """A fragment that is only a unit or a DIA ("MM" written apart from "80", "DIA" on the line under "10MM")
    joins the closest numeric label within ~1.3 glyph heights; leftover fragments are dropped."""
    numeric = [lb for lb in labels if lb.value is not None]
    for frag in (lb for lb in labels if lb.value is None):
        # only a blob that is just the unit / DIA (about one glyph per letter): "50 mm" whose number was not
        # readable is not a "mm" fragment
        if frag.n_glyphs > len(re.sub(r"[^A-Za-z0-9]", "", frag.raw)) + 1:
            continue
        reach = 1.3 * max(frag.glyph_h, 1.0)
        best = None
        for lb in numeric:
            gap = _bbox_gap(frag.bbox_px, lb.bbox_px)
            if gap <= max(reach, 1.3 * lb.glyph_h) and (best is None or gap < best[0]):
                best = (gap, lb)
        if best is None:
            continue
        lb = best[1]
        if frag.prefix == "diameter" and not lb.prefix:
            lb.prefix = "diameter"
            lb.ambiguous = True  # hand-print "10MM / DIA" form
        if frag.has_unit and not lb.clear_unit:
            lb.has_unit = True
            lb.clear_unit = frag.clear_unit
            lb.unit = frag.unit
        lb.raw = f"{lb.raw} {frag.raw}"
        lb.bbox_px = _union_bbox(lb.bbox_px, frag.bbox_px)
    return numeric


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


# ---------------------------------------------------------------------------------------------------------------
# Placement-driven binding
# ---------------------------------------------------------------------------------------------------------------

AXIS_TOLERANCE_DEG = 15.0  # a drawn edge within this of horizontal / vertical is an H / V edge
SPAN_MARGIN = 0.05  # a label "beside" an edge has its center within the edge's span (+5 % of its length)
SIMILAR_HOLE_RATIO = 1.4  # unlabeled holes inherit a diameter from a labeled hole up to this radius ratio


def _label_box_mm(
    c: DimensionCallout, mm_per_px: float | None, image_height_px: float | None
) -> tuple[float, float, float, float] | None:
    """Label box (x0, y0, x1, y1) in sketch mm (Y up); a point box at ``center_mm`` without image scale."""
    bx, by, bw, bh = c.bbox_px
    if mm_per_px and image_height_px and bw > 0 and bh > 0:
        return (bx * mm_per_px, (image_height_px - by - bh) * mm_per_px, (bx + bw) * mm_per_px, (image_height_px - by) * mm_per_px)
    if c.center_mm is None:
        return None
    x, y = c.center_mm
    return (x, y, x, y)


def _box_point_distance(box: tuple[float, float, float, float], p: tuple[float, float]) -> float:
    dx = max(box[0] - p[0], 0.0, p[0] - box[2])
    dy = max(box[1] - p[1], 0.0, p[1] - box[3])
    return math.hypot(dx, dy)


def _edge_kind(ln: VectorLine) -> str:
    dx = ln.end_mm[0] - ln.start_mm[0]
    dy = ln.end_mm[1] - ln.start_mm[1]
    ang = math.degrees(math.atan2(abs(dy), abs(dx)))
    if ang <= AXIS_TOLERANCE_DEG:
        return "horizontal_distance"
    if ang >= 90.0 - AXIS_TOLERANCE_DEG:
        return "vertical_distance"
    return "line_length"


def _linear_placement(box: tuple[float, float, float, float], ln: VectorLine) -> tuple[str, float] | None:
    """(binding kind, gap mm) when the label sits beside / above / below the edge, else None.

    * H edge: the label center is within the edge's x span; the gap is the vertical distance to the edge.
    * V edge: the label center is within the edge's y span; the gap is the horizontal distance.
    * Oblique edge: the label center projects onto the segment; the gap is the distance to it."""
    (ax, ay), (bx, by) = ln.start_mm, ln.end_mm
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    kind = _edge_kind(ln)
    if kind == "horizontal_distance":
        x0, x1 = min(ax, bx), max(ax, bx)
        m = SPAN_MARGIN * (x1 - x0)
        if not (x0 - m <= cx <= x1 + m) or x1 - x0 < 1e-6:
            return None
        t = min(1.0, max(0.0, (cx - ax) / (bx - ax))) if abs(bx - ax) > 1e-9 else 0.5
        yl = ay + t * (by - ay)
        gap = 0.0 if box[1] <= yl <= box[3] else min(abs(box[1] - yl), abs(box[3] - yl))
        return kind, gap
    if kind == "vertical_distance":
        y0, y1 = min(ay, by), max(ay, by)
        m = SPAN_MARGIN * (y1 - y0)
        if not (y0 - m <= cy <= y1 + m) or y1 - y0 < 1e-6:
            return None
        t = min(1.0, max(0.0, (cy - ay) / (by - ay))) if abs(by - ay) > 1e-9 else 0.5
        xl = ax + t * (bx - ax)
        gap = 0.0 if box[0] <= xl <= box[2] else min(abs(box[0] - xl), abs(box[2] - xl))
        return kind, gap
    vx, vy = bx - ax, by - ay
    t = ((cx - ax) * vx + (cy - ay) * vy) / max(vx * vx + vy * vy, 1e-12)
    if not (-SPAN_MARGIN <= t <= 1.0 + SPAN_MARGIN):
        return None
    half = 0.5 * min(box[2] - box[0], box[3] - box[1])
    return kind, max(0.0, _point_to_segment_distance((cx, cy), ln.start_mm, ln.end_mm) - half)


def bind_labels(
    callouts: list[DimensionCallout],
    lines: list[VectorLine],
    circles: list[VectorCircle],
    arcs: list[VectorArc],
    *,
    mm_per_px: float | None = None,
    image_height_px: float | None = None,
) -> tuple[list[DimensionCallout], list[DimensionBinding]]:
    """Bind callouts by where they are written; returns (callouts incl. inherited hole copies, bindings).

    * A plain number beside a vertical edge is that edge's ``vertical_distance``; under / over a horizontal edge
      its ``horizontal_distance``; beside an oblique edge its ``line_length``. The closest such edge wins; a
      label beside no edge (e.g. a depth note off to the side) stays unbound.
    * ``DIA`` / ``Ø`` labels go to circles one-to-one (closest first); ``R`` labels to arcs, then circles.
    * Holes nobody labeled inherit the diameter of a labeled hole of similar drawn size (a single "10mm DIA"
      applies to all four corner holes); the copies are extra callouts ``<id>_<n>`` noted as inherited.
    """
    bindings: list[DimensionBinding] = []
    out_callouts = list(callouts)
    edges = [ln for ln in lines if not ln.construction]
    holes = [cr for cr in circles if not cr.construction]

    dia_pairs: list[tuple[float, int, str]] = []
    for idx, c in enumerate(callouts):
        box = _label_box_mm(c, mm_per_px, image_height_px)
        if box is None:
            continue
        label_h = max(box[3] - box[1], 1e-6)

        if c.prefix == "radius" and arcs:
            best_arc = min(arcs, key=lambda a: _box_point_distance(box, a.center_mm))
            bindings.append(DimensionBinding(c.id, best_arc.id, "radius", name=f"rad_{c.id}"))
            continue
        if c.prefix in ("diameter", "radius"):
            if holes:
                for cr in holes:
                    d = max(0.0, _box_point_distance(box, cr.center_mm) - cr.radius_mm)
                    dia_pairs.append((d, idx, cr.id))
            elif arcs:
                best_arc = min(arcs, key=lambda a: _box_point_distance(box, a.center_mm))
                bindings.append(DimensionBinding(c.id, best_arc.id, "radius", name=f"rad_{c.id}"))
            continue

        best: tuple[float, str, str] | None = None
        for ln in edges:
            placed = _linear_placement(box, ln)
            if placed is None:
                continue
            kind, gap = placed
            length = math.hypot(ln.end_mm[0] - ln.start_mm[0], ln.end_mm[1] - ln.start_mm[1])
            if gap > max(3.0 * label_h, 0.25 * length):
                continue
            if best is None or gap < best[0]:
                best = (gap, ln.id, kind)
        if best is not None:
            bindings.append(DimensionBinding(c.id, best[1], best[2], name=f"dim_{c.id}"))
        elif not edges and holes:
            best_circ = min(holes, key=lambda cir: _box_point_distance(box, cir.center_mm))
            bindings.append(DimensionBinding(c.id, best_circ.id, "diameter", name=f"dia_{c.id}"))

    # diameter / radius labels -> holes, one-to-one, closest pairs first
    hole_by_id = {cr.id: cr for cr in holes}
    labeled: dict[str, int] = {}
    done: set[int] = set()
    for d, idx, cid in sorted(dia_pairs):
        if idx in done or cid in labeled:
            continue
        labeled[cid] = idx
        done.add(idx)
    for idx in sorted({i for _, i, _ in dia_pairs} - done):  # more labels than holes: closest hole anyway
        cid = min((p for p in dia_pairs if p[1] == idx), key=lambda p: p[0])[2]
        labeled.setdefault(cid, idx)
        done.add(idx)
    for cid, idx in labeled.items():
        c = callouts[idx]
        kind = "radius" if c.prefix == "radius" else "diameter"
        bindings.append(DimensionBinding(c.id, cid, kind, name=f"{'rad' if kind == 'radius' else 'dia'}_{c.id}"))

    # unlabeled holes inherit from the labeled hole of the most similar drawn size
    if labeled:
        n_copy: dict[str, int] = {}
        for cr in holes:
            if cr.id in labeled:
                continue
            src_cid = min(labeled, key=lambda k: abs(math.log(max(cr.radius_mm, 1e-6) / max(hole_by_id[k].radius_mm, 1e-6))))
            ratio = max(cr.radius_mm, hole_by_id[src_cid].radius_mm) / max(min(cr.radius_mm, hole_by_id[src_cid].radius_mm), 1e-6)
            if ratio > SIMILAR_HOLE_RATIO:
                continue
            src = callouts[labeled[src_cid]]
            n_copy[src.id] = n_copy.get(src.id, 1) + 1
            copy = dataclasses.replace(
                src,
                id=f"{src.id}_{n_copy[src.id]}",
                bbox_px=(0, 0, 0, 0),
                center_mm=cr.center_mm,
                note=f"Not labeled: same size as the hole labeled {src.id}",
            )
            out_callouts.append(copy)
            kind = "radius" if src.prefix == "radius" else "diameter"
            bindings.append(DimensionBinding(copy.id, cr.id, kind, name=f"dia_{copy.id}"))
    return out_callouts, bindings


def bind_callouts_to_primitives(
    callouts: list[DimensionCallout],
    lines: list[VectorLine],
    circles: list[VectorCircle],
    arcs: list[VectorArc],
    *,
    mm_per_px: float | None = None,
    image_height_px: float | None = None,
) -> list[DimensionBinding]:
    """Bind parsed OCR dimension callouts to primitives by placement (``bind_labels``; bindings of inherited
    hole copies are not included, since their callouts are not in ``callouts``)."""
    known = {c.id for c in callouts}
    _, bindings = bind_labels(callouts, lines, circles, arcs, mm_per_px=mm_per_px, image_height_px=image_height_px)
    return [b for b in bindings if b.callout_id in known]


# ---------------------------------------------------------------------------------------------------------------
# Sanity check against the drawing
# ---------------------------------------------------------------------------------------------------------------

DRAWING_TOLERANCE = 1.4  # hand-drawn proportions are trusted to within this factor


def _measured_linear_mm(b: DimensionBinding, line_by_id: dict[str, VectorLine]) -> float:
    ln = line_by_id.get(b.target_primitive_id)
    if ln is None:
        return 0.0
    dx = abs(ln.end_mm[0] - ln.start_mm[0])
    dy = abs(ln.end_mm[1] - ln.start_mm[1])
    if b.kind == "horizontal_distance":
        return dx
    if b.kind == "vertical_distance":
        return dy
    if b.kind == "line_length":
        return math.hypot(dx, dy)
    return 0.0


def sanity_check_callouts(
    callouts: list[DimensionCallout],
    bindings: list[DimensionBinding],
    lines: list[VectorLine],
    *,
    circles: list[VectorCircle] | None = None,
    tolerance: float = DRAWING_TOLERANCE,
) -> list[DimensionCallout]:
    """Compare the reads with the drawing; a read that does not fit is marked ``check_value`` (and
    ``needs_review``) with a ``suggested_value`` and a ``note`` saying why.

    * Linear reads vs. the drawn proportions: every candidate value of every bound linear label proposes a
      drawing scale (value / drawn length); the scale that the most labels can match (within ``tolerance``)
      wins, best reads weighing more than alternatives. Labels whose best read misses that scale are flagged and
      get the closest other read of the same label as the suggestion. With two labels that do not fit together,
      the one with another read that fits is flagged (with that read as suggestion); if neither or both have
      one, both are flagged.
    * Hole diameters are not compared with the drawing (holes are rarely drawn to scale), but holes of similar
      drawn size are expected to share one diameter: when their DIA reads disagree, the value most of them read
      (then the most confident) wins and the others are flagged with it as the suggestion."""
    out = _check_linear_reads(callouts, bindings, lines, tolerance)
    if circles:
        out = _check_hole_reads(out, bindings, circles)
    return out


def _flag(c: DimensionCallout, suggestion: float | None, note: str) -> DimensionCallout:
    return dataclasses.replace(c, check_value=True, needs_review=True, suggested_value=suggestion, note=note)


def _check_hole_reads(
    callouts: list[DimensionCallout], bindings: list[DimensionBinding], circles: list[VectorCircle]
) -> list[DimensionCallout]:
    circ = {cr.id: cr for cr in circles}
    by_id = {c.id: c for c in callouts}
    holes: list[tuple[DimensionCallout, VectorCircle]] = []
    for b in bindings:
        c = by_id.get(b.callout_id)
        if c is not None and b.kind == "diameter" and b.target_primitive_id in circ:
            holes.append((c, circ[b.target_primitive_id]))
    holes.sort(key=lambda h: h[1].radius_mm)
    groups: list[list[tuple[DimensionCallout, VectorCircle]]] = []
    for h in holes:
        if groups and h[1].radius_mm <= SIMILAR_HOLE_RATIO * groups[-1][0][1].radius_mm:
            groups[-1].append(h)
        else:
            groups.append([h])
    flags: dict[str, tuple[float, str]] = {}
    for group in groups:
        votes: dict[float, list[float]] = {}
        for c, _ in group:
            if c.bbox_px[2] > 0:  # written labels vote; inherited copies (no box) do not
                votes.setdefault(round(Length.from_value(c.value, c.unit).mm, 3), []).append(c.confidence)
        if len(votes) < 2:
            continue
        consensus = max(votes, key=lambda v: (len(votes[v]), sum(votes[v])))
        for c, _ in group:
            if abs(Length.from_value(c.value, c.unit).mm - consensus) > 1e-6:
                sug = Length.from_mm(consensus).to(c.unit)
                flags[c.id] = (sug, f"Check value: read {c.value:g} {c.unit.value}, but other holes of this size "
                                    f"read {sug:g} {c.unit.value}.")
    return [_flag(c, *flags[c.id]) if c.id in flags else c for c in callouts]


def _check_linear_reads(
    callouts: list[DimensionCallout],
    bindings: list[DimensionBinding],
    lines: list[VectorLine],
    tolerance: float,
) -> list[DimensionCallout]:
    line_by_id = {ln.id: ln for ln in lines}
    by_id = {c.id: c for c in callouts}
    items: list[tuple[DimensionCallout, float]] = []
    seen: set[str] = set()
    for b in bindings:
        c = by_id.get(b.callout_id)
        if c is None or c.id in seen:
            continue
        measured = _measured_linear_mm(b, line_by_id)
        if measured > 1e-6:
            items.append((c, measured))
            seen.add(c.id)
    if len(items) < 2:
        return callouts

    log_tol = math.log(tolerance)

    def _cands(c: DimensionCallout) -> list[float]:
        vals = [Length.from_value(c.value, c.unit).mm]
        for v in c.candidates:
            vm = Length.from_value(v, c.unit).mm
            if all(abs(vm - x) > 1e-9 for x in vals):
                vals.append(vm)
        return vals

    def _support(scale: float) -> tuple[float, int]:
        score, n_best = 0.0, 0
        for c, measured in items:
            expected = scale * measured
            best_w = 0.0
            for k, v in enumerate(_cands(c)):
                if abs(math.log(v / expected)) <= log_tol:
                    best_w = max(best_w, (1.0 + c.confidence) if k == 0 else 0.5 * c.confidence)
            score += best_w
            n_best += 1 if best_w >= 1.0 else 0
        return score, n_best

    proposals = [(v / measured) for c, measured in items for v in _cands(c) if v > 0]
    best_scale = max(proposals, key=lambda s: (_support(s), -abs(math.log(s))))
    _, n_best = _support(best_scale)

    flag: dict[str, float] = {}  # callout id -> expected mm
    if n_best <= 1 and len(items) == 2:
        # Two labels whose reads do not fit together. Tesseract's confidence on handwriting cannot say which one
        # is wrong (a clear "8" read as "6" scores 0.9+), so only another read of a label decides: when exactly
        # one label has an alternative read that fits the other label's scale, that label is flagged (with the
        # alternative as suggestion); otherwise both are.
        rescues: list[tuple[DimensionCallout, float]] = []
        for (trusted, m_t), (other, m_o) in (items, items[::-1]):
            s = Length.from_value(trusted.value, trusted.unit).mm / m_t
            if any(abs(math.log(v / (s * m_o))) <= log_tol for v in _cands(other)[1:]):
                rescues.append((other, s * m_o))
        if len(rescues) == 1:
            flag[rescues[0][0].id] = rescues[0][1]
        else:
            flag[items[0][0].id] = 0.0
            flag[items[1][0].id] = 0.0
    else:
        for c, measured in items:
            expected = best_scale * measured
            if abs(math.log(Length.from_value(c.value, c.unit).mm / expected)) > log_tol:
                flag[c.id] = expected

    if not flag:
        return callouts
    out: list[DimensionCallout] = []
    for c in callouts:
        if c.id not in flag:
            out.append(c)
            continue
        expected = flag[c.id]
        suggestion = None
        if expected > 0:
            alts = [v for v in _cands(c)[1:]]
            fitting = [v for v in alts if abs(math.log(v / expected)) <= log_tol]
            if fitting:
                best_mm = min(fitting, key=lambda v: abs(math.log(v / expected)))
                suggestion = Length.from_mm(best_mm).to(c.unit)
        drawn = (
            f"the drawing suggests about {Length.from_mm(expected).to(c.unit):.0f} {c.unit.value}"
            if expected > 0
            else "the two dimensions do not match the drawn proportions"
        )
        note = f"Check value: read {c.value:g} {c.unit.value}, but {drawn}."
        if suggestion is not None:
            note += f" Other read: {suggestion:g}."
        out.append(_flag(c, suggestion, note))
    return out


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
        if c is None or c.needs_review or c.check_value:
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
    """Deterministic local Tesseract OCR extractor for sketch dimension labels."""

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

        tessdata_dir = _ensure_tessdata_prefix(status.executable_path)
        mm_per_px = (
            pre.source_image.calibration_mm_per_px
            if pre.source_image.calibration_mm_per_px is not None
            else (25.4 / max(pre.source_image.dpi, 1.0)) / max(pre.scale_factor, 1e-6)
        )
        img_h = float(pre.height_px)

        runner = TesseractBatchRunner(status.executable_path, tessdata_dir)
        try:
            blob_reads = read_label_blobs(
                np.asarray(pre.binary_ink), pre.structural_mask, np.asarray(pre.normalized_gray), runner
            )
        except Exception as exc:  # a broken OCR run must not break the import
            warnings.append(f"OCR skipped: {exc}")
            return [], [], status, warnings

        labels: list[LabelReading] = []
        for br in blob_reads:
            lr = consolidate_reads([(r.text, r.confidence) for r in br.reads], config.default_unit)
            if lr is None:
                continue
            lr.bbox_px, lr.glyph_h, lr.n_glyphs = br.blob.bbox_px, br.blob.glyph_h, br.blob.n_glyphs
            labels.append(lr)
        labels = merge_label_fragments(labels)
        labels = [lb for lb in labels if is_label_like(lb)]
        labels.sort(key=lambda lb: (lb.bbox_px[1], lb.bbox_px[0]))

        callouts: list[DimensionCallout] = []
        for i, lb in enumerate(labels, start=1):
            bx, by, bw, bh = lb.bbox_px
            cx_px, cy_px = bx + 0.5 * bw, by + 0.5 * bh
            callouts.append(
                DimensionCallout(
                    id=f"dim_{i}",
                    raw_text=lb.raw,
                    value=float(lb.value),
                    unit=lb.unit,
                    bbox_px=lb.bbox_px,
                    confidence=lb.confidence,
                    prefix=lb.prefix,
                    multiplicity=lb.multiplicity,
                    needs_review=lb.ambiguous or lb.confidence < config.min_ocr_confidence,
                    center_mm=(cx_px * mm_per_px, (img_h - cy_px) * mm_per_px),
                    candidates=tuple(lb.candidates),
                )
            )

        callouts, bindings = bind_labels(callouts, lines, circles, arcs, mm_per_px=mm_per_px, image_height_px=img_h)
        callouts = sanity_check_callouts(callouts, bindings, lines, circles=circles)
        return callouts, bindings, status, warnings

    def extract(
        self,
        image: RawSketchImage,
        lines: list[VectorLine],
        circles: list[VectorCircle],
        arcs: list[VectorArc],
    ) -> tuple[list[DimensionCallout], list[DimensionBinding]]:
        return [], []
