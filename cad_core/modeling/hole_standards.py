"""Hole wizard presets (Phase 3B run 2): ISO metric screw sizes M2-M8, their fits, counterbores, countersinks and
heat-set inserts, and US screw sizes #2 to 1/4" with their clearance holes. Plain data, no geometry.

A preset only *fills in* a ``HoleFeature``'s dimensions (``apply_preset``); the feature stores every dimension, so a
changed table never changes a saved part. ``preset_matches`` tells the panel whether the feature's dimensions are
still exactly the preset's (else it shows "Custom").

Values are common published values (ISO 273 clearance holes, ISO coarse tap drills, ISO 4762 socket head cap screw
counterbores, ISO 10642 countersunk head countersinks at 90 deg, short brass heat-set inserts). Users check insert
sizes against the inserts they actually use; every value can be overridden in the panel.

Sources of the table (all mm):

- Clearance holes: ISO 273 (= DIN EN 20273) fine / medium / coarse series, shown here as close / normal / loose.
- Tap drills: the usual drill for ISO metric coarse threads (ISO 261 / ISO 724), i.e. major diameter minus pitch
  (M2.5: 2.05 = 2.5 - 0.45).
- Counterbores: for ISO 4762 (DIN 912) socket head cap screws, the common counterbore diameter / depth (head
  diameter plus clearance, head height plus a little), as in the usual DIN 974-1 style tables.
- Countersinks: 90 deg included angle; diameter at the surface = the screw's head diameter + ``CSK_EXTRA_DIA_MM``
  (0.2 mm), heads from ISO 10642 (countersunk socket head, M3 and up) and ISO 7046 (countersunk cross-recessed
  head, below M3).
- Heat-set inserts: **typical** values for common short brass inserts for 3D prints (hole diameter / insert
  length); the hole depth is the insert length + ``INSERT_EXTRA_DEPTH_MM`` so the insert does not bottom out.
  Insert makers differ: check these against the inserts you actually use and override them in the panel.

Sources for the US sizes (inches in the tables, mm in the presets), looked up 2026-12-25:

- Clearance holes: the usual close / normal / loose clearance drills, as in Albany County Fasteners' clearance hole
  chart. It lists #12, which ASME B18.2.8 leaves out.
- Counterbores: for ASME B18.3 socket head cap screws, the common counterbore diameters (amesweb.info); depth = head
  height + ``US_CBORE_EXTRA_IN``. A #12 socket head cap screw is not standard, so #12 has none.
- Countersinks: 82 deg; the larger heads of B18.3 flat socket screws (fasten.it), for #12 the B18.6.3 machine screw
  head (aftfasteners.com), + ``CSK_EXTRA_DIA_MM``.
- No tap drills and inserts: they depend on the thread (#10-24 or #10-32), which the size alone does not say.

The counterbore / countersink belong to the screw size, so every fit of a size carries them (a counterbored tap
hole is unusual but valid).

Helpers for the panel: ``size_label`` ("M3 clearance (normal)"), ``fit_label`` ("clearance (normal)") and
``all_presets`` (every preset, ``SIZES`` x ``FITS`` order, then the US ones). ``fits_of``: the fits a size has.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Sizes offered by the wizard, small to large
SIZES: tuple[str, ...] = ("M2", "M2.5", "M3", "M4", "M5", "M6", "M8")

#: What ``HoleFeature.standard`` says of a hole that was filled in from a preset
STANDARDS = ("iso_metric", "us_inch")

#: Fit key -> label shown in the panel
FITS: dict[str, str] = {
    "close": "Clearance (close)",
    "normal": "Clearance (normal)",
    "loose": "Clearance (loose)",
    "tap": "Tap drill",
    "insert": "Heat-set insert",
}

#: US screw sizes, small to large, and the fits they have
US_SIZES: tuple[str, ...] = ("#2", "#4", "#6", "#8", "#10", "#12", '1/4"')
US_FITS: tuple[str, ...] = ("close", "normal", "loose")

#: Extra depth (mm) below a heat-set insert (insert hole depth = insert length + this)
INSERT_EXTRA_DEPTH_MM = 1.0
#: Included angle (deg) of a metric countersink
CSK_ANGLE_DEG = 90.0
#: A countersink's diameter at the surface is the screw head diameter + this (mm)
CSK_EXTRA_DIA_MM = 0.2
#: Included angle (deg) of a US countersink
US_CSK_ANGLE_DEG = 82.0
#: A US counterbore is so much (inches) deeper than the screw head is high
US_CBORE_EXTRA_IN = 0.015


@dataclass(frozen=True, slots=True)
class HolePreset:
    """The dimensions one preset gives (mm / degrees). ``depth_mm`` is None when the preset does not set a depth
    (clearance / tap holes keep the user's depth); a heat-set insert sets it. ``cbore_*`` / ``csk_*`` are the
    counterbore / countersink for that screw size (used when the hole type asks for them)."""

    size: str
    fit: str
    diameter_mm: float
    depth_mm: float | None = None
    cbore_diameter_mm: float | None = None
    cbore_depth_mm: float | None = None
    csk_diameter_mm: float | None = None
    csk_angle_deg: float = CSK_ANGLE_DEG


# ISO 273 clearance holes: size -> (close, normal, loose)
_CLEARANCE: dict[str, tuple[float, float, float]] = {
    "M2": (2.2, 2.4, 2.6),
    "M2.5": (2.7, 2.9, 3.1),
    "M3": (3.2, 3.4, 3.6),
    "M4": (4.3, 4.5, 4.8),
    "M5": (5.3, 5.5, 5.8),
    "M6": (6.4, 6.6, 7.0),
    "M8": (8.4, 9.0, 10.0),
}
# Tap drill for the ISO coarse thread
_TAP: dict[str, float] = {"M2": 1.6, "M2.5": 2.05, "M3": 2.5, "M4": 3.3, "M5": 4.2, "M6": 5.0, "M8": 6.8}
# ISO 4762 socket head cap screw counterbore: (diameter, depth)
_CBORE: dict[str, tuple[float, float]] = {
    "M2": (4.4, 2.2),
    "M2.5": (5.5, 2.7),
    "M3": (6.5, 3.3),
    "M4": (8.0, 4.4),
    "M5": (9.5, 5.4),
    "M6": (11.0, 6.5),
    "M8": (14.0, 8.6),
}
# Countersunk head diameter (ISO 7046 below M3, ISO 10642 from M3)
_CSK_HEAD: dict[str, float] = {"M2": 3.8, "M2.5": 4.7, "M3": 6.72, "M4": 8.96, "M5": 11.2, "M6": 13.44, "M8": 17.92}
# Typical short brass heat-set insert: (hole diameter, insert length)
_INSERT: dict[str, tuple[float, float]] = {
    "M2": (3.2, 4.0),
    "M2.5": (3.6, 5.7),
    "M3": (4.0, 5.7),
    "M4": (5.6, 8.1),
    "M5": (6.4, 9.5),
    "M6": (8.0, 12.7),
    "M8": (9.7, 12.7),
}

_INCH = 25.4
# inches: size -> clearance (close, normal, loose), socket head counterbore (diameter, head height) or None, flat head diameter
_US: dict[str, tuple[tuple[float, float, float], tuple[float, float] | None, float]] = {
    "#2": ((0.0890, 0.0960, 0.1040), (3 / 16, 0.086), 0.197),
    "#4": ((0.1160, 0.1285, 0.1440), (7 / 32, 0.112), 0.255),
    "#6": ((0.1440, 0.1495, 0.1695), (9 / 32, 0.138), 0.307),
    "#8": ((0.1695, 0.1800, 0.1935), (5 / 16, 0.164), 0.359),
    "#10": ((0.1960, 0.2055, 0.2210), (3 / 8, 0.190), 0.411),
    "#12": ((0.2210, 0.2344, 0.2500), None, 0.412),
    '1/4"': ((0.2570, 0.2656, 0.2812), (7 / 16, 0.250), 0.531),
}


def _build_table() -> dict[tuple[str, str], HolePreset]:
    table: dict[tuple[str, str], HolePreset] = {}
    for size in SIZES:
        cb_d, cb_h = _CBORE[size]
        csk = round(_CSK_HEAD[size] + CSK_EXTRA_DIA_MM, 6)
        head = {"cbore_diameter_mm": cb_d, "cbore_depth_mm": cb_h, "csk_diameter_mm": csk}
        for fit, dia in zip(("close", "normal", "loose"), _CLEARANCE[size]):
            table[(size, fit)] = HolePreset(size, fit, dia, None, **head)
        table[(size, "tap")] = HolePreset(size, "tap", _TAP[size], None, **head)
        ins_d, ins_len = _INSERT[size]
        table[(size, "insert")] = HolePreset(size, "insert", ins_d, round(ins_len + INSERT_EXTRA_DEPTH_MM, 6), **head)
    for size, (clearance, cbore, flat_head) in _US.items():
        head = {"csk_diameter_mm": round(flat_head * _INCH + CSK_EXTRA_DIA_MM, 4), "csk_angle_deg": US_CSK_ANGLE_DEG}
        if cbore is not None:
            head |= {"cbore_diameter_mm": round(cbore[0] * _INCH, 4), "cbore_depth_mm": round((cbore[1] + US_CBORE_EXTRA_IN) * _INCH, 4)}
        for fit, dia in zip(US_FITS, clearance):
            table[(size, fit)] = HolePreset(size, fit, round(dia * _INCH, 4), None, **head)
    return table


_TABLE: dict[tuple[str, str], HolePreset] = _build_table()


def hole_preset(size: str, fit: str) -> HolePreset:
    """The preset for ``size`` ("M3") and ``fit`` (a ``FITS`` key). Raises ``KeyError`` for an unknown pair."""
    try:
        return _TABLE[(size, fit)]
    except KeyError:
        raise KeyError(f"No hole preset for {size} {fit!r}") from None


def all_presets() -> list[HolePreset]:
    """Every preset, sizes small to large (metric, then US), fits in ``FITS`` order."""
    return [_TABLE[(size, fit)] for size in SIZES + US_SIZES for fit in fits_of(size)]


def fits_of(size: str) -> tuple[str, ...]:
    """The fits there are for a size."""
    return US_FITS if size in US_SIZES else tuple(FITS)


def fit_label(fit: str) -> str:
    """The fit in running text, e.g. "clearance (normal)", "tap drill", "heat-set insert". Raises ``KeyError``
    for an unknown fit."""
    label = FITS[fit]
    return label[:1].lower() + label[1:]


def size_label(size: str, fit: str) -> str:
    """A preset's name for the panel / tree, e.g. "M3 clearance (normal)", "M4 tap drill", "M5 heat-set insert".
    Raises ``KeyError`` for an unknown fit."""
    return f"{size} {fit_label(fit)}"


def preset_fields(size: str, fit: str, hole_type: Any) -> dict[str, Any]:
    """The ``HoleFeature`` fields (mm / degrees, as ``SolidFeatureSession.set_fields`` takes them) a preset sets
    for ``hole_type`` (a ``HoleType`` or its value), plus ``standard`` / ``size`` / ``fit``.

    Always ``diameter``; ``depth`` for a heat-set insert (insert length + ``INSERT_EXTRA_DEPTH_MM``); for a
    counterbore hole ``cbore_diameter`` / ``cbore_depth``, for a countersink hole ``csk_diameter`` / ``csk_angle``
    (the screw size's, whatever the fit). The extent / direction / drill point are left as the user set them.
    Raises ``KeyError`` for an unknown size / fit and ``ValueError`` for an unknown hole type.
    """
    from cad_core.modeling.features import HoleType  # local: keep this module free of feature imports

    p = hole_preset(size, fit)
    ht = HoleType(hole_type)
    out: dict[str, Any] = {"standard": "us_inch" if size in US_SIZES else "iso_metric", "size": size, "fit": fit, "diameter": p.diameter_mm}
    if p.depth_mm is not None:
        out["depth"] = p.depth_mm
    if ht == HoleType.COUNTERBORE and p.cbore_diameter_mm is not None:
        out["cbore_diameter"] = p.cbore_diameter_mm
        out["cbore_depth"] = p.cbore_depth_mm
    if ht == HoleType.COUNTERSINK and p.csk_diameter_mm is not None:
        out["csk_diameter"] = p.csk_diameter_mm
        out["csk_angle"] = p.csk_angle_deg
    return out


def preset_matches(feature: Any, tol_mm: float = 1e-9) -> bool:
    """True when ``feature`` (a ``HoleFeature``) records a preset and its dimensions still equal that preset's."""
    if feature.standard not in STANDARDS or not feature.size or not feature.fit:
        return False
    try:
        want = preset_fields(feature.size, feature.fit, feature.hole_type)
    except (KeyError, ValueError):
        return False
    for key, value in want.items():
        if key in ("standard", "size", "fit"):
            continue
        have = getattr(feature, key)
        have = getattr(have, "mm", getattr(have, "degrees", have))
        if have is None or abs(float(have) - float(value)) > tol_mm:
            return False
    return True
