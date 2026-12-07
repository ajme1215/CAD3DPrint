"""Hole wizard presets (Phase 3B run 2): ISO metric screw sizes M2-M8, their fits, counterbores, countersinks and
heat-set inserts. Plain data, no geometry.

A preset only *fills in* a ``HoleFeature``'s dimensions (``apply_preset``); the feature stores every dimension, so a
changed table never changes a saved part. ``preset_matches`` tells the panel whether the feature's dimensions are
still exactly the preset's (else it shows "Custom").

Values are common published values (ISO 273 clearance holes, ISO coarse tap drills, ISO 4762 socket head cap screw
counterbores, ISO 10642 countersunk head countersinks at 90 deg, short brass heat-set inserts). Users check insert
sizes against the inserts they actually use; every value can be overridden in the panel.

Step 0 (interface skeleton): the API is final; the table holds M3 only (slice S1 fills in M2-M8 and the rest).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Sizes offered by the wizard, small to large
SIZES: tuple[str, ...] = ("M2", "M2.5", "M3", "M4", "M5", "M6", "M8")

#: Fit key -> label shown in the panel
FITS: dict[str, str] = {
    "close": "Clearance (close)",
    "normal": "Clearance (normal)",
    "loose": "Clearance (loose)",
    "tap": "Tap drill",
    "insert": "Heat-set insert",
}

#: Extra depth (mm) below a heat-set insert (insert hole depth = insert length + this)
INSERT_EXTRA_DEPTH_MM = 1.0
#: Included angle (deg) of a metric countersink
CSK_ANGLE_DEG = 90.0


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


# Step 0: M3 only (S1 fills in every size)
_TABLE: dict[tuple[str, str], HolePreset] = {
    ("M3", "close"): HolePreset("M3", "close", 3.2, None, 6.5, 3.3, 6.9),
    ("M3", "normal"): HolePreset("M3", "normal", 3.4, None, 6.5, 3.3, 6.9),
    ("M3", "loose"): HolePreset("M3", "loose", 3.6, None, 6.5, 3.3, 6.9),
    ("M3", "tap"): HolePreset("M3", "tap", 2.5),
    ("M3", "insert"): HolePreset("M3", "insert", 4.0, 5.7 + INSERT_EXTRA_DEPTH_MM),
}


def hole_preset(size: str, fit: str) -> HolePreset:
    """The preset for ``size`` ("M3") and ``fit`` (a ``FITS`` key). Raises ``KeyError`` for an unknown pair."""
    try:
        return _TABLE[(size, fit)]
    except KeyError:
        raise KeyError(f"No hole preset for {size} {fit!r}") from None


def preset_fields(size: str, fit: str, hole_type: Any) -> dict[str, Any]:
    """The ``HoleFeature`` fields (mm / degrees, as ``SolidFeatureSession.set_fields`` takes them) a preset sets
    for ``hole_type`` (a ``HoleType`` or its value), plus ``standard`` / ``size`` / ``fit``.

    Step 0: diameter (+ depth for inserts) and the counterbore / countersink of the size.
    """
    from cad_core.modeling.features import HoleType  # local: keep this module free of feature imports

    p = hole_preset(size, fit)
    ht = HoleType(hole_type)
    out: dict[str, Any] = {"standard": "iso_metric", "size": size, "fit": fit, "diameter": p.diameter_mm}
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
    if feature.standard != "iso_metric" or not feature.size or not feature.fit:
        return False
    try:
        want = preset_fields(feature.size, feature.fit, feature.hole_type)
    except KeyError:
        return False
    for key, value in want.items():
        if key in ("standard", "size", "fit"):
            continue
        have = getattr(feature, key)
        have = getattr(have, "mm", getattr(have, "degrees", have))
        if have is None or abs(float(have) - float(value)) > tol_mm:
            return False
    return True
