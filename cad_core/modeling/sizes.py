"""Every length of a part in one list, and changing them safely (``docs/NAMED_SIZES_PLAN.md``).

``list_sizes`` gives the lengths the part uses, in the order of the Feature History: the dimensions of its sketches, and the
distances, radii, diameters and depths of its features. A length that does nothing now, such as the depth of a hole that goes
all the way through, is left out. Angles and counts are not lengths.

``try_sizes`` changes them on a copy first. The part itself changes only if everything that worked before still works.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from cad_core.modeling.document import BuildResult, PartDocument
from cad_core.modeling.features import (
    ChamferFeature,
    EdgeSelector,
    ExtrudeExtent,
    ExtrudeFeature,
    Feature,
    FilletFeature,
    HoleFeature,
    HoleType,
    LinearPatternFeature,
    PlaneFeature,
    ShellFeature,
    SketchFeature,
)
from cad_core.units import Length

#: What a dimension of a sketch is stored under: ``"dim:" + its id``
DIM = "dim:"
_FIELDS = (
    "distance", "radius", "z_plane", "diameter", "depth", "cbore_diameter", "cbore_depth", "csk_diameter", "spacing", "thickness", "offset",
)
#: Larger than this is a slip of the pen (the Inspector has the same limit)
MAX_MM = 10_000.0


@dataclass(frozen=True, slots=True, order=True)
class SizeRef:
    """Which length: ``key`` is a field of the feature (``"distance"``) or a dimension of the sketch (``"dim:c12"``)."""

    feature_id: str
    key: str


@dataclass(frozen=True, slots=True)
class SizeRow:
    """One length of the part. ``mm`` is what the owner sees: always positive, but for the offset of a plane."""

    ref: SizeRef
    where: str
    label: str
    mm: float
    suppressed: bool = False


@dataclass(slots=True)
class SizeTrial:
    """What happens if sizes are changed: ``message`` says why not, ``warnings`` what else to look at."""

    ok: bool
    message: str = ""
    warnings: list[str] = field(default_factory=list)


def _keys(feature: Feature) -> list[tuple[str, str]]:
    """(key, label) of the lengths ``feature`` uses."""
    if isinstance(feature, SketchFeature):
        return [(DIM + c.id, getattr(c, "name", None) or c.id) for c in feature.sketch.constraints if _length_field(c)]
    if isinstance(feature, ExtrudeFeature):
        return [("distance", "Distance")] if feature.extent in (ExtrudeExtent.BLIND, ExtrudeExtent.TO_POINT) else []
    if isinstance(feature, FilletFeature):
        return [("radius", "Radius")] + ([("z_plane", "Edges at height")] if _by_height(feature) else [])
    if isinstance(feature, ChamferFeature):
        return [("distance", "Distance")] + ([("z_plane", "Edges at height")] if _by_height(feature) else [])
    if isinstance(feature, HoleFeature):
        keys = [("diameter", "Diameter")]
        if feature.extent == ExtrudeExtent.BLIND:
            keys.append(("depth", "Depth"))
        if feature.hole_type == HoleType.COUNTERBORE:
            keys += [("cbore_diameter", "Counterbore diameter"), ("cbore_depth", "Counterbore depth")]
        if feature.hole_type == HoleType.COUNTERSINK:
            keys.append(("csk_diameter", "Countersink diameter"))
        return [(k, label) for k, label in keys if getattr(feature, k) is not None]
    if isinstance(feature, LinearPatternFeature):
        return [("spacing", "Spacing")]
    if isinstance(feature, ShellFeature):
        return [("thickness", "Wall thickness")]
    if isinstance(feature, PlaneFeature):
        return [("offset", "Offset")]
    return []


def _length_field(constraint: object) -> str:
    """The field that holds the length of a dimension; "" for an angle or a constraint without a number."""
    fields = ("distance", "length", "radius", "diameter")
    return next((k for k in fields if isinstance(getattr(constraint, k, None), Length)), "")


def _holder(doc: PartDocument, ref: SizeRef) -> tuple[object, str] | None:
    """The object and the field ``ref`` stands for."""
    feature = doc.get_feature(ref.feature_id)
    if isinstance(feature, SketchFeature) and ref.key.startswith(DIM):
        # by id only: another dimension may have this one's id as its name
        dim = next((c for c in feature.sketch.constraints if DIM + c.id == ref.key and _length_field(c)), None)
        return (dim, _length_field(dim)) if dim is not None else None
    if feature is not None and ref.key in _FIELDS and isinstance(getattr(feature, ref.key, None), Length):
        return feature, ref.key
    return None


def _by_height(feature: FilletFeature | ChamferFeature) -> bool:
    return feature.edge_selector == EdgeSelector.BY_Z_PLANE and feature.z_plane is not None


def _any_sign(key: str) -> bool:
    """A plane may lie on either side of its base, and edges may be at any height."""
    return key in ("offset", "z_plane")


def get_size(doc: PartDocument, ref: SizeRef) -> float | None:
    """The length in mm as the owner sees it; ``None`` if the part has no such length (any more)."""
    held = _holder(doc, ref)
    if held is None:
        return None
    mm = float(getattr(*held).mm)
    return mm if _any_sign(ref.key) else abs(mm)


def set_size(doc: PartDocument, ref: SizeRef, mm: float) -> bool:
    """Write a length without any check. A sketch distance measured to the left or down keeps its direction."""
    held = _holder(doc, ref)
    if held is None:
        return False
    backwards = getattr(*held).mm < 0 and not _any_sign(ref.key)
    setattr(*held, Length.from_mm(-mm if backwards else mm))
    return True


def list_sizes(doc: PartDocument) -> list[SizeRow]:
    """Every length the part uses, in the order of the Feature History."""
    rows = []
    for feature in doc.features:
        for key, label in _keys(feature):
            ref = SizeRef(feature.id, key)
            mm = get_size(doc, ref)
            if mm is not None:
                rows.append(SizeRow(ref, feature.name, label, mm, feature.suppressed))
    return rows


def size_name(doc: PartDocument, ref: SizeRef) -> str:
    """"Hole 1, Diameter": how a length is named in a message."""
    feature = doc.get_feature(ref.feature_id)
    label = next((text for key, text in _keys(feature) if key == ref.key), ref.key) if feature is not None else ref.key
    return f"{feature.name}, {label}" if feature is not None else label


def refused(ref: SizeRef, mm: float) -> str:
    """Why a length can never be ``mm``, or ""."""
    if not math.isfinite(mm):
        return "that is not a number"
    if mm <= 0.0 and not _any_sign(ref.key):
        return "a size must be more than 0"
    if abs(mm) > MAX_MM:
        return f"that is more than {MAX_MM / 1000:g} meters"
    return ""


def _build_state(build: BuildResult) -> dict[str, tuple[bool, str]]:
    """Feature id -> (did it work, what it warned about)."""
    return {s.feature_id: (s.success, s.warning) for s in build.feature_statuses}


def try_sizes(doc: PartDocument, values: Mapping[SizeRef, float]) -> SizeTrial:
    """What the part would do with ``values`` (mm). ``doc`` is not changed."""
    copy = PartDocument.from_dict(doc.to_dict())
    names = {f.id: f.name for f in doc.features}
    for ref, mm in values.items():
        why = refused(ref, mm)
        if why:
            return SizeTrial(False, f"{size_name(doc, ref)}: {why}.")
        if get_size(copy, ref) is None:
            return SizeTrial(False, "That size is not in the part any more.")
    before = doc.last_build
    if before is None or [s.feature_id for s in before.feature_statuses] != list(names):
        before = PartDocument.from_dict(doc.to_dict()).rebuild()
    for ref, mm in values.items():
        set_size(copy, ref, mm)
    after = copy.rebuild()
    old, new = _build_state(before), _build_state(after)
    for status in after.feature_statuses:
        if not status.success and old.get(status.feature_id, (True, ""))[0]:
            reason = "; ".join(t for t in (status.message, status.warning) if t)
            return SizeTrial(False, f"{names[status.feature_id]} would not work any more: {reason}")
    if after.shape is None and before.shape is not None:
        return SizeTrial(False, "Nothing would be left of the part.")
    warnings = [f"{names[fid]}: {text}" for fid, (_ok, text) in new.items() if text and text != old.get(fid, (True, ""))[1]]
    if any(getattr(doc.get_feature(ref.feature_id), "suppressed", False) for ref in values):
        warnings.append("A suppressed feature got a new size. It was not tried out.")
    return SizeTrial(True, "", warnings)


def change_sizes(doc: PartDocument, values: Mapping[SizeRef, float]) -> SizeTrial:
    """Write ``values`` (mm) if the part still works with them; else ``doc`` stays exactly as it is."""
    trial = try_sizes(doc, values)
    if trial.ok:
        for ref, mm in values.items():
            set_size(doc, ref, mm)
    return trial
