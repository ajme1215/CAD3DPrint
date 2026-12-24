"""Every length of a part in one list, and changing them safely (``docs/NAMED_SIZES_PLAN.md``).

``list_sizes`` gives the lengths the part uses, in the order of the Feature History: the dimensions of its sketches, and the
distances, radii, diameters and depths of its features. A length that does nothing now, such as the depth of a hole that goes
all the way through, is left out. Angles and counts are not lengths.

``try_sizes`` changes them on a copy first. The part itself changes only if everything that worked before still works.

Names and formulas (``SizeLinks``): the functions at the end change them and write the lengths that follow, all or nothing.
Lengths are only ever written there, never by a rebuild. ``reconcile`` ends the links of lengths that were typed over elsewhere.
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
    MoveFeature,
    PlaneFeature,
    ShellFeature,
    SketchFeature,
    TextFeature,
    ThreadFeature,
)
from cad_core.modeling.formulas import Formula, FormulaError, check_name, parse_formula, work_out, work_out_each
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.size_links import SAME_MM, SizeLink, SizeLinks, SizeRef
from cad_core.units import Length

#: What a dimension of a sketch is stored under: ``"dim:" + its id``
DIM = "dim:"
_FIELDS = (
    "distance", "radius", "z_plane", "diameter", "depth", "cbore_diameter", "cbore_depth", "csk_diameter", "spacing", "thickness", "offset",
    "height", "x", "y", "gap", "length", "dx", "dy", "dz",
)
#: What a length is called while its feature does not use it
_LABELS = {
    "distance": "Distance", "depth": "Depth", "cbore_diameter": "Counterbore diameter", "cbore_depth": "Counterbore depth",
    "csk_diameter": "Countersink diameter", "z_plane": "Edges at height",
    "length": "Thread length",
}
#: Larger than this is a slip of the pen (the Inspector has the same limit)
MAX_MM = 10_000.0


@dataclass(frozen=True, slots=True)
class SizeRow:
    """One length of the part. ``mm`` is what the owner sees: always positive, but for the offset of a plane, the place of a text and a Move."""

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


def plain_dimension_name(constraint: object, plane: SketchPlane | None = None) -> str:
    """What a sketch dimension without a name is called: its id ("c_w_13") says nothing to the user. The sides of a rectangle are
    named by the way they run on the part: X is its width, Y its depth and Z its height."""
    cid = str(getattr(constraint, "id", ""))
    for start, word, way in (("c_w_", "Width", "x_dir"), ("c_ht_", "Height", "y_dir")):
        if cid.startswith(start):
            along = [abs(v) for v in getattr(plane, way)] if plane is not None else []
            return next((name for name, v in zip(("Width", "Depth", "Height"), along) if v > 0.999), word)
    return {"length": "Length", "radius": "Radius", "diameter": "Diameter"}.get(_length_field(constraint), "Distance")


def _keys(feature: Feature) -> list[tuple[str, str]]:
    """(key, label) of the lengths ``feature`` uses."""
    if isinstance(feature, SketchFeature):
        return [(DIM + c.id, getattr(c, "name", None) or plain_dimension_name(c, feature.plane)) for c in feature.sketch.constraints if _length_field(c)]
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
    if isinstance(feature, TextFeature):
        return [("height", "Letter height"), ("depth", "Depth" if feature.cut else "Stands out"), ("x", "Position X"), ("y", "Position Y")]
    if isinstance(feature, ThreadFeature):
        return [("gap", "Gap")] + ([] if feature.whole else [("length", "Thread length")])
    if isinstance(feature, MoveFeature):
        return [("dx", "Move X"), ("dy", "Move Y"), ("dz", "Move Z")]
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
    """A plane may lie on either side of its base, edges may be at any height, a text on either side of the origin, and a part may be
    moved either way."""
    return key in ("offset", "z_plane", "x", "y", "dx", "dy", "dz")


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
    label = next((text for key, text in _keys(feature) if key == ref.key), "") if feature is not None else ""
    label = label or _LABELS.get(ref.key, ref.key)
    return f"{feature.name}, {label}" if feature is not None else label


def refused(ref: SizeRef, mm: float) -> str:
    """Why a length can never be ``mm``, or ""."""
    if not math.isfinite(mm):
        return "that is not a number"
    if mm == 0.0 and ref.key == "gap":
        return ""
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
    """Write ``values`` (mm) if the part still works with them; else ``doc`` stays exactly as it is. A plain number ends the link
    of a length, which is said."""
    links, ended = doc.size_links.copy(), []
    for ref in values:
        link = links.links.pop(ref, None)
        if link is not None:
            links.dropped[ref] = link.formula
            ended.append(_ended_text(doc, ref, link.formula))
    trial = _apply(doc, links, values)
    if trial.ok:
        trial.warnings[:0] = ended
    return trial


def _ended_text(doc: PartDocument, ref: SizeRef, formula: Formula) -> str:
    return f"{size_name(doc, ref)} has a plain number now. It was {formula.text}."


# ---- Names and formulas ---------------------------------------------------------------------------------------


def _apply(doc: PartDocument, new: SizeLinks, typed: Mapping[SizeRef, float] | None = None) -> SizeTrial:
    """Make ``new`` the names and links of ``doc`` and write every length that follows, or change nothing at all."""
    values = dict(typed or {})
    try:
        names = work_out(new.names)
        for ref, link in new.links.items():
            mm = link.formula.value_mm(names)
            now = get_size(doc, ref)
            if now is None:
                return SizeTrial(False, "That size is not in the part any more.")
            why = refused(ref, mm)
            if why:
                return SizeTrial(False, f"{size_name(doc, ref)} = {link.formula.text}: {why}.")
            if abs(mm - now) > 1e-9:
                values[ref] = mm
    except FormulaError as exc:
        return SizeTrial(False, _sentence(str(exc)))
    trial = try_sizes(doc, values) if values else SizeTrial(True)
    if trial.ok:
        for ref, mm in values.items():
            set_size(doc, ref, mm)
        new.links = {ref: SizeLink(link.formula, get_size(doc, ref) or 0.0) for ref, link in new.links.items()}
        doc.size_links = new
    return trial


_STARTS = ("there is ", "the formula ", "the result ", "the names ", "type a ", "a bracket ", "a sign ", "a number ")


def _sentence(text: str) -> str:
    """``text`` as a sentence. A name at the start stays as it is: Wall is not wall."""
    return (text[:1].upper() + text[1:] if text.startswith(_STARTS) else text) + "."


def type_size(doc: PartDocument, ref: SizeRef, text: str, unit: str) -> SizeTrial:
    """What was typed for a length: a number, or a formula that it follows from now on."""
    if not _in_use(doc, ref):
        return SizeTrial(False, "That size is not in the part any more.")
    try:
        formula = parse_formula(text, unit, doc.size_links.names)
        if not formula.names:
            return change_sizes(doc, {ref: formula.value_mm({})})
    except FormulaError as exc:
        return SizeTrial(False, _sentence(str(exc)))
    new = doc.size_links.copy()
    new.links[ref] = SizeLink(formula, 0.0)
    new.dropped.pop(ref, None)
    return _apply(doc, new)


def type_name_value(doc: PartDocument, name: str, text: str, unit: str) -> SizeTrial:
    """What was typed for a name: every length that uses it changes too."""
    try:
        formula = parse_formula(text, unit, doc.size_links.names)
    except FormulaError as exc:
        return SizeTrial(False, _sentence(str(exc)))
    return set_name(doc, name, formula)


def set_name(doc: PartDocument, name: str, formula: Formula) -> SizeTrial:
    new = doc.size_links.copy()
    if name not in new.names:
        return SizeTrial(False, f"There is no size with the name {name}.")
    new.names[name] = formula
    return _apply(doc, new)


def name_size(doc: PartDocument, ref: SizeRef, name: str) -> SizeTrial:
    """Give a length a name. The name takes over its value or formula, and the length follows the name."""
    mm = get_size(doc, ref)
    if mm is None or not _in_use(doc, ref):
        return SizeTrial(False, "That size is not in the part any more.")
    new = doc.size_links.copy()
    try:
        name = check_name(name, new.names)
        new.names[name] = new.links[ref].formula if ref in new.links else Formula.of_mm(mm)
        new.links[ref] = SizeLink(parse_formula(name, "mm"), mm)
    except FormulaError as exc:
        return SizeTrial(False, _sentence(str(exc)))
    new.dropped.pop(ref, None)
    return _apply(doc, new)


def unlink_size(doc: PartDocument, key: SizeRef | str) -> bool:
    """A length or a name keeps its exact value and follows nothing any more. For a length without a formula: forget the old one."""
    links = doc.size_links
    if isinstance(key, str):
        if key not in links.names or not links.names[key].names:
            return False
        links.names[key] = Formula.of_mm(name_values(doc)[key])
        return True
    return links.links.pop(key, None) is not None or links.dropped.pop(key, None) is not None


def link_again(doc: PartDocument, ref: SizeRef) -> SizeTrial:
    """Follow the formula again that ended when a number was typed."""
    formula = doc.size_links.dropped.get(ref)
    return type_size(doc, ref, formula.text, "mm") if formula is not None else SizeTrial(False, "That size had no formula.")


def rename_size(doc: PartDocument, old: str, new_name: str) -> SizeTrial:
    """Another name, in every formula that uses it."""
    links = doc.size_links
    if old not in links.names:
        return SizeTrial(False, f"There is no size with the name {old}.")
    try:
        new_name = check_name(new_name, [n for n in links.names if n != old])
    except FormulaError as exc:
        return SizeTrial(False, _sentence(str(exc)))
    doc.size_links = SizeLinks(
        {new_name if n == old else n: f.renamed(old, new_name) for n, f in links.names.items()},
        {ref: SizeLink(link.formula.renamed(old, new_name), link.mm) for ref, link in links.links.items()},
        {ref: f.renamed(old, new_name) for ref, f in links.dropped.items()},
    )
    return SizeTrial(True)


def users_of(doc: PartDocument, name: str) -> list[str]:
    """What uses a name: other names, and lengths of the part."""
    links = doc.size_links
    return [n for n, f in links.names.items() if name in f.names] + [
        size_name(doc, ref) for ref, link in links.links.items() if name in link.formula.names
    ]


def delete_name(doc: PartDocument, name: str) -> SizeTrial:
    """Only a name that nothing uses can go."""
    users = users_of(doc, name)
    if users:
        return SizeTrial(False, f"{name} is still used by: {'; '.join(users)}. Give them a plain number first.")
    if doc.size_links.names.pop(name, None) is None:
        return SizeTrial(False, f"There is no size with the name {name}.")
    return SizeTrial(True)


def _in_use(doc: PartDocument, ref: SizeRef) -> bool:
    feature = doc.get_feature(ref.feature_id)
    return feature is not None and any(key == ref.key for key, _label in _keys(feature))


def reconcile(doc: PartDocument) -> list[str]:
    """After an edit somewhere else: a length that is not what its formula wrote was typed there, so the number wins and the link
    ends. So does the link of a length that does nothing now, such as the depth of a hole that goes all the way through: nobody
    could see or change it. Links of what is gone are forgotten. Returns what ended, in words. Never changes a length."""
    links, ended = doc.size_links, []
    for ref in [r for r in (*links.links, *links.dropped) if doc.get_feature(r.feature_id) is None or r.key.startswith(DIM) and get_size(doc, r) is None]:
        links.links.pop(ref, None)
        links.dropped.pop(ref, None)
    for ref, link in list(links.links.items()):
        used = _in_use(doc, ref)
        if used and abs((get_size(doc, ref) or 0.0) - link.mm) <= SAME_MM:
            continue
        del links.links[ref]
        links.dropped[ref] = link.formula
        ended.append(
            _ended_text(doc, ref, link.formula) if used
            else f"{size_name(doc, ref)} is not used now, so it no longer follows {link.formula.text}."
        )
    return ended


def check_opened(doc: PartDocument) -> list[str]:
    """After opening a file: names and links that cannot be worked out, or do not fit the lengths in the file, end. The lengths stay
    as they are in the file. Returns what the owner should know."""
    links = doc.size_links
    notes = list(links.problems)
    links.problems.clear()
    names, bad = work_out_each(links.names)
    for name, why in bad.items():
        notes.append(f"The name {name} was left out: {why}.")
        del links.names[name]
    lost = 0
    for ref, link in list(links.links.items()):
        now = get_size(doc, ref)
        if now is None:
            lost += 1
            continue
        why = "the file has another size"
        try:
            if abs(link.formula.value_mm(names) - now) <= SAME_MM:
                continue
        except FormulaError as exc:
            why = str(exc)
        del links.links[ref]
        links.dropped[ref] = link.formula
        notes.append(f"{size_name(doc, ref)} does not follow {link.formula.text} any more: {why}.")
    if lost:
        notes.append(f"{lost} {'formula was' if lost == 1 else 'formulas were'} left out: the size is not in the part.")
    return notes + reconcile(doc)


def followed(doc: PartDocument, feature_id: str) -> list[tuple[SizeRef, str, str]]:
    """(which, label, formula) of every length of a feature that follows a formula."""
    feature = doc.get_feature(feature_id)
    links = doc.size_links.links
    keys = _keys(feature) if feature is not None else []
    return [
        (SizeRef(feature_id, key), label, links[SizeRef(feature_id, key)].formula.text) for key, label in keys if SizeRef(feature_id, key) in links
    ]


def name_values(doc: PartDocument) -> dict[str, float]:
    """The length in mm of every name."""
    return work_out(doc.size_links.names)
