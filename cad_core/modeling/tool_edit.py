"""GUI-free editing of the stage 2 tools (Measure and the ones that follow): the tool panel's model.

``ToolSession`` is a ``SolidFeatureSession`` for the tools whose input is clicked on the model: it works on a copy of
the document, previews, and writes one undo step on ``commit``. Clicks are ``click_edge`` / ``click_face`` with indices
of ``pick_shape()`` (the body as it is just before the feature); what a click means depends on the tool.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import numpy as np

from cad_core.modeling.document import PartDocument
from cad_core.modeling.edge_refs import EdgeRef, describe_edge_ref, face_edge_indices, same_face
from cad_core.modeling.errors import FeatureError
from cad_core.modeling.face_picks import FacePick, face_pick, find_face
from cad_core.modeling.feature_edit import (
    PreviewResult,
    SolidFeatureSession,
    _copy_feature,
    describe_face_ref,
    kind_of,
    next_feature_id,
)
from cad_core.modeling.features import (
    CircularPatternFeature,
    ExtrudeFeature,
    Feature,
    HoleFeature,
    LinearPatternFeature,
    MeasureFeature,
    MirrorFeature,
    MoveFeature,
    PlaneFeature,
    RevolveFeature,
    ShellFeature,
    TextFeature,
    ThreadFeature,
)
from cad_core.modeling.font_outlines import clean_text
from cad_core.modeling.measure import Measurement
from cad_core.modeling.operations import analyze_shape
from cad_core.modeling.planes import SketchPlane
from cad_core.modeling.placement import Put
from cad_core.modeling.references import FaceRef
from cad_core.modeling.text_ops import face_middle, face_under
from cad_core.modeling.thread_ops import round_pick, suggest_size
from cad_core.units import Angle, Length

TOOL_KINDS = ("measure", "mirror", "linear_pattern", "circular_pattern", "shell", "plane", "text", "thread", "move")
#: Tools that copy features or the whole body
COPY_KINDS = ("mirror", "linear_pattern", "circular_pattern")
#: Tools that run along / about an axis
AXIS_KINDS = ("linear_pattern", "circular_pattern")
DEFAULT_SPACING_MM = 10.0
DEFAULT_WALL_MM = 2.0
DEFAULT_PLANE_OFFSET_MM = 10.0
DEFAULT_LETTER_MM = 8.0
DEFAULT_TEXT_DEPTH_MM = 0.8
#: A click for the place of a text is rounded to this (mm)
TEXT_STEP_MM = 0.1
DEFAULT_GAP_MM = 0.2
DEFAULT_THREAD_MM = 15.0
#: Tools that start from a plane -> the field that names it
PLANE_FIELDS = {"mirror": "plane", "plane": "base"}
#: The origin planes offered by the tools that need a plane
ORIGIN_PLANES = (("XY plane", SketchPlane.XY()), ("XZ plane", SketchPlane.XZ()), ("YZ plane", SketchPlane.YZ()))

#: What to do next while a tool still misses its input
MSG_TOOL_INPUT = {
    "measure": "Click an edge or a face to measure it; click a second one for the distance between them",
    "shell": "Click the face(s) to leave open, for example the top",
    "text": "Click the flat face for the text",
    "thread": "Click the side of a rod or the wall of a hole",
    "move": "Type a distance or an angle",
}
MSG_TYPE_TEXT = "Type the text"
MSG_TYPE_MOVE = "the whole part moves: there is nothing to pick, type the distances and angles"


def can_be_copied(feat: Feature | None) -> bool:
    """Mirrors and patterns can repeat this feature: it adds / cuts a shape of its own."""
    if isinstance(feat, (ExtrudeFeature, RevolveFeature, HoleFeature, TextFeature, ThreadFeature)):
        return True
    return kind_of(feat) in COPY_KINDS and bool(getattr(feat, "sources", None))


def _same_plane(a: SketchPlane, b: SketchPlane) -> bool:
    """The same place and side, whatever the planes are called (the number of a face changes with the part)."""
    same_way = sum(p * q for p, q in zip(a.normal, b.normal)) > 1.0 - 1e-9
    return same_way and abs(a.signed_distance(b.origin_mm)) < 1e-6


def plane_outline(plane: SketchPlane, shape: Any) -> np.ndarray:
    """A closed rectangle on ``plane`` a bit larger than ``shape`` seen along its normal (40 mm square without a
    shape), to draw the plane in the view."""
    if shape is None:
        lo, hi = np.array([-20.0, -20.0]), np.array([20.0, 20.0])
    else:
        m = analyze_shape(shape)
        a, b = m.bbox_min_mm, m.bbox_max_mm
        uv = plane.to_local([[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])])
        lo, hi = uv.min(axis=0), uv.max(axis=0)
        margin = 0.1 * max(10.0, float(max(hi - lo)))
        lo, hi = lo - margin, hi + margin
    return plane.to_world([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]), (lo[0], lo[1])])


def axis_line(session: ToolSession, point: Any, way: Any) -> np.ndarray:
    """The line that shows a pattern's direction (from the middle of the body, as long as the row of copies) or its
    axis."""
    m = analyze_shape(session.pick_shape())
    middle = 0.5 * (np.asarray(m.bbox_min_mm) + np.asarray(m.bbox_max_mm))
    f = session.feature
    if isinstance(f, CircularPatternFeature):  # the axis itself, past both ends of the body
        point, way = np.asarray(point), np.asarray(way)
        half = 0.6 * float(np.linalg.norm(np.subtract(m.bbox_max_mm, m.bbox_min_mm)))
        foot = point + float((middle - point) @ way) * way
        return np.array([foot - half * way, foot + half * way])
    return np.array([middle, middle + (f.count - 1) * f.spacing.mm * np.asarray(way)])


class ToolSession(SolidFeatureSession):
    """Create (no ``feature_id``) or edit (``feature_id``) a stage 2 tool feature on a copy of ``doc``."""

    def __init__(
        self, doc: PartDocument, kind: str, *, feature_id: str | None = None, source_ids: Sequence[str] = ()
    ) -> None:
        """``source_ids``: what a new mirror / pattern copies (features that cannot be copied are left out)."""
        if kind not in TOOL_KINDS:
            raise ValueError(f"Unknown tool {kind!r} (expected one of {TOOL_KINDS})")
        self.kind = kind
        self._base = doc.to_dict()
        self._doc_build = doc.last_build
        self.closed = False
        self.last_preview: PreviewResult | None = None
        self.placement = None
        self._pick_build = None
        self._ref_cache = {}
        self._pick_model_cache = None
        self._pickable = None
        self._edge_total = None
        base_doc = PartDocument.from_dict(self._base)
        if feature_id is not None:
            old = base_doc.get_feature(feature_id)
            if old is None or kind_of(old) != kind:
                raise KeyError(f"{feature_id!r} is not a {kind} feature")
            self.is_new = False
            self.index = base_doc.features.index(old)
            self.feature: Any = _copy_feature(old)
            self._original = old.to_dict()
            self.baseline = self._baseline_statuses(doc, base_doc)
            return
        self.is_new = True
        self.index = len(base_doc.features)
        self._original = None
        self.baseline = {}
        fid, name = next_feature_id(base_doc, kind)
        self.feature = self._new_feature(fid, name)
        if kind in COPY_KINDS:
            copyable = [f.id for f in base_doc.features if can_be_copied(f) and not f.suppressed]
            chosen = [fid for fid in copyable if fid in source_ids]
            if not chosen and kind in AXIS_KINDS:
                chosen = copyable[-1:]  # a pattern is mostly of the feature made last
            self.feature.sources = chosen
        if hasattr(self.feature, "body_name"):
            self.feature.body_name = self._active_body_name()

    def _new_feature(self, fid: str, name: str) -> Any:
        if self.kind == "mirror":
            return MirrorFeature(fid, name, FaceRef.fixed(SketchPlane.YZ()))
        if self.kind == "linear_pattern":
            return LinearPatternFeature(fid, name, Length.from_mm(DEFAULT_SPACING_MM))
        if self.kind == "circular_pattern":
            return CircularPatternFeature(fid, name)
        if self.kind == "shell":
            return ShellFeature(fid, name, Length.from_mm(DEFAULT_WALL_MM))
        if self.kind == "plane":
            return PlaneFeature(fid, name, FaceRef.fixed(SketchPlane.XY()), Length.from_mm(DEFAULT_PLANE_OFFSET_MM))
        if self.kind == "text":
            return TextFeature(
                fid, name, "", Length.from_mm(DEFAULT_LETTER_MM), Length.from_mm(DEFAULT_TEXT_DEPTH_MM)
            )
        if self.kind == "thread":
            return ThreadFeature(fid, name, "M8", Length.from_mm(DEFAULT_GAP_MM), Length.from_mm(DEFAULT_THREAD_MM))
        if self.kind == "move":
            return MoveFeature(fid, name)
        return MeasureFeature(fid, name)

    # -- what the panel shows ---------------------------------------------------------------------------------------

    @property
    def preview_operation(self) -> str:
        return "modify"

    @property
    def changes_model(self) -> bool:
        """False for a tool that leaves the body as it is (nothing to preview)."""
        return self.kind not in ("measure", "plane")

    def missing_input(self) -> str:
        if self.kind == "text" and self.feature.face is not None:
            return "" if clean_text(self.feature.text) else MSG_TYPE_TEXT
        if self.kind == "thread" and self.feature.face is not None:
            return ""
        if self.kind == "move":
            f = self.feature
            return MSG_TOOL_INPUT["move"] if self.is_new and not any((*f.shift_mm, *f.turn_deg)) else ""
        return MSG_TOOL_INPUT[self.kind] if self.kind in MSG_TOOL_INPUT and not self._picks() else ""

    def measurement(self) -> Measurement | None:
        """The result of the last ``update`` of a Measure."""
        res = self.last_preview
        return res.build.measurements.get(self.feature.id) if res is not None and res.build is not None else None

    # -- what a mirror / pattern copies -----------------------------------------------------------------------------

    def source_choices(self) -> list[tuple[str, str, bool]]:
        """(feature id, name, chosen) of every feature before this one that can be copied, and of the chosen ones
        that cannot any more. No chosen feature means the whole body."""
        doc = self.base_document()
        chosen = self.feature.sources
        out = [
            (f.id, f.name, f.id in chosen)
            for f in doc.features[: self.index]
            if f.id in chosen or (can_be_copied(f) and not f.suppressed)
        ]
        known = {fid for fid, _, _ in out}
        return out + [(fid, f"{fid} (missing)", True) for fid in chosen if fid not in known]

    # -- the plane of a mirror, the base of an offset plane --------------------------------------------------------

    @property
    def plane_ref(self) -> FaceRef:
        return getattr(self.feature, PLANE_FIELDS[self.kind])

    def plane_choices(self) -> list[tuple[str, FaceRef]]:
        """The planes to choose from; a face that was clicked comes last."""
        out = [(name, FaceRef.fixed(plane)) for name, plane in ORIGIN_PLANES]
        planes, places = self.pick_build().tool_planes, self.pick_build().places
        for f in self.base_document().features[: self.index]:
            if isinstance(f, PlaneFeature) and f.id in planes:
                put = Put(f.id, places[f.id]) if f.id in places else None
                out.append((f.name, FaceRef(f.id, "plane", planes[f.id], put=put)))
        ref = self.plane_ref
        # the chosen one exactly as it is stored (the plane it names may have moved since)
        out = [(name, ref if same_face(r, ref) else r) for name, r in out]
        if all(ref != r for _, r in out):
            text = "Clicked face" if not ref.is_linked else "Face: " + describe_face_ref(
                self.base_document(), ref
            ).removesuffix(" (linked)")
            out.append((text, ref))
        return out

    def _plane_from_face(self, index: int) -> FaceRef:
        shape = self.pick_shape()
        if shape is None:
            raise IndexError("There is no model to pick on")
        try:
            plane = SketchPlane.from_shape_face(shape, index)
        except ValueError:
            raise FeatureError("that face is not flat: click a flat face") from None
        ref = self.pick_face_refs().get(index)
        return FaceRef.fixed(plane, self.pick_put(index)) if ref is None else dataclasses.replace(ref, fallback_plane=plane)

    def used_plane(self) -> SketchPlane | None:
        """The plane the last ``update`` used (mirror, text) or made (offset plane)."""
        res = self.last_preview
        return res.build.tool_planes.get(self.feature.id) if res is not None and res.build is not None else None

    # -- the place of a text ------------------------------------------------------------------------------------------

    def _put_text(self, index: int, point: Any) -> None:
        """The first click on a face puts the text in its middle, the next ones on that face where they are."""
        ref, old = self._plane_from_face(index), self.feature.face
        again = old is not None and (same_face(old, ref) if ref.is_linked else _same_plane(old.fallback_plane, ref.fallback_plane))
        self.feature.face = ref
        if again and point is not None:
            u, v = (round(float(c) / TEXT_STEP_MM) * TEXT_STEP_MM for c in ref.fallback_plane.to_local(point))
        else:
            u, v = face_middle(self.pick_shape(), index, ref.fallback_plane)
        self.set_fields(x=u, y=v)

    def center_text(self) -> None:
        """Move the text to the middle of its face."""
        face = self.feature.face
        plane = self.used_plane() or (face.fallback_plane if face is not None else None)
        index = face_under(self.pick_shape(), plane, self.feature.x.mm, self.feature.y.mm) if plane is not None else None
        if index is None:
            raise FeatureError("click the face for the text first")
        u, v = face_middle(self.pick_shape(), index, plane)
        self.set_fields(x=u, y=v)

    # -- the axis of a pattern ------------------------------------------------------------------------------------

    def pattern_axis_choices(self) -> list[tuple[str, str]]:
        """(text, ``axis`` value) to choose from; a clicked edge comes last."""
        out = [("X axis", "X"), ("Y axis", "Y"), ("Z axis", "Z")]
        if self.feature.edge is not None:
            out.append((f"Edge: {self._describe_pick(self.feature.edge)}", "edge"))
        return out

    def used_axis(self) -> tuple[Any, Any] | None:
        """(point, unit direction) the last ``update`` used (patterns)."""
        res = self.last_preview
        return res.build.tool_axes.get(self.feature.id) if res is not None and res.build is not None else None

    # -- picks ------------------------------------------------------------------------------------------------------

    def _picks(self) -> list[Any]:
        if self.kind in AXIS_KINDS:
            return [self.feature.edge] if self.feature.axis == "edge" and self.feature.edge is not None else []
        return getattr(self.feature, "picks", [])

    def _pick_indices(self, pick: Any) -> tuple[str, list[int]]:
        """("edge" | "face", indices on the pick model) of a pick; no indices when it is not found."""
        if isinstance(pick, EdgeRef):
            return "edge", self._ref_edge_indices(pick)
        shape = self.pick_shape()
        index = find_face(shape, pick, self.pick_face_refs(), self.pick_build().places) if shape is not None else None
        return "face", [] if index is None else [index]

    def _toggle_pick(self, kind: str, index: int, pick: Any, limit: int | None = None) -> bool:
        """Add a pick (True) or take it away when it was picked already (False). Past ``limit`` picks the list starts
        again with the new one."""
        picks = self._picks()
        for i, old in enumerate(picks):
            if self._pick_indices(old) == (kind, [index]):
                del picks[i]
                return False
        if limit is not None and len(picks) >= limit:
            picks.clear()
        picks.append(pick)
        return True

    def _face_pick(self, index: int) -> FacePick:
        shape = self.pick_shape()
        if shape is None:
            raise IndexError("There is no model to pick on")
        return face_pick(shape, index, self.pick_face_refs(), self.pick_put(index))

    def click_edge(self, index: int) -> bool:
        """A click on edge ``index`` of the pick model. True: added / used; False: taken away.
        ``FeatureError`` (plain words) for an edge the tool cannot use."""
        if self.kind == "move":
            raise FeatureError(MSG_TYPE_MOVE)
        ref = self._ref_from_index(index)
        if ref is None:
            raise FeatureError("that is the seam of a round face, not a real edge")
        if self.kind in AXIS_KINDS:
            if ref.curve != "line" and (self.kind == "linear_pattern" or ref.curve != "circle"):
                round_ = " or a round" if self.kind == "circular_pattern" else ""
                raise FeatureError(f"click a straight{round_} edge")
            self.feature.axis, self.feature.edge = "edge", ref
            return True
        if self.kind == "shell":
            raise FeatureError("click a face, not an edge")
        return self._toggle_pick("edge", index, ref, limit=2)

    def _features_before(self) -> list[Feature]:
        return PartDocument.from_dict(self._base).features[: self.index]

    def click_face(self, index: int, point: Any = None) -> bool:
        """A click on face ``index`` of the pick model (see ``click_edge``), at ``point`` (world mm) when known."""
        if self.kind == "move":
            raise FeatureError(MSG_TYPE_MOVE)
        if self.kind == "text":
            self._put_text(index, point)
            return True
        if self.kind == "thread":
            pick = round_pick(self.pick_shape(), index, self._features_before(), self.pick_build().places, self.pick_put(index))
            if pick != self.feature.face:  # the same one again keeps the size that was chosen
                self.feature.face, self.feature.size = pick, suggest_size(pick)
            return True
        if self.kind in PLANE_FIELDS:
            setattr(self.feature, PLANE_FIELDS[self.kind], self._plane_from_face(index))
            return True
        return self._toggle_pick("face", index, self._face_pick(index), limit=2 if self.kind == "measure" else None)

    def remove_pick(self, i: int) -> None:
        del self._picks()[i]

    def clear_picks(self) -> None:
        self._picks().clear()

    def _describe_pick(self, pick: Any) -> str:
        if isinstance(pick, EdgeRef):
            text = describe_edge_ref(pick, self._feature_names())
        elif pick.ref is not None:
            text = describe_face_ref(self.base_document(), pick.ref).removesuffix(" (linked)")
        elif pick.radius_mm is not None:
            text = f"{pick.surface} face, R {pick.radius_mm:g} mm"
        else:
            text = {"Plane": "Flat face"}.get(pick.surface, f"{pick.surface} face")
        return text if self._pick_indices(pick)[1] else f"{text} (not found)"

    def pick_labels(self) -> list[str]:
        return [self._describe_pick(p) for p in self._picks()]

    def highlight_edges(self) -> list[int]:
        """Pick-model edges to highlight: the picked edges and the outline of the picked faces."""
        out: list[int] = []
        shape = self.pick_shape()
        for pick in self._picks():
            kind, indices = self._pick_indices(pick)
            for i in indices:
                out.extend([i] if kind == "edge" else face_edge_indices(shape, i))
        return list(dict.fromkeys(out))

    # -- fields -----------------------------------------------------------------------------------------------------

    _MM_FIELDS = ("spacing", "thickness", "offset", "height", "depth", "x", "y", "gap", "length", "dx", "dy", "dz")
    _ANGLE_FIELDS = ("angle", "rx", "ry", "rz")
    _FIELDS = (
        "name", "suppressed", "sources", "plane", "base", "axis", "reverse", "count", "text", "cut",
        "size", "whole", "other_end", "metal", "about", *_ANGLE_FIELDS, *_MM_FIELDS
    )

    def set_fields(self, **fields: Any) -> None:
        """Change fields without rebuilding: ``sources`` (feature ids), ``plane`` / ``base`` (FaceRef), ``axis``, ``reverse``,
        ``count``, angles (degrees), ``text``, ``cut``, ``size``, ``whole``, ``other_end``, ``metal``, ``about`` and lengths in mm (a value equal to the stored one up to round-off is the stored one)."""
        for key, value in fields.items():
            if key not in self._FIELDS or not hasattr(self.feature, key):
                raise AttributeError(f"{type(self.feature).__name__} has no editable field {key!r}")
            if key == "sources":
                value = list(value)
            elif key in self._MM_FIELDS:
                value = self._keep_stored(key, Length.from_mm(float(value)))
            elif key in self._ANGLE_FIELDS:
                value = self._keep_stored(key, Angle.from_degrees(float(value)))
            setattr(self.feature, key, value)
