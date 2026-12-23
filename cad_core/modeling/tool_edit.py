"""GUI-free editing of the stage 2 tools (Measure and the ones that follow): the tool panel's model.

``ToolSession`` is a ``SolidFeatureSession`` for the tools whose input is clicked on the model: it works on a copy of
the document, previews, and writes one undo step on ``commit``. Clicks are ``click_edge`` / ``click_face`` with indices
of ``pick_shape()`` (the body as it is just before the feature); what a click means depends on the tool.
"""

from __future__ import annotations

from typing import Any

from cad_core.modeling.document import PartDocument
from cad_core.modeling.edge_refs import EdgeRef, describe_edge_ref, face_edge_indices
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
from cad_core.modeling.features import MeasureFeature
from cad_core.modeling.measure import Measurement

TOOL_KINDS = ("measure",)

#: What to do next while a tool still misses its input
MSG_TOOL_INPUT = {
    "measure": "Click an edge or a face to measure it; click a second one for the distance between them",
}


class ToolSession(SolidFeatureSession):
    """Create (no ``feature_id``) or edit (``feature_id``) a stage 2 tool feature on a copy of ``doc``."""

    def __init__(self, doc: PartDocument, kind: str, *, feature_id: str | None = None) -> None:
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
        if hasattr(self.feature, "body_name"):
            self.feature.body_name = self._active_body_name()

    def _new_feature(self, fid: str, name: str) -> Any:
        return MeasureFeature(fid, name)

    # -- what the panel shows ---------------------------------------------------------------------------------------

    @property
    def preview_operation(self) -> str:
        return "modify"

    @property
    def changes_model(self) -> bool:
        """False for a tool that leaves the body as it is (nothing to preview)."""
        return self.kind != "measure"

    def missing_input(self) -> str:
        if self.kind == "measure" and not self.feature.picks:
            return MSG_TOOL_INPUT["measure"]
        return ""

    def measurement(self) -> Measurement | None:
        """The result of the last ``update`` of a Measure."""
        res = self.last_preview
        return res.build.measurements.get(self.feature.id) if res is not None and res.build is not None else None

    # -- picks ------------------------------------------------------------------------------------------------------

    def _picks(self) -> list[Any]:
        return self.feature.picks

    def _pick_indices(self, pick: Any) -> tuple[str, list[int]]:
        """("edge" | "face", indices on the pick model) of a pick; no indices when it is not found."""
        if isinstance(pick, EdgeRef):
            return "edge", self._ref_edge_indices(pick)
        shape = self.pick_shape()
        index = find_face(shape, pick, self.pick_face_refs()) if shape is not None else None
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
        return face_pick(shape, index, self.pick_face_refs())

    def click_edge(self, index: int) -> bool:
        """A click on edge ``index`` of the pick model. True: added / used; False: taken away.
        ``FeatureError`` (plain words) for an edge the tool cannot use."""
        ref = self._ref_from_index(index)
        if ref is None:
            raise FeatureError("that is the seam of a round face, not a real edge")
        return self._toggle_pick("edge", index, ref, limit=2)

    def click_face(self, index: int) -> bool:
        """A click on face ``index`` of the pick model (see ``click_edge``)."""
        return self._toggle_pick("face", index, self._face_pick(index), limit=2)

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

    def set_fields(self, **fields: Any) -> None:
        for key, value in fields.items():
            if key not in ("name", "suppressed"):
                raise AttributeError(f"{type(self.feature).__name__} has no editable field {key!r}")
            setattr(self.feature, key, value)
