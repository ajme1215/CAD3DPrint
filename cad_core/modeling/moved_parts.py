"""What the Move steps of a part took along.

A Move takes everything that is there. What is made later on something that was moved (a sketch on its face, a boss from that
sketch, a pin on that boss) belongs to it too: it has the same place, and goes along when the Move is changed. What is drawn later on
an origin plane does not. ``MovedParts`` keeps account of both during a rebuild; ``put_at`` finds out which of the two a picked face is.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.Bnd import Bnd_Box
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.TopoDS import TopoDS_Shape
from OCP.gp import gp_Pnt

from cad_core.modeling.edge_refs import EdgeRef, _Topology
from cad_core.modeling.face_picks import FacePick
from cad_core.modeling.features import BooleanFeature, OperationType, SketchFeature
from cad_core.modeling.placement import Placement, Places, Put, body_key, carry
from cad_core.modeling.references import FaceRef, _face_sample_points
from cad_core.modeling.tool_features import MoveFeature, RoundPick

#: A face was made by a step when it lies this close (mm) to the outside of what the step added or cut
_ON_IT_MM = 1e-3
#: What ``Put.of`` says of something no Move ever took along
NOTHING = ""


def key_of(ref: FaceRef) -> str:
    """Whose moves the face of ``ref`` goes along with."""
    return ref.put.of if ref.put is not None else ref.feature_id


def _made_on(feat: Any) -> str:
    """What ``feat`` was made on, so what it goes along with (a feature id or a ``body_key``; "": on nothing that moves)."""
    face = getattr(feat, "face_ref", None) or getattr(feat, "base", None) or getattr(feat, "face", None)
    if isinstance(face, FaceRef):
        return key_of(face)
    if isinstance(face, RoundPick):
        return face.made_by or (face.put.of if face.put is not None else NOTHING)
    sources = getattr(feat, "sources", None)
    return sources[0] if sources else getattr(feat, "sketch_id", NOTHING)


@dataclass(slots=True)
class MovedParts:
    """``places``: see ``placement.Places``. ``along``: the Move steps each of them went along with, also those that are switched
    off."""

    places: dict[str, Placement] = field(default_factory=dict)
    along: dict[str, tuple[str, ...]] = field(default_factory=dict)
    _made: dict[str, list[str]] = field(default_factory=dict)  # body -> the features it is made of so far

    def step_done(self, feat: Any, built: bool) -> None:
        """Note what ``feat`` belongs to. One that is switched off or failed is noted too: what was picked on it still moves along."""
        if isinstance(feat, MoveFeature):
            return
        if isinstance(feat, BooleanFeature):
            if built:
                self._made.setdefault(feat.target_body, []).extend(self._made.get(feat.tool_body, []))
                if not feat.keep_tool and feat.tool_body != feat.target_body:
                    self._made.pop(feat.tool_body, None)
                    self._forget(body_key(feat.tool_body))
            return
        on = _made_on(feat)
        if on in self.places:
            self.places[feat.id], self.along[feat.id] = self.places[on], self.along[on]
        name = getattr(feat, "body_name", None)
        if name is None:
            return
        if built and getattr(feat, "operation", None) == OperationType.NEW_BODY:  # it takes the place of the old one
            self._made[name] = []
            self._forget(body_key(name))
        self._made.setdefault(name, []).append(feat.id)

    def _forget(self, key: str) -> None:
        self.places.pop(key, None)
        self.along.pop(key, None)

    def goes_along(self, move: MoveFeature) -> list[str]:
        """Note that everything of its body goes along with ``move``; the keys of what does."""
        keys = [body_key(move.body_name), *dict.fromkeys(self._made.get(move.body_name, []))]
        for key in keys:
            self.places.setdefault(key, Placement())
            self.along[key] = (*self.along.get(key, ()), move.id)
        return keys


def lies_on(points: np.ndarray, shape: TopoDS_Shape) -> bool:
    """Are all ``points`` on the outside of ``shape``?"""
    from cad_core.modeling.operations import get_indexed_faces  # local: operations imports features

    left = [gp_Pnt(*p) for p in points.tolist()]
    if not left:
        return False
    for face in get_indexed_faces(shape):
        box = Bnd_Box()
        BRepBndLib.Add_s(face, box)
        box.Enlarge(_ON_IT_MM)
        rest = []
        for p in left:
            if not box.IsOut(p):
                far = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(p).Vertex(), face)
                if far.IsDone() and far.Value() <= _ON_IT_MM:
                    continue
            rest.append(p)
        left = rest
        if not left:
            return True
    return False


def put_at(
    shape: TopoDS_Shape, face_index: int, face_refs: Mapping[int, FaceRef], tools: Mapping[str, Sequence[TopoDS_Shape]],
    places: Places, along: Mapping[str, tuple[str, ...]], body_name: str,
) -> Put | None:
    """What to remember with something picked on face ``face_index`` of ``shape``: where the thing it belongs to has been moved to.
    None when there is no Move. ``tools``: what each step added or cut, in history order.

    A face no step is known to have made (a fillet, the inside of a shell) belongs to what most of its border touches."""
    if not along:
        return None
    body = body_key(body_name)
    whole = along.get(body, ())

    def put(key: str) -> Put:
        return Put(key, places.get(key, Placement()))

    ref = face_refs.get(face_index)
    if ref is not None and ref.is_linked:
        return put(ref.feature_id)
    if all(along.get(fid, ()) == whole for fid in tools):  # the usual case: everything went along
        return put(body)
    topo = _Topology(shape)

    def maker(fi: int) -> Put | None:
        known = face_refs.get(fi)
        if known is not None and known.is_linked:
            return put(known.feature_id)
        points = _face_sample_points(topo.faces[fi])
        return next((put(fid) for fid in reversed(tools) if any(lies_on(points, tool) for tool in tools[fid])), None)

    found = maker(face_index)
    if found is not None:
        return found
    seen, ring = {face_index}, [face_index]
    while ring:
        share: dict[tuple[str, ...], float] = {}
        first: dict[tuple[str, ...], Put] = {}
        further = []
        for fi in ring:
            for ei in topo.face_edges.get(fi, []):
                for other in topo.adjacent[ei]:
                    if other in seen and other not in further:
                        continue
                    if other not in seen:
                        seen.add(other)
                        further.append(other)
                    known = maker(other)
                    if known is not None:
                        moves = along.get(known.of, ())
                        first.setdefault(moves, known)
                        share[moves] = share.get(moves, 0.0) + GCPnts_AbscissaPoint.Length_s(BRepAdaptor_Curve(topo.edges[ei]))
        if share:
            return first[max(share, key=lambda moves: share[moves])]
        ring = further
    return put(body)


def beside(feature_id: str, along: Mapping[str, tuple[str, ...]], body_name: str) -> str:
    """Something else that went along with the same Move steps as ``feature_id``, for when that is deleted."""
    moves = along.get(feature_id, ())
    if not moves:
        return NOTHING
    body = body_key(body_name)
    return next((key for key in (body, *along) if key != feature_id and along.get(key) == moves), body)


def without_step(pick: Any, feature_id: str, places: Places, instead: str) -> Any:
    """``pick`` when the step whose moves it goes along with is deleted: it goes along with ``instead`` from now on."""
    if isinstance(pick, RoundPick) and pick.made_by == feature_id:
        pick = replace(pick, made_by=instead or None)
    if getattr(pick, "put", None) is None or pick.put.of != feature_id:
        return pick
    return replace(carry(pick, places), put=Put(instead, places.get(instead, Placement())))


def change_picks(feat: Any, change: Callable[[Any], Any]) -> None:
    """Replace every pick (face, edge, rod or hole) ``feat`` has by ``change`` of it."""
    kinds = (FaceRef, FacePick, EdgeRef, RoundPick)
    for f in fields(feat):
        value = getattr(feat, f.name)
        if isinstance(value, kinds):
            setattr(feat, f.name, change(value))
        elif isinstance(value, list) and any(isinstance(v, kinds) for v in value):
            setattr(feat, f.name, [change(v) for v in value])


def plane_now(feat: SketchFeature, places: Places) -> Any:
    """The plane ``feat`` had in the last rebuild, on the same place of the part now."""
    assert feat.face_ref is not None
    was = feat.plane_put or feat.face_ref.put
    return carry(FaceRef.fixed(feat.plane, was), places).fallback_plane


def note_plane(feat: SketchFeature, places: Places) -> None:
    """Remember with the plane of ``feat`` where its face has been moved to."""
    assert feat.face_ref is not None
    key = key_of(feat.face_ref)
    known = key in places or feat.plane_put is not None or feat.face_ref.put is not None
    feat.plane_put = Put(key, places.get(key, Placement())) if known else None
