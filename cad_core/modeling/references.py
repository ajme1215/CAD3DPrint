"""Persistent face references (Phase 3B): a face named by the feature that made it, not by its index.

A ``FaceRef`` survives rebuilds: the face's plane is recomputed from the producing feature's current parameters
(e.g. the end cap of an extrude moves when its distance changes), so a sketch on that face, or an extrude
"up to" it, follows the model. ``fallback_plane`` is the plane as it was when the reference was made; it is used
when the reference cannot be resolved (producing feature deleted / suppressed / failed) and, for a sketch, keeps
the sketch's own in-plane X direction and origin (projected onto the resolved plane).

``role == "fixed"`` (``feature_id == ""``) is an unlinked reference: always ``fallback_plane`` (faces made by a
fillet, chamfer or boolean only, or any face whose producer cannot be identified).

Provenance (``identify_faces``): after a rebuild every planar face of the result is matched against analytic
descriptors (``FaceDescriptor``) of the extrudes / revolves that built: same plane (either orientation) and every
sample point of the face inside the feature's profile footprint; the most recent feature wins.
``FaceMatcher.resolve`` moves a reference's fallback plane rigidly to where the producer's face is now.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_IN, TopAbs_ON
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape
from OCP.gp import gp_Pnt, gp_Pnt2d

from cad_core.modeling.placement import Placement, Put
from cad_core.modeling.planes import SketchPlane

#: Extrude end cap (far side), extrude start cap (on the sketch plane side), extrude side face made from a sketch
#: line (``entity_id`` = that line), the start / end faces of a partial revolve, and an unlinked plane copy.
#: ``"plane"``: not a face but the plane of an offset plane feature.
FACE_ROLES: tuple[str, ...] = ("end_cap", "start_cap", "side", "revolve_start", "revolve_end", "plane", "fixed")


@dataclass(frozen=True, slots=True)
class FaceRef:
    feature_id: str
    role: str
    fallback_plane: SketchPlane
    entity_id: str | None = None
    #: Where the face had been moved to when it was picked (None: it was not)
    put: Put | None = None

    def __post_init__(self) -> None:
        if self.role not in FACE_ROLES:
            raise ValueError(f"Unknown face role {self.role!r} (expected one of {FACE_ROLES})")

    @classmethod
    def fixed(cls, plane: SketchPlane, put: Put | None = None) -> FaceRef:
        """An unlinked reference: always this plane (with ``put``: this place on that body)."""
        return cls(feature_id="", role="fixed", fallback_plane=plane, put=put)

    def moved(self, move: Placement) -> FaceRef:
        """An unlinked reference after its body was moved."""
        return replace(self, fallback_plane=move.plane(self.fallback_plane))

    @property
    def is_linked(self) -> bool:
        return self.role != "fixed"

    def to_dict(self) -> dict[str, Any]:
        data = {
            "feature_id": self.feature_id,
            "role": self.role,
            "entity_id": self.entity_id,
            "fallback_plane": self.fallback_plane.to_dict(),
        }
        return data if self.put is None else {**data, "put": self.put.to_dict()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FaceRef:
        ent = data.get("entity_id")
        return cls(
            feature_id=str(data.get("feature_id", "")),
            role=str(data.get("role", "fixed")),
            fallback_plane=SketchPlane.from_dict(data["fallback_plane"]),
            entity_id=str(ent) if ent is not None else None,
            put=Put.from_dict(data.get("put")),
        )


# ----------------------------------------------------------------------------------------------------------------------
# Face provenance: analytic descriptors of the faces an extrude / revolve makes, and matching of a built shape's planar
# faces against them. Everything is computed from the feature's current parameters (no topological naming).
# ----------------------------------------------------------------------------------------------------------------------

#: A face lies on a descriptor plane when every sample point is within this distance (mm) of it.
PLANE_TOL_MM = 1e-3
#: Normals count as parallel (either orientation) when ``|n1 . n2| >= 1 - NORMAL_TOL``.
NORMAL_TOL = 1e-6
#: A projected sample point is inside a profile footprint / on a side line within this distance (mm).
FOOTPRINT_TOL_MM = 1e-3


@dataclass(frozen=True, slots=True)
class FaceDescriptor:
    """The current analytic plane of a face role of a feature (e.g. the end cap of ``Extrude 1`` at Z=8).

    ``plane.normal`` points out of the feature's tool solid (for a cut, the built face faces the other way);
    ``plane.x_dir`` is an in-plane direction (the sketch's X for caps, the line direction for side faces) used when
    a sketch's own X direction cannot be projected.
    """

    feature_id: str
    role: str
    plane: SketchPlane
    entity_id: str | None = None


def _v(t: tuple[float, float, float] | Sequence[float]) -> np.ndarray:
    return np.asarray(t, dtype=np.float64)


def _t3(a: np.ndarray) -> tuple[float, float, float]:
    return (float(a[0]), float(a[1]), float(a[2]))


def _rotate(p: np.ndarray, origin: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate world point(s) ``p`` (N, 3) about the axis through ``origin`` along unit ``axis`` (right-hand rule)."""
    rel = np.atleast_2d(p) - origin[None, :]
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    cross = np.cross(axis[None, :], rel)
    dot = rel @ axis
    out = rel * c + cross * s + np.outer(dot, axis) * (1.0 - c)
    return out + origin[None, :]


def _rotate_dir(d: tuple[float, float, float] | np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    return _rotate(_v(d)[None, :], np.zeros(3), axis, angle_rad)[0]


def _signed_angle(a: np.ndarray, b: np.ndarray, axis: np.ndarray) -> float | None:
    """Angle (rad) turning ``a`` to ``b`` about unit ``axis`` (both projected perpendicular to it); None if degenerate."""
    a = a - float(a @ axis) * axis
    b = b - float(b @ axis) * axis
    if float(np.linalg.norm(a)) < 1e-9 or float(np.linalg.norm(b)) < 1e-9:
        return None
    return math.atan2(float(axis @ np.cross(a, b)), float(a @ b))


def _plane_from(o: np.ndarray, n: np.ndarray, x: np.ndarray, name: str) -> SketchPlane:
    return SketchPlane(_t3(o), _t3(n), _t3(x), name)


def _profile_center(profile: Sequence[TopoDS_Face]) -> np.ndarray | None:
    """Area centroid of the profile faces (on the sketch plane), or None for an empty profile."""
    # SurfaceProperties_s overwrites the GProp_GProps it is given, so each face gets its own and they are added up
    # (else a profile of several separate loops would give only the last loop's centroid).
    props = GProp_GProps()
    for face in profile:
        face_props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, face_props)
        props.Add(face_props)
    if props.Mass() <= 1e-12:
        return None
    c = props.CentreOfMass()
    return np.array([c.X(), c.Y(), c.Z()])


@dataclass(slots=True)
class FaceMatcher:
    """A ``FaceDescriptor`` plus what is needed to test whether a built face came from it, and to move a sketch that
    was picked on that face to where the face is now (``resolve``).

    ``kind``: ``"cap"`` (extrude start / end cap: sample points projected along the extrude direction onto the sketch
    plane must lie in the profile), ``"side"`` (projected points must lie on the sketch line segment, and between the
    caps along the extrude direction when that span is known), ``"slope"`` (a side of a To a Point extrude: points seen
    from the tip ``tip_mm`` must lie on the sketch line segment) or ``"revolve"`` (points rotated back by ``angle_rad``
    about the axis must lie in the profile). ``face_sign`` is -1 for a cut (its faces look into the tool solid).
    """

    descriptor: FaceDescriptor
    kind: str
    sketch_plane: SketchPlane
    profile: list[TopoDS_Face]
    draft_tan: float = 0.0
    segment_2d: tuple[tuple[float, float], tuple[float, float]] | None = None
    axial_range: tuple[float, float] | None = None
    axis_origin: tuple[float, float, float] | None = None
    axis_dir: tuple[float, float, float] | None = None
    angle_rad: float = 0.0
    face_sign: float = 1.0
    profile_center: tuple[float, float, float] | None = None
    tip_mm: tuple[float, float, float] | None = None
    #: Where the Move steps since it was made have put it; None: there were none
    place: Placement | None = None
    _boxes: list[Bnd_Box] | None = None

    def moved(self, move: Placement, place: Placement) -> FaceMatcher:
        """The same face after its body was moved, to ``place`` in all."""
        if move.stays:
            return replace(self, place=place)

        def point(p: tuple[float, float, float] | None) -> tuple[float, float, float] | None:
            return None if p is None else move.point(p)

        return replace(
            self, descriptor=replace(self.descriptor, plane=move.plane(self.descriptor.plane)), sketch_plane=move.plane(self.sketch_plane),
            profile=[TopoDS.Face_s(move.shape(face)) for face in self.profile], axis_origin=point(self.axis_origin),
            axis_dir=None if self.axis_dir is None else move.direction(self.axis_dir), profile_center=point(self.profile_center),
            tip_mm=point(self.tip_mm), place=place, _boxes=None,
        )

    # -- footprint ------------------------------------------------------------------------------------------------

    def _in_profile(self, q: np.ndarray, tol: float = FOOTPRINT_TOL_MM) -> bool:
        """Is world point ``q`` (on the sketch plane) inside the profile, within ``tol`` mm?"""
        if self._boxes is None:
            self._boxes = []
            for face in self.profile:
                box = Bnd_Box()
                BRepBndLib.Add_s(face, box)
                box.Enlarge(FOOTPRINT_TOL_MM)
                self._boxes.append(box)
        pnt = gp_Pnt(float(q[0]), float(q[1]), float(q[2]))
        for face, box in zip(self.profile, self._boxes):
            if box.IsOut(pnt):
                continue
            if BRepClass_FaceClassifier(face, pnt, FOOTPRINT_TOL_MM).State() in (TopAbs_IN, TopAbs_ON):
                return True
        if tol <= FOOTPRINT_TOL_MM:
            return False
        vertex = BRepBuilderAPI_MakeVertex(pnt).Vertex()
        for face in self.profile:  # drafted cap: the face may be larger than the profile
            dist = BRepExtrema_DistShapeShape(vertex, face)
            if dist.IsDone() and float(dist.Value()) <= tol:
                return True
        return False

    def matches(self, normal: tuple[float, float, float], points: np.ndarray) -> bool:
        """True when a planar face with unit ``normal`` and sample ``points`` (N, 3) lies on this descriptor."""
        if self.kind == "plane":
            return False  # a reference plane makes no faces
        dp = self.descriptor.plane
        n = _v(dp.normal)
        if abs(float(np.dot(n, _v(normal)))) < 1.0 - NORMAL_TOL:
            return False
        if np.max(np.abs((points - _v(dp.origin_mm)[None, :]) @ n)) > PLANE_TOL_MM:
            return False
        sp = self.sketch_plane
        sn = _v(sp.normal)
        so = _v(sp.origin_mm)
        if self.kind == "revolve":
            assert self.axis_origin is not None and self.axis_dir is not None
            back = _rotate(points, _v(self.axis_origin), _v(self.axis_dir), -self.angle_rad)
            return all(self._in_profile(q) for q in back)
        axial = (points - so[None, :]) @ sn
        if self.kind == "slope":
            assert self.segment_2d is not None and self.tip_mm is not None
            tip = _v(self.tip_mm)
            height = float((tip - so) @ sn)
            share = 1.0 - axial / height  # 1 on the sketch plane, 0 at the tip
            if np.any(share < 1e-9) or np.any(share > 1.0 + PLANE_TOL_MM / abs(height)):
                return False
            uv = sp.to_local(tip[None, :] + (points - tip[None, :]) / share[:, None])
            return bool(np.max(self._off_segment(uv) * share) <= FOOTPRINT_TOL_MM)
        if self.kind == "side":
            assert self.segment_2d is not None
            if self.axial_range is not None:
                lo, hi = self.axial_range
                if np.any(axial < lo - PLANE_TOL_MM) or np.any(axial > hi + PLANE_TOL_MM):
                    return False
            return bool(np.max(self._off_segment(sp.to_local(points))) <= FOOTPRINT_TOL_MM)
        # cap: project along the extrude direction onto the sketch plane
        projected = points - np.outer(axial, sn)
        return all(
            self._in_profile(q, FOOTPRINT_TOL_MM + abs(float(s)) * self.draft_tan) for q, s in zip(projected, axial)
        )

    def _off_segment(self, uv: np.ndarray) -> np.ndarray:
        """How far each point (sketch coordinates) is from the sketch line of a side."""
        assert self.segment_2d is not None
        a, b = (np.array(p, dtype=np.float64) for p in self.segment_2d)
        seg = b - a
        seg_len2 = float(seg @ seg)
        if seg_len2 <= 1e-18:
            return np.full(len(uv), np.inf)
        t = np.clip(((uv - a[None, :]) @ seg) / seg_len2, 0.0, 1.0)
        return np.linalg.norm(uv - (a[None, :] + t[:, None] * seg[None, :]), axis=1)

    # -- following the face ---------------------------------------------------------------------------------------

    def since(self, ref: FaceRef) -> Placement:
        """How the face was moved since ``ref`` was picked on it."""
        was = ref.put.place if ref.put is not None else Placement()
        now = self.place if self.place is not None else Placement()
        return Placement() if was == now else was.inverse().then(now)

    def follow(self, ref: FaceRef) -> SketchPlane:
        """The plane of ``ref`` where its face is now."""
        return self.resolve(self.since(ref).plane(ref.fallback_plane))

    def resolve(self, fallback: SketchPlane) -> SketchPlane:
        """``fallback`` (the plane of the face when it was picked) moved rigidly to where the face is now.

        The face's current normal is the descriptor's outward normal (reversed for a cut). The fallback plane is first
        turned like the face turned: a revolve end face about the revolve axis, a side face about the sketch normal
        through the line's start point (a slope also about its base line), a cap that now faces the other way (e.g. the producer went Normal -> Reverse)
        by a half turn about the sketch X direction through the profile centroid (so content near the profile's middle
        stays there; the content is seen from the other side). It is then moved onto the current plane
        (``resolve_plane``: origin and X projected).
        """
        d = self.descriptor
        if self.kind == "plane":
            return d.plane  # what lies on a reference plane keeps its place on it
        want = self.face_sign * _v(d.plane.normal)
        o, n, x = _v(fallback.origin_mm), _v(fallback.normal), _v(fallback.x_dir)

        def turn(center: np.ndarray, axis: np.ndarray, ang: float) -> None:
            nonlocal o, n, x
            o = _rotate(o[None, :], center, axis, ang)[0]
            n = _rotate_dir(n, axis, ang)
            x = _rotate_dir(x, axis, ang)

        if self.kind == "revolve" and self.axis_origin is not None and self.axis_dir is not None:
            k = _v(self.axis_dir)
            ang = _signed_angle(n, want, k)
            if ang is not None:
                turn(_v(self.axis_origin), k, ang)
        elif self.kind == "side" and self.segment_2d is not None:
            sn = _v(self.sketch_plane.normal)
            ang = _signed_angle(n, want, sn)
            if ang is not None:
                start = _v(self.sketch_plane.to_3d_tuple(*self.segment_2d[0]))
                turn(start, sn, ang)
        elif self.kind == "slope" and self.segment_2d is not None:
            # First the way the base line looks, then the slope about the line where the old plane met the sketch
            # plane, then that line onto the base line: places keep their distance from the base edge up the slope
            sn, so = _v(self.sketch_plane.normal), _v(self.sketch_plane.origin_mm)
            start = _v(self.sketch_plane.to_3d_tuple(*self.segment_2d[0]))
            ang = _signed_angle(n, want, sn)
            if ang is not None:
                turn(start, sn, ang)
            level = np.cross(sn, want)
            level /= max(float(np.linalg.norm(level)), 1e-12)
            up = np.cross(n, level)
            rise = float(up @ sn)
            ang = _signed_angle(n, want, level)
            if abs(rise) > 1e-9 and ang is not None:
                foot = o - up * (float((o - so) @ sn) / rise)
                turn(foot, level, ang)
                out = np.cross(level, sn)
                o = o + float((start - foot) @ out) * out
        elif self.kind == "cap" and float(n @ want) < 0.0:
            c = _v(self.profile_center) if self.profile_center is not None else _v(self.sketch_plane.origin_mm)
            c = c - float((c - o) @ n) * n  # onto the fallback plane
            turn(c, _v(self.sketch_plane.x_dir), math.pi)
        if float(n @ want) < 0.0:  # any remaining flip: half turn about the plane's own X axis
            turn(o, x / max(float(np.linalg.norm(x)), 1e-12), math.pi)
        moved = _plane_from(o, n, x, fallback.name)
        target = SketchPlane(d.plane.origin_mm, _t3(want), d.plane.x_dir, d.plane.name)
        return resolve_plane(moved, target)


def plane_matcher(feature_id: str, plane: SketchPlane) -> FaceMatcher:
    """What lets a sketch (or a mirror, ...) follow the offset plane feature ``feature_id``."""
    return FaceMatcher(FaceDescriptor(feature_id, "plane", plane), "plane", plane, [])


def _offset_plane(plane: SketchPlane, offset_mm: float, outward_sign: float) -> SketchPlane:
    """``plane`` moved ``offset_mm`` along its normal, normal flipped when ``outward_sign`` < 0."""
    moved = plane.offset(offset_mm)
    if outward_sign < 0:
        n = moved.normal
        return SketchPlane(moved.origin_mm, (-n[0], -n[1], -n[2]), moved.x_dir, moved.name)
    return moved


def _profile_contains(profile: Sequence[TopoDS_Face], q: np.ndarray) -> bool:
    pnt = gp_Pnt(float(q[0]), float(q[1]), float(q[2]))
    return any(BRepClass_FaceClassifier(face, pnt, 1e-7).State() == TopAbs_IN for face in profile)


def extrude_face_matchers(
    feature_id: str,
    sketch: Any,
    plane: SketchPlane,
    profile: list[TopoDS_Face],
    *,
    distance_mm: float,
    direction: Any,
    extent: Any,
    draft_deg: float = 0.0,
    up_to_plane: SketchPlane | None = None,
    cut: bool = False,
) -> list[FaceMatcher]:
    """Descriptors of the planar faces an extrude makes, from its current parameters.

    - Caps: ``BLIND`` NORMAL = start on the sketch plane, end at +distance; REVERSE = end at -distance; SYMMETRIC =
      start at -distance/2, end at +distance/2. ``UP_TO_FACE``: start on the sketch plane, end = ``up_to_plane``
      (on whichever side of the sketch it lies). ``THROUGH_ALL`` NORMAL / REVERSE: only the start cap on the sketch
      plane (the far end depends on the body's extent); SYMMETRIC: no caps (both ends are past the body).
      ``TO_POINT``: only the start cap; its sides are planes through a sketch line and the tip.
    - Sides: one per non-construction sketch line that bounds the profile (one side of it inside, the other outside;
      stray / internal lines are skipped), normal pointing out of the profile. They are limited to the span between
      the caps when it is known (BLIND, UP_TO_FACE with a parallel target). With a non-zero draft the side walls are
      tilted; they are not described (such faces get no reference).
    - ``cut``: the feature removes material (its faces look into the tool solid, see ``FaceMatcher.resolve``).
    """
    from cad_core.modeling.features import ExtrudeDirection, ExtrudeExtent  # local: features imports this module

    direction = ExtrudeDirection(direction)
    extent = ExtrudeExtent(extent)
    draft_tan = abs(math.tan(math.radians(draft_deg)))
    sign = -1.0 if cut else 1.0
    center = _profile_center(profile)
    center_t = _t3(center) if center is not None else None
    out: list[FaceMatcher] = []

    def cap(role: str, cap_plane: SketchPlane) -> None:
        out.append(
            FaceMatcher(
                FaceDescriptor(feature_id, role, cap_plane),
                "cap",
                plane,
                profile,
                draft_tan=draft_tan,
                face_sign=sign,
                profile_center=center_t,
            )
        )

    axial_range: tuple[float, float] | None = None
    tip: np.ndarray | None = None
    if extent == ExtrudeExtent.BLIND:
        d = float(distance_mm)
        if direction == ExtrudeDirection.NORMAL:
            cap("start_cap", _offset_plane(plane, 0.0, -1.0))
            cap("end_cap", _offset_plane(plane, d, 1.0))
            axial_range = (0.0, d)
        elif direction == ExtrudeDirection.REVERSE:
            cap("start_cap", _offset_plane(plane, 0.0, 1.0))
            cap("end_cap", _offset_plane(plane, -d, -1.0))
            axial_range = (-d, 0.0)
        else:
            cap("start_cap", _offset_plane(plane, -0.5 * d, -1.0))
            cap("end_cap", _offset_plane(plane, 0.5 * d, 1.0))
            axial_range = (-0.5 * d, 0.5 * d)
    elif extent == ExtrudeExtent.THROUGH_ALL:
        if direction == ExtrudeDirection.NORMAL:
            cap("start_cap", _offset_plane(plane, 0.0, -1.0))
        elif direction == ExtrudeDirection.REVERSE:
            cap("start_cap", _offset_plane(plane, 0.0, 1.0))
    elif extent == ExtrudeExtent.UP_TO_FACE and up_to_plane is not None:
        # The side of the sketch the target plane lies on (seen from the profile centroid) sets the direction.
        nt, ns = _v(up_to_plane.normal), _v(plane.normal)
        p0 = center if center is not None else _v(plane.origin_mm)
        denom = float(np.dot(nt, ns))
        reach = float(np.dot(nt, _v(up_to_plane.origin_mm) - p0))
        t = reach / denom if abs(denom) > 1e-12 else 1.0
        side = 1.0 if t >= 0.0 else -1.0
        cap("start_cap", _offset_plane(plane, 0.0, -side))
        n = up_to_plane.normal
        if float(np.dot(_v(n), ns)) * side < 0:
            n = (-n[0], -n[1], -n[2])
        cap("end_cap", SketchPlane(up_to_plane.origin_mm, n, up_to_plane.x_dir, up_to_plane.name))
        if abs(denom) >= 1.0 - NORMAL_TOL:  # parallel target: the sides end on it
            s = float(np.dot(ns, _v(up_to_plane.origin_mm) - _v(plane.origin_mm)))
            axial_range = (min(0.0, s), max(0.0, s))

    elif extent == ExtrudeExtent.TO_POINT:
        down = direction == ExtrudeDirection.REVERSE
        cap("start_cap", _offset_plane(plane, 0.0, 1.0 if down else -1.0))
        if len(profile) == 1 and center is not None:
            tip = center + (-1.0 if down else 1.0) * float(distance_mm) * _v(plane.normal)
        else:
            return out  # several outlines have a tip each: their sides are not described

    if abs(draft_deg) > 1e-9 and tip is None:
        return out

    from cad_core.sketch.entities import SketchLine  # local: keep this module light to import

    sn = _v(plane.normal)
    for ent_id, ent in sketch.entities.items():
        if not isinstance(ent, SketchLine) or ent.construction:
            continue
        p0 = sketch.points.get(ent.start_id)
        p1 = sketch.points.get(ent.end_id)
        if p0 is None or p1 is None:
            continue
        a = _v(plane.to_3d_tuple(p0.x, p0.y))
        b = _v(plane.to_3d_tuple(p1.x, p1.y))
        along = b - a
        length = float(np.linalg.norm(along))
        if length < 1e-9:
            continue
        along /= length
        perp = np.cross(along, sn)
        mid = 0.5 * (a + b)
        eps = min(1e-2, 0.05 * length)
        inside_plus = _profile_contains(profile, mid + eps * perp)
        inside_minus = _profile_contains(profile, mid - eps * perp)
        if inside_plus == inside_minus:
            continue  # not on the profile boundary (stray or internal line)
        outward = -perp if inside_plus else perp
        if tip is not None:  # tilted, so that the plane goes through the tip
            rise = np.cross(along, tip - a)
            rise /= float(np.linalg.norm(rise))
            outward = rise if float(rise @ outward) > 0.0 else -rise
        out.append(
            FaceMatcher(
                FaceDescriptor(feature_id, "side", _plane_from(a, outward, along, f"{ent_id} side"), entity_id=ent_id),
                "side" if tip is None else "slope",
                plane,
                profile,
                segment_2d=((p0.x, p0.y), (p1.x, p1.y)),
                axial_range=axial_range,
                face_sign=sign,
                profile_center=center_t,
                tip_mm=_t3(tip) if tip is not None else None,
            )
        )
    return out


def revolve_face_matchers(
    feature_id: str,
    plane: SketchPlane,
    profile: list[TopoDS_Face],
    axis_origin_2d: tuple[float, float],
    axis_dir_2d: tuple[float, float],
    angle_deg: float,
    direction: Any,
    *,
    cut: bool = False,
) -> list[FaceMatcher]:
    """Start / end planes of a partial revolve: the sketch plane rotated about the axis by the start / end angle.

    NORMAL: 0 -> +angle (right-hand rule about the axis direction); REVERSE: 0 -> -angle (= about the reversed axis);
    SYMMETRIC: -angle/2 -> +angle/2. A full turn (|angle| >= 360) has no start / end faces. Normals point out of the
    swept solid (which side depends on the side of the axis the profile lies on).
    """
    from cad_core.modeling.features import ExtrudeDirection  # local: features imports this module

    direction = ExtrudeDirection(direction)
    if abs(angle_deg) >= 360.0 - 1e-9 or abs(angle_deg) <= 1e-9:
        return []
    a = math.radians(angle_deg)
    if direction == ExtrudeDirection.NORMAL:
        start, end = 0.0, a
    elif direction == ExtrudeDirection.REVERSE:
        start, end = 0.0, -a
    else:
        start, end = -0.5 * a, 0.5 * a
    origin = _v(plane.to_3d_tuple(axis_origin_2d[0], axis_origin_2d[1]))
    axis = _v(plane.to_3d_tuple(axis_dir_2d[0], axis_dir_2d[1])) - _v(plane.origin_mm)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return []
    axis /= norm
    sn = _v(plane.normal)
    center = _profile_center(profile)
    # The sketch-plane direction the profile moves in when turned positively about the axis.
    sigma = 1.0
    if center is not None and float(np.dot(np.cross(axis, center - origin), sn)) < 0.0:
        sigma = -1.0
    sweep = 1.0 if end >= start else -1.0
    out: list[FaceMatcher] = []
    for role, ang, out_sign in (("revolve_start", start, -1.0), ("revolve_end", end, 1.0)):
        o = _rotate(_v(plane.origin_mm)[None, :], origin, axis, ang)[0]
        n = _rotate_dir(out_sign * sigma * sweep * sn, axis, ang)
        x = _rotate_dir(plane.x_dir, axis, ang)
        out.append(
            FaceMatcher(
                FaceDescriptor(feature_id, role, _plane_from(o, n, x, f"{role} plane")),
                "revolve",
                plane,
                profile,
                axis_origin=_t3(origin),
                axis_dir=_t3(axis),
                angle_rad=ang,
                face_sign=-1.0 if cut else 1.0,
                profile_center=_t3(center) if center is not None else None,
            )
        )
    return out


def _face_sample_points(face: TopoDS_Face, max_points: int = 9) -> np.ndarray:
    """Up to ``max_points`` well-spread points strictly inside ``face`` (UV grid + face classifier)."""
    umin, umax, vmin, vmax = BRepTools.UVBounds_s(face)
    surf = BRepAdaptor_Surface(face, True)
    pts: list[tuple[float, float, float]] = []
    for n in (5, 17):
        for i in range(n):
            for j in range(n):
                u = umin + (i + 0.5) / n * (umax - umin)
                v = vmin + (j + 0.5) / n * (vmax - vmin)
                if BRepClass_FaceClassifier(face, gp_Pnt2d(u, v), 1e-7).State() == TopAbs_IN:
                    p = surf.Value(u, v)
                    pts.append((p.X(), p.Y(), p.Z()))
        if pts:
            break
    if len(pts) > max_points:
        step = len(pts) / max_points
        pts = [pts[int(k * step)] for k in range(max_points)]
    return np.asarray(pts, dtype=np.float64).reshape(-1, 3)


def identify_faces(shape: TopoDS_Shape, matchers: Sequence[FaceMatcher]) -> dict[int, FaceRef]:
    """Linked ``FaceRef`` per planar face index of ``shape`` (``get_indexed_faces`` order) whose producer is found.

    A face matches a descriptor when its plane coincides with the descriptor's (normals parallel in either
    orientation, so cut floors count; every sample point within ``PLANE_TOL_MM``) and every sample point lies in the
    feature's profile footprint (see ``FaceMatcher``). ``matchers`` are in history order; when several match, the
    most recent feature wins. ``fallback_plane`` is the face's plane as ``SketchPlane.from_planar_face`` gives it.
    """
    from cad_core.modeling.operations import get_indexed_faces  # local: operations imports features

    refs: dict[int, FaceRef] = {}
    if not matchers:
        return refs
    for idx, face in enumerate(get_indexed_faces(shape)):
        if BRepAdaptor_Surface(face, True).GetType() != GeomAbs_Plane:
            continue
        face_plane = SketchPlane.from_planar_face(face, name=f"Face {idx}")
        fn = _v(face_plane.normal)
        candidates = [m for m in matchers if abs(float(fn @ _v(m.descriptor.plane.normal))) >= 1.0 - NORMAL_TOL]
        if not candidates:
            continue
        points = _face_sample_points(face)
        if len(points) == 0:
            continue
        for m in reversed(candidates):
            if m.matches(face_plane.normal, points):
                d = m.descriptor
                put = Put(d.feature_id, m.place) if m.place is not None else None
                refs[idx] = FaceRef(d.feature_id, d.role, face_plane, d.entity_id, put)
                break
    return refs


def resolve_plane(fallback: SketchPlane, descriptor_plane: SketchPlane) -> SketchPlane:
    """``fallback`` moved onto ``descriptor_plane``: the descriptor's normal (oriented like the fallback's), the
    fallback origin projected onto the new plane, the fallback X direction projected (or the descriptor's in-plane
    direction when that projection degenerates). Keeps the fallback's name. (Pure projection: see
    ``FaceMatcher.resolve`` for the rigid turn applied first when the face turned.)
    """
    n = _v(descriptor_plane.normal)
    if float(np.dot(n, _v(fallback.normal))) < 0.0:
        n = -n
    fo = _v(fallback.origin_mm)
    origin = fo - float(np.dot(fo - _v(descriptor_plane.origin_mm), n)) * n
    fx = _v(fallback.x_dir)
    x = fx - float(np.dot(fx, n)) * n
    if float(np.linalg.norm(x)) < 1e-6:
        dx = _v(descriptor_plane.x_dir)
        x = dx - float(np.dot(dx, n)) * n
    return _plane_from(origin, n, x, fallback.name)


def find_matcher(matchers: Sequence[FaceMatcher], role: str, entity_id: str | None = None) -> FaceMatcher | None:
    """The matcher of ``role`` (and ``entity_id`` for side faces) among one feature's matchers."""
    for m in matchers:
        d = m.descriptor
        if d.role == role and (role != "side" or d.entity_id == entity_id):
            return m
    return None


def find_descriptor(
    matchers: Sequence[FaceMatcher], role: str, entity_id: str | None = None
) -> FaceDescriptor | None:
    """The descriptor of ``role`` (and ``entity_id`` for side faces) among one feature's matchers."""
    m = find_matcher(matchers, role, entity_id)
    return m.descriptor if m is not None else None
