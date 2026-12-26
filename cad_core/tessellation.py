"""B-Rep tessellation producing tagged DisplayMesh and welded PrintMesh."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.gp import gp_Pnt


@dataclass(slots=True)
class DisplayMesh:
    """Visualization mesh preserving analytical B-Rep face and edge IDs."""

    vertices: np.ndarray  # (N, 3) float64
    triangles: np.ndarray  # (M, 3) int32
    normals: np.ndarray  # (M, 3) float64 per-triangle normals
    face_ids: np.ndarray  # (M,) int32 mapping triangle -> B-Rep face_index
    edge_points: np.ndarray  # (K, 3) float64
    edge_lines: np.ndarray  # (L, 2) int32
    edge_ids: np.ndarray  # (L,) int32 mapping line segment -> B-Rep edge_index


@dataclass(slots=True)
class PrintMesh:
    """Welded, outward-oriented triangle mesh for validation and 3D print export."""

    vertices: np.ndarray  # (V, 3) float64 in millimeters
    triangles: np.ndarray  # (T, 3) int32


def _signed_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    if triangles.size == 0:
        return 0.0
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _weld_vertices(
    vertices: np.ndarray,
    triangles: np.ndarray,
    weld_tol: float = 1e-5,
) -> PrintMesh:
    """Merge coincident vertices across B-Rep seam edges for a watertight PrintMesh."""
    if vertices.size == 0 or triangles.size == 0:
        return PrintMesh(
            vertices=np.zeros((0, 3), dtype=np.float64),
            triangles=np.zeros((0, 3), dtype=np.int32),
        )

    inv_tol = 1.0 / weld_tol
    # The steps are moved by an odd amount: sizes in 1/64" lie exactly between two whole steps, and there the smallest
    # rounding error would put two equal points on different steps and leave the seam open.
    quantized = np.floor(vertices * inv_tol + 0.3183).astype(np.int64)

    key_to_new: dict[tuple[int, int, int], int] = {}
    old_to_new = np.empty(len(vertices), dtype=np.int32)
    unique_verts: list[np.ndarray] = []

    for old_idx in range(len(vertices)):
        key = (int(quantized[old_idx, 0]), int(quantized[old_idx, 1]), int(quantized[old_idx, 2]))
        new_idx = key_to_new.get(key)
        if new_idx is None:
            new_idx = len(unique_verts)
            key_to_new[key] = new_idx
            unique_verts.append(vertices[old_idx])
        old_to_new[old_idx] = new_idx

    welded_verts = np.asarray(unique_verts, dtype=np.float64)
    remapped = old_to_new[triangles]

    # Filter out degenerate triangles with duplicate vertex indices or zero area
    non_dup = (
        (remapped[:, 0] != remapped[:, 1])
        & (remapped[:, 1] != remapped[:, 2])
        & (remapped[:, 2] != remapped[:, 0])
    )
    remapped = remapped[non_dup]

    if remapped.size > 0:
        v0 = welded_verts[remapped[:, 0]]
        v1 = welded_verts[remapped[:, 1]]
        v2 = welded_verts[remapped[:, 2]]
        area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        remapped = remapped[area2 > 1e-10]

    # Ensure strictly positive outward volume
    if remapped.size > 0 and _signed_volume(welded_verts, remapped) < 0.0:
        remapped = remapped[:, [0, 2, 1]]

    return PrintMesh(vertices=welded_verts, triangles=remapped.astype(np.int32, copy=False))


def tessellate_shape(
    shape: TopoDS_Shape,
    *,
    linear_deflection: float = 0.05,
    angular_deflection_deg: float = 12.0,
    weld_tol: float = 1e-5,
) -> tuple[DisplayMesh, PrintMesh]:
    """Tessellate an OCCT TopoDS_Shape into a tagged DisplayMesh and welded PrintMesh."""
    if shape.IsNull():
        raise ValueError("Cannot tessellate null TopoDS_Shape")

    BRepMesh_IncrementalMesh(
        shape,
        float(linear_deflection),
        False,
        math.radians(float(angular_deflection_deg)),
        True,
    )

    fmap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)

    disp_verts: list[tuple[float, float, float]] = []
    disp_tris: list[tuple[int, int, int]] = []
    disp_normals: list[tuple[float, float, float]] = []
    disp_face_ids: list[int] = []

    for f_idx_1 in range(1, fmap.Extent() + 1):
        face = TopoDS.Face_s(fmap.FindKey(f_idx_1))
        face_id = f_idx_1 - 1
        loc = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, loc)
        if triangulation is None:
            continue

        trsf = loc.Transformation()
        is_reversed = face.Orientation() == TopAbs_REVERSED
        base_offset = len(disp_verts)
        nb_nodes = triangulation.NbNodes()

        for n_idx in range(1, nb_nodes + 1):
            pnt = triangulation.Node(n_idx).Transformed(trsf)
            disp_verts.append((float(pnt.X()), float(pnt.Y()), float(pnt.Z())))

        nb_tris = triangulation.NbTriangles()
        for t_idx in range(1, nb_tris + 1):
            n1, n2, n3 = triangulation.Triangle(t_idx).Get()
            if is_reversed:
                n2, n3 = n3, n2
            i0 = base_offset + (n1 - 1)
            i1 = base_offset + (n2 - 1)
            i2 = base_offset + (n3 - 1)

            p0 = disp_verts[i0]
            p1 = disp_verts[i1]
            p2 = disp_verts[i2]
            ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
            nx = uy * vz - uz * vy
            ny = uz * vx - ux * vz
            nz = ux * vy - uy * vx
            nmag = math.sqrt(nx * nx + ny * ny + nz * nz)
            if nmag <= 1e-12:
                continue
            disp_tris.append((i0, i1, i2))
            disp_normals.append((nx / nmag, ny / nmag, nz / nmag))
            disp_face_ids.append(face_id)

    # Discretize analytical B-Rep edges
    emap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, emap)

    edge_pts: list[tuple[float, float, float]] = []
    edge_lines: list[tuple[int, int]] = []
    edge_ids: list[int] = []

    for e_idx_1 in range(1, emap.Extent() + 1):
        edge = TopoDS.Edge_s(emap.FindKey(e_idx_1))
        edge_id = e_idx_1 - 1
        adaptor = BRepAdaptor_Curve(edge)
        u0 = adaptor.FirstParameter()
        u1 = adaptor.LastParameter()

        sampled: list[gp_Pnt] = []
        try:
            algo = GCPnts_QuasiUniformDeflection(adaptor, max(linear_deflection, 0.02))
            if algo.IsDone() and algo.NbPoints() >= 2:
                for k in range(1, algo.NbPoints() + 1):
                    sampled.append(algo.Value(k))
        except Exception:
            sampled = []

        if len(sampled) < 2:
            sampled = [adaptor.Value(u0), adaptor.Value(0.5 * (u0 + u1)), adaptor.Value(u1)]

        pt_start_idx = len(edge_pts)
        for p in sampled:
            edge_pts.append((float(p.X()), float(p.Y()), float(p.Z())))
        for k in range(len(sampled) - 1):
            edge_lines.append((pt_start_idx + k, pt_start_idx + k + 1))
            edge_ids.append(edge_id)

    v_arr = np.asarray(disp_verts, dtype=np.float64) if disp_verts else np.zeros((0, 3), dtype=np.float64)
    t_arr = np.asarray(disp_tris, dtype=np.int32) if disp_tris else np.zeros((0, 3), dtype=np.int32)
    n_arr = np.asarray(disp_normals, dtype=np.float64) if disp_normals else np.zeros((0, 3), dtype=np.float64)
    f_arr = np.asarray(disp_face_ids, dtype=np.int32) if disp_face_ids else np.zeros((0,), dtype=np.int32)

    ep_arr = np.asarray(edge_pts, dtype=np.float64) if edge_pts else np.zeros((0, 3), dtype=np.float64)
    el_arr = np.asarray(edge_lines, dtype=np.int32) if edge_lines else np.zeros((0, 2), dtype=np.int32)
    eid_arr = np.asarray(edge_ids, dtype=np.int32) if edge_ids else np.zeros((0,), dtype=np.int32)

    display_mesh = DisplayMesh(
        vertices=v_arr,
        triangles=t_arr,
        normals=n_arr,
        face_ids=f_arr,
        edge_points=ep_arr,
        edge_lines=el_arr,
        edge_ids=eid_arr,
    )
    print_mesh = _weld_vertices(v_arr, t_arr, weld_tol=weld_tol)
    return display_mesh, print_mesh
