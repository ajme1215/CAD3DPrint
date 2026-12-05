"""Deterministic watertight, manifold, and winding mesh validation for 3D printing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from cad_core.tessellation import PrintMesh


@dataclass(frozen=True, slots=True)
class MeshValidationReport:
    """Comprehensive printability report for a tessellated triangle mesh."""

    vertex_count: int
    triangle_count: int
    degenerate_triangle_count: int
    boundary_edge_count: int
    non_manifold_edge_count: int
    non_manifold_vertex_count: int
    inconsistent_winding_edges: int
    signed_volume_mm3: float
    surface_area_mm2: float
    bounding_box_min_mm: tuple[float, float, float]
    bounding_box_max_mm: tuple[float, float, float]
    shell_count: int
    issues: list[str]

    @property
    def is_watertight(self) -> bool:
        return self.triangle_count > 0 and self.boundary_edge_count == 0

    @property
    def is_manifold(self) -> bool:
        return (
            self.triangle_count > 0
            and self.non_manifold_edge_count == 0
            and self.non_manifold_vertex_count == 0
            and self.inconsistent_winding_edges == 0
        )

    @property
    def is_print_ready(self) -> bool:
        return (
            self.is_watertight
            and self.is_manifold
            and self.degenerate_triangle_count == 0
            and self.signed_volume_mm3 > 0.0
        )

    @property
    def dimensions_mm(self) -> tuple[float, float, float]:
        return (
            self.bounding_box_max_mm[0] - self.bounding_box_min_mm[0],
            self.bounding_box_max_mm[1] - self.bounding_box_min_mm[1],
            self.bounding_box_max_mm[2] - self.bounding_box_min_mm[2],
        )


def validate_mesh(mesh: PrintMesh) -> MeshValidationReport:
    """Validate a PrintMesh for watertightness, 2-manifoldness, winding, and positive volume."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    v_count = int(verts.shape[0])
    t_count = int(tris.shape[0])

    if v_count == 0 or t_count == 0:
        return MeshValidationReport(
            vertex_count=v_count,
            triangle_count=t_count,
            degenerate_triangle_count=0,
            boundary_edge_count=0,
            non_manifold_edge_count=0,
            non_manifold_vertex_count=0,
            inconsistent_winding_edges=0,
            signed_volume_mm3=0.0,
            surface_area_mm2=0.0,
            bounding_box_min_mm=(0.0, 0.0, 0.0),
            bounding_box_max_mm=(0.0, 0.0, 0.0),
            shell_count=0,
            issues=["Mesh is empty"],
        )

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    double_area = np.linalg.norm(cross, axis=1)
    dup_mask = (tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 2] == tris[:, 0])
    degen_count = int(np.sum(dup_mask | (double_area <= 1e-10)))

    surface_area = float(0.5 * np.sum(double_area))
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)

    bmin = tuple(float(x) for x in np.min(verts, axis=0))
    bmax = tuple(float(x) for x in np.max(verts, axis=0))

    # Build directed half-edges: shape (3*T, 2)
    e01 = tris[:, [0, 1]]
    e12 = tris[:, [1, 2]]
    e20 = tris[:, [2, 0]]
    directed = np.vstack([e01, e12, e20])
    tri_indices = np.tile(np.arange(t_count, dtype=np.int64), 3)

    undir_min = np.minimum(directed[:, 0], directed[:, 1])
    undir_max = np.maximum(directed[:, 0], directed[:, 1])
    undir_keys = undir_min * (v_count + 1) + undir_max

    order = np.argsort(undir_keys, kind="mergesort")
    sorted_keys = undir_keys[order]
    sorted_dir = directed[order]
    sorted_tris = tri_indices[order]

    _, start_idx, counts = np.unique(sorted_keys, return_index=True, return_counts=True)

    boundary_count = int(np.sum(counts == 1))
    non_manifold_edge_count = int(np.sum(counts > 2))

    # For edges with exactly 2 incident triangles, verify opposite half-edge directions
    inconsistent_winding = 0
    two_mask = counts == 2
    if np.any(two_mask):
        idx2 = start_idx[two_mask]
        d_first = sorted_dir[idx2]
        d_second = sorted_dir[idx2 + 1]
        same_dir = (d_first[:, 0] == d_second[:, 0]) & (d_first[:, 1] == d_second[:, 1])
        inconsistent_winding = int(np.sum(same_dir))

    # Build triangle adjacency and vertex->triangles for shell count & pinch-vertex check
    tri_adj: list[list[int]] = [[] for _ in range(t_count)]
    vert_tris: list[list[int]] = [[] for _ in range(v_count)]
    for t_idx in range(t_count):
        a, b, c = int(tris[t_idx, 0]), int(tris[t_idx, 1]), int(tris[t_idx, 2])
        vert_tris[a].append(t_idx)
        vert_tris[b].append(t_idx)
        vert_tris[c].append(t_idx)

    for s_i, cnt in zip(start_idx.tolist(), counts.tolist()):
        if cnt == 2:
            t_a = int(sorted_tris[s_i])
            t_b = int(sorted_tris[s_i + 1])
            tri_adj[t_a].append(t_b)
            tri_adj[t_b].append(t_a)
        elif cnt > 2:
            group = [int(sorted_tris[s_i + k]) for k in range(cnt)]
            for k in range(len(group) - 1):
                tri_adj[group[k]].append(group[k + 1])
                tri_adj[group[k + 1]].append(group[k])

    # Connected shell count
    visited_tri = [False] * t_count
    shell_count = 0
    for start_t in range(t_count):
        if visited_tri[start_t]:
            continue
        shell_count += 1
        stack = [start_t]
        visited_tri[start_t] = True
        while stack:
            cur = stack.pop()
            for nb in tri_adj[cur]:
                if not visited_tri[nb]:
                    visited_tri[nb] = True
                    stack.append(nb)

    # Check non-manifold vertices (incident triangles must form 1 connected fan around vertex)
    non_manifold_vert_count = 0
    for v_idx in range(v_count):
        inc = vert_tris[v_idx]
        if len(inc) <= 1:
            continue
        inc_set = set(inc)
        edge_neighbors: dict[int, list[int]] = defaultdict(list)
        for t_idx in inc:
            a, b, c = int(tris[t_idx, 0]), int(tris[t_idx, 1]), int(tris[t_idx, 2])
            others = [u for u in (a, b, c) if u != v_idx]
            if len(others) == 2:
                edge_neighbors[others[0]].append(t_idx)
                edge_neighbors[others[1]].append(t_idx)
        # BFS over incident triangles via shared edges incident to v_idx
        fan_adj: dict[int, list[int]] = defaultdict(list)
        for t_list in edge_neighbors.values():
            if len(t_list) == 2:
                fan_adj[t_list[0]].append(t_list[1])
                fan_adj[t_list[1]].append(t_list[0])
        seen = {inc[0]}
        q = [inc[0]]
        while q:
            cur = q.pop()
            for nb in fan_adj[cur]:
                if nb in inc_set and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        if len(seen) != len(inc):
            non_manifold_vert_count += 1

    issues: list[str] = []
    if degen_count > 0:
        issues.append(f"{degen_count} degenerate triangle(s)")
    if boundary_count > 0:
        issues.append(f"{boundary_count} open boundary edge(s) (not watertight)")
    if non_manifold_edge_count > 0:
        issues.append(f"{non_manifold_edge_count} non-manifold edge(s)")
    if non_manifold_vert_count > 0:
        issues.append(f"{non_manifold_vert_count} non-manifold vertex/vertices")
    if inconsistent_winding > 0:
        issues.append(f"{inconsistent_winding} edge(s) with inconsistent triangle winding")
    if signed_vol <= 0.0:
        issues.append(f"Non-positive signed volume ({signed_vol:.4f} mm^3)")

    return MeshValidationReport(
        vertex_count=v_count,
        triangle_count=t_count,
        degenerate_triangle_count=degen_count,
        boundary_edge_count=boundary_count,
        non_manifold_edge_count=non_manifold_edge_count,
        non_manifold_vertex_count=non_manifold_vert_count,
        inconsistent_winding_edges=inconsistent_winding,
        signed_volume_mm3=signed_vol,
        surface_area_mm2=surface_area,
        bounding_box_min_mm=bmin,  # type: ignore[arg-type]
        bounding_box_max_mm=bmax,  # type: ignore[arg-type]
        shell_count=shell_count,
        issues=issues,
    )
