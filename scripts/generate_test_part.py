"""Headless generator that builds the Phase 1 test part and exports .3mf, .stl, and .step."""

from __future__ import annotations

from pathlib import Path

from cad_core.sample_parts import create_mounting_bracket_document
from print_export.exporters import export_3mf, export_step, export_stl


def main(output_dir: str | Path = "exports") -> int:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    doc = create_mounting_bracket_document()
    res = doc.rebuild()
    if not res.success or res.shape is None or res.metrics is None:
        failed = [s for s in res.feature_statuses if not s.success]
        raise RuntimeError(f"Failed to build sample part: {failed}")

    if not res.metrics.is_valid:
        raise RuntimeError("BRepCheck_Analyzer reported invalid B-Rep solid")

    res_3mf = export_3mf(
        res.shape,
        out / "mounting_bracket.3mf",
        object_name="Mounting Bracket",
        metadata={"Designer": "CAD3DPrint", "Units": "millimeter"},
        validate=True,
    )
    res_stl = export_stl(
        res.shape,
        out / "mounting_bracket.stl",
        binary=True,
        object_name="Mounting Bracket",
        validate=True,
    )
    res_step = export_step(res.shape, out / "mounting_bracket.step")
    proj_path = doc.save_json(out / "mounting_bracket.cadproj.json")

    rep = res_3mf.validation
    assert rep is not None
    dims = rep.dimensions_mm

    print("=== CAD3DPrint Phase 1 Test Part Export ===")
    print(f"Part Name         : {doc.name}")
    print(f"B-Rep Valid       : {res.metrics.is_valid}")
    print(f"Faces / Edges     : {res.metrics.face_count} / {res.metrics.edge_count}")
    print(f"Dimensions (mm)   : {dims[0]:.3f} x {dims[1]:.3f} x {dims[2]:.3f}")
    print(f"Volume (mm^3)     : {rep.signed_volume_mm3:.2f}")
    print(f"Triangles         : {rep.triangle_count}")
    print(f"Watertight        : {rep.is_watertight} (boundary_edges={rep.boundary_edge_count})")
    print(
        f"Manifold          : {rep.is_manifold} "
        f"(non_manifold_edges={rep.non_manifold_edge_count}, "
        f"non_manifold_verts={rep.non_manifold_vertex_count}, "
        f"winding_errors={rep.inconsistent_winding_edges})"
    )
    print(f"Print Ready       : {rep.is_print_ready}")
    print(f"Exported 3MF      : {res_3mf.path.resolve()} ({res_3mf.file_size_bytes:,} bytes)")
    print(f"Exported STL      : {res_stl.path.resolve()} ({res_stl.file_size_bytes:,} bytes)")
    print(f"Exported STEP     : {res_step.path.resolve()} ({res_step.file_size_bytes:,} bytes)")
    print(f"Saved Project     : {proj_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
