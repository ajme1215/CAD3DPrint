"""3D printing & CAD interoperability exporters (.3mf, .stl, .step)."""

from __future__ import annotations

import datetime as dt
import re
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopoDS import TopoDS_Shape

from cad_core.files import replacing
from cad_core.tessellation import PrintMesh, tessellate_shape
from print_export.validator import MeshValidationReport, validate_mesh


class MeshValidationError(ValueError):
    """Raised when a mesh fails printability validation during strict export."""

    def __init__(self, report: MeshValidationReport) -> None:
        self.report = report
        super().__init__("Mesh failed printability validation: " + "; ".join(report.issues))


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Result summary returned by .3mf, .stl, and .step exporters."""

    path: Path
    format: str
    file_size_bytes: int
    validation: MeshValidationReport | None = None


def _resolve_print_mesh(
    shape_or_mesh: TopoDS_Shape | PrintMesh,
    linear_deflection: float,
    angular_deflection_deg: float,
    validate: bool,
) -> tuple[PrintMesh, MeshValidationReport]:
    if isinstance(shape_or_mesh, PrintMesh):
        mesh = shape_or_mesh
    elif isinstance(shape_or_mesh, TopoDS_Shape):
        _, mesh = tessellate_shape(
            shape_or_mesh,
            linear_deflection=linear_deflection,
            angular_deflection_deg=angular_deflection_deg,
        )
    else:
        raise TypeError(f"Expected TopoDS_Shape or PrintMesh, got {type(shape_or_mesh)}")

    report = validate_mesh(mesh)
    if validate and not report.is_print_ready:
        raise MeshValidationError(report)
    return mesh, report


_CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"""

#: Characters an XML file must not hold, not even written another way
_NOT_IN_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")

_RELS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""


def export_3mf(
    shape_or_mesh: TopoDS_Shape | PrintMesh,
    path: str | Path,
    *,
    object_name: str = "Part",
    linear_deflection: float = 0.05,
    angular_deflection_deg: float = 12.0,
    metadata: dict[str, str] | None = None,
    validate: bool = True,
) -> ExportResult:
    """Export a solid or PrintMesh as a 3MF Core Spec v1.3.0 archive in millimeters.

    Preserves millimeter units (`unit="millimeter"`), object naming, and metadata
    for seamless import into Bambu Studio, OrcaSlicer, and PrusaSlicer.
    """
    mesh, report = _resolve_print_mesh(shape_or_mesh, linear_deflection, angular_deflection_deg, validate)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    object_name = _NOT_IN_XML.sub("", object_name)

    meta: dict[str, str] = {
        "Application": "CAD3DPrint",
        "Title": object_name,
        "CreationDate": dt.date.today().isoformat(),
    }
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">',
    ]
    for k, v in meta.items():
        lines.append(f'  <metadata name="{escape(k)}">{escape(v)}</metadata>')

    lines.extend(
        [
            "  <resources>",
            f'    <object id="1" name={quoteattr(object_name)} type="model">',
            "      <mesh>",
            "        <vertices>",
        ]
    )

    verts = mesh.vertices
    for vx, vy, vz in verts:
        lines.append(f'          <vertex x="{vx:.6f}" y="{vy:.6f}" z="{vz:.6f}"/>')

    lines.extend(["        </vertices>", "        <triangles>"])
    tris = mesh.triangles
    for v1, v2, v3 in tris:
        lines.append(f'          <triangle v1="{int(v1)}" v2="{int(v2)}" v3="{int(v3)}"/>')

    lines.extend(
        [
            "        </triangles>",
            "      </mesh>",
            "    </object>",
            "  </resources>",
            "  <build>",
            '    <item objectid="1"/>',
            "  </build>",
            "</model>",
        ]
    )
    model_xml = "\n".join(lines) + "\n"

    with replacing(out_path) as part, zipfile.ZipFile(part, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES_XML)
        zf.writestr("_rels/.rels", _RELS_XML)
        zf.writestr("3D/3dmodel.model", model_xml.encode("utf-8"))

    return ExportResult(
        path=out_path,
        format="3mf",
        file_size_bytes=out_path.stat().st_size,
        validation=report,
    )


def export_stl(
    shape_or_mesh: TopoDS_Shape | PrintMesh,
    path: str | Path,
    *,
    binary: bool = True,
    object_name: str = "Part",
    linear_deflection: float = 0.05,
    angular_deflection_deg: float = 12.0,
    validate: bool = True,
) -> ExportResult:
    """Export a solid or PrintMesh as Binary or ASCII STL (in millimeters)."""
    mesh, report = _resolve_print_mesh(shape_or_mesh, linear_deflection, angular_deflection_deg, validate)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    verts = mesh.vertices.astype(np.float32)
    tris = mesh.triangles
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    unit_normals = (normals / norms).astype(np.float32)

    if binary:
        header_text = f"CAD3DPrint Binary STL | units=mm | object={object_name}".encode("ascii", errors="replace")
        header = header_text[:80].ljust(80, b" ")
        tri_count = len(tris)
        # Structured record matching IEEE-754 little-endian binary STL facet (50 bytes each)
        rec_dtype = np.dtype(
            [
                ("n", "<f4", (3,)),
                ("v0", "<f4", (3,)),
                ("v1", "<f4", (3,)),
                ("v2", "<f4", (3,)),
                ("attr", "<u2"),
            ]
        )
        records = np.empty(tri_count, dtype=rec_dtype)
        records["n"] = unit_normals
        records["v0"] = v0
        records["v1"] = v1
        records["v2"] = v2
        records["attr"] = 0

        with replacing(out_path) as part, part.open("wb") as fp:
            fp.write(header)
            fp.write(struct.pack("<I", tri_count))
            fp.write(records.tobytes())
    else:
        chunks = [f"solid {object_name}\n"]
        for n, p0, p1, p2 in zip(unit_normals, v0, v1, v2):
            chunks.append(
                f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n"
                "    outer loop\n"
                f"      vertex {p0[0]:.6e} {p0[1]:.6e} {p0[2]:.6e}\n"
                f"      vertex {p1[0]:.6e} {p1[1]:.6e} {p1[2]:.6e}\n"
                f"      vertex {p2[0]:.6e} {p2[1]:.6e} {p2[2]:.6e}\n"
                "    endloop\n"
                "  endfacet\n"
            )
        chunks.append(f"endsolid {object_name}\n")
        with replacing(out_path) as part:
            part.write_text("".join(chunks), encoding="ascii")

    return ExportResult(
        path=out_path,
        format="stl",
        file_size_bytes=out_path.stat().st_size,
        validation=report,
    )


def export_step(
    shape: TopoDS_Shape,
    path: str | Path,
    *,
    schema: str = "AP214",
) -> ExportResult:
    """Export an exact analytical B-Rep TopoDS_Shape to STEP (units=MM)."""
    if shape.IsNull():
        raise ValueError("Cannot export null TopoDS_Shape to STEP")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetCVal_s("write.step.schema", schema)
    writer = STEPControl_Writer()
    status = writer.Transfer(shape, STEPControl_AsIs)
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEP transfer failed with status {status}")
    with replacing(out_path) as part:
        write_status = writer.Write(str(part))
        if write_status != IFSelect_RetDone:
            raise RuntimeError(f"STEP write failed with status {write_status}")

    return ExportResult(
        path=out_path,
        format="step",
        file_size_bytes=out_path.stat().st_size,
        validation=None,
    )
