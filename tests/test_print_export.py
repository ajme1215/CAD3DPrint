"""Tests for mesh printability validation and .3mf / .stl / .step export."""

import struct
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader

from cad_core import PrintMesh, create_mounting_bracket_document, tessellate_shape
from print_export import MeshValidationError, export_3mf, export_step, export_stl, validate_mesh


def _unit_cube_mesh() -> PrintMesh:
    verts = np.array(
        [
            [0, 0, 0],
            [10, 0, 0],
            [10, 10, 0],
            [0, 10, 0],
            [0, 0, 10],
            [10, 0, 10],
            [10, 10, 10],
            [0, 10, 10],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom (z=0, normal -z)
            [4, 5, 6], [4, 6, 7],  # top (z=10, normal +z)
            [0, 1, 5], [0, 5, 4],  # front (y=0, normal -y)
            [2, 3, 7], [2, 7, 6],  # back (y=10, normal +y)
            [1, 2, 6], [1, 6, 5],  # right (x=10, normal +x)
            [3, 0, 4], [3, 4, 7],  # left (x=0, normal -x)
        ],
        dtype=np.int32,
    )
    return PrintMesh(vertices=verts, triangles=tris)


def test_validate_mesh_passes_valid_cube_and_catches_defects():
    cube = _unit_cube_mesh()
    rep = validate_mesh(cube)
    assert rep.is_watertight
    assert rep.is_manifold
    assert rep.is_print_ready
    assert rep.signed_volume_mm3 == pytest.approx(1000.0)
    assert rep.shell_count == 1

    # Defect 1: open boundary edge (remove 1 triangle)
    open_cube = PrintMesh(vertices=cube.vertices, triangles=cube.triangles[:-1])
    rep_open = validate_mesh(open_cube)
    assert not rep_open.is_watertight
    assert rep_open.boundary_edge_count == 3
    assert not rep_open.is_print_ready

    # Defect 2: flipped winding on 1 triangle
    bad_wind_tris = cube.triangles.copy()
    bad_wind_tris[0] = bad_wind_tris[0][[0, 2, 1]]
    rep_wind = validate_mesh(PrintMesh(vertices=cube.vertices, triangles=bad_wind_tris))
    assert not rep_wind.is_manifold
    assert rep_wind.inconsistent_winding_edges == 3

    # Defect 3: non-manifold edge (add internal fin triangle sharing edge (0, 2))
    nm_tris = np.vstack([cube.triangles, np.array([[0, 2, 6]], dtype=np.int32)])
    rep_nm = validate_mesh(PrintMesh(vertices=cube.vertices, triangles=nm_tris))
    assert not rep_nm.is_manifold
    assert rep_nm.non_manifold_edge_count >= 1


def test_mounting_bracket_exports_3mf_stl_step(tmp_path):
    doc = create_mounting_bracket_document()
    build = doc.rebuild()
    assert build.success and build.shape is not None

    _, pm = tessellate_shape(build.shape)
    rep = validate_mesh(pm)
    assert rep.is_watertight
    assert rep.is_manifold
    assert rep.is_print_ready
    assert rep.dimensions_mm[0] == pytest.approx(80.0, abs=0.05)
    assert rep.dimensions_mm[1] == pytest.approx(50.0, abs=0.05)
    assert rep.dimensions_mm[2] == pytest.approx(50.0, abs=0.05)

    # 3MF export & schema inspection
    p_3mf = tmp_path / "bracket.3mf"
    res_3mf = export_3mf(build.shape, p_3mf, object_name="Mounting Bracket")
    assert res_3mf.file_size_bytes > 0
    with zipfile.ZipFile(p_3mf, "r") as zf:
        names = set(zf.namelist())
        assert {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"} <= names
        xml_bytes = zf.read("3D/3dmodel.model")
    root = ET.fromstring(xml_bytes)
    assert root.attrib["unit"] == "millimeter"
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    obj = root.find("m:resources/m:object", ns)
    assert obj is not None
    assert obj.attrib["name"] == "Mounting Bracket"
    verts = obj.findall("m:mesh/m:vertices/m:vertex", ns)
    tris = obj.findall("m:mesh/m:triangles/m:triangle", ns)
    assert len(verts) == rep.vertex_count
    assert len(tris) == rep.triangle_count

    # Binary STL export & header/count check
    p_stl = tmp_path / "bracket.stl"
    res_stl = export_stl(build.shape, p_stl, binary=True, object_name="Mounting Bracket")
    raw = p_stl.read_bytes()
    assert b"units=mm" in raw[:80]
    (tri_count,) = struct.unpack("<I", raw[80:84])
    assert tri_count == res_stl.validation.triangle_count
    assert len(raw) == 84 + 50 * tri_count

    # Strict export rejects non-watertight mesh
    bad_mesh = PrintMesh(vertices=pm.vertices, triangles=pm.triangles[:-1])
    with pytest.raises(MeshValidationError):
        export_3mf(bad_mesh, tmp_path / "bad.3mf", validate=True)

    # STEP export + OCCT round-trip read check
    p_step = tmp_path / "bracket.step"
    res_step = export_step(build.shape, p_step)
    assert res_step.file_size_bytes > 0
    reader = STEPControl_Reader()
    assert reader.ReadFile(str(p_step)) == IFSelect_RetDone
    reader.TransferRoots()
    step_shape = reader.OneShape()
    vprops = GProp_GProps()
    BRepGProp.VolumeProperties_s(step_shape, vprops)
    assert abs(float(vprops.Mass())) == pytest.approx(build.metrics.volume_mm3, rel=1e-4)
