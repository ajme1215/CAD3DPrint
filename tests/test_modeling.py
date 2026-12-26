"""Tests for 3D B-Rep modeling operations, PartDocument history, JSON round-trip, and zero-UI boundary."""

import ast
import math
from pathlib import Path

import pytest

from cad_core import (
    Angle,
    BooleanFeature,
    BooleanOp,
    ChamferFeature,
    EdgeSelector,
    ExtrudeFeature,
    FilletFeature,
    Length,
    OperationType,
    PartDocument,
    RevolveFeature,
    Sketch,
    SketchFeature,
    SketchPlane,
    create_flanged_pulley_document,
    create_mounting_bracket_document,
)


def test_cad_core_has_zero_ui_or_ai_imports():
    forbidden = {"PySide6", "PyQt5", "PyQt6", "vtk", "vtkmodules", "ui_desktop", "print_export", "sketch_ingest", "assistant",
                 "openai", "anthropic", "torch", "tensorflow", "sklearn", "transformers",
                 # AI may assist on top of the kernel, but the kernel itself never calls it, local or not
                 "onnxruntime", "llama_cpp", "keras", "jax"}
    core_dir = Path(__file__).resolve().parent.parent / "cad_core"
    for py_file in core_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{py_file} imports forbidden module {top}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{py_file} imports forbidden module {top}"


def test_extrude_cut_revolve_fillet_chamfer_boolean():
    doc = PartDocument(name="Boolean & Features Test")

    # Body A: 40x40x20 box
    sk_a = Sketch(id="sk_a", name="Box A")
    sk_a.add_rectangle(0.0, 0.0, 40.0, 40.0, width_name="w", height_name="h")
    doc.add_feature(SketchFeature("sk_a", "Box A Sketch", SketchPlane.XY(), sk_a))
    doc.add_feature(ExtrudeFeature("ext_a", "Box A", "sk_a", Length.from_mm(20.0), OperationType.NEW_BODY, body_name="A"))

    # Body B: cylinder centered at (20, 20), R=10, height=30
    sk_b = Sketch(id="sk_b", name="Cyl B")
    pc = sk_b.add_point(20.0, 20.0, fixed=True)
    sk_b.add_circle(pc, 10.0)
    doc.add_feature(SketchFeature("sk_b", "Cyl B Sketch", SketchPlane.XY(), sk_b))
    doc.add_feature(ExtrudeFeature("ext_b", "Cyl B", "sk_b", Length.from_mm(30.0), OperationType.NEW_BODY, body_name="B"))

    # Boolean DIFFERENCE: A - B
    doc.add_feature(BooleanFeature("bool_cut", "Cut B from A", BooleanOp.DIFFERENCE, "A", "B"))
    doc.add_feature(FilletFeature("fil", "Vertical Fillet", Length.from_mm(2.0), EdgeSelector.VERTICAL_EDGES, body_name="A"))
    doc.add_feature(ChamferFeature("cham", "Top Chamfer", Length.from_mm(1.0), EdgeSelector.TOP_EDGES, body_name="A"))

    res = doc.rebuild()
    assert res.success
    assert res.metrics is not None
    assert res.metrics.is_valid
    # Volume should be slightly less than box - cylinder due to fillet + chamfer
    base_vol = 40.0 * 40.0 * 20.0 - math.pi * 10.0 ** 2 * 20.0
    assert base_vol * 0.90 < res.metrics.volume_mm3 < base_vol


def test_revolve_cylinder_exact_volume():
    doc = PartDocument(name="Hollow Cylinder")
    sk = Sketch(id="sk", name="Section")
    sk.add_rectangle(10.0, 0.0, 5.0, 20.0)  # r_in=10, r_out=15, h=20
    doc.add_feature(SketchFeature("sk", "Section", SketchPlane.XZ(), sk))
    doc.add_feature(
        RevolveFeature(
            id="rev",
            name="Revolve 360",
            sketch_id="sk",
            axis_origin_2d=(0.0, 0.0),
            axis_dir_2d=(0.0, 1.0),
            angle=Angle.from_degrees(360.0),
            operation=OperationType.NEW_BODY,
        )
    )
    res = doc.rebuild()
    assert res.success
    assert res.metrics is not None
    assert res.metrics.is_valid
    expected = math.pi * (15.0 ** 2 - 10.0 ** 2) * 20.0
    assert res.metrics.volume_mm3 == pytest.approx(expected, rel=1e-4)


def test_sample_parts_parametric_rebuild_and_json_roundtrip(tmp_path):
    for factory in (create_mounting_bracket_document, create_flanged_pulley_document):
        doc = factory()
        res = doc.rebuild()
        assert res.success
        assert res.metrics is not None and res.metrics.is_valid

        p = tmp_path / f"{doc.name.lower().replace(' ', '_')}.cadproj.json"
        doc.save_json(p)
        loaded = PartDocument.load_json(p)
        res_rt = loaded.rebuild()
        assert res_rt.success
        assert res_rt.metrics is not None
        assert res_rt.metrics.volume_mm3 == pytest.approx(res.metrics.volume_mm3, rel=1e-5)

    # Parametric edit on Mounting Bracket
    bracket = create_mounting_bracket_document()
    orig_vol = bracket.rebuild().metrics.volume_mm3
    assert bracket.update_sketch_dimension("sk_base", "base_width", Length.from_mm(95.0))
    assert bracket.update_sketch_dimension("sk_flange", "flange_width", Length.from_mm(95.0))
    res_mod = bracket.rebuild()
    assert res_mod.success
    assert res_mod.metrics.is_valid
    assert res_mod.metrics.volume_mm3 > orig_vol
    assert res_mod.metrics.bbox_max_mm[0] == pytest.approx(95.0, abs=1e-2)
