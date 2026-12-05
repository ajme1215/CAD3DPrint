"""Offscreen Qt6 UI smoke tests and zero-AI dependency audit."""

import os
from importlib.metadata import distributions
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from cad_core import Length, Unit, create_mounting_bracket_document
from ui_desktop.app import create_application
from ui_desktop.feature_tree import FeatureTreeWidget
from ui_desktop.inspector import PropertyInspectorWidget
from ui_desktop.main_window import CadMainWindow


def test_zero_ai_dependencies_installed():
    banned_substrings = (
        "torch",
        "tensorflow",
        "keras",
        "onnx",
        "openai",
        "anthropic",
        "transformers",
        "langchain",
        "llama",
        "scikit-learn",
        "sklearn",
        "xgboost",
        "lightgbm",
        "jax",
        "diffusers",
    )
    installed = {d.metadata["Name"].lower() for d in distributions() if d.metadata["Name"]}
    for pkg in installed:
        for banned in banned_substrings:
            assert banned not in pkg, f"Forbidden AI/ML package detected in environment: {pkg}"

    pyproject_text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8").lower()
    for banned in banned_substrings:
        assert banned not in pyproject_text, f"Forbidden AI/ML dependency in pyproject.toml: {banned}"


def test_ui_widgets_and_main_window_smoke():
    app = create_application([])
    assert isinstance(app, QApplication)

    doc = create_mounting_bracket_document()
    build = doc.rebuild()
    assert build.success

    tree = FeatureTreeWidget()
    tree.refresh(doc, build)
    assert tree.tree.topLevelItemCount() == 1

    inspector = PropertyInspectorWidget()
    inspector.set_feature(doc, doc.get_feature("sk_base"))
    inspector.set_document_units(doc.units)

    # Full MainWindow smoke test with init_vtk=False (no GL context required in headless CI)
    win = CadMainWindow(init_vtk=False)
    assert win.document.name == "Mounting Bracket"
    assert win._last_print_mesh is not None

    # Switch unit to inches via toolbar combo
    idx_in = win._cmb_units.findData(Unit.INCH.value)
    assert idx_in >= 0
    win._cmb_units.setCurrentIndex(idx_in)
    assert win.document.units.display_unit == Unit.INCH
    assert "in" in win._status_label.text()

    # Switch back to mm and verify parametric edit rebuild
    idx_mm = win._cmb_units.findData(Unit.MM.value)
    win._cmb_units.setCurrentIndex(idx_mm)
    win.document.update_sketch_dimension("sk_base", "base_width", Length.from_mm(88.0))
    win.rebuild_document()
    assert win._last_build is not None
    assert win._last_build.metrics.bbox_max_mm[0] == pytest.approx(88.0, abs=1e-2)

    win.close()
