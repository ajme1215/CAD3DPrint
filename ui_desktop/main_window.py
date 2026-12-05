"""Main native Windows desktop window for CAD3DPrint."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QToolBar,
)

from cad_core.modeling.document import BuildResult, PartDocument
from cad_core.modeling.features import ChamferFeature, EdgeSelector, FilletFeature
from cad_core.modeling.operations import inspect_edge, inspect_face
from cad_core.sample_parts import (
    create_flanged_pulley_document,
    create_mounting_bracket_document,
)
from cad_core.tessellation import PrintMesh, tessellate_shape
from cad_core.units import DocumentUnits, Length, Unit
from print_export.exporters import export_3mf, export_step, export_stl
from print_export.validator import validate_mesh
from ui_desktop.feature_tree import FeatureTreeWidget
from ui_desktop.inspector import PropertyInspectorWidget
from ui_desktop.sketch_import_dialog import SketchImportDialog
from ui_desktop.viewport import CadViewportWidget, SelectionInfo


class CadMainWindow(QMainWindow):
    """Standalone parametric CAD main window."""

    def __init__(self, *, init_vtk: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("CAD3DPrint — Standalone Parametric CAD (Zero-AI)")
        self.resize(1380, 860)

        self.document: PartDocument = create_mounting_bracket_document()
        self._last_build: BuildResult | None = None
        self._last_print_mesh: PrintMesh | None = None
        self._feature_seq = 100

        # Central 3D viewport
        self.viewport = CadViewportWidget(self, init_vtk=init_vtk)
        self.setCentralWidget(self.viewport)
        self.viewport.entity_selected.connect(self._on_entity_selected)

        # Left Dock: Feature History Tree
        self.feature_tree = FeatureTreeWidget(self)
        left_dock = QDockWidget("Feature History", self)
        left_dock.setWidget(self.feature_tree)
        left_dock.setMinimumWidth(265)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, left_dock)

        self.feature_tree.feature_selected.connect(self._on_feature_selected)
        self.feature_tree.feature_suppressed_toggled.connect(self._on_feature_suppressed)
        self.feature_tree.feature_deleted.connect(self._on_feature_deleted)
        self.feature_tree.rebuild_requested.connect(self.rebuild_document)

        # Right Dock: Property & Dimension Inspector
        self.inspector = PropertyInspectorWidget(self)
        right_dock = QDockWidget("Property & Dimension Inspector", self)
        right_dock.setWidget(self.inspector)
        right_dock.setMinimumWidth(315)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, right_dock)

        self.inspector.feature_modified.connect(self.rebuild_document)
        self.inspector.add_fillet_on_edge_requested.connect(self._on_add_edge_fillet)
        self.inspector.add_chamfer_on_edge_requested.connect(self._on_add_edge_chamfer)

        # Status bar
        self._status_label = QLabel("Ready")
        self.statusBar().addWidget(self._status_label, 1)

        self._build_menus_and_toolbar()
        self.rebuild_document(reset_camera=True)

    def _build_menus_and_toolbar(self) -> None:
        menubar = self.menuBar()

        # File Menu
        file_menu = menubar.addMenu("&File")
        act_new = QAction("New Empty Part", self)
        act_new.triggered.connect(self._new_empty_document)
        file_menu.addAction(act_new)

        act_sample_bracket = QAction("Load Sample: Mounting Bracket", self)
        act_sample_bracket.triggered.connect(lambda: self.load_document(create_mounting_bracket_document()))
        file_menu.addAction(act_sample_bracket)

        act_sample_pulley = QAction("Load Sample: Flanged Pulley (Spline/Revolve)", self)
        act_sample_pulley.triggered.connect(lambda: self.load_document(create_flanged_pulley_document()))
        file_menu.addAction(act_sample_pulley)

        act_import_sketch = QAction("Import Paper Sketch...", self)
        act_import_sketch.setShortcut("Ctrl+I")
        act_import_sketch.triggered.connect(self._open_sketch_import_dialog)
        file_menu.addAction(act_import_sketch)

        file_menu.addSeparator()
        act_open = QAction("Open Project (.cadproj.json)...", self)
        act_open.triggered.connect(self._open_project)
        file_menu.addAction(act_open)

        act_save = QAction("Save Project (.cadproj.json)...", self)
        act_save.triggered.connect(self._save_project)
        file_menu.addAction(act_save)

        file_menu.addSeparator()
        act_exp_3mf = QAction("Export 3MF (Bambu Studio / mm)...", self)
        act_exp_3mf.triggered.connect(lambda: self._export_dialog("3mf"))
        file_menu.addAction(act_exp_3mf)

        act_exp_stl = QAction("Export STL (mm)...", self)
        act_exp_stl.triggered.connect(lambda: self._export_dialog("stl"))
        file_menu.addAction(act_exp_stl)

        act_exp_step = QAction("Export STEP (AP214)...", self)
        act_exp_step.triggered.connect(lambda: self._export_dialog("step"))
        file_menu.addAction(act_exp_step)

        file_menu.addSeparator()
        act_exit = QAction("Exit", self)
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

        # Model Menu
        model_menu = menubar.addMenu("&Model")
        act_rebuild = QAction("Rebuild All (F5)", self)
        act_rebuild.setShortcut("F5")
        act_rebuild.triggered.connect(self.rebuild_document)
        model_menu.addAction(act_rebuild)

        # View Menu
        view_menu = menubar.addMenu("&View")
        for label, preset in [
            ("Isometric", "iso"),
            ("Front", "front"),
            ("Top", "top"),
            ("Right", "right"),
            ("Fit All", "fit"),
        ]:
            act = QAction(label, self)
            if preset == "fit":
                act.triggered.connect(self.viewport.fit_all)
            else:
                act.triggered.connect(lambda _=False, p=preset: self.viewport.set_view_preset(p))
            view_menu.addAction(act)

        # Tools Menu
        tools_menu = menubar.addMenu("&Tools")
        act_validate = QAction("Validate Print Mesh (Watertight / Manifold)...", self)
        act_validate.triggered.connect(self._show_validation_dialog)
        tools_menu.addAction(act_validate)

        # Main Toolbar
        tb = QToolBar("CAD Toolbar", self)
        tb.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)

        for label, preset in [("Iso", "iso"), ("Front", "front"), ("Top", "top"), ("Right", "right")]:
            act = QAction(label, self)
            act.triggered.connect(lambda _=False, p=preset: self.viewport.set_view_preset(p))
            tb.addAction(act)

        act_fit = QAction("Fit", self)
        act_fit.triggered.connect(self.viewport.fit_all)
        tb.addAction(act_fit)
        tb.addSeparator()

        tb.addWidget(QLabel(" Display: ", self))
        self._cmb_display = QComboBox(self)
        self._cmb_display.addItem("Shaded + Edges", "shaded_edges")
        self._cmb_display.addItem("Shaded", "shaded")
        self._cmb_display.addItem("Wireframe", "wireframe")
        self._cmb_display.currentIndexChanged.connect(
            lambda: self.viewport.set_display_mode(self._cmb_display.currentData())
        )
        tb.addWidget(self._cmb_display)

        tb.addWidget(QLabel(" Pick: ", self))
        self._cmb_pick = QComboBox(self)
        self._cmb_pick.addItem("Auto (Edge/Face)", "auto")
        self._cmb_pick.addItem("Face Only", "face")
        self._cmb_pick.addItem("Edge Only", "edge")
        self._cmb_pick.currentIndexChanged.connect(
            lambda: self.viewport.set_selection_mode(self._cmb_pick.currentData())
        )
        tb.addWidget(self._cmb_pick)

        tb.addSeparator()
        tb.addWidget(QLabel(" Units: ", self))
        self._cmb_units = QComboBox(self)
        self._cmb_units.addItem("mm", Unit.MM.value)
        self._cmb_units.addItem("in", Unit.INCH.value)
        self._cmb_units.currentIndexChanged.connect(self._on_unit_changed)
        tb.addWidget(self._cmb_units)

        tb.addSeparator()
        act_tb_import = QAction("Import Sketch", self)
        act_tb_import.triggered.connect(self._open_sketch_import_dialog)
        tb.addAction(act_tb_import)

        act_tb_val = QAction("Validate Mesh", self)
        act_tb_val.triggered.connect(self._show_validation_dialog)
        tb.addAction(act_tb_val)

        act_tb_3mf = QAction("Export .3MF", self)
        act_tb_3mf.triggered.connect(lambda: self._export_dialog("3mf"))
        tb.addAction(act_tb_3mf)

        act_tb_stl = QAction("Export .STL", self)
        act_tb_stl.triggered.connect(lambda: self._export_dialog("stl"))
        tb.addAction(act_tb_stl)

        act_tb_step = QAction("Export .STEP", self)
        act_tb_step.triggered.connect(lambda: self._export_dialog("step"))
        tb.addAction(act_tb_step)

    def load_document(self, doc: PartDocument) -> None:
        self.document = doc
        idx = self._cmb_units.findData(doc.units.display_unit.value)
        if idx >= 0:
            self._cmb_units.setCurrentIndex(idx)
        self.inspector.clear_geometry_selection()
        self.inspector.set_feature(self.document, None)
        self.rebuild_document(reset_camera=True)

    def _new_empty_document(self) -> None:
        self.load_document(PartDocument(name="New Part", units=DocumentUnits()))

    def _open_sketch_import_dialog(self) -> None:
        dlg = SketchImportDialog(self)
        if dlg.exec() and dlg.generated_document is not None:
            self.load_document(dlg.generated_document)

    def rebuild_document(self, reset_camera: bool = False) -> None:
        result = self.document.rebuild()
        self._last_build = result
        self.feature_tree.refresh(self.document, result)

        # Keep selected feature synced in inspector
        sel_fid = self.feature_tree.selected_feature_id()
        if sel_fid is None and self.document.features:
            sel_fid = self.document.features[0].id
        self.inspector.set_feature(self.document, self.document.get_feature(sel_fid) if sel_fid else None)

        if result.shape is not None:
            disp_mesh, print_mesh = tessellate_shape(result.shape)
            self._last_print_mesh = print_mesh
            self.viewport.load_display_mesh(disp_mesh, reset_camera=reset_camera)
            m = result.metrics
            assert m is not None
            u = self.document.units
            bmin = m.bbox_min_mm
            bmax = m.bbox_max_mm
            dx = u.format_length(bmax[0] - bmin[0], 2)
            dy = u.format_length(bmax[1] - bmin[1], 2)
            dz = u.format_length(bmax[2] - bmin[2], 2)
            valid_txt = "Valid B-Rep" if m.is_valid else "B-Rep Warning"
            self._status_label.setText(
                f"{self.document.name} | {valid_txt} | Size: {dx} x {dy} x {dz} | "
                f"Faces: {m.face_count}, Edges: {m.edge_count}, Tris: {len(print_mesh.triangles)} | "
                f"Rebuild: {result.total_elapsed_ms:.1f} ms"
            )
        else:
            self._last_print_mesh = None
            self._status_label.setText(f"{self.document.name} | Empty Part | Rebuild: {result.total_elapsed_ms:.1f} ms")

    def _on_feature_selected(self, feature_id: str) -> None:
        feat = self.document.get_feature(feature_id)
        self.inspector.set_feature(self.document, feat)

    def _on_feature_suppressed(self, feature_id: str, suppressed: bool) -> None:
        self.document.set_suppressed(feature_id, suppressed)
        self.rebuild_document()

    def _on_feature_deleted(self, feature_id: str) -> None:
        self.document.remove_feature(feature_id)
        self.inspector.set_feature(self.document, None)
        self.rebuild_document()

    def _on_entity_selected(self, sel: SelectionInfo) -> None:
        if self._last_build is None or self._last_build.shape is None or sel.kind == "none":
            self.inspector.clear_geometry_selection()
            return
        try:
            if sel.kind == "face":
                finfo = inspect_face(self._last_build.shape, sel.entity_id)
                self.inspector.show_face_info(finfo, self.document.units)
            elif sel.kind == "edge":
                einfo = inspect_edge(self._last_build.shape, sel.entity_id)
                self.inspector.show_edge_info(einfo, self.document.units)
        except Exception as exc:
            self._status_label.setText(f"Selection error: {exc}")

    def _on_add_edge_fillet(self, edge_index: int, radius_mm: float) -> None:
        self._feature_seq += 1
        fid = f"fillet_edge_{self._feature_seq}"
        self.document.add_feature(
            FilletFeature(
                id=fid,
                name=f"Fillet Edge #{edge_index}",
                radius=Length.from_mm(radius_mm),
                edge_selector=EdgeSelector.EXPLICIT,
                edge_indices=[edge_index],
            )
        )
        self.rebuild_document()

    def _on_add_edge_chamfer(self, edge_index: int, distance_mm: float) -> None:
        self._feature_seq += 1
        fid = f"chamfer_edge_{self._feature_seq}"
        self.document.add_feature(
            ChamferFeature(
                id=fid,
                name=f"Chamfer Edge #{edge_index}",
                distance=Length.from_mm(distance_mm),
                edge_selector=EdgeSelector.EXPLICIT,
                edge_indices=[edge_index],
            )
        )
        self.rebuild_document()

    def _on_unit_changed(self) -> None:
        raw_val = self._cmb_units.currentData()
        if raw_val is not None:
            unit = Unit(raw_val)
            self.document.units.display_unit = unit
            self.viewport.set_unit(unit)
            self.inspector.set_document_units(self.document.units)
            self.feature_tree.refresh(self.document, self._last_build)
            if self._last_build and self._last_build.metrics:
                m = self._last_build.metrics
                u = self.document.units
                dx = u.format_length(m.bbox_max_mm[0] - m.bbox_min_mm[0], 2)
                dy = u.format_length(m.bbox_max_mm[1] - m.bbox_min_mm[1], 2)
                dz = u.format_length(m.bbox_max_mm[2] - m.bbox_min_mm[2], 2)
                self._status_label.setText(
                    f"{self.document.name} | Unit switched to {unit.value} | Size: {dx} x {dy} x {dz}"
                )

    def _show_validation_dialog(self) -> None:
        if self._last_print_mesh is None:
            QMessageBox.information(self, "Mesh Validation", "No solid mesh to validate.")
            return
        rep = validate_mesh(self._last_print_mesh)
        dims = rep.dimensions_mm
        status = "PRINT READY (Watertight & 2-Manifold)" if rep.is_print_ready else "ISSUES DETECTED"
        msg = (
            f"Status: {status}\n"
            f"Vertices: {rep.vertex_count:,} | Triangles: {rep.triangle_count:,}\n"
            f"Boundary Edges (open): {rep.boundary_edge_count}\n"
            f"Non-Manifold Edges: {rep.non_manifold_edge_count}\n"
            f"Non-Manifold Vertices: {rep.non_manifold_vertex_count}\n"
            f"Inconsistent Winding Edges: {rep.inconsistent_winding_edges}\n"
            f"Degenerate Triangles: {rep.degenerate_triangle_count}\n"
            f"Shells: {rep.shell_count}\n"
            f"Volume: {rep.signed_volume_mm3:,.2f} mm^3\n"
            f"Dimensions: {dims[0]:.2f} x {dims[1]:.2f} x {dims[2]:.2f} mm"
        )
        if rep.issues:
            msg += "\n\nIssues:\n- " + "\n- ".join(rep.issues)
        QMessageBox.information(self, "Print Mesh Validation", msg)

    def _open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open CAD3DPrint Project", str(Path.cwd()), "CAD3DPrint Project (*.cadproj.json *.json)"
        )
        if not path:
            return
        try:
            doc = PartDocument.load_json(path)
            self.load_document(doc)
        except Exception as exc:
            QMessageBox.critical(self, "Open Failed", str(exc))

    def _save_project(self) -> None:
        default_name = f"{self.document.name.lower().replace(' ', '_')}.cadproj.json"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save CAD3DPrint Project", str(Path.cwd() / default_name), "CAD3DPrint Project (*.cadproj.json)"
        )
        if not path:
            return
        try:
            saved = self.document.save_json(path)
            self._status_label.setText(f"Saved project to {saved}")
        except Exception as exc:
            QMessageBox.critical(self, "Save Failed", str(exc))

    def _export_dialog(self, fmt: str) -> None:
        if self._last_build is None or self._last_build.shape is None:
            QMessageBox.warning(self, "Export", "No solid geometry available to export.")
            return
        slug = self.document.name.lower().replace(" ", "_")
        ext_map = {
            "3mf": ("3MF Manufacturing (*.3mf)", f"{slug}.3mf"),
            "stl": ("STL Mesh (*.stl)", f"{slug}.stl"),
            "step": ("STEP B-Rep (*.step *.stp)", f"{slug}.step"),
        }
        filt, default_fn = ext_map[fmt]
        path, _ = QFileDialog.getSaveFileName(self, f"Export {fmt.upper()}", str(Path.cwd() / "exports" / default_fn), filt)
        if not path:
            return
        try:
            if fmt == "3mf":
                res = export_3mf(self._last_build.shape, path, object_name=self.document.name)
            elif fmt == "stl":
                res = export_stl(self._last_build.shape, path, object_name=self.document.name)
            else:
                res = export_step(self._last_build.shape, path)
            QMessageBox.information(
                self,
                "Export Complete",
                f"Exported {res.format.upper()} ({res.file_size_bytes:,} bytes) to:\n{res.path}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))

    def closeEvent(self, event) -> None:
        self.viewport.shutdown()
        super().closeEvent(event)
