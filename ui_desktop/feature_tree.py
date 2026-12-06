"""Feature history tree dock widget."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import QMenu, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from cad_core.modeling.document import BuildResult, PartDocument
from cad_core.modeling.features import (
    BooleanFeature,
    ChamferFeature,
    ExtrudeFeature,
    Feature,
    FilletFeature,
    RevolveFeature,
    SketchFeature,
)


class FeatureTreeWidget(QWidget):
    """Displays origin planes, ordered parametric features, and sketch parameters."""

    PLANE_ROLE = Qt.ItemDataRole.UserRole + 1

    feature_selected = Signal(str)  # feature_id
    feature_suppressed_toggled = Signal(str, bool)  # feature_id, suppressed
    feature_deleted = Signal(str)  # feature_id
    rebuild_requested = Signal()
    feature_edit_requested = Signal(str)  # feature_id (double-click; the window opens sketches for editing)
    plane_sketch_requested = Signal(str)  # "XY" | "XZ" | "YZ" (double-click on an origin plane)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.tree = QTreeWidget(self)
        self.tree.setHeaderLabels(["Feature Tree", "Status"])
        self.tree.setColumnWidth(0, 185)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.itemClicked.connect(self._on_item_clicked)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tree.customContextMenuRequested.connect(self._on_context_menu)
        layout.addWidget(self.tree)

    def refresh(self, doc: PartDocument, build_result: BuildResult | None) -> None:
        selected_id = self.selected_feature_id()
        self.tree.clear()

        root = QTreeWidgetItem(self.tree, [doc.name, f"[{doc.units.display_unit.value}]"])
        root.setExpanded(True)

        planes_node = QTreeWidgetItem(root, ["Origin Planes", ""])
        for p_name in ("XY Plane", "XZ Plane", "YZ Plane"):
            p_item = QTreeWidgetItem(planes_node, [p_name, "Ref"])
            p_item.setData(0, self.PLANE_ROLE, p_name.split()[0])
            p_item.setToolTip(0, "Double-click to start a new sketch on this plane")
        planes_node.setExpanded(False)

        status_map = {s.feature_id: s for s in build_result.feature_statuses} if build_result else {}

        for feat in doc.features:
            prefix = self._feature_prefix(feat)
            st = status_map.get(feat.id)
            if feat.suppressed:
                badge = "Suppressed"
            elif st is None:
                badge = "Pending"
            elif st.success:
                badge = "OK"
            else:
                badge = "Error"

            item = QTreeWidgetItem(root, [f"{prefix} {feat.name}", badge])
            item.setData(0, Qt.ItemDataRole.UserRole, feat.id)

            if feat.suppressed:
                item.setForeground(0, QColor("#888888"))
                item.setForeground(1, QColor("#888888"))
            elif badge == "OK":
                item.setForeground(1, QColor("#66BB6A"))
            elif badge == "Error":
                item.setForeground(1, QColor("#EF5350"))
                if st:
                    item.setToolTip(1, st.message)

            if isinstance(feat, SketchFeature):
                for dim in feat.sketch.get_named_dimensions():
                    val = feat.sketch.get_dimension_value(dim.id)
                    if val is not None:
                        val_str = (
                            doc.units.format_length(val)
                            if hasattr(val, "mm")
                            else val.format()
                        )
                        child = QTreeWidgetItem(item, [f"  {dim.name}", val_str])
                        child.setData(0, Qt.ItemDataRole.UserRole, feat.id)
                item.setExpanded(True)

            if selected_id and feat.id == selected_id:
                self.tree.setCurrentItem(item)

    def _on_item_double_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        plane = item.data(0, self.PLANE_ROLE)
        if plane:
            self.plane_sketch_requested.emit(str(plane))
            return
        fid = item.data(0, Qt.ItemDataRole.UserRole)
        if fid:
            self.feature_edit_requested.emit(str(fid))

    def item_for_feature(self, feature_id: str) -> QTreeWidgetItem | None:
        """Top-level tree item of a feature (not its dimension children)."""
        root = self.tree.topLevelItem(0)
        if root is None:
            return None
        for i in range(root.childCount()):
            it = root.child(i)
            if it.data(0, Qt.ItemDataRole.UserRole) == feature_id:
                return it
        return None

    def selected_feature_id(self) -> str | None:
        item = self.tree.currentItem()
        if item is None:
            return None
        fid = item.data(0, Qt.ItemDataRole.UserRole)
        return str(fid) if fid else None

    def _on_item_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        fid = item.data(0, Qt.ItemDataRole.UserRole)
        if fid:
            self.feature_selected.emit(str(fid))

    def _on_context_menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        if item is None:
            return
        fid = item.data(0, Qt.ItemDataRole.UserRole)
        if not fid:
            return
        feature_id = str(fid)
        is_suppressed = item.text(1) == "Suppressed"

        menu = QMenu(self)
        act_toggle = QAction("Unsuppress Feature" if is_suppressed else "Suppress Feature", self)
        act_toggle.triggered.connect(lambda: self.feature_suppressed_toggled.emit(feature_id, not is_suppressed))
        menu.addAction(act_toggle)

        act_del = QAction("Delete Feature", self)
        act_del.triggered.connect(lambda: self.feature_deleted.emit(feature_id))
        menu.addAction(act_del)

        menu.addSeparator()
        act_rebuild = QAction("Rebuild All", self)
        act_rebuild.triggered.connect(self.rebuild_requested.emit)
        menu.addAction(act_rebuild)

        menu.exec(self.tree.viewport().mapToGlobal(pos))

    @staticmethod
    def _feature_prefix(feat: Feature) -> str:
        if isinstance(feat, SketchFeature):
            return "[Sketch]"
        if isinstance(feat, ExtrudeFeature):
            return "[Cut]" if feat.operation.value == "cut" else "[Extrude]"
        if isinstance(feat, RevolveFeature):
            return "[Revolve]"
        if isinstance(feat, FilletFeature):
            return "[Fillet]"
        if isinstance(feat, ChamferFeature):
            return "[Chamfer]"
        if isinstance(feat, BooleanFeature):
            return "[Boolean]"
        return "[Feature]"
