"""Feature history tree dock widget."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import QHeaderView, QMenu, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from cad_core.modeling.document import BuildResult, PartDocument
from cad_core.modeling.feature_edit import kind_of
from cad_core.modeling.features import (
    BooleanFeature,
    ChamferFeature,
    ExtrudeFeature,
    Feature,
    FilletFeature,
    HoleFeature,
    PlaneFeature,
    RevolveFeature,
    SketchFeature,
    TextFeature,
    ThreadFeature,
)
from cad_core.modeling.tool_edit import TOOL_KINDS
from ui_desktop.sketch_ui import command_icon

#: Feature kinds that open the feature panel on double-click / Edit Feature... (Phase 3B; run 2: hole / fillet /
#: chamfer)
EDITABLE_KINDS = ("extrude", "revolve", "hole", "fillet", "chamfer", *TOOL_KINDS)

#: What each kind of step is called and which icon it has
STEP_WORDS = {
    "sketch": ("Sketch", "sketch"), "extrude": ("Extrude", "extrude"), "cut": ("Cut", "cut"), "revolve": ("Revolve", "revolve"),
    "hole": ("Hole", "hole"), "fillet": ("Fillet", "solid_fillet"), "chamfer": ("Chamfer", "solid_chamfer"), "boolean": ("Combine", "boolean"),
    "measure": ("Measure", "measure"), "mirror": ("Mirror", "mirror_body"), "linear_pattern": ("Pattern", "linear_pattern_body"),
    "circular_pattern": ("Pattern", "circular_pattern_body"), "shell": ("Shell", "shell"), "plane": ("Plane", "plane"),
    "text": ("Text", "text"), "thread": ("Thread", "thread"), "move": ("Move", "move"),
}


class FeatureTreeWidget(QWidget):
    """Displays origin planes, ordered parametric features, and sketch parameters."""

    PLANE_ROLE = Qt.ItemDataRole.UserRole + 1
    BODY_ROLE = Qt.ItemDataRole.UserRole + 2
    WORD_ROLE = Qt.ItemDataRole.UserRole + 4  # "Sketch" | "Cut" | ...: what the step is, in a word
    KIND_ROLE = Qt.ItemDataRole.UserRole + 3  # "sketch" | "extrude" | "revolve" | "hole" | ... (top-level features)

    feature_selected = Signal(str)  # feature_id
    feature_suppressed_toggled = Signal(str, bool)  # feature_id, suppressed
    feature_deleted = Signal(str)  # feature_id
    rebuild_requested = Signal()
    feature_edit_requested = Signal(str)  # feature_id (double-click / Edit Feature: sketches and solid features)
    plane_sketch_requested = Signal(str)  # "XY" | "XZ" | "YZ" (double-click on an origin plane) or the id of an offset plane
    body_visibility_toggled = Signal(str, bool)  # body name, visible
    sketch_visibility_toggled = Signal(str, bool)  # sketch feature id, visible

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.tree = QTreeWidget(self)
        self.tree.setHeaderLabels(["Step", "Status"])
        self.tree.setIndentation(14)
        self.tree.setIconSize(QSize(18, 18))
        header = self.tree.header()  # the names take the room there is, the sizes are never cut off
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(40)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.itemClicked.connect(self._on_item_clicked)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tree.customContextMenuRequested.connect(self._on_context_menu)
        self.tree.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.tree)
        self._loading = False
        self._hidden_sketches: set[str] = set()

    def refresh(
        self,
        doc: PartDocument,
        build_result: BuildResult | None,
        *,
        hidden_bodies: set[str] | frozenset[str] = frozenset(),
        hidden_sketches: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        self._loading = True
        try:
            self._refresh(doc, build_result, set(hidden_bodies), set(hidden_sketches))
        finally:
            self._loading = False

    def _refresh(self, doc: PartDocument, build_result: BuildResult | None, hidden_bodies: set[str], hidden_sketches: set[str]) -> None:
        selected_id = self.selected_feature_id()
        self._hidden_sketches = set(hidden_sketches)
        self.tree.clear()

        root = QTreeWidgetItem(self.tree, [doc.name, f"[{doc.units.display_unit.value}]"])
        root.setExpanded(True)

        planes_node = QTreeWidgetItem(root, ["Origin Planes", ""])
        for p_name in ("XY Plane", "XZ Plane", "YZ Plane"):
            p_item = QTreeWidgetItem(planes_node, [p_name, ""])
            p_item.setData(0, self.PLANE_ROLE, p_name.split()[0])
            p_item.setToolTip(0, "Double-click to start a new sketch on this plane")
        planes_node.setExpanded(False)

        # Bodies shown in the viewport: tick box (or right-click) = Show / Hide
        bodies = self.displayed_bodies(build_result)
        if bodies:
            bodies_node = QTreeWidgetItem(root, ["Bodies", ""])
            for name in bodies:
                hidden = name in hidden_bodies
                b_item = QTreeWidgetItem(bodies_node, [name, ""])
                b_item.setData(0, self.BODY_ROLE, name)
                b_item.setFlags(b_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                b_item.setToolTip(0, "Tick to show, untick to hide this body (right-click: Hide / Show)")
                self._mark_body(b_item, visible=not hidden)
            bodies_node.setExpanded(True)

        status_map = {s.feature_id: s for s in build_result.feature_statuses} if build_result else {}

        for feat in doc.features:
            st = status_map.get(feat.id)
            warning = str(getattr(st, "warning", "") or "") if st is not None else ""
            if feat.suppressed:
                badge = "Off"
            elif st is None:
                badge = "Pending"
            elif st.success:
                badge = "Warning" if warning else "OK"
            else:
                badge = "Error"

            hidden_sk = isinstance(feat, (SketchFeature, PlaneFeature)) and feat.id in hidden_sketches
            item = QTreeWidgetItem(root, [feat.name + (" (hidden)" if hidden_sk else ""), badge])
            word, icon = self._what_it_is(feat)
            item.setIcon(0, command_icon(icon))
            item.setData(0, self.WORD_ROLE, word)
            item.setData(0, Qt.ItemDataRole.UserRole, feat.id)
            item.setData(0, self.KIND_ROLE, self.feature_kind(feat))
            if self.feature_kind(feat) in EDITABLE_KINDS:
                item.setToolTip(0, f"{word}: double-click to edit")
            else:
                item.setToolTip(0, word)

            if feat.suppressed:
                item.setForeground(0, QColor("#7F8A99"))
                item.setForeground(1, QColor("#7F8A99"))
            elif badge == "OK":
                item.setForeground(1, QColor("#6CCB7F"))
            elif badge == "Error":
                item.setForeground(1, QColor("#F0706A"))
                if st:
                    item.setToolTip(1, st.message + (f"\n{warning}" if warning else ""))
            elif badge == "Warning":
                item.setForeground(1, QColor("#F2B457"))
                item.setToolTip(1, warning)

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

            measured = build_result.measurements.get(feat.id) if build_result else None
            for row in measured.rows if measured is not None else ():
                child = QTreeWidgetItem(item, [f"  {row.label}", row.format(doc.units)])
                child.setData(0, Qt.ItemDataRole.UserRole, feat.id)
            if measured is not None:
                item.setExpanded(True)

            if isinstance(feat, TextFeature):
                child = QTreeWidgetItem(item, [f"  \"{feat.text}\"", "Cut" if feat.cut else "Raised"])
                child.setData(0, Qt.ItemDataRole.UserRole, feat.id)
                item.setExpanded(True)

            if isinstance(feat, ThreadFeature):
                where = "" if feat.face is None else "In a hole" if feat.face.inside else "On a rod"
                child = QTreeWidgetItem(item, [f"  {feat.size}", where])
                child.setData(0, Qt.ItemDataRole.UserRole, feat.id)
                item.setExpanded(True)

            if selected_id and feat.id == selected_id:
                self.tree.setCurrentItem(item)

    @staticmethod
    def displayed_bodies(build_result: BuildResult | None) -> list[str]:
        """Names of the bodies the viewport shows: the active body, or all bodies when they were fused."""
        if build_result is None or build_result.shape is None:
            return []
        same = [n for n, shp in build_result.bodies.items() if shp.IsSame(build_result.shape)]
        return same or list(build_result.bodies)

    def body_item(self, name: str) -> QTreeWidgetItem | None:
        root = self.tree.topLevelItem(0)
        if root is None:
            return None
        for i in range(root.childCount()):
            node = root.child(i)
            for j in range(node.childCount()):
                it = node.child(j)
                if it.data(0, self.BODY_ROLE) == name:
                    return it
        return None

    @staticmethod
    def _mark_body(item: QTreeWidgetItem, visible: bool) -> None:
        item.setText(1, "Shown" if visible else "Hidden")
        item.setCheckState(0, Qt.CheckState.Checked if visible else Qt.CheckState.Unchecked)
        item.setData(0, Qt.ItemDataRole.ForegroundRole, None if visible else QColor("#7F8A99"))

    def show_body_state(self, name: str, visible: bool) -> None:
        """Mark a body as shown or hidden in its existing row.

        Called while Qt is still handling the tick box of that row, so the tree must not be rebuilt here: that deletes the
        row under Qt and crashes the program.
        """
        item = self.body_item(name)
        if item is None:
            return
        self._loading = True
        try:
            self._mark_body(item, visible)
        finally:
            self._loading = False

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._loading or column != 0:
            return
        name = item.data(0, self.BODY_ROLE)
        if name:
            self.body_visibility_toggled.emit(str(name), item.checkState(0) == Qt.CheckState.Checked)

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

    def step_text(self, feature_id: str) -> tuple[str, str] | None:
        """(what it is, its name) of the row of a feature: ("Hole", "Hole 1"). The first is its icon and its tooltip."""
        item = self.item_for_feature(feature_id)
        return None if item is None else (str(item.data(0, self.WORD_ROLE)), item.text(0))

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
        menu = self.context_menu_for(item)
        if menu is not None:
            menu.exec(self.tree.viewport().mapToGlobal(pos))

    def context_menu_for(self, item: QTreeWidgetItem) -> QMenu | None:
        """The right-click menu of a tree item (bodies: Hide / Show; features: suppress, delete, ...)."""
        body = item.data(0, self.BODY_ROLE)
        if body:
            menu = QMenu(self)
            shown = item.checkState(0) == Qt.CheckState.Checked
            act = QAction("Hide Body" if shown else "Show Body", menu)
            act.triggered.connect(lambda: self.body_visibility_toggled.emit(str(body), not shown))
            menu.addAction(act)
            return menu
        fid = item.data(0, Qt.ItemDataRole.UserRole)
        if not fid:
            return None
        feature_id = str(fid)
        is_suppressed = item.text(1) == "Off"

        menu = QMenu(self)
        if item.data(0, self.KIND_ROLE) in EDITABLE_KINDS:
            act_edit = QAction("Edit Feature...", menu)
            act_edit.triggered.connect(lambda: self.feature_edit_requested.emit(feature_id))
            menu.addAction(act_edit)
            menu.addSeparator()
        is_plane = item.data(0, self.KIND_ROLE) == "plane"
        if is_plane:
            act_sketch = QAction("New Sketch on This Plane", menu)
            act_sketch.setEnabled(not is_suppressed)
            act_sketch.triggered.connect(lambda: self.plane_sketch_requested.emit(feature_id))
            menu.addAction(act_sketch)
        if item.data(0, self.KIND_ROLE) == "sketch" or is_plane:
            hidden = feature_id in self._hidden_sketches
            word = "Plane" if is_plane else "Sketch"
            act_vis = QAction(f"Show {word}" if hidden else f"Hide {word}", menu)
            act_vis.triggered.connect(lambda: self.sketch_visibility_toggled.emit(feature_id, hidden))
            menu.addAction(act_vis)
            menu.addSeparator()
        act_toggle = QAction("Switch On" if is_suppressed else "Switch Off", self)
        act_toggle.triggered.connect(lambda: self.feature_suppressed_toggled.emit(feature_id, not is_suppressed))
        menu.addAction(act_toggle)

        act_del = QAction("Delete", self)
        act_del.triggered.connect(lambda: self.feature_deleted.emit(feature_id))
        menu.addAction(act_del)

        menu.addSeparator()
        act_rebuild = QAction("Rebuild All", self)
        act_rebuild.triggered.connect(self.rebuild_requested.emit)
        menu.addAction(act_rebuild)
        return menu

    @staticmethod
    def feature_kind(feat: Feature) -> str:
        """"sketch" / "extrude" / "revolve" / "hole" / "fillet" / "chamfer" / "boolean"."""
        return {
            SketchFeature: "sketch",
            ExtrudeFeature: "extrude",
            RevolveFeature: "revolve",
            HoleFeature: "hole",
            FilletFeature: "fillet",
            ChamferFeature: "chamfer",
            BooleanFeature: "boolean",
        }.get(type(feat)) or kind_of(feat) or "feature"

    @classmethod
    def _what_it_is(cls, feat: Feature) -> tuple[str, str]:
        """(word, icon) of a step."""
        kind = cls.feature_kind(feat)
        if isinstance(feat, ExtrudeFeature) and feat.operation.value == "cut":
            kind = "cut"
        return STEP_WORDS.get(kind, ("Step", "body"))
