"""Hide / Show of a body with its tick box in Feature History.

The tick box used to rebuild the whole tree while Qt was still busy with the ticked row. The row was deleted under it, and
Python crashed (segmentation fault).
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
import shiboken6
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionViewItem

from cad_core import create_mounting_bracket_document
from ui_desktop.app import create_application
from ui_desktop.main_window import CadMainWindow


@pytest.fixture()
def win():
    create_application([])
    window = CadMainWindow(init_vtk=False)
    window.resize(1400, 900)
    window.show()
    window.load_document(create_mounting_bracket_document())
    QApplication.processEvents()
    yield window
    window.close()


def test_hiding_a_body_keeps_its_row_in_the_tree(win):
    """Checked without the tick box, so that the old code fails here instead of crashing Python."""
    name = win.displayed_body_names()[0]
    row = win.feature_tree.body_item(name)
    shown_colour = row.foreground(0)
    for visible, badge, state in ((False, "Hidden", Qt.CheckState.Unchecked), (True, "Shown", Qt.CheckState.Checked)):
        win.set_body_visible(name, visible)
        assert shiboken6.isValid(row), "the row was deleted: a crash when Qt is still using it"
        assert win.feature_tree.body_item(name) is row
        assert (row.text(1), row.checkState(0)) == (badge, state)
        assert win.viewport.model_drawn is visible
        assert (row.foreground(0) == shown_colour) is visible, "a hidden body is grey"


def test_clicking_the_tick_box_hides_and_shows_the_body(win):
    name = win.displayed_body_names()[0]
    tree = win.feature_tree.tree
    row = win.feature_tree.body_item(name)
    tree.scrollToItem(row)
    option = QStyleOptionViewItem()
    option.initFrom(tree)
    option.rect = tree.visualItemRect(row)
    option.features = QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
    box = tree.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, tree)
    for click in range(6):
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(box.center()))
        QApplication.processEvents()
        hidden = click % 2 == 0
        assert (name in win.hidden_bodies) is hidden
        assert win.viewport.model_drawn is not hidden
        assert win.feature_tree.body_item(name).text(1) == ("Hidden" if hidden else "Shown")


def test_a_hidden_body_stays_hidden_when_the_tree_is_rebuilt(win):
    name = win.displayed_body_names()[0]
    win.set_body_visible(name, False)
    win.rebuild_document()
    row = win.feature_tree.body_item(name)
    assert row.text(1) == "Hidden" and row.checkState(0) == Qt.CheckState.Unchecked
    assert not win.viewport.model_drawn
