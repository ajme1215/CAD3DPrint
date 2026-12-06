"""Generic, GUI-free linear undo/redo history of immutable state snapshots.

Shared by the paper-sketch review dialog (``sketch_ingest.editing.EditHistory``), the interactive sketch
editor (``cad_core.sketch.editor.SketchEditSession``) and the main window's document history.
"""

from __future__ import annotations

from collections import deque
from typing import Generic, TypeVar

UNDO_LIMIT: int = 100

T = TypeVar("T")


def _label_of(state: object) -> str:
    return str(getattr(state, "label", "") or "")


class UndoHistory(Generic[T]):
    """Linear undo/redo history of committed snapshots, capped at ``limit`` undo steps.

    ``commit`` is called *after* each edit with the new state; the previous current state becomes
    undoable and the redo branch is discarded. Committing a state equal to the current one is a no-op,
    so snapshots must implement value equality (frozen dataclasses do; exclude labels from comparison).
    When more than ``limit`` steps exist, the oldest are dropped first. A snapshot's optional ``label``
    attribute names the edit that produced it (shown as "Undo <label>").
    """

    def __init__(self, initial: T | None = None, *, limit: int = UNDO_LIMIT) -> None:
        if limit < 1:
            raise ValueError("Undo history limit must be >= 1")
        self._limit = int(limit)
        self._undo: deque[T] = deque(maxlen=self._limit)
        self._redo: list[T] = []
        self._current: T | None = initial

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def current(self) -> T | None:
        return self._current

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_depth(self) -> int:
        return len(self._undo)

    @property
    def redo_depth(self) -> int:
        return len(self._redo)

    @property
    def undo_label(self) -> str:
        """Label of the edit that ``undo`` would revert."""
        return _label_of(self._current) if (self._undo and self._current is not None) else ""

    @property
    def redo_label(self) -> str:
        """Label of the edit that ``redo`` would re-apply."""
        return _label_of(self._redo[-1]) if self._redo else ""

    def reset(self, state: T | None) -> None:
        self._undo.clear()
        self._redo.clear()
        self._current = state

    def commit(self, state: T) -> bool:
        if self._current is not None and state == self._current:
            return False
        if self._current is not None:
            self._undo.append(self._current)
        self._current = state
        self._redo.clear()
        return True

    def undo(self) -> T | None:
        if not self._undo or self._current is None:
            return None
        self._redo.append(self._current)
        self._current = self._undo.pop()
        return self._current

    def redo(self) -> T | None:
        if not self._redo or self._current is None:
            return None
        self._undo.append(self._current)
        self._current = self._redo.pop()
        return self._current
