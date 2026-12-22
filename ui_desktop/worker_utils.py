"""Helpers for ending background ``QThread`` workers without freezing or crashing the UI."""

from __future__ import annotations

from PySide6.QtCore import QThread

# Workers that outlived their dialog. Destroying a running QThread aborts the process, so a reference is
# kept here until the thread has finished.
_DETACHED_WORKERS: set[QThread] = set()


def release_worker(worker: QThread | None, wait_ms: int = 3000) -> bool:
    """Let go of ``worker`` when its dialog closes; return ``True`` if it has already finished.

    Its signals are cut first, so a late result never reaches a closed dialog. A worker that is still
    running after ``wait_ms`` is detached from the dialog and kept alive until it ends by itself.
    Ask the worker to stop (its own cancel hook) before calling this.
    """
    if worker is None:
        return True
    worker.blockSignals(True)
    if worker.wait(wait_ms):
        return True
    worker.setParent(None)
    _DETACHED_WORKERS.add(worker)
    return False


def prune_detached_workers() -> int:
    """Drop references to detached workers that have finished; return how many still run."""
    for worker in list(_DETACHED_WORKERS):
        if worker.isFinished():
            _DETACHED_WORKERS.discard(worker)
    return len(_DETACHED_WORKERS)


def wait_for_detached_workers(wait_ms: int = 5000) -> bool:
    """Give detached workers time to end at application exit; ``True`` when none is left."""
    for worker in list(_DETACHED_WORKERS):
        worker.wait(wait_ms)
    return prune_detached_workers() == 0
