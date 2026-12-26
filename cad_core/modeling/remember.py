"""Finished work of slow features. Every change of the part rebuilds all of them, mostly with the same input as before."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCP.TopoDS import TopoDS_Shape

from cad_core.modeling import kernel_helper

T = TypeVar("T")


class Remembered(Generic[T]):
    """The last ``size`` results by the body they were made on and everything else that counts. An error is not remembered."""

    def __init__(self, size: int = 16) -> None:
        self._size = size
        self.known: OrderedDict[tuple, T] = OrderedDict()

    def get(self, body: TopoDS_Shape, rest: Hashable, work: Callable[[], T]) -> T:
        key = (hashlib.sha256(kernel_helper.as_text(body)).hexdigest(), rest)
        if key not in self.known:
            self.known[key] = work()
            if len(self.known) > self._size:
                self.known.popitem(last=False)
        self.known.move_to_end(key)
        return self.known[key]


def fresh_copy(shape: TopoDS_Shape) -> TopoDS_Shape:
    """Whoever gets a remembered shape may put a display mesh on it, which must not come back with the next one."""
    return BRepBuilderAPI_Copy(shape, True, False).Shape()
