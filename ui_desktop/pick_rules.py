"""What the open tool can use of the part, for the picking of the 3D view."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from cad_core.modeling.planes import SketchPlane
from cad_core.sketch.areas import Area


def _anything(_kind: str, _index: int) -> bool:
    return True


@dataclass(frozen=True, slots=True)
class PickRule:
    """``usable("face" | "edge", index)``; ``needs``: what the tool wants, in words ("a flat face"), shown over something it cannot
    use. ``near``: a usable face close to the mouse will do. ``rims``: see ``things_under``. ``sketches``: finished sketches too."""

    usable: Callable[[str, int], bool] = _anything
    needs: str = ""
    near: bool = False
    rims: tuple[tuple[tuple[int, ...], tuple[int, ...], bool], ...] = ()
    sketches: bool = False


@dataclass(frozen=True, slots=True)
class FlatArea:
    """A closed area of a finished sketch that nothing is made of yet."""

    feature_id: str
    name: str
    plane: SketchPlane
    area: Area
    triangles: np.ndarray  # (N, 3, 3) world mm
