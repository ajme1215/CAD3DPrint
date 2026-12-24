"""Photos from disk. OpenCV on Windows cannot open a path with letters such as é or 図, so Python reads the file."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path) -> np.ndarray | None:
    """The picture as BGR, turned as the camera held it; ``None`` when the file is missing or is no picture."""
    try:
        data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_png(path: str | Path, image: np.ndarray) -> None:
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"The picture for {path} could not be made")
    Path(path).write_bytes(data.tobytes())
