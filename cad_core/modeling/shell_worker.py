"""The Shell in a process of its own: the kernel can crash on it, which would end the program and lose unsaved work.

``ask`` is the program's side, ``python -m cad_core.modeling.shell_worker`` the helper's. One helper is started for the
first Shell and answers all of them; it ends with the program, when its input closes. A question is one line of JSON and
the body as BRep text; an answer is a length and the hollow body, no bytes when there is none.
"""

from __future__ import annotations

import io
import json
import logging
import os
import struct
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from OCP.BRep import BRep_Builder
from OCP.BRepTools import BRepTools
from OCP.TopoDS import TopoDS_Shape

_log = logging.getLogger("cad3dprint.shell")
_READY = b"ready\n"
_helper: subprocess.Popen | None = None


class NoHelper(Exception):
    """The helper cannot be started on this computer."""


class HelperCrashed(Exception):
    """The kernel crashed on this question."""


def as_text(shape: TopoDS_Shape) -> bytes:
    text = io.BytesIO()
    BRepTools.Write_s(shape, text)
    return text.getvalue()


def _shape(text: bytes) -> TopoDS_Shape:
    shape = TopoDS_Shape()
    BRepTools.Read_s(shape, io.BytesIO(text), BRep_Builder())
    return shape


def _running() -> subprocess.Popen:
    global _helper
    if _helper is not None and _helper.poll() is None:
        return _helper
    root = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH", "")) if p)}
    try:
        _helper = subprocess.Popen(
            [sys.executable, "-m", __name__], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        raise NoHelper(str(exc)) from exc
    if _helper.stdout.readline() != _READY:  # type: ignore[union-attr]
        raise NoHelper("it ended while starting")
    return _helper


def ask(body: bytes, open_faces: Sequence[int], thickness_mm: float, *, kernel_ways: bool) -> TopoDS_Shape | None:
    """``shell_ops._try_shell`` in the helper. ``HelperCrashed`` when the kernel crashed, ``NoHelper`` when there is none."""
    helper = _running()
    head = json.dumps({"bytes": len(body), "open": list(open_faces), "thickness": thickness_mm, "kernel_ways": kernel_ways})
    try:
        helper.stdin.write(head.encode() + b"\n" + body)  # type: ignore[union-attr]
        helper.stdin.flush()  # type: ignore[union-attr]
        size = helper.stdout.read(8)  # type: ignore[union-attr]
        answer = helper.stdout.read(struct.unpack("<q", size)[0]) if len(size) == 8 else None  # type: ignore[union-attr]
    except OSError:
        answer = None
    if answer is None:
        _log.warning("The kernel crashed while making a Shell (code %s)", helper.wait())
        raise HelperCrashed
    return _shape(answer) if answer else None


def main() -> None:
    from cad_core.modeling.operations import get_indexed_faces
    from cad_core.modeling.shell_ops import _try_shell

    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # what the kernel prints must not get between the answers
    out.write(_READY)
    out.flush()
    while line := sys.stdin.buffer.readline():
        asked = json.loads(line)
        solid = _shape(sys.stdin.buffer.read(asked["bytes"]))
        faces = get_indexed_faces(solid)
        result = _try_shell(solid, [faces[i] for i in asked["open"]], asked["thickness"], asked["kernel_ways"])
        answer = b"" if result is None else as_text(result)
        out.write(struct.pack("<q", len(answer)) + answer)
        out.flush()


if __name__ == "__main__":
    main()
