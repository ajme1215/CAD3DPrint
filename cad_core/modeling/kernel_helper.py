"""Risky kernel work in a process of its own: Shell, Fillet and Chamfer.

The kernel can crash on these or never come back, which would end or freeze the program and lose unsaved work. Here only
the helper is lost. ``ask`` is the program's side, ``python -m cad_core.modeling.kernel_helper`` the helper's. One helper
is started for the first question and answers all of them; it ends with the program, when its input closes. A question is
one line of JSON and the body as BRep text; an answer is a length and the new body, no bytes when there is none.
"""

from __future__ import annotations

import io
import json
import logging
import os
import struct
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from OCP.BRep import BRep_Builder
from OCP.BRepTools import BRepTools
from OCP.TopoDS import TopoDS_Shape

_log = logging.getLogger("cad3dprint.kernel")
_READY = b"ready\n"
#: Seconds after which the kernel will not come back in any useful time
LIMIT_S = 30.0
_helper: subprocess.Popen | None = None
_one_at_a_time = threading.Lock()


class NoHelper(Exception):
    """The helper cannot be started on this computer."""


class HelperCrashed(Exception):
    """The kernel crashed on this question."""


class TookTooLong(HelperCrashed):
    """The kernel did not come back within ``LIMIT_S``."""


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


def ask(job: str, body: bytes, picked: Sequence[int], size_mm: float, **more: Any) -> TopoDS_Shape | None:
    """One of ``_jobs`` in the helper, on the faces or edges ``picked`` (``get_indexed_*`` order) of ``body``.

    ``HelperCrashed`` when the kernel crashed or took too long, ``NoHelper`` when there is no helper."""
    with _one_at_a_time:
        helper = _running()
        head = json.dumps({"job": job, "bytes": len(body), "picked": list(picked), "size_mm": size_mm, "more": more})
        late = threading.Event()
        watch = threading.Timer(LIMIT_S, lambda: (late.set(), helper.kill()))
        watch.daemon = True
        watch.start()
        try:
            helper.stdin.write(head.encode() + b"\n" + body)  # type: ignore[union-attr]
            helper.stdin.flush()  # type: ignore[union-attr]
            size = helper.stdout.read(8)  # type: ignore[union-attr]
            answer = helper.stdout.read(struct.unpack("<q", size)[0]) if len(size) == 8 else None  # type: ignore[union-attr]
        except OSError:
            answer = None
        finally:
            watch.cancel()
        if answer is None:
            code = helper.wait()
            _log.warning("The kernel %s on a %s (code %s)", "took too long" if late.is_set() else "crashed", job, code)
            raise TookTooLong if late.is_set() else HelperCrashed
    return _shape(answer) if answer else None


def _jobs() -> dict[str, Any]:
    from cad_core.modeling import operations, shell_ops

    def shell(solid, picked, size_mm, care):
        faces = operations.get_indexed_faces(solid)
        return shell_ops._try_shell(solid, [faces[i] for i in picked], size_mm, care)

    def blend(shape, picked, size_mm, fillet):
        edges = operations.get_indexed_edges(shape)
        make = operations.BRepFilletAPI_MakeFillet if fillet else operations.BRepFilletAPI_MakeChamfer
        return operations._try_blend(make, shape, [edges[i] for i in picked], size_mm)

    return {"shell": shell, "blend": blend}


def main() -> None:
    jobs = _jobs()
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # what the kernel prints must not get between the answers
    out.write(_READY)
    out.flush()
    while line := sys.stdin.buffer.readline():
        asked = json.loads(line)
        body = _shape(sys.stdin.buffer.read(asked["bytes"]))
        result = jobs[asked["job"]](body, asked["picked"], asked["size_mm"], **asked["more"])
        answer = b"" if result is None else as_text(result)
        out.write(struct.pack("<q", len(answer)) + answer)
        out.flush()


if __name__ == "__main__":
    main()
