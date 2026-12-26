"""Write a file whole or not at all: a full disk or a crash halfway never destroys the file that was there."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def replacing(path: Path) -> Iterator[Path]:
    """A new file beside ``path`` to write to; it takes the place of ``path`` once the block ends without an error."""
    path = path.resolve()  # a link stays a link
    handle, name = tempfile.mkstemp(prefix=".saving-", suffix=path.suffix, dir=path.parent)
    os.close(handle)
    part = Path(name)
    try:
        yield part
        if path.exists():
            part.chmod(path.stat().st_mode)
        elif os.name != "nt":
            mask = os.umask(0)
            os.umask(mask)
            part.chmod(0o666 & ~mask)  # as a file that was written directly
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
