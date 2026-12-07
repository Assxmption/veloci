"""Write files that may hold secrets: private permissions, atomic, no symlink tricks."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


class PrivatePathError(OSError):
    """The target path is a symlink or otherwise unsafe to write."""


def atomic_write_private(path: str | os.PathLike, text: str) -> None:
    """Write `text` to `path` (mode 0600) via a temp file + rename.

    Refuses to write through a symlink, so a planted link can't redirect the write.
    """
    target = Path(path)
    if target.is_symlink():
        raise PrivatePathError(f"refusing to write through a symlink: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, 0o600)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
