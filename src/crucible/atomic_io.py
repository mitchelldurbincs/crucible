"""Atomic file-write helpers.

Write-to-temp-then-rename so readers never observe partial files. Used by
the orchestrator's own persistence (stats JSON files, best-model promotion)
and by host repos (Cartridge2's checkpoint.py and storage/filesystem.py).
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable


def atomic_write(dest: Path, write: Callable[[str], object]) -> None:
    """Write to a temp file in dest's directory, then atomically rename onto dest.

    The ``write`` callback receives the temp file path to write into (its
    return value is ignored). On any failure the temp file is removed and the
    exception re-raised, leaving any existing ``dest`` untouched.
    """
    # The ".tmp" suffix keeps in-flight temps out of globs matching dest's
    # extension (e.g. a frontend scanning data_dir/*.json).
    temp_fd, temp_path = tempfile.mkstemp(suffix=dest.suffix + ".tmp", dir=dest.parent)
    os.close(temp_fd)
    try:
        # mkstemp creates the file 0600; match open()'s umask-default mode so
        # readers running as another user keep access to the renamed file.
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(temp_path, 0o666 & ~umask)
        write(temp_path)
        os.replace(temp_path, dest)
    except Exception:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise


def atomic_copy(src: Path, dest: Path) -> None:
    """Copy ``src`` over ``dest`` atomically (temp copy in dest's directory)."""
    atomic_write(dest, lambda temp_path: shutil.copy2(src, temp_path))
