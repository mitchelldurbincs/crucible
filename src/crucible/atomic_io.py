"""Atomic file-write helpers.

Shared by checkpoint.py (the trainer's direct checkpoint path) and
storage/filesystem.py (the ModelStore backend), which both rely on
write-to-temp-then-rename so readers never observe partial files.
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable


def atomic_write(dest: Path, write: Callable[[str], None]) -> None:
    """Write to a temp file in dest's directory, then atomically rename onto dest.

    The ``write`` callback receives the temp file path to write into. On any
    failure the temp file is removed and the exception re-raised, leaving any
    existing ``dest`` untouched.

    The temp file's contents are fsynced before the rename: ``os.replace`` makes
    the *name* change atomic, but without the fsync a machine crash shortly after
    can leave the renamed file empty or partial. Readers of ``dest`` therefore
    never observe a partial write, even across a power loss.
    """
    temp_fd, temp_path = tempfile.mkstemp(suffix=dest.suffix, dir=dest.parent)
    os.close(temp_fd)
    try:
        write(temp_path)
        _fsync_file(temp_path)
        os.replace(temp_path, dest)
        _fsync_dir(dest.parent)
    except BaseException:
        # BaseException, not Exception: KeyboardInterrupt is the single most
        # likely interruption of a write here (the orchestrator installs a SIGINT
        # handler and operators stop runs with Ctrl-C), and it does not derive
        # from Exception. Catching only Exception leaks one temp file into the
        # data directory per interrupted write.
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise


def atomic_copy(src: Path, dest: Path) -> None:
    """Copy ``src`` over ``dest`` atomically (temp copy in dest's directory)."""

    def copy_into(temp_path: str) -> None:
        shutil.copy2(src, temp_path)

    atomic_write(dest, copy_into)


def _fsync_file(path: str) -> None:
    """Flush a written file's contents to stable storage."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    """Flush a directory entry so the rename itself survives a crash.

    Best-effort: directory fsync is not supported on every platform (notably
    Windows, where opening a directory raises), and failing to durably record
    the rename is strictly less bad than failing the write.
    """
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
