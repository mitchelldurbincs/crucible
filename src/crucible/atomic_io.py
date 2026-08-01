"""Atomic file-write helpers.

Shared by checkpoint.py (the trainer's direct checkpoint path) and
storage/filesystem.py (the ModelStore backend), which both rely on
write-to-temp-then-rename so readers never observe partial files, and used
throughout the orchestrator for every file that outlives the process
(loop/eval/frontend stats, best-model metadata, and the promoted model).

Guarantees provided by :func:`atomic_write`:

* **Concurrent readers** never see a partial file. A reader opening the
  destination at any moment gets either the complete previous contents or
  the complete new contents, because the destination is only ever touched
  by ``os.replace``.
* **Crash durability.** The temp file's contents are fsynced before the
  rename, and (on POSIX) the containing directory is fsynced after it, so
  a crash or power loss cannot leave the new name pointing at data that
  never reached the disk. Without the first fsync the rename can be
  persisted while the bytes are still in the page cache, which surfaces as
  a file that exists, has the right name, and is empty or truncated.
* **Permissions are preserved.** An existing destination keeps its mode; a
  new destination gets ``0o666 & ~umask``, exactly what ``open(dest, "w")``
  would have produced. This matters because several of these files are read
  by other processes (the web frontend reads stats.json), and the temp file
  ``tempfile.mkstemp`` hands us is ``0600``.
"""

import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Callable


def _default_file_mode() -> int:
    """The mode ``open(path, "w")`` would create a new file with.

    There is no syscall to read the umask without setting it, so this
    briefly sets and restores it. The window is two syscalls wide and only
    matters if another thread creates a file inside it.
    """
    umask = os.umask(0o022)
    os.umask(umask)
    return 0o666 & ~umask


def _fsync_path(path: str) -> None:
    """Flush a written file's contents to disk."""
    fd = os.open(path, os.O_WRONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_directory(directory: Path) -> None:
    """Flush a rename into the directory itself (POSIX only).

    Windows has no equivalent -- opening a directory raises there -- so the
    rename's durability is left to the filesystem.
    """
    if os.name == "nt":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(dest: Path, write: Callable[[str], None]) -> None:
    """Write to a temp file in dest's directory, then atomically rename onto dest.

    The ``write`` callback receives the temp file path to write into. On any
    failure the temp file is removed and the exception re-raised, leaving any
    existing ``dest`` untouched.

    See the module docstring for the atomicity, durability, and permission
    guarantees.
    """
    # The temp file must live in dest's directory: os.replace is only atomic
    # within a single filesystem.
    mode = stat.S_IMODE(dest.stat().st_mode) if dest.exists() else _default_file_mode()
    temp_fd, temp_path = tempfile.mkstemp(suffix=dest.suffix, dir=dest.parent)
    os.close(temp_fd)
    try:
        write(temp_path)
        # mkstemp creates at 0600; restore the mode the destination should
        # have before it becomes visible under dest's name.
        os.chmod(temp_path, mode)
        _fsync_path(temp_path)
        os.replace(temp_path, dest)
    except Exception:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise
    _fsync_directory(dest.parent)


def atomic_copy(src: Path, dest: Path) -> None:
    """Copy ``src`` over ``dest`` atomically (temp copy in dest's directory).

    ``dest``'s permissions follow the same rule as :func:`atomic_write` --
    an existing destination keeps its mode rather than inheriting ``src``'s.
    """
    atomic_write(dest, lambda temp_path: shutil.copy2(src, temp_path))
