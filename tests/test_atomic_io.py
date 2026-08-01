"""Tests for atomic_io: write-to-temp-then-rename must never expose partials.

Written TDD-first against the public surface of Cartridge2's
``trainer.atomic_io`` (``atomic_write``, ``atomic_copy``) before the module
was copied into crucible.
"""

import os
import stat
from pathlib import Path

import pytest

from crucible import atomic_io
from crucible.atomic_io import atomic_copy, atomic_write


def entries(directory: Path) -> set[str]:
    """Names present in a directory -- catches stray temp files."""
    return {p.name for p in directory.iterdir()}


class TestAtomicWrite:
    def test_creates_new_file_with_complete_content(self, tmp_path):
        dest = tmp_path / "out.txt"
        atomic_write(dest, lambda temp: Path(temp).write_text("payload"))
        assert dest.read_text() == "payload"
        assert entries(tmp_path) == {"out.txt"}  # temp renamed away, no strays

    def test_replaces_existing_file_with_complete_content(self, tmp_path):
        dest = tmp_path / "out.txt"
        dest.write_text("old")
        atomic_write(dest, lambda temp: Path(temp).write_text("new content"))
        assert dest.read_text() == "new content"
        assert entries(tmp_path) == {"out.txt"}

    def test_dest_never_observably_partial_during_write(self, tmp_path):
        # Mid-write, dest must still serve the complete OLD content; the new
        # bytes only ever appear at dest whole, via the final rename.
        dest = tmp_path / "out.txt"
        dest.write_text("old")
        observed = []

        def write(temp: str) -> None:
            # Temp lives in dest's directory (same filesystem), which is what
            # makes the concluding os.replace atomic.
            assert Path(temp).parent == dest.parent
            Path(temp).write_text("new content, written incrementally")
            observed.append(dest.read_text())

        atomic_write(dest, write)
        assert observed == ["old"]
        assert dest.read_text() == "new content, written incrementally"

    def test_writer_exception_leaves_dest_untouched_and_no_temps(self, tmp_path):
        dest = tmp_path / "out.txt"
        dest.write_text("old")

        def write(temp: str) -> None:
            Path(temp).write_text("half-written garbage")
            raise RuntimeError("disk full")

        with pytest.raises(RuntimeError, match="disk full"):
            atomic_write(dest, write)
        assert dest.read_text() == "old"
        assert entries(tmp_path) == {"out.txt"}

    def test_contents_are_fsynced_before_the_rename(self, tmp_path, monkeypatch):
        # Ordering is the whole point: fsync after os.replace would leave a
        # window where the new name is durable but its contents are not, so
        # a power loss yields a correctly-named empty file.
        order = []
        real_fsync, real_replace = os.fsync, os.replace
        monkeypatch.setattr(
            atomic_io.os, "fsync", lambda fd: order.append("fsync") or real_fsync(fd)
        )
        monkeypatch.setattr(
            atomic_io.os,
            "replace",
            lambda a, b: order.append("replace") or real_replace(a, b),
        )
        dest = tmp_path / "out.txt"

        atomic_write(dest, lambda temp: Path(temp).write_text("payload"))

        assert order[0] == "fsync"
        assert "replace" in order
        assert order.index("fsync") < order.index("replace")
        assert dest.read_text() == "payload"

    def test_writer_exception_on_new_dest_leaves_nothing_behind(self, tmp_path):
        dest = tmp_path / "out.txt"

        def write(temp: str) -> None:
            Path(temp).write_text("doomed")
            raise OSError("boom")

        with pytest.raises(OSError, match="boom"):
            atomic_write(dest, write)
        assert not dest.exists()
        assert entries(tmp_path) == set()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
class TestPermissions:
    """A destination must not silently become owner-only.

    mkstemp creates its temp file 0600, so without an explicit chmod every
    atomic_write would downgrade the file it replaces -- which breaks any
    other process reading these files (the web frontend reads stats.json).
    """

    def test_existing_dest_keeps_its_mode(self, tmp_path):
        dest = tmp_path / "out.txt"
        dest.write_text("old")
        os.chmod(dest, 0o644)

        atomic_write(dest, lambda temp: Path(temp).write_text("new"))

        assert stat.S_IMODE(dest.stat().st_mode) == 0o644

    def test_unusual_dest_mode_is_preserved(self, tmp_path):
        dest = tmp_path / "out.txt"
        dest.write_text("old")
        os.chmod(dest, 0o640)

        atomic_write(dest, lambda temp: Path(temp).write_text("new"))

        assert stat.S_IMODE(dest.stat().st_mode) == 0o640

    def test_new_dest_matches_plain_open(self, tmp_path):
        # A file created by atomic_write must land on the same mode that
        # open(dest, "w") would have produced, so switching a writer over to
        # atomic_write never changes who can read the result.
        reference = tmp_path / "reference.txt"
        with open(reference, "w") as f:
            f.write("x")
        dest = tmp_path / "out.txt"

        atomic_write(dest, lambda temp: Path(temp).write_text("x"))

        assert stat.S_IMODE(dest.stat().st_mode) == stat.S_IMODE(
            reference.stat().st_mode
        )

    def test_atomic_copy_uses_dest_mode_not_source_mode(self, tmp_path):
        # atomic_write and atomic_copy must agree; copy2 would otherwise
        # carry the source's mode across.
        src = tmp_path / "src.bin"
        src.write_bytes(b"payload")
        os.chmod(src, 0o600)
        dest = tmp_path / "dest.bin"
        dest.write_bytes(b"stale")
        os.chmod(dest, 0o644)

        atomic_copy(src, dest)

        assert stat.S_IMODE(dest.stat().st_mode) == 0o644


class TestAtomicCopy:
    def test_copies_content_over_existing_dest(self, tmp_path):
        src = tmp_path / "src.bin"
        src.write_bytes(b"\x00\x01payload")
        dest = tmp_path / "dest.bin"
        dest.write_bytes(b"stale")
        atomic_copy(src, dest)
        assert dest.read_bytes() == b"\x00\x01payload"
        assert src.read_bytes() == b"\x00\x01payload"  # source untouched
        assert entries(tmp_path) == {"src.bin", "dest.bin"}

    def test_missing_source_leaves_dest_untouched_and_no_temps(self, tmp_path):
        src = tmp_path / "missing.bin"
        dest = tmp_path / "dest.bin"
        dest.write_bytes(b"stale")
        with pytest.raises(FileNotFoundError):
            atomic_copy(src, dest)
        assert dest.read_bytes() == b"stale"
        assert entries(tmp_path) == {"dest.bin"}
