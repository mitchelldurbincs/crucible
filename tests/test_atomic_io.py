"""Tests for atomic_io: write-to-temp-then-rename must never expose partials.

Written TDD-first against the public surface of Cartridge2's
``trainer.atomic_io`` (``atomic_write``, ``atomic_copy``) before the module
was copied into crucible.
"""

import os
from pathlib import Path

import pytest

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

    def test_writer_exception_on_new_dest_leaves_nothing_behind(self, tmp_path):
        dest = tmp_path / "out.txt"

        def write(temp: str) -> None:
            Path(temp).write_text("doomed")
            raise OSError("boom")

        with pytest.raises(OSError, match="boom"):
            atomic_write(dest, write)
        assert not dest.exists()
        assert entries(tmp_path) == set()

    def test_in_flight_temp_does_not_match_dest_glob(self, tmp_path):
        # A frontend scanning data_dir/*.json must never see a partial temp.
        dest = tmp_path / "out.json"

        def write(temp: str) -> None:
            assert not temp.endswith(".json")
            assert temp.endswith(".tmp")
            Path(temp).write_text("{}")

        atomic_write(dest, write)
        assert dest.read_text() == "{}"

    @pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
    def test_written_file_gets_umask_default_mode_like_open(self, tmp_path):
        # mkstemp creates 0600; the rename must not carry that restrictive
        # mode onto dest, or a frontend running as another user loses access.
        dest = tmp_path / "out.json"
        umask = os.umask(0)
        os.umask(umask)

        atomic_write(dest, lambda temp: Path(temp).write_text("{}"))

        assert dest.stat().st_mode & 0o777 == 0o666 & ~umask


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
