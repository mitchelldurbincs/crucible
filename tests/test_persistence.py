"""Tests for persistence: durable JSON writes and the resume-state error.

``write_json_atomic`` is the single write path for every file the orchestrator
reads back after a restart, so the guarantee under test is the same one
``test_atomic_io.py`` pins for the underlying primitive: a failed write must
leave the previous contents intact and no temp files behind.
"""

import json
from pathlib import Path

import pytest

from crucible.persistence import ResumeStateError, read_json, write_json_atomic


def entries(directory: Path) -> set[str]:
    """Names present in a directory -- catches stray temp files."""
    return {p.name for p in directory.iterdir()}


class TestWriteJsonAtomic:
    def test_writes_readable_indented_json(self, tmp_path):
        dest = tmp_path / "state.json"

        write_json_atomic(dest, {"iteration": 7, "nested": [1, 2]})

        assert json.loads(dest.read_text()) == {"iteration": 7, "nested": [1, 2]}
        assert "\n" in dest.read_text()  # indent=2, not a single line
        assert entries(tmp_path) == {"state.json"}

    def test_replaces_existing_file_completely(self, tmp_path):
        dest = tmp_path / "state.json"
        write_json_atomic(dest, {"iteration": 1})

        write_json_atomic(dest, {"iteration": 2})

        assert read_json(dest) == {"iteration": 2}
        assert entries(tmp_path) == {"state.json"}

    def test_unserializable_payload_leaves_previous_contents(self, tmp_path):
        dest = tmp_path / "state.json"
        write_json_atomic(dest, {"iteration": 1})

        with pytest.raises(TypeError):
            write_json_atomic(dest, {"buffer": object()})

        # The old state must still be loadable, and no temp file may survive.
        assert read_json(dest) == {"iteration": 1}
        assert entries(tmp_path) == {"state.json"}

    def test_unserializable_payload_on_new_dest_creates_nothing(self, tmp_path):
        dest = tmp_path / "state.json"

        with pytest.raises(TypeError):
            write_json_atomic(dest, {"buffer": object()})

        assert not dest.exists()
        assert entries(tmp_path) == set()

    def test_round_trips_non_ascii(self, tmp_path):
        # Encoding is pinned on both sides so a non-UTF-8 default locale
        # (Windows) cannot make writes and reads disagree.
        dest = tmp_path / "state.json"

        write_json_atomic(dest, {"note": "café ✓"})

        assert read_json(dest) == {"note": "café ✓"}


class TestResumeStateError:
    def test_message_names_path_and_reason_and_escape_hatch(self, tmp_path):
        path = tmp_path / "loop_stats.json"

        error = ResumeStateError(path, "truncated JSON")

        assert error.path == path
        assert error.reason == "truncated JSON"
        message = str(error)
        assert str(path) in message
        assert "truncated JSON" in message
        # An operator hitting this needs to know how to get unstuck.
        assert "start_iteration" in message
