"""Durable JSON persistence for state that survives a restart.

The orchestrator writes several files that are read back after a restart and
drive irreversible decisions: where to resume (``loop_stats.json``), which model
is the gatekeeper (``best_model.json``), and the evaluation record the frontend
displays. A partially written one of these is not a lost update -- it is a
poisoned input, so every such write goes through :func:`write_json_atomic`
rather than a plain ``open(..., "w")``.

:class:`ResumeStateError` is the counterpart on the read side: state that cannot
be parsed must stop the run rather than be silently treated as "no state", which
would restart training over the existing data directory.
"""

import json
from pathlib import Path
from typing import Any

from .atomic_io import atomic_write

__all__ = ["ResumeStateError", "read_json", "write_json_atomic"]


class ResumeStateError(Exception):
    """Raised when on-disk resume state exists but cannot be interpreted.

    Distinct from a missing file, which is a legitimate fresh start. Carries the
    offending path so the operator can inspect or move it aside.
    """

    def __init__(self, path: Path, reason: str):
        self.path = path
        self.reason = reason
        super().__init__(
            f"Cannot interpret resume state in {path}: {reason}. "
            "Move the file aside to start fresh, or pass an explicit "
            "start_iteration to resume from a known point."
        )


def write_json_atomic(path: Path, payload: Any) -> None:
    """Serialize ``payload`` as indented JSON and place it at ``path`` atomically.

    Readers observe either the previous contents or the complete new contents,
    never a prefix of the new ones. Requires ``path.parent`` to exist.
    """
    text = json.dumps(payload, indent=2)

    def write_text(temp_path: str) -> None:
        Path(temp_path).write_text(text, encoding="utf-8")

    atomic_write(path, write_text)


def read_json(path: Path) -> Any:
    """Read JSON from ``path``.

    Thin wrapper that pins the encoding, so writes and reads cannot disagree
    about it on a platform whose default is not UTF-8 (Windows).
    """
    return json.loads(path.read_text(encoding="utf-8"))
