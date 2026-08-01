"""Stats management for the orchestrator.

This module handles saving and loading of training statistics including:
- loop_stats.json: Iteration history
- eval_stats.json: Evaluation history
- stats.json: Frontend-readable stats

**Durability policy.** Every file here is written through
:func:`crucible.atomic_io.atomic_write`, so a crash mid-write can never
truncate one. The three files differ in how *read* failures are handled,
and that difference is deliberate:

* ``loop_stats.json`` is the sole source of truth for where a run resumes.
  An unreadable one raises :class:`CorruptStateError` rather than silently
  resetting to iteration 1, because guessing wrong there restarts an entire
  training run from scratch.
* ``eval_stats.json`` is supporting history. An unreadable one warns and
  yields an empty list; the run can continue without it.
* ``stats.json`` is a projection for the web frontend. Failures to update
  it warn and are otherwise ignored; it is never read back by the loop.
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from ..atomic_io import atomic_write
from .config import IterationStats, LoopConfig

logger = logging.getLogger(__name__)


class CorruptStateError(RuntimeError):
    """Raised when loop_stats.json exists but cannot be used to resume.

    The damaged file is moved aside (``loop_stats.json.corrupt-<timestamp>``)
    before this is raised, so it survives for diagnosis instead of being
    overwritten by the run that would otherwise have restarted from
    iteration 1. Recovery is a human decision: repair the file, restore a
    backup, or start deliberately fresh by removing it.
    """


def _write_json(path: Path, payload: object) -> None:
    """Serialize ``payload`` to ``path`` atomically."""
    atomic_write(
        path, lambda temp: Path(temp).write_text(json.dumps(payload, indent=2))
    )


class StatsManager:
    """Manages saving and loading of training statistics."""

    def __init__(self, config: LoopConfig):
        self.config = config

    def save_loop_stats(self, history: list[IterationStats]) -> None:
        """Save iteration history to loop_stats.json."""
        stats = {
            "config": {
                "env_id": self.config.env_id,
                "episodes_per_iteration": self.config.episodes_per_iteration,
                "steps_per_iteration": self.config.steps_per_iteration,
                "batch_size": self.config.batch_size,
                "learning_rate": self.config.learning_rate,
                "eval_interval": self.config.eval_interval,
                "eval_games": self.config.eval_games,
            },
            "iterations": [
                {
                    "iteration": s.iteration,
                    "episodes": s.episodes_generated,
                    "transitions": s.transitions_generated,
                    "steps": s.training_steps,
                    "actor_time": s.actor_time_seconds,
                    "trainer_time": s.trainer_time_seconds,
                    "eval_time": s.eval_time_seconds,
                    "total_time": s.total_time_seconds,
                    "eval_win_rate": s.eval_win_rate,
                    "eval_draw_rate": s.eval_draw_rate,
                    "timestamp": s.timestamp,
                }
                for s in history
            ],
        }

        _write_json(self.config.loop_stats_path, stats)

    def save_eval_stats(self, eval_history: list[dict]) -> None:
        """Save evaluation history to eval_stats.json."""
        _write_json(self.config.eval_stats_path, {"evaluations": eval_history})

    def _format_eval_for_frontend(self, record: dict) -> dict:
        """Convert one eval-history record to the shape the frontend expects."""
        return {
            "step": record.get(
                "step",
                record.get("iteration", 0) * self.config.steps_per_iteration,
            ),
            "current_iteration": record.get("iteration", 0),
            # Model vs Best results
            "opponent": "best",
            "opponent_iteration": record.get("vs_best_opponent_iteration"),
            "win_rate": record.get("vs_best_win_rate", 0.0),
            "draw_rate": record.get("vs_best_draw_rate", 0.0),
            "loss_rate": 1.0
            - record.get("vs_best_win_rate", 0.0)
            - record.get("vs_best_draw_rate", 0.0),
            "became_new_best": record.get("became_new_best", False),
            # Model vs Random results
            "vs_random_win_rate": record.get("vs_random_win_rate"),
            "vs_random_draw_rate": record.get("vs_random_draw_rate"),
            # Metadata
            "games_played": record.get("games", 0),
            "timestamp": time.time(),
        }

    def update_stats_with_eval(
        self, eval_history: list[dict], best_iteration: int | None
    ) -> None:
        """Update stats.json with evaluation results for frontend display.

        The frontend reads stats.json and expects `last_eval`, `eval_history`,
        and `best_model` fields to display evaluation metrics.
        """
        if not eval_history:
            return

        try:
            # Read existing stats.json
            stats_data = {}
            if self.config.stats_path.exists():
                with open(self.config.stats_path) as f:
                    stats_data = json.load(f)

            # Convert eval_history to the format expected by frontend
            formatted_history = [
                self._format_eval_for_frontend(record) for record in eval_history
            ]
            stats_data["last_eval"] = formatted_history[-1]
            stats_data["eval_history"] = formatted_history

            # Add best model info
            if best_iteration is not None:
                stats_data["best_model"] = {
                    "iteration": best_iteration,
                    "step": best_iteration * self.config.steps_per_iteration,
                }

            _write_json(self.config.stats_path, stats_data)

            logger.debug(
                f"Updated stats.json with {len(formatted_history)} eval records"
            )

        except Exception as e:
            logger.warning(f"Failed to update stats.json with eval results: {e}")

    def _quarantine_loop_stats(self) -> Path:
        """Move an unusable loop_stats.json aside and return its new path.

        Without this the run that follows would overwrite the damaged file on
        its first completed iteration, destroying the only evidence of what
        went wrong.
        """
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = self.config.loop_stats_path
        quarantined = path.with_name(f"{path.name}.corrupt-{stamp}")
        try:
            path.rename(quarantined)
        except OSError as e:  # pragma: no cover - filesystem-specific
            logger.error(f"Could not move {path} aside: {e}")
            return path
        return quarantined

    @staticmethod
    def _iteration_stats_from_dict(data: dict) -> IterationStats:
        """Rebuild one IterationStats from its loop_stats.json record."""
        return IterationStats(
            iteration=data["iteration"],
            episodes_generated=data.get("episodes", 0),
            transitions_generated=data.get("transitions", 0),
            training_steps=data.get("steps", 0),
            actor_time_seconds=data.get("actor_time", 0.0),
            trainer_time_seconds=data.get("trainer_time", 0.0),
            eval_time_seconds=data.get("eval_time", 0.0),
            total_time_seconds=data.get("total_time", 0.0),
            eval_win_rate=data.get("eval_win_rate"),
            eval_draw_rate=data.get("eval_draw_rate"),
            timestamp=data.get("timestamp", ""),
        )

    def _load_eval_history(self) -> list[dict]:
        """Restore eval history; supporting data, so failures are non-fatal."""
        if not self.config.eval_stats_path.exists():
            return []
        try:
            with open(self.config.eval_stats_path) as f:
                eval_history = json.load(f)["evaluations"]
            logger.debug(f"Restored {len(eval_history)} evaluation records")
            return eval_history
        except Exception as e:
            logger.warning(f"Failed to restore eval history: {e}")
            return []

    def load_previous_state(
        self,
    ) -> tuple[list[IterationStats], list[dict], int]:
        """Load previous training state from disk for auto-resume.

        Returns:
            Tuple of (iteration_history, eval_history, start_iteration).
            If no previous state exists, returns empty lists and
            start_iteration=1.

        Raises:
            CorruptStateError: if loop_stats.json exists but cannot be
                parsed or does not hold the expected shape. A *missing*
                file is a fresh start; an *unreadable* one is ambiguous, and
                resolving that ambiguity by silently restarting at iteration
                1 would discard the run's entire history and retrain from
                scratch. The damaged file is moved aside first.
        """
        if not self.config.loop_stats_path.exists():
            logger.debug("No loop_stats.json found, starting fresh")
            return [], [], 1

        # Parsing and history reconstruction share one failure policy, and
        # rebuilding is all-or-nothing: a half-restored history paired with an
        # advanced start iteration would silently drop completed iterations.
        try:
            with open(self.config.loop_stats_path) as f:
                iterations = json.load(f)["iterations"]
            iteration_history = [
                self._iteration_stats_from_dict(it) for it in iterations
            ]
        except Exception as e:
            quarantined = self._quarantine_loop_stats()
            raise CorruptStateError(
                f"{self.config.loop_stats_path} exists but could not be read "
                f"for auto-resume ({e}). It has been moved to {quarantined}. "
                "Refusing to restart from iteration 1 automatically: repair or "
                "restore the file, or delete it to start deliberately fresh."
            ) from e

        if not iteration_history:
            logger.debug("loop_stats.json has no completed iterations")
            return [], [], 1

        last_iteration = max(s.iteration for s in iteration_history)
        if last_iteration <= 0:
            logger.warning(
                "loop_stats.json holds no iteration numbered above 0; starting fresh"
            )
            return [], [], 1

        start_iteration = last_iteration + 1
        logger.info(
            f"Auto-resuming from iteration {start_iteration} "
            f"(found {len(iteration_history)} completed iterations in loop_stats.json)"
        )
        return iteration_history, self._load_eval_history(), start_iteration
