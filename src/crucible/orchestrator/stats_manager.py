"""Stats management for the orchestrator.

This module handles saving and loading of training statistics including:
- loop_stats.json: Iteration history
- eval_stats.json: Evaluation history
- stats.json: Frontend-readable stats
"""

import json
import logging
import time
from pathlib import Path

from ..persistence import ResumeStateError, read_json, write_json_atomic
from .config import IterationStats, LoopConfig

logger = logging.getLogger(__name__)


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

        write_json_atomic(self.config.loop_stats_path, stats)

    def save_eval_stats(self, eval_history: list[dict]) -> None:
        """Save evaluation history to eval_stats.json."""
        write_json_atomic(self.config.eval_stats_path, {"evaluations": eval_history})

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
                stats_data = read_json(self.config.stats_path)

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

            write_json_atomic(self.config.stats_path, stats_data)

            logger.debug(
                f"Updated stats.json with {len(formatted_history)} eval records"
            )

        except Exception as e:
            logger.warning(f"Failed to update stats.json with eval results: {e}")

    def load_previous_state(
        self,
    ) -> tuple[list[IterationStats], list[dict], int]:
        """Load previous training state from disk for auto-resume.

        Returns:
            Tuple of (iteration_history, eval_history, start_iteration).
            If no previous state exists, returns empty lists and start_iteration=1.

        Raises:
            ResumeStateError: If loop_stats.json exists but cannot be
                interpreted. Resuming is a control-flow decision, and guessing
                "start over" would clear the replay buffer and retrain across
                the existing model directory -- the most destructive available
                guess. Evaluation history is treated differently below: it only
                feeds display, so losing it degrades rather than misleads.
        """
        iteration_history: list[IterationStats] = []
        eval_history: list[dict] = []
        start_iteration = 1

        path = self.config.loop_stats_path
        if not path.exists():
            logger.debug("No loop_stats.json found, starting fresh")
            return iteration_history, eval_history, start_iteration

        iterations = self._read_completed_iterations(path)
        if not iterations:
            logger.debug("loop_stats.json has no completed iterations")
            return iteration_history, eval_history, start_iteration

        # Find the last completed iteration
        last_iteration = max(it.get("iteration", 0) for it in iterations)
        if last_iteration <= 0:
            return iteration_history, eval_history, start_iteration

        # Resume from the next iteration
        start_iteration = last_iteration + 1
        logger.info(
            f"Auto-resuming from iteration {start_iteration} "
            f"(found {len(iterations)} completed iterations in loop_stats.json)"
        )
        if len(iterations) != last_iteration:
            # Gaps or duplicates mean an earlier run failed part-way through, so
            # the history is not the contiguous 1..N the summary assumes.
            logger.warning(
                f"loop_stats.json holds {len(iterations)} records but the last "
                f"iteration is {last_iteration}; the history has gaps or duplicates"
            )

        # Restore iteration history for continuity
        for it_data in iterations:
            stats = IterationStats(
                iteration=it_data.get("iteration", 0),
                episodes_generated=it_data.get("episodes", 0),
                transitions_generated=it_data.get("transitions", 0),
                training_steps=it_data.get("steps", 0),
                actor_time_seconds=it_data.get("actor_time", 0.0),
                trainer_time_seconds=it_data.get("trainer_time", 0.0),
                eval_time_seconds=it_data.get("eval_time", 0.0),
                total_time_seconds=it_data.get("total_time", 0.0),
                eval_win_rate=it_data.get("eval_win_rate"),
                eval_draw_rate=it_data.get("eval_draw_rate"),
                timestamp=it_data.get("timestamp", ""),
            )
            iteration_history.append(stats)

        eval_history = self._load_eval_history()
        return iteration_history, eval_history, start_iteration

    def _read_completed_iterations(self, path: Path) -> list[dict]:
        """Parse the ``iterations`` list out of loop_stats.json.

        Raises ResumeStateError for anything the file could be other than a
        valid record set: unparseable JSON, a non-object document, or an
        ``iterations`` value that is not a list of objects.
        """
        try:
            saved_state = read_json(path)
        except OSError as e:
            raise ResumeStateError(path, f"cannot be read ({e})") from e
        except json.JSONDecodeError as e:
            raise ResumeStateError(path, f"is not valid JSON ({e})") from e

        if not isinstance(saved_state, dict):
            raise ResumeStateError(path, "does not contain a JSON object")

        iterations = saved_state.get("iterations", [])
        if not isinstance(iterations, list):
            raise ResumeStateError(path, "'iterations' is not a list")
        if not all(isinstance(it, dict) for it in iterations):
            raise ResumeStateError(path, "'iterations' contains a non-object entry")
        return iterations

    def _load_eval_history(self) -> list[dict]:
        """Load eval history if present, tolerating loss.

        Unlike loop_stats.json this only drives display, so a corrupt file
        degrades the run (empty history, warning logged) rather than stopping it.
        """
        path = self.config.eval_stats_path
        if not path.exists():
            return []
        try:
            eval_data = read_json(path)
            eval_history = eval_data["evaluations"]
            if not isinstance(eval_history, list):
                raise TypeError("'evaluations' is not a list")
        except Exception as e:
            logger.warning(f"Failed to restore eval history from {path}: {e}")
            return []
        logger.debug(f"Restored {len(eval_history)} evaluation records")
        return eval_history
