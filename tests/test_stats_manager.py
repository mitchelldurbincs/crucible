"""Tests for StatsManager persistence (loop/eval/frontend stats files)."""

import json

import pytest

from crucible.orchestrator.config import IterationStats, LoopConfig
from crucible.orchestrator.stats_manager import StatsManager


def make_iteration_stats(iteration):
    return IterationStats(
        iteration=iteration,
        episodes_generated=10,
        transitions_generated=100,
        training_steps=50,
        actor_time_seconds=1.0,
        trainer_time_seconds=2.0,
        eval_time_seconds=0.5,
        total_time_seconds=3.5,
        eval_win_rate=0.6,
        eval_draw_rate=0.1,
    )


class TestStatsManager:
    def _manager(self, tmp_path, **overrides):
        return StatsManager(LoopConfig(data_dir=tmp_path, **overrides))

    def test_save_loop_stats_schema(self, tmp_path):
        manager = self._manager(tmp_path, env_id="connect4")

        manager.save_loop_stats([make_iteration_stats(1)])

        data = json.loads(manager.config.loop_stats_path.read_text())
        assert data["config"]["env_id"] == "connect4"
        entry = data["iterations"][0]
        assert entry["iteration"] == 1
        assert entry["episodes"] == 10
        assert entry["transitions"] == 100
        assert entry["eval_win_rate"] == 0.6

    def test_save_and_load_round_trip(self, tmp_path):
        manager = self._manager(tmp_path)
        history = [make_iteration_stats(1), make_iteration_stats(2)]
        manager.save_loop_stats(history)
        manager.save_eval_stats([{"iteration": 1, "vs_best_win_rate": 0.7}])

        loaded_history, eval_history, start_iteration = manager.load_previous_state()

        assert start_iteration == 3
        assert loaded_history == history
        assert eval_history == [{"iteration": 1, "vs_best_win_rate": 0.7}]

    def test_load_previous_state_fresh_dir(self, tmp_path):
        assert self._manager(tmp_path).load_previous_state() == ([], [], 1)

    def test_load_previous_state_no_completed_iterations(self, tmp_path):
        manager = self._manager(tmp_path)
        manager.save_loop_stats([])

        assert manager.load_previous_state() == ([], [], 1)

    def test_corrupt_loop_stats_starts_fresh(self, tmp_path):
        manager = self._manager(tmp_path)
        manager.config.loop_stats_path.write_text("{not json")

        assert manager.load_previous_state() == ([], [], 1)

    def test_corrupt_eval_stats_keeps_iteration_history(self, tmp_path):
        manager = self._manager(tmp_path)
        manager.save_loop_stats([make_iteration_stats(4)])
        manager.config.eval_stats_path.write_text("{not json")

        history, eval_history, start_iteration = manager.load_previous_state()

        assert start_iteration == 5
        assert [s.iteration for s in history] == [4]
        assert eval_history == []

    def test_update_stats_with_eval_writes_frontend_fields(self, tmp_path):
        manager = self._manager(tmp_path)
        manager.config.stats_path.write_text(json.dumps({"policy_loss": 1.2}))
        eval_history = [
            {
                "iteration": 2,
                "step": 2000,
                "vs_best_win_rate": 0.6,
                "vs_best_draw_rate": 0.2,
                "vs_best_opponent_iteration": 1,
                "became_new_best": True,
                "vs_random_win_rate": 0.9,
                "vs_random_draw_rate": 0.05,
                "games": 50,
            }
        ]

        manager.update_stats_with_eval(eval_history, best_iteration=2)

        data = json.loads(manager.config.stats_path.read_text())
        assert data["policy_loss"] == 1.2  # pre-existing keys preserved
        assert len(data["eval_history"]) == 1
        last = data["last_eval"]
        assert last["step"] == 2000
        assert last["opponent"] == "best"
        assert last["opponent_iteration"] == 1
        assert last["win_rate"] == 0.6
        assert last["loss_rate"] == pytest.approx(0.2)
        assert last["became_new_best"] is True
        assert last["games_played"] == 50
        assert data["best_model"] == {
            "iteration": 2,
            "step": 2 * manager.config.steps_per_iteration,
        }

    def test_update_stats_with_eval_step_falls_back_to_iteration(self, tmp_path):
        manager = self._manager(tmp_path)

        manager.update_stats_with_eval([{"iteration": 3}], best_iteration=None)

        data = json.loads(manager.config.stats_path.read_text())
        assert data["last_eval"]["step"] == 3 * manager.config.steps_per_iteration
        assert data["last_eval"]["win_rate"] == 0.0
        assert "best_model" not in data

    def test_update_stats_with_eval_empty_history_is_noop(self, tmp_path):
        manager = self._manager(tmp_path)

        manager.update_stats_with_eval([], best_iteration=1)

        assert not manager.config.stats_path.exists()


class TestCrashSafety:
    """Failed saves must leave the previous file intact and no stray temps.

    These files are what auto-resume (and the frontend) read; a crash
    mid-write previously truncated them, silently restarting training from
    iteration 1. All saves now go through atomic_io.atomic_write.
    """

    def _entries(self, tmp_path):
        return {p.name for p in tmp_path.iterdir()}

    def test_failed_loop_stats_save_keeps_previous_content(self, tmp_path):
        manager = StatsManager(LoopConfig(data_dir=tmp_path))
        manager.save_loop_stats([make_iteration_stats(1)])
        before = manager.config.loop_stats_path.read_text()

        bad = make_iteration_stats(2)
        bad.timestamp = object()  # unserializable -> the write callback raises

        with pytest.raises(TypeError):
            manager.save_loop_stats([make_iteration_stats(1), bad])

        assert manager.config.loop_stats_path.read_text() == before
        assert self._entries(tmp_path) == {"loop_stats.json"}

    def test_failed_eval_stats_save_keeps_previous_content(self, tmp_path):
        manager = StatsManager(LoopConfig(data_dir=tmp_path))
        manager.save_eval_stats([{"iteration": 1}])
        before = manager.config.eval_stats_path.read_text()

        with pytest.raises(TypeError):
            manager.save_eval_stats([{"iteration": object()}])

        assert manager.config.eval_stats_path.read_text() == before
        assert self._entries(tmp_path) == {"eval_stats.json"}

    def test_failed_frontend_update_keeps_existing_stats(self, tmp_path):
        # update_stats_with_eval is fail-soft: the failure is logged, the
        # existing stats.json survives byte-for-byte, and no temp remains.
        manager = StatsManager(LoopConfig(data_dir=tmp_path))
        manager.config.stats_path.write_text(json.dumps({"policy_loss": 1.2}))

        manager.update_stats_with_eval(
            [{"iteration": 1, "games": object()}], best_iteration=None
        )

        assert json.loads(manager.config.stats_path.read_text()) == {"policy_loss": 1.2}
        assert self._entries(tmp_path) == {"stats.json"}
