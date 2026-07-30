"""Tests for StatsManager persistence (loop/eval/frontend stats files)."""

import json
import logging

import pytest

from crucible.orchestrator.config import IterationStats, LoopConfig
from crucible.orchestrator.stats_manager import StatsManager
from crucible.persistence import ResumeStateError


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

    def test_corrupt_loop_stats_fails_closed(self, tmp_path):
        # Resuming is a control-flow decision: guessing "start over" would clear
        # the replay buffer and retrain over the existing model directory, so a
        # file that exists but cannot be interpreted must stop the run.
        manager = self._manager(tmp_path)
        manager.config.loop_stats_path.write_text("{not json")

        with pytest.raises(ResumeStateError) as excinfo:
            manager.load_previous_state()

        assert excinfo.value.path == manager.config.loop_stats_path
        assert "not valid JSON" in str(excinfo.value)

    def test_truncated_loop_stats_fails_closed(self, tmp_path):
        # The realistic corruption: killed mid-write with real history on disk.
        manager = self._manager(tmp_path)
        manager.save_loop_stats([make_iteration_stats(i) for i in range(1, 41)])
        full = manager.config.loop_stats_path.read_text()
        manager.config.loop_stats_path.write_text(full[: len(full) // 2])

        with pytest.raises(ResumeStateError):
            manager.load_previous_state()

    @pytest.mark.parametrize(
        ("contents", "expected"),
        [
            ("[1, 2, 3]", "does not contain a JSON object"),
            ('{"iterations": 5}', "'iterations' is not a list"),
            ('{"iterations": [{"iteration": 1}, 7]}', "non-object entry"),
        ],
        ids=["not-an-object", "iterations-not-a-list", "non-object-entry"],
    )
    def test_structurally_invalid_loop_stats_fails_closed(
        self, tmp_path, contents, expected
    ):
        # Valid JSON is not enough -- the document must actually be a record set,
        # or the resume arithmetic below it operates on garbage.
        manager = self._manager(tmp_path)
        manager.config.loop_stats_path.write_text(contents)

        with pytest.raises(ResumeStateError, match=expected):
            manager.load_previous_state()

    def test_absent_loop_stats_is_a_clean_start_not_an_error(self, tmp_path):
        # The distinction that matters: absent means fresh, corrupt means stop.
        assert self._manager(tmp_path).load_previous_state() == ([], [], 1)

    def test_gapped_history_warns(self, tmp_path, caplog):
        manager = self._manager(tmp_path)
        manager.config.loop_stats_path.write_text(
            json.dumps({"iterations": [{"iteration": 1}, {"iteration": 5}]})
        )

        with caplog.at_level(logging.WARNING):
            _, _, start_iteration = manager.load_previous_state()

        assert start_iteration == 6
        assert "gaps or duplicates" in caplog.text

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
