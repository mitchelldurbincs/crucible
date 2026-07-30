"""Tests for the orchestrator configuration dataclasses."""

from pathlib import Path

import pytest

from crucible.orchestrator.config import ConfigError, LoopConfig


class TestLoopConfigValidation:
    """Bad values must fail at construction, before any side effect."""

    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            # num_actors divides the episode count: 0 used to reach
            # ActorRunner.run as a ZeroDivisionError at iteration 1.
            ({"num_actors": 0}, "num_actors must be >= 1"),
            ({"num_actors": -1}, "num_actors must be >= 1"),
            # 0 collapses every W&B metric onto step 0.
            ({"steps_per_iteration": 0}, "steps_per_iteration must be >= 1"),
            ({"start_iteration": 0}, "start_iteration must be >= 1"),
            ({"iterations": -1}, "iterations must be >= 0"),
            ({"batch_size": 0}, "batch_size must be >= 1"),
            ({"learning_rate": 0.0}, "learning_rate must be > 0"),
            ({"checkpoint_interval": 0}, "checkpoint_interval must be >= 1"),
            ({"actor_log_interval": 0}, "actor_log_interval must be >= 1"),
            ({"env_id": ""}, "env_id must not be empty"),
            # A rate silently outside [0, 1] means the gate never or always opens.
            ({"eval_win_threshold": 1.5}, "eval_win_threshold must be a rate"),
            ({"eval_win_threshold": -0.1}, "eval_win_threshold must be a rate"),
            ({"promotion_margin": 2.0}, "promotion_margin must be a rate"),
            ({"eval_games": 0}, "eval_games must be >= 1"),
            ({"eval_interval": -1}, "eval_interval must be >= 0"),
            ({"solver_games": -1}, "solver_games must be >= 0"),
            # A start above the cap silently disables ramping entirely.
            (
                {"mcts_start_sims": 500, "mcts_max_sims": 400},
                "must be <= mcts_max_sims",
            ),
            ({"mcts_start_sims": 0}, "mcts_start_sims must be >= 1"),
            # A negative rate ramps downward instead of up.
            ({"mcts_sim_ramp_rate": -5}, "mcts_sim_ramp_rate must be >= 0"),
            ({"temp_threshold": -1}, "temp_threshold must be >= 0"),
            # A typo here silently selects a metric nobody chose.
            ({"promotion_metric": "elo"}, "promotion_metric must be one of"),
        ],
    )
    def test_invalid_field_is_rejected_by_name(self, overrides, expected):
        with pytest.raises(ConfigError, match=expected):
            LoopConfig(**overrides)

    def test_all_problems_reported_at_once(self):
        # An operator fixing a config wants the whole list, not one per attempt.
        with pytest.raises(ConfigError) as excinfo:
            LoopConfig(num_actors=0, eval_games=0, promotion_metric="elo")

        assert len(excinfo.value.problems) == 3
        message = str(excinfo.value)
        assert "num_actors" in message
        assert "eval_games" in message
        assert "promotion_metric" in message

    def test_defaults_are_valid(self):
        LoopConfig()  # must not raise

    def test_boundary_values_accepted(self):
        # 0 is the documented "disabled" value for these two, and
        # episodes_per_iteration=0 is used by the composition smoke test.
        LoopConfig(
            eval_interval=0,
            solver_games=0,
            iterations=0,
            episodes_per_iteration=0,
            mcts_sim_ramp_rate=0,
            temp_threshold=0,
            eval_win_threshold=0.0,
            promotion_margin=1.0,
        )

    def test_string_paths_are_coerced(self, tmp_path):
        # Passing a str used to surface as an AttributeError deep inside
        # _ensure_directories, far from the mistake.
        config = LoopConfig(data_dir=str(tmp_path), actor_binary=str(tmp_path / "a"))

        assert isinstance(config.data_dir, Path)
        assert isinstance(config.actor_binary, Path)
        assert config.models_dir == tmp_path / "models"

    def test_actor_binary_stays_optional(self):
        assert LoopConfig().actor_binary is None


class TestLoopConfig:
    def test_model_paths_derive_from_data_dir(self, tmp_path):
        config = LoopConfig(data_dir=tmp_path)

        assert config.latest_model_path == tmp_path / "models" / "latest.onnx"
        assert config.best_model_path == tmp_path / "models" / "best.onnx"

    def test_explicit_device_passes_through(self):
        assert LoopConfig(device="cpu").resolve_device() == "cpu"

    def test_num_simulations_ramp_and_cap(self):
        config = LoopConfig(
            mcts_start_sims=50, mcts_max_sims=400, mcts_sim_ramp_rate=20
        )

        assert config.get_num_simulations(1) == 50
        assert config.get_num_simulations(3) == 90
        assert config.get_num_simulations(1000) == 400

    def test_wandb_defaults_to_none(self):
        # crucible ships no W&B config of its own: hosts inject a
        # WandbConfigLike (Cartridge2's shim subclass restores its old
        # WandbConfig() default for that repo's callers).
        assert LoopConfig().wandb is None
