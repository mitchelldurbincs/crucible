"""Tests for the orchestrator configuration dataclasses."""

from training_core.orchestrator.config import LoopConfig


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
        # training-core ships no W&B config of its own: hosts inject a
        # WandbConfigLike (Cartridge2's shim subclass restores its old
        # WandbConfig() default for that repo's callers).
        assert LoopConfig().wandb is None
