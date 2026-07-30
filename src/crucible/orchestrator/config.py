"""Configuration dataclasses for the orchestrator.

This module contains the configuration dataclasses used by the orchestrator
and its components. These are intentionally in a separate module to avoid
circular import issues.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..protocols import WandbConfigLike

PROMOTION_METRICS = ("win_rate", "solver_optimal")


class ConfigError(ValueError):
    """Raised when a :class:`LoopConfig` cannot describe a runnable loop.

    Collects every violation rather than the first, so an operator fixing a
    configuration sees the whole list instead of one error per attempt.
    """

    def __init__(self, problems: list[str]):
        self.problems = problems
        joined = "\n  - ".join(problems)
        super().__init__(f"Invalid LoopConfig:\n  - {joined}")


@dataclass
class IterationStats:
    """Statistics for a single training iteration."""

    iteration: int
    episodes_generated: int
    transitions_generated: int
    training_steps: int
    actor_time_seconds: float
    trainer_time_seconds: float
    eval_time_seconds: float
    total_time_seconds: float
    eval_win_rate: float | None = None
    eval_draw_rate: float | None = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class LoopConfig:
    """Configuration for the synchronized training loop."""

    # Iteration settings
    iterations: int = 100
    start_iteration: int = 1
    episodes_per_iteration: int = 500
    steps_per_iteration: int = 1000

    # Environment
    env_id: str = "tictactoe"

    # Paths
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    actor_binary: Path | None = None  # Auto-detect or use ACTOR_BINARY env var

    # Actor settings
    actor_log_interval: int = 200
    num_actors: int = 1  # Number of parallel actor processes
    # Seconds an actor gets to exit on SIGTERM before it is killed. Generous by
    # default so a normal run can flush in-flight transitions; a hung actor
    # flushes nothing anyway, so the escalation costs no data in practice.
    actor_shutdown_grace_seconds: float = 15.0

    # MCTS simulation ramping: start_sims + (iteration-1) * sim_ramp_rate, capped at max_sims
    mcts_start_sims: int = 50  # Simulations for first iteration
    mcts_max_sims: int = 400  # Maximum simulations (reached after ramping)
    mcts_sim_ramp_rate: int = 20  # Simulations to add per iteration

    # Temperature schedule: after temp_threshold moves, reduce temperature for exploitation
    # Set to 0 to disable (always use temp=1.0)
    # Recommended: ~60% of typical game length (tictactoe=5, connect4=20, othello=30)
    temp_threshold: int = 0

    # Trainer settings
    batch_size: int = 64
    learning_rate: float = 1e-3
    checkpoint_interval: int = 100
    device: str = "cpu"

    # Evaluation settings - enabled by default
    eval_interval: int = 1  # Run evaluation every N iterations (0 to disable)
    eval_games: int = 50  # Games per evaluation
    eval_win_threshold: float = 0.55  # Win rate needed to become new best
    eval_vs_random: bool = True  # Also evaluate against random baseline

    # Perfect-solver move scoring during evaluation (connect4 only)
    solver_games: int = 100  # Games per solver eval (0 = disable)
    solver_seed: int = 42  # Fixed seed so rates are comparable across iterations
    promotion_metric: str = "win_rate"  # "win_rate" or "solver_optimal"
    promotion_margin: float = 0.01  # solver_optimal: candidate must exceed best by this

    # W&B logging (one run per loop invocation). crucible ships no W&B
    # config of its own, so the default is None; host repos supply a concrete
    # WandbConfigLike (Cartridge2's shim subclass restores its old default).
    wandb: WandbConfigLike | None = None

    # Logging
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        """Coerce path-like fields, then reject unrunnable configurations.

        Runs at construction so a bad value is reported before any side effect.
        Previously the loop discovered these at iteration 1 -- after the replay
        buffer had been cleared and a W&B run created -- or, worse, silently
        disabled a feature the operator believed was enabled.
        """
        if not isinstance(self.data_dir, Path):
            self.data_dir = Path(self.data_dir)
        if self.actor_binary is not None and not isinstance(self.actor_binary, Path):
            self.actor_binary = Path(self.actor_binary)
        self.validate()

    def validate(self) -> None:
        """Raise :class:`ConfigError` listing every problem with this config."""
        problems: list[str] = []

        def require(condition: bool, message: str) -> None:
            if not condition:
                problems.append(message)

        # num_actors divides the episode count, so 0 is a ZeroDivisionError in
        # ActorRunner.run rather than a configuration error.
        require(self.num_actors >= 1, f"num_actors must be >= 1, got {self.num_actors}")
        require(self.iterations >= 0, f"iterations must be >= 0, got {self.iterations}")
        require(
            self.start_iteration >= 1,
            f"start_iteration must be >= 1, got {self.start_iteration}",
        )
        require(
            self.episodes_per_iteration >= 0,
            "episodes_per_iteration must be >= 0, "
            f"got {self.episodes_per_iteration}",
        )
        # steps_per_iteration is the W&B step multiplier; 0 collapses every
        # metric onto step 0, where wandb drops all but the first point.
        require(
            self.steps_per_iteration >= 1,
            f"steps_per_iteration must be >= 1, got {self.steps_per_iteration}",
        )
        require(self.batch_size >= 1, f"batch_size must be >= 1, got {self.batch_size}")
        require(
            self.learning_rate > 0,
            f"learning_rate must be > 0, got {self.learning_rate}",
        )
        require(
            self.checkpoint_interval >= 1,
            f"checkpoint_interval must be >= 1, got {self.checkpoint_interval}",
        )
        require(
            self.actor_log_interval >= 1,
            f"actor_log_interval must be >= 1, got {self.actor_log_interval}",
        )
        require(
            self.actor_shutdown_grace_seconds >= 0,
            "actor_shutdown_grace_seconds must be >= 0, "
            f"got {self.actor_shutdown_grace_seconds}",
        )
        require(
            not self.env_id or self.env_id.strip() == self.env_id,
            f"env_id must not have surrounding whitespace, got {self.env_id!r}",
        )
        require(bool(self.env_id), "env_id must not be empty")

        # MCTS ramp: a start above the cap silently disables ramping, and a
        # negative rate ramps downward instead of up.
        require(
            self.mcts_start_sims >= 1,
            f"mcts_start_sims must be >= 1, got {self.mcts_start_sims}",
        )
        require(
            self.mcts_start_sims <= self.mcts_max_sims,
            f"mcts_start_sims ({self.mcts_start_sims}) must be <= mcts_max_sims "
            f"({self.mcts_max_sims})",
        )
        require(
            self.mcts_sim_ramp_rate >= 0,
            f"mcts_sim_ramp_rate must be >= 0, got {self.mcts_sim_ramp_rate}",
        )
        require(
            self.temp_threshold >= 0,
            f"temp_threshold must be >= 0, got {self.temp_threshold}",
        )

        require(
            self.eval_interval >= 0,
            f"eval_interval must be >= 0 (0 disables), got {self.eval_interval}",
        )
        require(self.eval_games >= 1, f"eval_games must be >= 1, got {self.eval_games}")
        require(
            0.0 <= self.eval_win_threshold <= 1.0,
            "eval_win_threshold must be a rate in [0, 1], "
            f"got {self.eval_win_threshold}",
        )
        require(
            self.solver_games >= 0,
            f"solver_games must be >= 0 (0 disables), got {self.solver_games}",
        )
        require(
            0.0 <= self.promotion_margin <= 1.0,
            f"promotion_margin must be a rate in [0, 1], got {self.promotion_margin}",
        )
        # Unknown metrics are tolerated at decision time as defense in depth,
        # but a typo here means the loop silently uses a metric nobody chose.
        require(
            self.promotion_metric in PROMOTION_METRICS,
            f"promotion_metric must be one of {list(PROMOTION_METRICS)}, "
            f"got {self.promotion_metric!r}",
        )

        if problems:
            raise ConfigError(problems)

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def stats_path(self) -> Path:
        return self.data_dir / "stats.json"

    @property
    def loop_stats_path(self) -> Path:
        return self.data_dir / "loop_stats.json"

    @property
    def eval_stats_path(self) -> Path:
        return self.data_dir / "eval_stats.json"

    @property
    def solver_stats_path(self) -> Path:
        return self.data_dir / "solver_stats.json"

    @property
    def latest_model_path(self) -> Path:
        return self.models_dir / "latest.onnx"

    @property
    def best_model_path(self) -> Path:
        return self.models_dir / "best.onnx"

    @property
    def best_model_info_path(self) -> Path:
        return self.data_dir / "best_model.json"

    def resolve_device(self) -> str:
        """Resolve 'auto' device to the best available: cuda > mps > cpu."""
        if self.device != "auto":
            return self.device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def get_num_simulations(self, iteration: int) -> int:
        """Calculate MCTS simulations for given iteration (ramping schedule).

        Starts at mcts_start_sims and increases by mcts_sim_ramp_rate per iteration,
        capped at mcts_max_sims.
        """
        sims = self.mcts_start_sims + (iteration - 1) * self.mcts_sim_ramp_rate
        return min(sims, self.mcts_max_sims)
