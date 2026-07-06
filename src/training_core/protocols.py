"""Runtime-checkable structural interfaces for the training orchestrator.

Every Protocol here is decorated with ``@runtime_checkable``, so
``isinstance()`` checks verify only the *presence* of the listed methods and
attributes -- signatures and value types are NOT validated at runtime. Full
signatures are enforced statically by type checkers.
"""

from typing import Protocol, runtime_checkable

__all__ = [
    "ActorRunnerLike",
    "EvalResultsLike",
    "EvalRunnerLike",
    "GameConfigLike",
    "HeadToHeadEvalLike",
    "PolicyLike",
    "ReplayBuffer",
    "SolverEvalResultsLike",
    "SolverHooks",
    "SolverOverallLike",
    "TrainStatsLike",
    "TrainerLike",
    "WandbConfigLike",
]


@runtime_checkable
class ReplayBuffer(Protocol):
    """Transition store the orchestrator manages between training phases."""

    def clear_transitions(self) -> int: ...

    def vacuum(self) -> None: ...

    def count(self, env_id: str) -> int: ...

    def close(self) -> None: ...


@runtime_checkable
class ActorRunnerLike(Protocol):
    """Self-play generation phase as the ``Orchestrator`` drives it.

    Derivation: the orchestrator constructs one per run via its injected
    ``actor_runner_factory(config, shutdown_check=...)`` and only calls
    ``run(num_episodes, iteration, trace_id=...)``, unpacking the
    ``(success, elapsed_seconds)`` result; training-core's ``ActorRunner``
    is the reference implementation.
    """

    def run(
        self, num_episodes: int, iteration: int, trace_id: str | None = None
    ) -> tuple[bool, float]: ...


@runtime_checkable
class EvalRunnerLike(Protocol):
    """Evaluation phase as the ``Orchestrator`` drives it.

    Derivation: the orchestrator constructs one per run via its injected
    ``eval_runner_factory(config, wandb_logger=...)``, calls
    ``run(iteration, eval_history)`` (unpacking win rate, draw rate, and
    elapsed seconds), and reads ``best_iteration`` for the startup summary
    and the post-eval frontend stats update; training-core's ``EvalRunner``
    is the reference implementation.
    """

    def run(
        self, iteration: int, eval_history: list[dict]
    ) -> tuple[float | None, float | None, float]: ...

    @property
    def best_iteration(self) -> int | None: ...


@runtime_checkable
class TrainStatsLike(Protocol):
    """Final training statistics as the ``Orchestrator`` reads them.

    Derivation: exactly the attribute the orchestrator reads (one
    completion log line) on the value returned by ``TrainerLike.train``;
    Cartridge2's ``TrainerStats`` is the reference implementation.
    """

    total_loss: float


@runtime_checkable
class TrainerLike(Protocol):
    """One iteration's training phase, built by the injected trainer factory.

    Derivation: the orchestrator obtains one per iteration via
    ``trainer_factory(TrainSpec(...))`` and only calls ``train()``;
    Cartridge2's ``Trainer`` is the reference implementation.
    """

    def train(self) -> TrainStatsLike: ...


@runtime_checkable
class WandbConfigLike(Protocol):
    """Config surface duck-typed by Cartridge2's ``wandb_logger.make_logger``."""

    enabled: bool
    project: str
    entity: str
    group: str
    tags: list[str]
    init_timeout_seconds: float
    required: bool


@runtime_checkable
class PolicyLike(Protocol):
    """Game-playing policy as ``EvalRunner`` sees it: an opaque token.

    Derivation: eval_runner obtains policies from its injected
    ``policy_loader``/``baseline_policy_factory`` and passes them straight
    into the injected ``run_eval`` and ``SolverHooks.evaluate`` -- it never
    reads a policy attribute or method itself, so this Protocol is
    deliberately member-free (structurally, any object conforms). The real
    policy surface (Cartridge2's ``Policy``: ``name``, ``select_action``) is
    a contract between the host's loader and the host's eval callables.
    """


@runtime_checkable
class GameConfigLike(Protocol):
    """Game configuration as ``EvalRunner`` sees it: an opaque token.

    Derivation: eval_runner fetches it once per ``run()`` via the injected
    ``game_config_getter`` and passes it unchanged to ``run_eval`` and
    ``SolverHooks.evaluate`` (including the best-model backfill path in
    ``PromotionMixin._ensure_best_solver_rate``). No attribute of it is read
    by the moved code, so this Protocol is deliberately member-free
    (structurally, any object conforms).
    """


@runtime_checkable
class EvalResultsLike(Protocol):
    """Head-to-head evaluation results consumed by ``EvalRunner``.

    Derivation: exactly the attributes eval_runner reads on the value
    returned by its injected ``run_eval`` (win/draw/loss logging plus the
    promotion decision in ``_evaluate_vs_best``/``_evaluate_vs_random``);
    Cartridge2's ``EvalResults`` is the reference implementation.
    """

    @property
    def player1_win_rate(self) -> float: ...

    @property
    def player2_win_rate(self) -> float: ...

    @property
    def draw_rate(self) -> float: ...


@runtime_checkable
class HeadToHeadEvalLike(Protocol):
    """Head-to-head evaluation callable injected into ``EvalRunner``.

    Derivation: ``EvalRunner`` invokes its injected ``run_eval`` with exactly
    these six keywords (candidate-vs-best and candidate-vs-random alike); the
    TestSeamWiring keyword-set test is the behavioral pin. Cartridge2's
    ``evaluator.evaluate`` is the reference implementation. This Protocol's
    single member is ``__call__``, so at runtime ``isinstance()`` accepts any
    callable -- the keyword signature is enforced statically.
    """

    def __call__(
        self,
        *,
        player1: PolicyLike,
        player2: PolicyLike,
        env_id: str,
        config: GameConfigLike,
        num_games: int,
        verbose: bool,
    ) -> EvalResultsLike: ...


@runtime_checkable
class SolverOverallLike(Protocol):
    """Aggregate move-quality slice behind ``SolverEvalResultsLike.overall``.

    Derivation: exactly the attributes read on ``results.overall`` by
    eval_runner (solver log line, candidate rate), ``PromotionMixin``
    (best-model rate backfill), and ``EvalReportingMixin`` (eval record and
    W&B solver metrics); Cartridge2's ``BucketStats`` is the reference
    implementation.
    """

    positions: int
    blunders_win_to_draw: int
    blunders_win_to_loss: int
    blunders_draw_to_loss: int

    @property
    def value_optimal_rate(self) -> float: ...

    @property
    def exact_best_rate(self) -> float: ...

    @property
    def blunder_rate(self) -> float: ...


@runtime_checkable
class SolverEvalResultsLike(Protocol):
    """Per-model solver-eval results consumed by the orchestrator modules.

    Replaces eval_reporting's former ``SolverEvalResults = Any`` alias.
    Derivation: exactly the members eval_runner and ``EvalReportingMixin``
    touch -- ``overall`` (see ``SolverOverallLike``), ``to_dict()`` for the
    solver-history entry, and ``model_wins``/``games``/``wall_time_seconds``
    for the W&B solver metrics; Cartridge2's ``SolverEvalResults`` is the
    reference implementation.
    """

    overall: SolverOverallLike
    model_wins: int
    games: int
    wall_time_seconds: float

    def to_dict(self) -> dict: ...


@runtime_checkable
class SolverHooks(Protocol):
    """Perfect-solver scoring backend injected into ``EvalRunner``.

    Bundles what eval_runner previously imported from Cartridge2's
    solver_eval: ``make_scorer`` replaces ``SolverScorer()`` construction
    (the scorer is opaque to training-core -- eval_runner caches it for the
    whole run and hands it back via ``evaluate(scorer=...)``), and
    ``evaluate`` replaces ``solver_evaluate`` with its keyword call
    preserved. ``EvalRunner(solver=None)`` disables every solver path.

    Exception contract: ``ImportError`` or ``RuntimeError`` raised by
    ``make_scorer`` or ``evaluate`` is fail-soft -- eval_runner logs a
    warning and disables solver eval for the rest of the run. Any other
    exception propagates and aborts that iteration's evaluation entirely.
    """

    def make_scorer(self) -> object: ...

    def evaluate(
        self,
        *,
        model: PolicyLike,
        opponent: PolicyLike,
        scorer: object,
        env_id: str,
        config: GameConfigLike,
        num_games: int,
        seed: int,
    ) -> SolverEvalResultsLike: ...
