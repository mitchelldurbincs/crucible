"""Evaluation and best model tracking for the orchestrator.

This module handles running evaluations and managing the "gatekeeper" best model.
"""

import logging
import time
from typing import TYPE_CHECKING, Callable

from ..protocols import (
    GameConfigLike,
    HeadToHeadEvalLike,
    PolicyLike,
    SolverEvalResultsLike,
    SolverHooks,
)
from .config import LoopConfig
from .eval_reporting import EvalReportingMixin
from .promotion import ModelLoadError, PromotionMixin, should_promote

if TYPE_CHECKING:
    from ..wandb_logger import WandbLogger

# Re-exported so existing imports (and tests) keep working.
__all__ = ["EvalRunner", "should_promote"]

logger = logging.getLogger(__name__)

# Head-to-head evaluation uses a small sampling temperature: with temperature
# 0, two deterministic policies would replay the exact same game every time.
EVAL_TEMPERATURE = 0.2


class EvalRunner(PromotionMixin, EvalReportingMixin):
    """Manages model evaluation and best model (gatekeeper) tracking.

    Evaluation backends are constructor-injected (crucible ships no
    policies, eval loop, game configs, or solver); Cartridge2's shim wires
    in OnnxPolicy/RandomPolicy/evaluate/get_config/solver_eval.
    """

    def __init__(
        self,
        config: LoopConfig,
        wandb_logger: "WandbLogger | None" = None,
        *,
        policy_loader: Callable[[str, float], PolicyLike],
        baseline_policy_factory: Callable[[], PolicyLike],
        run_eval: HeadToHeadEvalLike,
        game_config_getter: Callable[[str], GameConfigLike],
        solver: SolverHooks | None = None,
    ):
        """Initialize the evaluation runner.

        Args:
            config: Loop configuration.
            wandb_logger: Optional W&B logger for eval metrics.
            policy_loader: Loads a model policy, called as
                ``policy_loader(model_path_str, temperature)``. Replaces
                Cartridge2's ``OnnxPolicy(str(path), temperature=...)``.
            baseline_policy_factory: Returns a fresh baseline opponent per
                call. Replaces ``RandomPolicy()``.
            run_eval: Head-to-head evaluation function, invoked with the
                keywords ``player1``, ``player2``, ``env_id``, ``config``,
                ``num_games``, ``verbose``. Replaces Cartridge2's
                ``evaluate``.
            game_config_getter: Returns the game config for an env id; the
                result is passed through opaquely to ``run_eval`` and
                ``solver.evaluate``. Replaces ``get_config``.
            solver: Perfect-solver scoring hooks (scorer construction +
                evaluation). None disables all solver paths; with hooks
                injected, solver eval keeps its connect4-only gating.
        """
        self.config = config
        self.wandb_logger = wandb_logger
        self._policy_loader = policy_loader
        self._baseline_policy_factory = baseline_policy_factory
        self._run_eval = run_eval
        self._game_config_getter = game_config_getter
        self._solver = solver
        self.best_model_iteration: int | None = None
        self.best_solver_rate: float | None = None
        # Perfect-solver scoring: one scorer for the whole run (its position
        # cache persists across iterations), disabled permanently on failure.
        self._solver_scorer: object | None = None
        self._solver_disabled: bool = False
        self._promotion_fallback_warned: bool = False
        self._load_best_model_info()

    def _load_policy(self, model_path, temperature: float) -> PolicyLike:
        """Load one model through the injected loader.

        Wraps whatever the host's loader raises in :class:`ModelLoadError` so
        an unloadable model file is distinguishable from a match that failed
        to play -- see the handlers in :meth:`run`.
        """
        try:
            return self._policy_loader(str(model_path), temperature)
        except Exception as e:
            raise ModelLoadError(f"Could not load model {model_path}: {e}") from e

    def _solver_enabled(self) -> bool:
        """Solver eval runs only for connect4, when configured and healthy."""
        return (
            self._solver is not None
            and self.config.env_id == "connect4"
            and self.config.solver_games > 0
            and not self._solver_disabled
        )

    def _run_solver_eval(self, model_path, game_config) -> SolverEvalResultsLike | None:
        """Score the candidate model's moves against the perfect solver.

        Fail-soft: any solver problem (solver backend missing, calibration
        or desync failure) logs a warning and disables solver eval for the
        rest of the run — training must never crash over metrics.
        """
        if not self._solver_enabled():
            return None

        try:
            if self._solver_scorer is None:
                self._solver_scorer = self._solver.make_scorer()
            model = self._load_policy(model_path, 0.0)
            results = self._solver.evaluate(
                model=model,
                opponent=self._baseline_policy_factory(),
                scorer=self._solver_scorer,
                env_id=self.config.env_id,
                config=game_config,
                num_games=self.config.solver_games,
                seed=self.config.solver_seed,
            )
            logger.info(
                f"Solver eval: value-optimal {results.overall.value_optimal_rate:.1%}, "
                f"exact-best {results.overall.exact_best_rate:.1%}, "
                f"blunders {results.overall.blunder_rate:.1%} "
                f"({results.overall.positions} positions)"
            )
            return results
        except (ImportError, RuntimeError) as e:
            logger.warning(f"Solver eval unavailable, disabling for this run: {e}")
            self._solver_disabled = True
            return None

    @property
    def best_iteration(self) -> int | None:
        """Get the iteration number of the current best model."""
        return self.best_model_iteration

    def _decide_vs_best(
        self,
        current_policy,
        game_config,
        candidate_solver_rate: float | None,
        promotion_metric: str,
    ) -> tuple[float, float, bool]:
        """Run the gatekeeper evaluation and return the promotion verdict.

        Deliberately does **not** promote. Deciding and applying are split so
        the caller can finish every evaluation and build the eval record
        before anything durable changes -- see :meth:`run`. The one durable
        write reachable from here is ``_ensure_best_solver_rate``'s backfill,
        which records a fact about the *existing* best model and is true
        regardless of how this decision goes.

        The very first evaluation has no best model to play against: the
        candidate is credited with a 100% win rate and promoted
        unconditionally. Otherwise the candidate plays against best.onnx and
        ``should_promote`` decides using the effective promotion metric.

        Returns:
            Tuple of (win_rate_vs_best, draw_rate_vs_best, promote).
        """
        if not self.config.best_model_path.exists():
            # First iteration: current becomes best
            logger.info("No best model yet - current model will become best")
            return 1.0, 0.0, True

        logger.info(
            f"Evaluating vs best model (iter {self.best_model_iteration}) "
            f"- {self.config.eval_games} games..."
        )
        best_policy = self._load_policy(self.config.best_model_path, EVAL_TEMPERATURE)

        vs_best_results = self._run_eval(
            player1=current_policy,
            player2=best_policy,
            env_id=self.config.env_id,
            config=game_config,
            num_games=self.config.eval_games,
            verbose=False,
        )

        vs_best_win_rate = vs_best_results.player1_win_rate
        vs_best_draw_rate = vs_best_results.draw_rate

        logger.info(
            f"vs Best (iter {self.best_model_iteration}): "
            f"Win {vs_best_win_rate:.1%}, Draw {vs_best_draw_rate:.1%}, "
            f"Loss {vs_best_results.player2_win_rate:.1%}"
        )

        # Promotion decision (win_rate or solver_optimal)
        best_solver_rate = (
            self._ensure_best_solver_rate(game_config)
            if promotion_metric == "solver_optimal"
            else self.best_solver_rate
        )
        promote, reason = should_promote(
            promotion_metric=promotion_metric,
            vs_best_win_rate=vs_best_win_rate,
            win_threshold=self.config.eval_win_threshold,
            candidate_solver_rate=candidate_solver_rate,
            best_solver_rate=best_solver_rate,
            margin=self.config.promotion_margin,
        )
        logger.info(f"Promotion decision: {reason}")
        return vs_best_win_rate, vs_best_draw_rate, promote

    def _evaluate_vs_random(
        self, current_policy, game_config
    ) -> tuple[float | None, float | None]:
        """Evaluate the candidate against the random baseline, if enabled.

        Returns:
            Tuple of (win_rate, draw_rate); both None when disabled.
        """
        if not self.config.eval_vs_random:
            return None, None

        logger.info(f"Evaluating vs random - {self.config.eval_games} games...")
        vs_random_results = self._run_eval(
            player1=current_policy,
            player2=self._baseline_policy_factory(),
            env_id=self.config.env_id,
            config=game_config,
            num_games=self.config.eval_games,
            verbose=False,
        )

        logger.info(
            f"vs Random: Win {vs_random_results.player1_win_rate:.1%}, "
            f"Draw {vs_random_results.draw_rate:.1%}, "
            f"Loss {vs_random_results.player2_win_rate:.1%}"
        )
        return vs_random_results.player1_win_rate, vs_random_results.draw_rate

    def run(
        self, iteration: int, eval_history: list[dict]
    ) -> tuple[float | None, float | None, float]:
        """Run evaluation against best model and optionally random baseline.

        Args:
            iteration: Current training iteration.
            eval_history: List to append evaluation records to.

        Returns:
            Tuple of (win_rate_vs_best, draw_rate_vs_best, elapsed_seconds).
        """
        model_path = self.config.latest_model_path

        if not model_path.exists():
            logger.warning(f"Model not found for evaluation: {model_path}")
            return None, None, 0.0

        start_time = time.time()
        game_config = self._game_config_getter(self.config.env_id)

        try:
            current_policy = self._load_policy(model_path, EVAL_TEMPERATURE)

            # Solver scoring (connect4 only) runs before the promotion
            # decision so the candidate's rate can drive it and gets
            # recorded even on the very first promotion.
            solver_results = self._run_solver_eval(model_path, game_config)
            candidate_solver_rate = (
                solver_results.overall.value_optimal_rate if solver_results else None
            )
            promotion_metric = self._effective_promotion_metric()

            vs_best_win_rate, vs_best_draw_rate, became_new_best = self._decide_vs_best(
                current_policy,
                game_config,
                candidate_solver_rate=candidate_solver_rate,
                promotion_metric=promotion_metric,
            )

            vs_random_win_rate, vs_random_draw_rate = self._evaluate_vs_random(
                current_policy, game_config
            )

            # Built before the promotion is applied, so
            # ``vs_best_opponent_iteration`` names the model actually played
            # against rather than the candidate that is about to replace it.
            eval_record = self._build_eval_record(
                iteration,
                vs_best_win_rate=vs_best_win_rate,
                vs_best_draw_rate=vs_best_draw_rate,
                became_new_best=became_new_best,
                vs_random_win_rate=vs_random_win_rate,
                vs_random_draw_rate=vs_random_draw_rate,
                solver_results=solver_results,
                promotion_metric=promotion_metric,
            )

            # Promotion is the last durable act. Every evaluation has now
            # succeeded and the record describing this decision exists, so a
            # failure after this point cannot leave a promoted best.onnx that
            # nothing accounts for -- and a failure before it leaves the
            # previous best model untouched.
            if became_new_best:
                self.promote_to_best(
                    iteration,
                    vs_best_win_rate,
                    solver_rate=candidate_solver_rate,
                    metric=promotion_metric,
                )

            eval_history.append(eval_record)
            self._append_solver_history(solver_results, iteration)
            self._log_eval_to_wandb(eval_record, solver_results)

            return vs_best_win_rate, vs_best_draw_rate, time.time() - start_time

        except ModelLoadError:
            # Distinct from a failed match: a model file that will not load
            # stays broken, so this repeats every iteration and the gatekeeper
            # is out of action until someone acts on it. Kept fail-soft (the
            # loop must not die over metrics) but named so it is greppable and
            # actionable rather than one more "Evaluation failed".
            logger.exception(
                "Evaluation skipped: a model file could not be loaded, so no "
                "promotion decision was made. This will repeat every iteration "
                f"until it is resolved -- check {self.config.latest_model_path} "
                f"and {self.config.best_model_path}."
            )
            return None, None, time.time() - start_time
        except Exception as e:
            logger.exception(f"Evaluation failed: {e}")
            return None, None, time.time() - start_time
