"""Synchronized AlphaZero Training Loop Orchestrator.

This module implements the classic AlphaZero iteration pattern:
1. Clear replay buffer (start fresh with current model)
2. Run actor for N episodes (self-play data generation)
3. Train for M steps on the generated data
4. Evaluate the new model (gatekeeper vs best, optional random baseline)
5. Export new model, repeat

This ensures each training iteration only uses data from the current model,
avoiding the noise that comes from mixing data from many model generations.
"""

import logging
import signal
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from ..protocols import ActorRunnerLike, EvalRunnerLike, ReplayBuffer, TrainerLike
from ..wandb_logger import make_logger
from .config import IterationStats, LoopConfig
from .stats_manager import StatsManager

logger = logging.getLogger(__name__)

# Restrict ``import *`` to the public API so the Cartridge2 composition-root
# shim (from ...orchestrator import *) does not leak this module's imports.
__all__ = ["EXPECTED_TRAIN_METRIC_KEYS", "Orchestrator", "TrainSpec"]

# The per-step metrics-payload contract between the host trainer and
# ``TrainSpec.metrics_hook``: payload key -> W&B metric name. Keys absent
# from a payload are skipped (with a once-per-run warning each), never a
# KeyError. ``grad_norm`` is optional by design: Cartridge2's trainer emits
# it only on gradient-clipping steps, so its absence is expected and draws
# no warning.
EXPECTED_TRAIN_METRIC_KEYS: dict[str, str] = {
    "total_loss": "train/total_loss",
    "value_loss": "train/value_loss",
    "policy_loss": "train/policy_loss",
    "learning_rate": "train/lr",
    "samples_seen": "train/samples_seen",
}
_OPTIONAL_TRAIN_METRIC_KEYS: dict[str, str] = {
    "grad_norm": "train/grad_norm",
}


@dataclass
class TrainSpec:
    """One iteration's training request, handed to the injected trainer factory.

    Mirrors exactly the keyword set the pre-move orchestrator passed to
    Cartridge2's ``TrainerConfig`` -- field names, types, and (for the two
    constants the loop controls, ``max_wait``/``eval_interval``) defaults;
    the field defaults below are the single source for those constants,
    which ``_run_trainer`` deliberately does not override. The host's
    ``trainer_factory`` converts it into its own trainer configuration;
    crucible attaches no meaning to the values beyond constructing them.
    """

    model_dir: str
    stats_path: str
    env_id: str
    total_steps: int
    start_step: int
    batch_size: int
    learning_rate: float
    checkpoint_interval: int
    device: str
    max_wait: float = 60.0  # Short timeout since we know data exists
    eval_interval: int = 0  # Disable trainer's built-in eval, we do it ourselves
    lr_total_steps: int = 0  # Continuous LR decay across iterations (0 = total_steps)
    shutdown_check: Callable[[], bool] | None = None
    # Called by the host trainer once per step as ``metrics_hook(payload, step)``.
    # The payload keys the orchestrator's hook forwards to W&B are listed in
    # EXPECTED_TRAIN_METRIC_KEYS (plus optional ``grad_norm``); missing keys
    # are skipped with a once-per-run warning, extra keys are ignored.
    metrics_hook: Callable[[dict, int], None] | None = None


class Orchestrator:
    """Synchronized AlphaZero training loop orchestrator.

    Uses composition with specialized components for:
    - Actor management (ActorRunner)
    - Evaluation and best model tracking (EvalRunner)
    - Stats persistence (StatsManager)

    Every backend arrives through a required keyword-only factory seam
    (crucible ships no storage, trainer, policies, or tracing).
    Deliberately no defaults: base-class defaults are either impossible
    (EvalRunner has required kwargs) or silently degraded (ActorRunner
    would search zero paths for the actor binary), so a missing factory
    fails loudly at construction. Cartridge2's composition root
    (trainer.orchestrator) binds its concrete pieces.

    By default the constructor installs SIGINT/SIGTERM handlers for
    graceful shutdown (skipped with a warning off the main thread, where
    ``signal.signal`` would raise). Hosts that manage their own signals
    pass ``install_signal_handlers=False`` and call :meth:`request_shutdown`
    themselves; the loop then stops at the next phase boundary exactly as
    it would on SIGINT.
    """

    def __init__(
        self,
        config: LoopConfig,
        *,
        replay_buffer_factory: Callable[[], ReplayBuffer],
        trainer_factory: Callable[[TrainSpec], TrainerLike],
        actor_runner_factory: Callable[..., ActorRunnerLike],
        eval_runner_factory: Callable[..., EvalRunnerLike],
        trace_starter: Callable[[], str],
        install_signal_handlers: bool = True,
    ):
        """Initialize the orchestrator.

        Args:
            config: Loop configuration.
            replay_buffer_factory: Builds the shared transition store,
                called once with no arguments. Replaces Cartridge2's
                ``create_replay_buffer()``.
            trainer_factory: Builds one iteration's trainer from a
                :class:`TrainSpec`, called as ``trainer_factory(spec)``;
                only ``train()`` is called on the result. Replaces the
                lazy ``Trainer(TrainerConfig(...))`` construction.
            actor_runner_factory: Builds the self-play phase, called once as
                ``actor_runner_factory(config, shutdown_check=...)`` --
                today's ``ActorRunner`` construction shape.
            eval_runner_factory: Builds the evaluation phase, called once
                (after auto-resume and W&B logger creation) as
                ``eval_runner_factory(config, wandb_logger=...)`` --
                today's ``EvalRunner`` construction shape.
            trace_starter: Begins one iteration's distributed-tracing
                context in the host's logging system and returns the trace
                id, which is logged and forwarded to the actor phase.
                Replaces Cartridge2's ``generate_trace_id`` +
                ``set_trace_context``.
            install_signal_handlers: Install SIGINT/SIGTERM handlers for
                graceful shutdown (the historical behavior, and the
                default). Pass False when the host process owns signal
                handling; trigger shutdown via :meth:`request_shutdown`
                instead.
        """
        self.config = config
        self._shutdown_requested = False
        self._trainer_factory = trainer_factory
        self._trace_starter = trace_starter
        self._warned_missing_metric_keys: set[str] = set()
        self._replay_buffer_closed = False

        # Directories first: every state write goes through atomic_io, which
        # needs the destination's parent to exist in order to place its temp
        # file there. run_iteration() is public, so this cannot wait for run().
        self._ensure_directories()

        # Initialize shared replay buffer connection (reused across iterations)
        self._replay_buffer = replay_buffer_factory()

        # From here on the buffer holds a real resource (a database connection
        # for the reference consumer). Any failure during the rest of
        # construction must release it: the caller never receives the instance,
        # so it would otherwise have no reference to close.
        try:
            # Initialize components
            self.stats_manager = StatsManager(config)
            self.actor_runner = actor_runner_factory(
                config, shutdown_check=lambda: self._shutdown_requested
            )

            # Initialize state
            self.iteration_history: list[IterationStats] = []
            self.eval_history: list[dict] = []

            # Set up signal handlers for graceful shutdown. signal.signal only
            # works on the main thread, so off it we skip rather than raise --
            # request_shutdown() remains available either way.
            if install_signal_handlers:
                if threading.current_thread() is threading.main_thread():
                    signal.signal(signal.SIGINT, self._signal_handler)
                    signal.signal(signal.SIGTERM, self._signal_handler)
                else:
                    logger.warning(
                        "Not on the main thread; skipping SIGINT/SIGTERM handler "
                        "installation (use request_shutdown() to stop the loop)"
                    )

            # Auto-resume from previous state if start_iteration is default (1)
            self._auto_resume_if_needed()

            # W&B logger and eval runner are created after auto-resume so the
            # run name reflects the actual starting iteration.
            start = self.config.start_iteration
            run_name = (
                f"{config.env_id}_loop_it{start:03d}_{datetime.now():%Y%m%d-%H%M%S}"
            )
            self.wandb_logger = make_logger(
                wandb_config=config.wandb,
                run_name=run_name,
                run_config=self._run_config_dict(),
                tags=(config.env_id, "alphazero", "loop"),
            )
            self.eval_runner = eval_runner_factory(
                config, wandb_logger=self.wandb_logger
            )
        except BaseException:
            self._close_replay_buffer()
            raise

    def _signal_handler(self, signum: int, frame: Any) -> None:
        """Handle shutdown signals gracefully."""
        logger.warning(f"Received signal {signum}, requesting shutdown...")
        self._shutdown_requested = True

    def request_shutdown(self) -> None:
        """Request a graceful stop at the next phase boundary.

        The public equivalent of receiving SIGINT/SIGTERM, for hosts that
        construct the orchestrator with ``install_signal_handlers=False``
        (or run it off the main thread) and manage shutdown themselves.
        Idempotent and safe to call from any thread.
        """
        logger.warning("Shutdown requested via request_shutdown()")
        self._shutdown_requested = True

    def _run_config_dict(self) -> dict:
        """LoopConfig as a JSON-friendly dict for the W&B run config."""
        raw = asdict(self.config)
        return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}

    def _train_metrics_hook(self, payload: dict, step: int) -> None:
        """Forward trainer per-step metrics to W&B under the train/ prefix.

        Tolerant of payload drift: keys from EXPECTED_TRAIN_METRIC_KEYS
        that the host trainer omits are skipped with a once-per-run warning
        each (never a KeyError), optional keys are skipped silently, and an
        empty result logs nothing.
        """
        metrics = {}
        for key, wandb_key in EXPECTED_TRAIN_METRIC_KEYS.items():
            if key in payload:
                metrics[wandb_key] = payload[key]
            elif key not in self._warned_missing_metric_keys:
                self._warned_missing_metric_keys.add(key)
                logger.warning(
                    f"Trainer metrics payload missing expected key {key!r}; "
                    "skipping it for the rest of the run"
                )
        for key, wandb_key in _OPTIONAL_TRAIN_METRIC_KEYS.items():
            if key in payload:
                metrics[wandb_key] = payload[key]
        if metrics:
            self.wandb_logger.log(metrics, step=step)

    def _auto_resume_if_needed(self) -> None:
        """Auto-resume from previous state if start_iteration is default (1)."""
        # Only auto-resume if start_iteration is the default value (1)
        if self.config.start_iteration != 1:
            logger.debug(
                f"start_iteration={self.config.start_iteration} (not default), "
                "skipping auto-resume"
            )
            return

        history, eval_history, start_iteration = (
            self.stats_manager.load_previous_state()
        )

        if start_iteration > 1:
            self.config.start_iteration = start_iteration
            self.iteration_history = history
            self.eval_history = eval_history

    def _ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        self.config.data_dir.mkdir(parents=True, exist_ok=True)
        self.config.models_dir.mkdir(parents=True, exist_ok=True)

    def _clear_replay_buffer(self) -> int:
        """Clear all transitions from the replay buffer.

        Returns the number of deleted transitions.
        """
        deleted = self._replay_buffer.clear_transitions()
        self._replay_buffer.vacuum()
        logger.info(f"Cleared {deleted} transitions from replay buffer (vacuumed)")
        return deleted

    def _get_transition_count(self) -> int:
        """Get the current number of transitions in the replay buffer."""
        return self._replay_buffer.count(env_id=self.config.env_id)

    def _final_iteration(self) -> int:
        """The highest iteration number this run will reach.

        ``iterations`` counts the iterations this invocation runs, so a resumed
        run ends past it: resuming at 41 with ``iterations=100`` covers 41..140.
        """
        return self.config.start_iteration + self.config.iterations - 1

    def _lr_total_steps(self) -> int:
        """Horizon handed to the host trainer for continuous LR decay.

        Must cover every step this run will actually take. It was previously
        ``iterations * steps_per_iteration``, computed as if the run began at
        iteration 1, so on any resumed run the later iterations' ``start_step``
        ran past the end of the schedule -- resuming at 3 with iterations=100
        and steps_per_iteration=1000 gave a 100,000-step horizon for a run whose
        final iteration starts at step 101,000. Depending on the host's
        scheduler that clamps, zeroes, or wraps the learning rate for the tail
        of every resumed run, silently and with no warning from either side.
        """
        return max(self._final_iteration(), 1) * self.config.steps_per_iteration

    def _run_trainer(self, num_steps: int, start_step: int) -> tuple[bool, float]:
        """Run the trainer for a specified number of steps.

        Returns (success, elapsed_seconds).
        """
        lr_total_steps = self._lr_total_steps()
        # The LR horizon must cover this iteration's steps, or the host's
        # scheduler is being asked to extrapolate past its own end.
        if start_step + num_steps > lr_total_steps:
            raise AssertionError(
                f"LR schedule horizon {lr_total_steps} does not cover steps "
                f"{start_step}..{start_step + num_steps} of iteration range "
                f"{self.config.start_iteration}..{self._final_iteration()}"
            )

        spec = TrainSpec(
            model_dir=str(self.config.models_dir),
            stats_path=str(self.config.stats_path),
            env_id=self.config.env_id,
            total_steps=num_steps,
            start_step=start_step,
            batch_size=self.config.batch_size,
            learning_rate=self.config.learning_rate,
            checkpoint_interval=self.config.checkpoint_interval,
            device=self.config.resolve_device(),
            # max_wait / eval_interval: TrainSpec's field defaults are the
            # single source for these two loop-controlled constants.
            lr_total_steps=lr_total_steps,  # Continuous LR decay across iterations
            shutdown_check=lambda: self._shutdown_requested,  # Pass shutdown check
            metrics_hook=self._train_metrics_hook,  # Forward step metrics to W&B
        )

        logger.info(f"Starting trainer for {num_steps} steps (start_step={start_step})")
        start_time = time.time()

        try:
            trainer = self._trainer_factory(spec)
            stats = trainer.train()
            elapsed = time.time() - start_time

            logger.info(
                f"Trainer completed in {elapsed:.1f}s, final loss: {stats.total_loss:.4f}"
            )
            return True, elapsed

        except Exception:
            logger.exception("Trainer failed")
            return False, time.time() - start_time

    def run_iteration(self, iteration: int) -> IterationStats | None:
        """Run a single training iteration.

        Returns iteration stats, or None if shutdown was requested.
        """
        iter_start = time.time()
        num_simulations = self.config.get_num_simulations(iteration)

        # Generate trace ID for this iteration (for distributed tracing)
        trace_id = self._trace_starter()

        logger.info("=" * 60)
        logger.info(
            f"ITERATION {iteration} | MCTS simulations: {num_simulations}",
            extra={
                "event": "iteration_start",
                "iteration": iteration,
                "trace_id": trace_id,
            },
        )
        logger.info("=" * 60)

        # Step 1: Clear replay buffer
        logger.info("Step 1: Clearing replay buffer...")
        self._clear_replay_buffer()

        if self._shutdown_requested:
            return None

        # Step 2: Run actor for N episodes
        logger.info(
            f"Step 2: Running actor for {self.config.episodes_per_iteration} episodes..."
        )
        actor_success, actor_time = self.actor_runner.run(
            self.config.episodes_per_iteration, iteration, trace_id=trace_id
        )

        if not actor_success:
            if self._shutdown_requested:
                return None
            logger.error("Actor failed, aborting iteration")
            return None

        transitions_count = self._get_transition_count()
        logger.info(f"Actor generated {transitions_count} transitions")

        if self._shutdown_requested:
            return None

        # Step 3: Train for M steps
        start_step = (iteration - 1) * self.config.steps_per_iteration
        logger.info(f"Step 3: Training for {self.config.steps_per_iteration} steps...")
        trainer_success, trainer_time = self._run_trainer(
            self.config.steps_per_iteration, start_step
        )

        if not trainer_success:
            if self._shutdown_requested:
                return None
            logger.error("Trainer failed, aborting iteration")
            return None

        if self._shutdown_requested:
            return None

        # Step 4: Run evaluation (if enabled)
        eval_time = 0.0
        win_rate = None
        draw_rate = None

        should_eval = (
            self.config.eval_interval > 0 and iteration % self.config.eval_interval == 0
        )

        if should_eval:
            logger.info("Step 4: Running evaluation...")
            win_rate, draw_rate, eval_time = self.eval_runner.run(
                iteration, self.eval_history
            )
            # Save eval stats and update frontend stats
            self.stats_manager.save_eval_stats(self.eval_history)
            self.stats_manager.update_stats_with_eval(
                self.eval_history, self.eval_runner.best_iteration
            )
        else:
            if self.config.eval_interval > 0:
                remaining = (
                    self.config.eval_interval - iteration % self.config.eval_interval
                )
                next_eval = iteration + remaining
                logger.info(
                    f"Step 4: Skipping evaluation (next at iteration {next_eval})"
                )
            else:
                logger.info("Step 4: Evaluation disabled (eval_interval=0)")

        total_time = time.time() - iter_start

        stats = IterationStats(
            iteration=iteration,
            episodes_generated=self.config.episodes_per_iteration,
            transitions_generated=transitions_count,
            training_steps=self.config.steps_per_iteration,
            actor_time_seconds=actor_time,
            trainer_time_seconds=trainer_time,
            eval_time_seconds=eval_time,
            total_time_seconds=total_time,
            eval_win_rate=win_rate,
            eval_draw_rate=draw_rate,
        )

        self.wandb_logger.log(
            {
                "loop/iteration": iteration,
                "loop/actor_seconds": actor_time,
                "loop/trainer_seconds": trainer_time,
                "loop/eval_seconds": eval_time,
                "loop/total_seconds": total_time,
                "loop/episodes": stats.episodes_generated,
                "loop/transitions": transitions_count,
                "loop/mcts_simulations": num_simulations,
            },
            step=iteration * self.config.steps_per_iteration,
        )

        logger.info(f"\nIteration {iteration} complete:")
        logger.info(f"  Episodes: {stats.episodes_generated}")
        logger.info(f"  Transitions: {stats.transitions_generated}")
        logger.info(f"  Actor time: {stats.actor_time_seconds:.1f}s")
        logger.info(f"  Trainer time: {stats.trainer_time_seconds:.1f}s")
        if win_rate is not None:
            logger.info(f"  Eval win rate: {win_rate:.1%}")
        logger.info(f"  Total time: {stats.total_time_seconds:.1f}s")

        return stats

    def _log_startup_summary(self) -> None:
        """Log the loop configuration with evaluation status prominently."""
        logger.info("=" * 60)
        logger.info("Synchronized AlphaZero Training")
        logger.info("=" * 60)
        logger.info(f"Environment: {self.config.env_id}")

        # Show resume status
        if self.iteration_history:
            logger.info(
                f"RESUMING from iteration {self.config.start_iteration} "
                f"({len(self.iteration_history)} previous iterations loaded)"
            )
        else:
            logger.info(f"Starting from iteration {self.config.start_iteration}")

        # State the resolved window explicitly: `iterations` counts what this
        # invocation runs, so on a resumed run the last iteration is not
        # `iterations`, and the LR horizon follows the window rather than the
        # count.
        logger.info(
            f"Iterations this session: {self.config.iterations} "
            f"(running {self.config.start_iteration}..{self._final_iteration()})"
        )
        logger.info(f"LR schedule horizon: {self._lr_total_steps()} steps")
        logger.info(f"Episodes per iteration: {self.config.episodes_per_iteration}")
        logger.info(f"Steps per iteration: {self.config.steps_per_iteration}")
        logger.info(f"Parallel actors: {self.config.num_actors}")
        logger.info(f"Data directory: {self.config.data_dir}")

        # Show MCTS simulation ramping settings
        start_sims = self.config.mcts_start_sims
        max_sims = self.config.mcts_max_sims
        ramp_rate = self.config.mcts_sim_ramp_rate
        iters_to_max = (
            max(1, (max_sims - start_sims) // ramp_rate) if ramp_rate > 0 else 1
        )
        logger.info(
            f"MCTS simulations: {start_sims} -> {max_sims} "
            f"(+{ramp_rate}/iter, reaches max at iter {iters_to_max})"
        )

        # Show temperature schedule
        if self.config.temp_threshold > 0:
            logger.info(
                f"Temperature schedule: temp=1.0 for moves 0-{self.config.temp_threshold - 1}, "
                f"temp=0.1 after move {self.config.temp_threshold}"
            )
        else:
            logger.info("Temperature schedule: DISABLED (temp=1.0 for all moves)")

        # Prominently show evaluation settings
        if self.config.eval_interval > 0:
            interval = self.config.eval_interval
            games = self.config.eval_games
            threshold = self.config.eval_win_threshold
            logger.info(
                f"Evaluation: ENABLED (every {interval} iteration(s), {games} games)"
            )
            logger.info(f"  Gatekeeper: win rate > {threshold:.0%} to become new best")
            if self.config.eval_vs_random:
                logger.info("  Also evaluating vs random baseline")
            if self.eval_runner.best_iteration:
                logger.info(
                    f"  Current best model: iteration {self.eval_runner.best_iteration}"
                )
        else:
            logger.info("Evaluation: DISABLED (set eval_interval > 0 to enable)")

        logger.info("=" * 60)

    def _log_completion_summary(self, total_time: float) -> None:
        """Log totals for the finished (or interrupted) training session."""
        total_in_history = len(self.iteration_history)
        # Count only iterations completed in this session
        new_completed = total_in_history - (self.config.start_iteration - 1)

        logger.info("")
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 60)
        if self.config.start_iteration > 1:
            logger.info(
                f"Completed iterations this session: {new_completed} "
                f"(total in history: {total_in_history})"
            )
        else:
            logger.info(f"Completed iterations: {total_in_history}")
        logger.info(f"Session time: {total_time:.1f}s ({total_time/3600:.2f}h)")

        if self.iteration_history:
            total_episodes = sum(s.episodes_generated for s in self.iteration_history)
            total_transitions = sum(
                s.transitions_generated for s in self.iteration_history
            )
            total_steps = sum(s.training_steps for s in self.iteration_history)
            logger.info(f"Total episodes: {total_episodes}")
            logger.info(f"Total transitions: {total_transitions}")
            logger.info(f"Total training steps: {total_steps}")

            # Report final evaluation if available
            final_with_eval = [
                s for s in self.iteration_history if s.eval_win_rate is not None
            ]
            if final_with_eval:
                final = final_with_eval[-1]
                logger.info(
                    f"Final evaluation: {final.eval_win_rate:.1%} win rate vs random"
                )

    def _close_replay_buffer(self) -> None:
        """Release the shared transition store, at most once.

        Idempotent so the construction-failure path and :meth:`run` cannot
        double-close. A failure to close is logged rather than raised: it must
        never replace the exception that is already unwinding.
        """
        if self._replay_buffer_closed:
            return
        self._replay_buffer_closed = True
        try:
            self._replay_buffer.close()
        except Exception:
            logger.exception("Failed to close the replay buffer")

    def run(self) -> None:
        """Run the full training loop."""
        self._log_startup_summary()

        loop_start = time.time()

        try:
            for iteration in range(
                self.config.start_iteration,
                self.config.start_iteration + self.config.iterations,
            ):
                if self._shutdown_requested:
                    logger.warning("Shutdown requested, stopping loop")
                    break

                stats = self.run_iteration(iteration)
                if stats:
                    self.iteration_history.append(stats)
                    self.stats_manager.save_loop_stats(self.iteration_history)
        finally:
            # Always release shared resources, including on shutdown or crash.
            # Previously the buffer was closed on the last line of run(), so any
            # exception from an iteration leaked the connection -- reachable via
            # the commonest misconfiguration, a missing actor binary.
            self.wandb_logger.finish()
            self._close_replay_buffer()

        self._log_completion_summary(time.time() - loop_start)
