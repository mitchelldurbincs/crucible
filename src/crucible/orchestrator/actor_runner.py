"""Actor process management for the orchestrator.

This module handles spawning and managing actor processes for self-play
episode generation.
"""

import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, NamedTuple

from .config import LoopConfig

logger = logging.getLogger(__name__)

# Relayed actor stdout/stderr goes to a dedicated child logger so hosts can
# route or silence the (potentially chatty) subprocess output independently
# of the runner's own log lines.
output_logger = logging.getLogger(__name__ + ".output")

# Shutdown escalates SIGTERM -> SIGKILL. An actor that ignores SIGTERM must
# not be left running: it keeps writing self-play transitions into the shared
# replay buffer, so a restarted run would train on a mix of its own fresh
# data and the orphan's stale-model data -- the exact mixing the synchronized
# loop exists to prevent.
TERMINATE_GRACE_SECONDS = 5.0
KILL_GRACE_SECONDS = 2.0

# Relay threads end at EOF, which the OS guarantees once the child is gone,
# so this bounds only the pathological case of a leaked pipe held open by a
# grandchild process.
OUTPUT_DRAIN_SECONDS = 10.0

# How often the wait loop re-checks process state and the shutdown flag.
POLL_INTERVAL_SECONDS = 0.1


class _ActorProcess(NamedTuple):
    """A spawned actor subprocess plus its episode quota and log label."""

    process: subprocess.Popen
    episodes: int
    actor_id: str


class ActorRunner:
    """Manages actor processes for self-play episode generation."""

    def __init__(
        self,
        config: LoopConfig,
        shutdown_check: Callable[[], bool] | None = None,
        binary_candidates: list[Path] | None = None,
    ):
        """Initialize the actor runner.

        Args:
            config: Loop configuration.
            shutdown_check: Callback that returns True if shutdown was requested.
            binary_candidates: Locations auto-detection searches for the actor
                binary, in order, when neither config.actor_binary nor the
                ACTOR_BINARY environment variable resolves it. crucible
                knows nothing about host build layouts, so None (the default)
                and an empty list both mean auto-detection searches nowhere;
                host repos inject their own paths (Cartridge2's shim passes
                its Docker path and cargo target dirs).
        """
        self.config = config
        self._shutdown_check = shutdown_check or (lambda: False)
        self._actor_binary: Path | None = None
        self._binary_candidates = list(binary_candidates) if binary_candidates else []
        # Actor ids from the most recent run() that could not be stopped.
        # Non-empty means processes may still be writing to the replay buffer.
        self._orphaned_actor_ids: tuple[str, ...] = ()

    @property
    def orphaned_actor_ids(self) -> tuple[str, ...]:
        """Actors from the last run() that survived SIGTERM and SIGKILL.

        Empty in the normal case. Non-empty means processes may still be
        generating episodes into the shared replay buffer, which a host
        should surface before allowing another run to start.
        """
        return self._orphaned_actor_ids

    def _auto_detect_candidates(self) -> list[Path]:
        """Locations to search for the actor binary (constructor-injected)."""
        return list(self._binary_candidates)

    def find_binary(self) -> Path:
        """Find the actor binary, preferring release build.

        Checks in order:
        1. config.actor_binary (if explicitly set)
        2. ACTOR_BINARY environment variable
        3. Injected binary_candidates locations

        Returns:
            Path to the actor binary.

        Raises:
            FileNotFoundError: If no actor binary is found.
        """
        # Return cached binary if already found
        if self._actor_binary is not None:
            return self._actor_binary

        # Check explicit config
        if self.config.actor_binary:
            if self.config.actor_binary.exists():
                self._actor_binary = self.config.actor_binary
                return self._actor_binary
            raise FileNotFoundError(
                f"Configured actor binary not found: {self.config.actor_binary}"
            )

        # Check environment variable
        env_path = os.environ.get("ACTOR_BINARY")
        if env_path:
            path = Path(env_path)
            if path.exists():
                logger.info(f"Using actor binary from ACTOR_BINARY: {path}")
                self._actor_binary = path
                return self._actor_binary
            raise FileNotFoundError(f"ACTOR_BINARY not found: {env_path}")

        # Auto-detect from standard locations
        candidates = self._auto_detect_candidates()
        for candidate in candidates:
            if candidate.exists():
                logger.info(f"Found actor binary: {candidate}")
                self._actor_binary = candidate
                return self._actor_binary

        raise FileNotFoundError(
            f"Actor binary not found. Searched: {[str(c) for c in candidates]}. "
            "Set ACTOR_BINARY environment variable or run 'cd actor && cargo build --release'."
        )

    def _build_command(
        self,
        actor_binary: Path,
        actor_id: str,
        num_episodes: int,
        num_simulations: int,
    ) -> list[str]:
        """Build the CLI invocation for one actor process."""
        return [
            str(actor_binary),
            "--env-id",
            self.config.env_id,
            "--max-episodes",
            str(num_episodes),
            "--data-dir",
            str(self.config.data_dir),
            "--log-interval",
            str(self.config.actor_log_interval),
            "--log-level",
            "info",
            "--num-simulations",
            str(num_simulations),
            "--temp-threshold",
            str(self.config.temp_threshold),
            "--actor-id",
            actor_id,
            "--no-watch",  # Orchestrator pre-loads model; no hot-reload needed
        ]

    @staticmethod
    def _stream_output(proc: subprocess.Popen, actor_id: str) -> None:
        """Relay one actor's combined stdout/stderr to output_logger, line-prefixed.

        Iteration ends at EOF, which is the only condition that matters: a
        text pipe returns "" from a read solely at EOF. The previous
        ``not line and proc.poll() is not None`` guard meant a child that
        closed stdout while still running spun this thread on empty reads.
        Closing the pipe here releases the descriptor deterministically.
        """
        with proc.stdout:
            for line in proc.stdout:
                output_logger.info(f"[{actor_id}] {line.rstrip()}")

    @staticmethod
    def _stop(actor: _ActorProcess) -> bool:
        """Stop one actor, escalating SIGTERM -> SIGKILL.

        Returns True if the process is gone. ``wait`` raises TimeoutExpired
        rather than returning, so without catching it here a hung actor used
        to abort the whole shutdown path and get abandoned.
        """
        for signal_name, stop, grace in (
            ("SIGTERM", actor.process.terminate, TERMINATE_GRACE_SECONDS),
            ("SIGKILL", actor.process.kill, KILL_GRACE_SECONDS),
        ):
            try:
                stop()
                actor.process.wait(timeout=grace)
                return True
            except subprocess.TimeoutExpired:
                logger.warning(
                    f"{actor.actor_id} did not exit within {grace:.0f}s of "
                    f"{signal_name}"
                )
            except OSError as e:
                # Already reaped, or we cannot signal it; poll() below decides.
                logger.debug(f"Signalling {actor.actor_id} failed: {e}")
                break
        return actor.process.poll() is not None

    def _terminate_all(self, processes: list[_ActorProcess]) -> list[str]:
        """Stop every still-running actor; return the ids of any that survived."""
        survivors = [actor.actor_id for actor in processes if not self._stop(actor)]
        if survivors:
            logger.error(
                f"Actor(s) {', '.join(survivors)} survived SIGTERM and SIGKILL and "
                "may still be running. A surviving actor keeps writing transitions "
                "into the shared replay buffer, so the next run would train on a "
                "mix of fresh and stale-model data: stop them before restarting."
            )
        return survivors

    @staticmethod
    def _drain_output(threads: list[threading.Thread]) -> None:
        """Wait for the relay threads to finish streaming.

        Only safe once every child is gone -- EOF is what ends these threads.
        Called then, the timeout is a backstop rather than the normal exit,
        so a failing actor's last lines (the diagnostically valuable ones)
        are no longer cut off by a one-second join.
        """
        for thread in threads:
            thread.join(timeout=OUTPUT_DRAIN_SECONDS)
            if thread.is_alive():
                logger.warning(
                    "An actor output relay did not finish within "
                    f"{OUTPUT_DRAIN_SECONDS:.0f}s; some actor output may be missing"
                )

    def run(
        self, num_episodes: int, iteration: int, trace_id: str | None = None
    ) -> tuple[bool, float]:
        """Run actor(s) for a specified number of episodes.

        Args:
            num_episodes: Total number of self-play episodes to run.
            iteration: Current training iteration (for simulation ramping).
            trace_id: Optional trace ID for distributed tracing correlation.

        Returns:
            Tuple of (success, elapsed_seconds).
        """
        actor_binary = self.find_binary()
        num_actors = self.config.num_actors

        # Calculate MCTS simulations based on iteration (ramping schedule)
        num_simulations = self.config.get_num_simulations(iteration)

        # Split episodes across actors
        base_episodes = num_episodes // num_actors
        remainder = num_episodes % num_actors

        logger.info(
            f"Starting {num_actors} actor(s): {num_simulations} sims (iter {iteration}), "
            f"temp_threshold={self.config.temp_threshold}"
        )

        start_time = time.time()
        processes: list[_ActorProcess] = []
        # Declared before the try so the failure path can clean up whatever
        # was started before the exception.
        threads: list[threading.Thread] = []
        self._orphaned_actor_ids = ()

        try:
            # Spawn all actors
            for i in range(num_actors):
                actor_id = f"actor-{i + 1}"
                # First actor gets remainder episodes
                episodes_for_actor = base_episodes + (remainder if i == 0 else 0)

                if episodes_for_actor == 0:
                    continue

                cmd = self._build_command(
                    actor_binary, actor_id, episodes_for_actor, num_simulations
                )

                if num_actors == 1:
                    logger.info(f"Command: {' '.join(cmd)}")

                # Build environment with trace context for distributed tracing
                env = os.environ.copy()
                if trace_id:
                    env["CARTRIDGE_TRACE_ID"] = trace_id
                    env["CARTRIDGE_TRACE_PARENT"] = f"iteration_{iteration}"

                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )
                processes.append(_ActorProcess(process, episodes_for_actor, actor_id))
                logger.info(f"Started {actor_id} for {episodes_for_actor} episodes")

            # Stream output from all actors using threads
            for actor in processes:
                t = threading.Thread(
                    target=self._stream_output,
                    args=(actor.process, actor.actor_id),
                    daemon=True,
                )
                t.start()
                threads.append(t)

            # Wait for all processes, checking for shutdown
            all_success = True
            while processes:
                if self._shutdown_check():
                    logger.warning("Shutdown requested, terminating actors...")
                    self._orphaned_actor_ids = tuple(self._terminate_all(processes))
                    self._drain_output(threads)
                    return False, time.time() - start_time

                # Check which processes are done
                still_running = []
                for actor in processes:
                    ret = actor.process.poll()
                    if ret is None:
                        still_running.append(actor)
                    elif ret != 0:
                        logger.error(f"{actor.actor_id} exited with code {ret}")
                        all_success = False
                    else:
                        logger.info(
                            f"{actor.actor_id} completed ({actor.episodes} episodes)"
                        )
                processes = still_running

                if processes:
                    time.sleep(POLL_INTERVAL_SECONDS)

            # Every child has exited, so the relay threads are at EOF and this
            # completes promptly. Draining here rather than abandoning the
            # threads is what keeps a failing actor's final lines.
            self._drain_output(threads)

            elapsed = time.time() - start_time

            if all_success:
                logger.info(f"All {num_actors} actor(s) completed in {elapsed:.1f}s")
            return all_success, elapsed

        except Exception:
            logger.exception("Actor(s) failed")
            self._orphaned_actor_ids = tuple(self._terminate_all(processes))
            self._drain_output(threads)
            return False, time.time() - start_time
