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

# How long to wait for a process to disappear after SIGKILL. Unlike the
# SIGTERM grace period this is not configurable: a process that ignores SIGKILL
# is stuck in the kernel, and no amount of extra waiting helps.
_KILL_WAIT_SECONDS = 5.0

# How long to wait for each output-relay thread to drain its pipe once its actor
# has exited. Short: the threads are daemons and the pipes are nearly empty by
# then, so this only covers the last few buffered lines.
_OUTPUT_JOIN_TIMEOUT_SECONDS = 1.0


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

    def _terminate_all(self, actors: list[_ActorProcess]) -> None:
        """Stop every actor, escalating to SIGKILL if SIGTERM is ignored.

        Without the escalation an actor that blocks in a syscall or installs its
        own SIGTERM handler simply survives: it keeps its database connection and
        keeps writing transitions into the data directory the next iteration
        trains on, and on container shutdown it becomes an orphan. This never
        raises -- it is called from shutdown and failure paths where an
        exception would replace the real reason for stopping.
        """
        grace = self.config.actor_shutdown_grace_seconds
        for actor in actors:
            try:
                actor.process.terminate()
            except Exception:
                logger.warning(f"Could not signal {actor.actor_id}", exc_info=True)
        for actor in actors:
            try:
                actor.process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                logger.warning(
                    f"{actor.actor_id} (pid {actor.process.pid}) ignored SIGTERM "
                    f"after {grace:.0f}s; killing it"
                )
                try:
                    actor.process.kill()
                    actor.process.wait(timeout=_KILL_WAIT_SECONDS)
                except Exception:
                    logger.error(
                        f"{actor.actor_id} (pid {actor.process.pid}) survived SIGKILL; "
                        "it may still hold resources",
                        exc_info=True,
                    )
            except Exception:
                logger.warning(f"Error waiting for {actor.actor_id}", exc_info=True)

    @staticmethod
    def _stream_output(proc: subprocess.Popen, actor_id: str) -> None:
        """Relay one actor's combined stdout/stderr to output_logger, line-prefixed."""
        while True:
            line = proc.stdout.readline()
            if not line and proc.poll() is not None:
                break
            if line:
                output_logger.info(f"[{actor_id}] {line.rstrip()}")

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
            threads = []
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
                    self._terminate_all(processes)
                    self._join_output_threads(threads)
                    logger.warning(
                        f"{len(processes)} actor(s) terminated on shutdown "
                        f"after {time.time() - start_time:.1f}s"
                    )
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
                    time.sleep(0.1)

            self._join_output_threads(threads)

            elapsed = time.time() - start_time

            if all_success:
                logger.info(f"All {num_actors} actor(s) completed in {elapsed:.1f}s")
            return all_success, elapsed

        except Exception:
            logger.exception("Actor(s) failed")
            self._terminate_all(processes)
            return False, time.time() - start_time

    @staticmethod
    def _join_output_threads(threads: list[threading.Thread]) -> None:
        """Wait briefly for the relay threads to drain their pipes.

        Bounded so a thread still blocked on a pipe cannot hold up the loop; the
        threads are daemons, so anything left is abandoned at process exit.
        """
        for t in threads:
            t.join(timeout=_OUTPUT_JOIN_TIMEOUT_SECONDS)
