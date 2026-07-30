"""Tests for ActorRunner subprocess handling (via a fake actor executable).

The fake actor's behavior lives in a Python stub (``fake_actor.py``) that the
real ``ActorRunner.run()`` / ``_build_command`` path spawns through a tiny
per-OS launcher, so the same subprocess coverage runs on both POSIX and
Windows. (The launcher exists because ``subprocess.Popen`` cannot exec a bare
Python file as ``cmd[0]``; a Windows ``.cmd`` / POSIX shebang script can.)
"""

import logging
import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from crucible.orchestrator import actor_runner as actor_runner_module
from crucible.orchestrator.actor_runner import ActorRunner
from crucible.orchestrator.config import LoopConfig

# Python stub that stands in for the real actor binary. It records its argv and
# CARTRIDGE_TRACE_ID (one file per --actor-id under <tmp_path>/runs), echoes a
# recognizable line, then exits (or sleeps, for the shutdown test). This is the
# cross-platform replacement for the old ``#!/bin/sh`` script; behavior is
# identical, including an empty env_<id> file when CARTRIDGE_TRACE_ID is unset.
_FAKE_ACTOR_STUB = """\
import os
import signal
import sys
import time

RECORD_DIR = {record_dir!r}
EXIT_CODE = {exit_code}
SLEEP_SECS = {sleep_secs}
IGNORE_SIGTERM = {ignore_sigterm}

if IGNORE_SIGTERM:
    # Stands in for an actor with its own SIGTERM handler, or one blocked in an
    # uninterruptible syscall: only SIGKILL will stop it.
    signal.signal(signal.SIGTERM, lambda *a: None)

actor_id = "unknown"
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--actor-id" and i + 1 < len(args):
        actor_id = args[i + 1]

with open(os.path.join(RECORD_DIR, "args_" + actor_id), "w") as f:
    f.write("\\n".join(args) + "\\n")
with open(os.path.join(RECORD_DIR, "env_" + actor_id), "w") as f:
    f.write(os.environ.get("CARTRIDGE_TRACE_ID", "") + "\\n")

print("fake actor " + actor_id + " running", flush=True)

if SLEEP_SECS:
    time.sleep(SLEEP_SECS)
sys.exit(EXIT_CODE)
"""


def make_fake_actor(tmp_path, exit_code=0, sleep_secs=0.0, ignore_sigterm=False):
    """A stand-in actor executable that records its argv and env, then exits.

    Writes one file per --actor-id under <tmp_path>/runs: args_<id> holds the
    argv (one arg per line) and env_<id> holds CARTRIDGE_TRACE_ID.

    Returns a launcher that ``subprocess.Popen`` can exec directly as cmd[0]:
    a ``.cmd`` shim on Windows, a ``#!/bin/sh`` (chmod +x) script on POSIX.
    Both just re-exec the shared ``fake_actor.py`` stub via ``sys.executable``,
    forwarding the actor CLI flags ``_build_command`` appends, so the fix is
    correct on both platforms rather than a Windows-only workaround.
    """
    record_dir = tmp_path / "runs"
    record_dir.mkdir(exist_ok=True)

    stub = tmp_path / "fake_actor.py"
    stub.write_text(
        _FAKE_ACTOR_STUB.format(
            record_dir=str(record_dir),
            exit_code=exit_code,
            sleep_secs=sleep_secs,
            ignore_sigterm=ignore_sigterm,
        )
    )

    python = sys.executable
    if os.name == "nt":
        launcher = tmp_path / "fake_actor.cmd"
        # %* forwards every appended flag; @echo off keeps the shim silent so
        # only the stub's own line reaches the runner's stdout stream.
        launcher.write_text(f'@echo off\n"{python}" "{stub}" %*\n')
    else:
        launcher = tmp_path / "fake_actor"
        launcher.write_text(f'#!/bin/sh\nexec "{python}" "{stub}" "$@"\n')
        launcher.chmod(0o755)
    return launcher, record_dir


def make_actor_runner(
    tmp_path,
    num_actors=1,
    shutdown_check=None,
    actor_shutdown_grace_seconds=None,
    **fake_kwargs,
):
    script, record_dir = make_fake_actor(tmp_path, **fake_kwargs)
    config_kwargs = {}
    if actor_shutdown_grace_seconds is not None:
        config_kwargs["actor_shutdown_grace_seconds"] = actor_shutdown_grace_seconds
    config = LoopConfig(
        data_dir=tmp_path,
        actor_binary=script,
        num_actors=num_actors,
        **config_kwargs,
    )
    return ActorRunner(config, shutdown_check=shutdown_check), record_dir


def capture_processes(monkeypatch):
    """Collect the real Popen objects ``run()`` spawns, for liveness assertions.

    Keeps the production class free of test-only bookkeeping while still letting
    tests assert on actual process state rather than on elapsed wall-clock time.
    """
    spawned = []
    real_popen = actor_runner_module.subprocess.Popen

    def tracking_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(actor_runner_module.subprocess, "Popen", tracking_popen)
    return spawned


def read_args(record_dir, actor_id):
    return (record_dir / f"args_{actor_id}").read_text().splitlines()


def arg_value(args, flag):
    return args[args.index(flag) + 1]


class TestActorRunnerFindBinary:
    def test_explicit_config_path_used_and_cached(self, tmp_path):
        script, _ = make_fake_actor(tmp_path)
        runner = ActorRunner(LoopConfig(data_dir=tmp_path, actor_binary=script))

        assert runner.find_binary() == script

        # Cached: a later call must not re-validate the config path.
        runner.config.actor_binary = tmp_path / "now-missing"
        assert runner.find_binary() == script

    def test_explicit_config_path_missing_raises(self, tmp_path):
        runner = ActorRunner(
            LoopConfig(data_dir=tmp_path, actor_binary=tmp_path / "missing")
        )

        with pytest.raises(FileNotFoundError, match="Configured actor binary"):
            runner.find_binary()

    def test_env_var_used_when_config_unset(self, tmp_path, monkeypatch):
        script, _ = make_fake_actor(tmp_path)
        monkeypatch.setenv("ACTOR_BINARY", str(script))

        runner = ActorRunner(LoopConfig(data_dir=tmp_path))

        assert runner.find_binary() == script

    def test_env_var_missing_raises(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ACTOR_BINARY", str(tmp_path / "nope"))

        with pytest.raises(FileNotFoundError, match="ACTOR_BINARY not found"):
            ActorRunner(LoopConfig(data_dir=tmp_path)).find_binary()

    def test_auto_detect_first_existing_candidate(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ACTOR_BINARY", raising=False)
        script, _ = make_fake_actor(tmp_path)

        runner = ActorRunner(
            LoopConfig(data_dir=tmp_path),
            binary_candidates=[tmp_path / "missing", script],
        )

        assert runner.find_binary() == script

    def test_no_binary_anywhere_raises_with_searched_paths(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ACTOR_BINARY", raising=False)
        runner = ActorRunner(
            LoopConfig(data_dir=tmp_path),
            binary_candidates=[tmp_path / "a", tmp_path / "b"],
        )

        with pytest.raises(FileNotFoundError, match="Actor binary not found"):
            runner.find_binary()


class TestBinaryCandidatesInjection:
    """The constructor seam that replaced Cartridge2-specific path math."""

    def test_candidates_searched_in_order(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ACTOR_BINARY", raising=False)
        first, _ = make_fake_actor(tmp_path)
        second = tmp_path / "second_actor.sh"
        second.write_text("#!/bin/sh\nexit 0\n")
        second.chmod(0o755)

        runner = ActorRunner(
            LoopConfig(data_dir=tmp_path), binary_candidates=[first, second]
        )

        # Both exist; the earlier candidate wins.
        assert runner.find_binary() == first

    def test_default_is_no_candidates(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ACTOR_BINARY", raising=False)

        runner = ActorRunner(LoopConfig(data_dir=tmp_path))

        assert runner._auto_detect_candidates() == []
        with pytest.raises(FileNotFoundError, match="Actor binary not found"):
            runner.find_binary()

    def test_empty_candidate_list_matches_default(self, tmp_path, monkeypatch):
        monkeypatch.delenv("ACTOR_BINARY", raising=False)

        runner = ActorRunner(LoopConfig(data_dir=tmp_path), binary_candidates=[])

        assert runner._auto_detect_candidates() == []
        with pytest.raises(FileNotFoundError, match="Actor binary not found"):
            runner.find_binary()


class TestActorRunnerRun:
    def test_single_actor_success(self, tmp_path, caplog):
        runner, record_dir = make_actor_runner(tmp_path)

        with caplog.at_level(
            logging.INFO, logger=actor_runner_module.output_logger.name
        ):
            success, elapsed = runner.run(
                num_episodes=5, iteration=1, trace_id="trace-abc"
            )

        assert success is True
        assert elapsed >= 0.0

        args = read_args(record_dir, "actor-1")
        assert arg_value(args, "--max-episodes") == "5"
        assert arg_value(args, "--env-id") == "tictactoe"
        assert arg_value(args, "--actor-id") == "actor-1"
        assert "--no-watch" in args

        # Trace context is forwarded through the subprocess environment.
        assert (record_dir / "env_actor-1").read_text().strip() == "trace-abc"

        # Actor output is relayed to the dedicated output logger, prefixed
        # with the actor id (hosts route/silence it via logging config).
        assert any(
            r.name == actor_runner_module.output_logger.name
            and r.getMessage() == "[actor-1] fake actor actor-1 running"
            for r in caplog.records
        )

    def test_episodes_split_with_remainder_to_first_actor(self, tmp_path):
        runner, record_dir = make_actor_runner(tmp_path, num_actors=3)

        success, _ = runner.run(num_episodes=7, iteration=1)

        assert success is True
        episodes = {
            actor_id: int(arg_value(read_args(record_dir, actor_id), "--max-episodes"))
            for actor_id in ("actor-1", "actor-2", "actor-3")
        }
        assert episodes == {"actor-1": 3, "actor-2": 2, "actor-3": 2}

    def test_zero_episode_actors_not_spawned(self, tmp_path):
        runner, record_dir = make_actor_runner(tmp_path, num_actors=3)

        success, _ = runner.run(num_episodes=1, iteration=1)

        assert success is True
        assert (record_dir / "args_actor-1").exists()
        assert not (record_dir / "args_actor-2").exists()
        assert not (record_dir / "args_actor-3").exists()

    def test_mcts_simulations_follow_ramp_schedule(self, tmp_path):
        runner, record_dir = make_actor_runner(tmp_path)

        runner.run(num_episodes=1, iteration=3)

        args = read_args(record_dir, "actor-1")
        expected = runner.config.get_num_simulations(3)
        assert int(arg_value(args, "--num-simulations")) == expected

    def test_no_trace_id_leaves_env_unset(self, tmp_path, monkeypatch):
        monkeypatch.delenv("CARTRIDGE_TRACE_ID", raising=False)
        runner, record_dir = make_actor_runner(tmp_path)

        runner.run(num_episodes=1, iteration=1)

        assert (record_dir / "env_actor-1").read_text().strip() == ""

    def test_nonzero_exit_reports_failure(self, tmp_path):
        runner, _ = make_actor_runner(tmp_path, exit_code=3)

        success, _ = runner.run(num_episodes=2, iteration=1)

        assert success is False

    def test_one_failing_actor_fails_the_batch(self, tmp_path):
        # Both actors run the same failing script; the batch must report failure.
        runner, _ = make_actor_runner(tmp_path, num_actors=2, exit_code=1)

        success, _ = runner.run(num_episodes=4, iteration=1)

        assert success is False

    def test_spawn_failure_logs_traceback_and_reports_failure(
        self, tmp_path, monkeypatch, caplog
    ):
        runner, _ = make_actor_runner(tmp_path)

        def boom(*args, **kwargs):
            raise RuntimeError("spawn exploded")

        monkeypatch.setattr(actor_runner_module.subprocess, "Popen", boom)

        with caplog.at_level(logging.ERROR, logger=actor_runner_module.logger.name):
            success, _ = runner.run(num_episodes=1, iteration=1)

        assert success is False
        # logger.exception attaches the full traceback, not just str(e).
        assert "Actor(s) failed" in caplog.text
        assert "Traceback" in caplog.text
        assert "spawn exploded" in caplog.text

    def test_shutdown_terminates_running_actors(self, tmp_path, monkeypatch):
        runner, _ = make_actor_runner(
            tmp_path, sleep_secs=30, shutdown_check=lambda: True
        )
        spawned = capture_processes(monkeypatch)

        success, _ = runner.run(num_episodes=1, iteration=1)

        assert success is False
        # Assert the process is actually gone rather than timing the call: a
        # wall-clock bound is the first thing to flake on a loaded CI runner.
        (proc,) = spawned
        assert proc.poll() is not None


class TestActorTermination:
    """Shutdown must always end with dead actors and an accurate log."""

    @staticmethod
    def _stubborn_runner(tmp_path):
        """Runner whose actor ignores SIGTERM, shut down once it is really up.

        Requesting shutdown unconditionally races the child's interpreter
        startup: SIGTERM arriving before the stub installs its handler kills it
        on the default disposition, and the escalation under test never runs.
        Gating on the stub's own record file removes the race without a sleep --
        the file is written after the handler is installed.
        """
        record_dir = tmp_path / "runs"
        started = record_dir / "args_actor-1"
        runner, _ = make_actor_runner(
            tmp_path,
            sleep_secs=120,
            ignore_sigterm=True,
            shutdown_check=started.exists,
            actor_shutdown_grace_seconds=1.0,
        )
        return runner

    def test_sigterm_ignoring_actor_is_killed(self, tmp_path, monkeypatch, caplog):
        # An actor that installs its own SIGTERM handler (or blocks in a syscall)
        # used to survive: terminate() was simply retried, never escalated.
        runner = self._stubborn_runner(tmp_path)
        spawned = capture_processes(monkeypatch)

        with caplog.at_level(logging.WARNING, logger=actor_runner_module.logger.name):
            success, _ = runner.run(num_episodes=1, iteration=1)

        assert success is False
        (proc,) = spawned
        assert proc.poll() is not None  # dead, via SIGKILL
        assert "ignored SIGTERM" in caplog.text

    def test_cooperative_actor_is_not_killed(self, tmp_path, monkeypatch):
        # The common case must stay on the graceful path.
        runner, _ = make_actor_runner(
            tmp_path, sleep_secs=30, shutdown_check=lambda: True
        )
        spawned = capture_processes(monkeypatch)

        runner.run(num_episodes=1, iteration=1)

        (proc,) = spawned
        assert proc.poll() is not None
        # SIGTERM, not SIGKILL: negative returncode is -signal on POSIX.
        if os.name != "nt":
            assert proc.returncode == -signal.SIGTERM

    def test_shutdown_does_not_report_actor_failure(self, tmp_path, caplog):
        # A timeout used to escape into the generic handler, logging
        # "Actor(s) failed" with a traceback for an operator-requested stop.
        runner = self._stubborn_runner(tmp_path)

        with caplog.at_level(logging.DEBUG):
            runner.run(num_episodes=1, iteration=1)

        assert "Actor(s) failed" not in caplog.text
        assert "Traceback" not in caplog.text
        assert "terminated on shutdown" in caplog.text

    def test_terminate_timeout_never_propagates(self, tmp_path, monkeypatch):
        # TimeoutExpired from the grace wait must be handled, not raised.
        runner, _ = make_actor_runner(tmp_path, shutdown_check=lambda: True)

        class StubbornProcess:
            pid = 4242
            stdout = SimpleNamespace(readline=lambda: "")

            def __init__(self):
                self.killed = False

            def poll(self):
                return None

            def terminate(self):
                pass

            def kill(self):
                self.killed = True

            def wait(self, timeout=None):
                if not self.killed:
                    raise subprocess.TimeoutExpired("actor", timeout)
                return -9

        stub = StubbornProcess()
        monkeypatch.setattr(
            actor_runner_module.subprocess, "Popen", lambda *a, **k: stub
        )

        success, _ = runner.run(num_episodes=1, iteration=1)

        assert success is False
        assert stub.killed is True
