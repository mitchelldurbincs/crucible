"""Tests for ActorRunner subprocess handling (via a fake actor executable).

The fake actor's behavior lives in a Python stub (``fake_actor.py``) that the
real ``ActorRunner.run()`` / ``_build_command`` path spawns through a tiny
per-OS launcher, so the same subprocess coverage runs on both POSIX and
Windows. (The launcher exists because ``subprocess.Popen`` cannot exec a bare
Python file as ``cmd[0]``; a Windows ``.cmd`` / POSIX shebang script can.)
"""

import logging
import os
import subprocess
import sys
import time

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
CHATTY_LINES = {chatty_lines}

if IGNORE_SIGTERM:
    # Stands in for an actor wedged in an uninterruptible section: it must be
    # SIGKILLed rather than abandoned as an orphan.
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

for i in range(CHATTY_LINES):
    print("line-" + str(i), flush=True)

if SLEEP_SECS:
    time.sleep(SLEEP_SECS)
sys.exit(EXIT_CODE)
"""


def make_fake_actor(
    tmp_path, exit_code=0, sleep_secs=0.0, ignore_sigterm=False, chatty_lines=0
):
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
            chatty_lines=chatty_lines,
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


def make_actor_runner(tmp_path, num_actors=1, shutdown_check=None, **fake_kwargs):
    script, record_dir = make_fake_actor(tmp_path, **fake_kwargs)
    config = LoopConfig(data_dir=tmp_path, actor_binary=script, num_actors=num_actors)
    return ActorRunner(config, shutdown_check=shutdown_check), record_dir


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

    def test_shutdown_terminates_running_actors(self, tmp_path):
        runner, _ = make_actor_runner(
            tmp_path, sleep_secs=30, shutdown_check=lambda: True
        )

        start = time.time()
        success, _ = runner.run(num_episodes=1, iteration=1)

        assert success is False
        assert time.time() - start < 10  # terminated, not waited out
        assert runner.orphaned_actor_ids == ()

    def test_final_output_is_not_cut_off_by_the_join(self, tmp_path, caplog):
        # A failing actor's last lines are the diagnostically valuable ones,
        # and they arrive exactly as the process exits. Abandoning the relay
        # threads after a fixed 1s join could drop them.
        runner, _ = make_actor_runner(tmp_path, exit_code=3, chatty_lines=200)

        with caplog.at_level(
            logging.INFO, logger=actor_runner_module.output_logger.name
        ):
            success, _ = runner.run(num_episodes=1, iteration=1)

        assert success is False
        relayed = [
            r.getMessage()
            for r in caplog.records
            if r.name == actor_runner_module.output_logger.name
        ]
        assert "[actor-1] line-199" in relayed  # the very last line survived


class TestShutdownEscalation:
    """SIGTERM alone is not enough: an actor that ignores it must be killed."""

    def test_actor_ignoring_sigterm_is_killed(self, tmp_path, monkeypatch):
        # Previously wait(timeout=5) raised TimeoutExpired, which escaped into
        # the generic handler, logged "Actor(s) failed" with a traceback, and
        # left the process running -- an orphan writing stale-model
        # transitions into the shared replay buffer.
        monkeypatch.setattr(actor_runner_module, "TERMINATE_GRACE_SECONDS", 0.5)
        runner, _ = make_actor_runner(
            tmp_path, sleep_secs=30, ignore_sigterm=True, shutdown_check=lambda: True
        )

        start = time.time()
        success, _ = runner.run(num_episodes=1, iteration=1)

        assert success is False
        assert time.time() - start < 20  # killed, not waited out
        assert runner.orphaned_actor_ids == ()  # SIGKILL got it

    def test_intentional_shutdown_logs_no_traceback(
        self, tmp_path, monkeypatch, caplog
    ):
        monkeypatch.setattr(actor_runner_module, "TERMINATE_GRACE_SECONDS", 0.5)
        runner, _ = make_actor_runner(
            tmp_path, sleep_secs=30, ignore_sigterm=True, shutdown_check=lambda: True
        )

        with caplog.at_level(logging.WARNING, logger=actor_runner_module.logger.name):
            runner.run(num_episodes=1, iteration=1)

        assert "Shutdown requested" in caplog.text
        assert "Actor(s) failed" not in caplog.text
        assert "Traceback" not in caplog.text

    def test_survivor_is_reported_not_silently_abandoned(self, tmp_path, caplog):
        # Simulate a process that outlives both signals. The run must say so:
        # a surviving actor keeps polluting the replay buffer.
        runner, _ = make_actor_runner(
            tmp_path, sleep_secs=30, shutdown_check=lambda: True
        )

        class Unkillable:
            returncode = None

            def terminate(self):
                pass

            def kill(self):
                pass

            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired("actor", timeout)

            def poll(self):
                return None

        real_popen = actor_runner_module.subprocess.Popen

        def fake_popen(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            proc.terminate()
            proc.wait()
            unkillable = Unkillable()
            unkillable.stdout = proc.stdout
            return unkillable

        actor_runner_module.subprocess.Popen = fake_popen
        try:
            with caplog.at_level(logging.ERROR, logger=actor_runner_module.logger.name):
                success, _ = runner.run(num_episodes=1, iteration=1)
        finally:
            actor_runner_module.subprocess.Popen = real_popen

        assert success is False
        assert runner.orphaned_actor_ids == ("actor-1",)
        assert "survived SIGTERM and SIGKILL" in caplog.text
        assert "replay buffer" in caplog.text
