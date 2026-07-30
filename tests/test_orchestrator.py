"""Tests for the orchestrator loop coordinator.

TestWandbLifecycle (4 tests) and TestAutoResume (3 tests) moved from
Cartridge2's tests/test_orchestrator_wandb.py, converted from module-global
monkeypatching (create_replay_buffer) to constructor injection through the
new factory seams. The W&B logger is deliberately NOT a seam (the
orchestrator builds it via crucible's own make_logger), so these tests
keep monkeypatching the make_logger module global exactly as before the
move. TestSeamWiring pins the factory call shapes, TrainSpec construction,
and trace propagation; TestIterationFlow drives one full iteration through
fakes.
"""

import json
import logging
import signal
import threading
from types import SimpleNamespace

import pytest

from crucible.orchestrator import orchestrator as orchestrator_module
from crucible.orchestrator.config import IterationStats, LoopConfig
from crucible.orchestrator.orchestrator import Orchestrator, TrainSpec
from crucible.orchestrator.stats_manager import StatsManager


class RecordingLogger:
    """Implements the WandbLogger protocol, recording all calls."""

    enabled = True

    def __init__(self):
        self.logged = []
        self.finish_calls = 0

    def log(self, metrics, step=None):
        self.logged.append((dict(metrics), step))

    def finish(self):
        self.finish_calls += 1


class FakeReplayBuffer:
    """ReplayBuffer protocol fake recording lifecycle calls."""

    def __init__(self, transitions: int = 0):
        self.transitions = transitions
        self.clear_calls = 0
        self.vacuum_calls = 0
        self.close_calls = 0
        self.count_env_ids = []

    def clear_transitions(self) -> int:
        self.clear_calls += 1
        return 0

    def vacuum(self) -> None:
        self.vacuum_calls += 1

    def count(self, env_id: str) -> int:
        self.count_env_ids.append(env_id)
        return self.transitions

    def close(self) -> None:
        self.close_calls += 1


class FakeActorRunner:
    """ActorRunnerLike fake mirroring the (config, shutdown_check=...) shape."""

    def __init__(self, config, shutdown_check=None):
        self.config = config
        self.shutdown_check = shutdown_check
        self.run_calls = []

    def run(self, num_episodes, iteration, trace_id=None):
        self.run_calls.append((num_episodes, iteration, trace_id))
        return True, 0.25


class FakeEvalRunner:
    """EvalRunnerLike fake mirroring the (config, wandb_logger=...) shape."""

    def __init__(self, config, wandb_logger=None):
        self.config = config
        self.wandb_logger = wandb_logger
        self.best_iteration = None
        self.run_calls = []

    def run(self, iteration, eval_history):
        self.run_calls.append(iteration)
        return 0.6, 0.1, 0.5


class FakeTrainer:
    """TrainerLike fake; train() returns a stats object with total_loss."""

    def __init__(self, spec):
        self.spec = spec

    def train(self):
        return SimpleNamespace(total_loss=0.125)


def make_orchestrator(
    tmp_path,
    monkeypatch,
    iterations=0,
    *,
    replay_buffer_factory=None,
    trainer_factory=None,
    actor_runner_factory=None,
    eval_runner_factory=None,
    trace_starter=None,
    install_signal_handlers=True,
    **config_overrides,
):
    """Construct an Orchestrator on fake seams, each overridable per test."""
    recorder = RecordingLogger()
    monkeypatch.setattr(orchestrator_module, "make_logger", lambda **kwargs: recorder)

    config = LoopConfig(
        iterations=iterations,
        data_dir=tmp_path,
        env_id="tictactoe",
        **config_overrides,
    )
    orchestrator = Orchestrator(
        config,
        replay_buffer_factory=replay_buffer_factory or FakeReplayBuffer,
        trainer_factory=trainer_factory or FakeTrainer,
        actor_runner_factory=actor_runner_factory or FakeActorRunner,
        eval_runner_factory=eval_runner_factory or FakeEvalRunner,
        trace_starter=trace_starter or (lambda: "trace-fixed"),
        install_signal_handlers=install_signal_handlers,
    )
    return orchestrator, recorder


def make_iteration_stats(iteration):
    return IterationStats(
        iteration=iteration,
        episodes_generated=10,
        transitions_generated=100,
        training_steps=50,
        actor_time_seconds=1.0,
        trainer_time_seconds=2.0,
        eval_time_seconds=0.5,
        total_time_seconds=3.5,
        eval_win_rate=0.6,
        eval_draw_rate=0.1,
    )


class TestWandbLifecycle:
    def test_finish_called_once_on_normal_completion(self, tmp_path, monkeypatch):
        orchestrator, recorder = make_orchestrator(tmp_path, monkeypatch, iterations=0)

        orchestrator.run()

        assert recorder.finish_calls == 1

    def test_finish_called_when_iteration_raises(self, tmp_path, monkeypatch):
        orchestrator, recorder = make_orchestrator(tmp_path, monkeypatch, iterations=1)

        def boom(iteration):
            raise RuntimeError("iteration exploded")

        monkeypatch.setattr(orchestrator, "run_iteration", boom)

        try:
            orchestrator.run()
        except RuntimeError:
            pass

        assert recorder.finish_calls == 1

    def test_train_metrics_hook_maps_payload(self, tmp_path, monkeypatch):
        orchestrator, recorder = make_orchestrator(tmp_path, monkeypatch)

        orchestrator._train_metrics_hook(
            {
                "step": 410,
                "total_loss": 1.5,
                "value_loss": 0.5,
                "policy_loss": 1.0,
                "learning_rate": 0.001,
                "grad_norm": 2.5,
                "samples_seen": 1024,
            },
            410,
        )

        assert len(recorder.logged) == 1
        metrics, step = recorder.logged[0]
        assert step == 410
        assert metrics["train/total_loss"] == 1.5
        assert metrics["train/lr"] == 0.001
        assert metrics["train/grad_norm"] == 2.5
        assert metrics["train/samples_seen"] == 1024

    def test_run_config_dict_is_json_friendly(self, tmp_path, monkeypatch):
        orchestrator, _ = make_orchestrator(tmp_path, monkeypatch)

        run_config = orchestrator._run_config_dict()

        assert run_config["data_dir"] == str(tmp_path)
        assert run_config["env_id"] == "tictactoe"
        json.dumps(run_config)  # W&B run config must be JSON-serializable


class TestAutoResume:
    def test_auto_resume_picks_up_previous_iterations(self, tmp_path, monkeypatch):
        StatsManager(LoopConfig(data_dir=tmp_path)).save_loop_stats(
            [make_iteration_stats(1), make_iteration_stats(2)]
        )

        orchestrator, _ = make_orchestrator(tmp_path, monkeypatch)

        assert orchestrator.config.start_iteration == 3
        assert [s.iteration for s in orchestrator.iteration_history] == [1, 2]

    def test_auto_resume_restores_eval_history(self, tmp_path, monkeypatch):
        manager = StatsManager(LoopConfig(data_dir=tmp_path))
        manager.save_loop_stats([make_iteration_stats(1)])
        manager.save_eval_stats([{"iteration": 1, "vs_best_win_rate": 0.6}])

        orchestrator, _ = make_orchestrator(tmp_path, monkeypatch)

        assert orchestrator.eval_history == [{"iteration": 1, "vs_best_win_rate": 0.6}]

    def test_explicit_start_iteration_skips_auto_resume(self, tmp_path, monkeypatch):
        StatsManager(LoopConfig(data_dir=tmp_path)).save_loop_stats(
            [make_iteration_stats(1)]
        )

        orchestrator, _ = make_orchestrator(tmp_path, monkeypatch, start_iteration=5)

        assert orchestrator.config.start_iteration == 5
        assert orchestrator.iteration_history == []


class TestSeamWiring:
    """Pins the injected factory seams to today's Cartridge2 call shapes."""

    def test_replay_buffer_created_once_and_closed_after_run(
        self, tmp_path, monkeypatch
    ):
        buffers = []

        def factory():
            buffers.append(FakeReplayBuffer())
            return buffers[-1]

        orchestrator, _ = make_orchestrator(
            tmp_path, monkeypatch, iterations=0, replay_buffer_factory=factory
        )
        # One shared connection at construction, reused across iterations.
        assert len(buffers) == 1

        orchestrator.run()

        assert buffers[0].close_calls == 1

    def test_replay_buffer_cleared_and_counted_per_iteration(
        self, tmp_path, monkeypatch
    ):
        buffer = FakeReplayBuffer(transitions=123)
        orchestrator, _ = make_orchestrator(
            tmp_path,
            monkeypatch,
            iterations=1,
            replay_buffer_factory=lambda: buffer,
            eval_interval=0,
        )

        orchestrator.run()

        assert buffer.clear_calls == 1
        assert buffer.vacuum_calls == 1
        assert buffer.count_env_ids == ["tictactoe"]
        assert orchestrator.iteration_history[0].transitions_generated == 123

    def test_actor_runner_factory_receives_config_and_live_shutdown_check(
        self, tmp_path, monkeypatch
    ):
        orchestrator, _ = make_orchestrator(tmp_path, monkeypatch)
        runner = orchestrator.actor_runner

        assert isinstance(runner, FakeActorRunner)
        assert runner.config is orchestrator.config
        # The shutdown check must be live, not a snapshot of the flag.
        assert runner.shutdown_check() is False
        orchestrator._shutdown_requested = True
        assert runner.shutdown_check() is True

    def test_eval_runner_factory_receives_config_and_wandb_logger(
        self, tmp_path, monkeypatch
    ):
        orchestrator, recorder = make_orchestrator(tmp_path, monkeypatch)
        runner = orchestrator.eval_runner

        assert isinstance(runner, FakeEvalRunner)
        assert runner.config is orchestrator.config
        assert runner.wandb_logger is recorder
        assert runner.wandb_logger is orchestrator.wandb_logger

    def test_wandb_run_name_reflects_resumed_start_iteration(
        self, tmp_path, monkeypatch
    ):
        # The logger (and thus the eval runner) is created after auto-resume
        # so the run name carries the actual starting iteration.
        StatsManager(LoopConfig(data_dir=tmp_path)).save_loop_stats(
            [make_iteration_stats(1), make_iteration_stats(2)]
        )
        captured = {}

        def capturing_make_logger(**kwargs):
            captured.update(kwargs)
            return RecordingLogger()

        monkeypatch.setattr(orchestrator_module, "make_logger", capturing_make_logger)
        config = LoopConfig(iterations=0, data_dir=tmp_path, env_id="tictactoe")

        Orchestrator(
            config,
            replay_buffer_factory=FakeReplayBuffer,
            trainer_factory=FakeTrainer,
            actor_runner_factory=FakeActorRunner,
            eval_runner_factory=FakeEvalRunner,
            trace_starter=lambda: "trace-fixed",
        )

        assert "tictactoe_loop_it003_" in captured["run_name"]
        assert captured["wandb_config"] is config.wandb
        assert captured["tags"] == ("tictactoe", "alphazero", "loop")

    def test_trainspec_mirrors_pre_move_trainer_config_kwargs(
        self, tmp_path, monkeypatch
    ):
        specs = []

        def factory(spec):
            specs.append(spec)
            return FakeTrainer(spec)

        orchestrator, _ = make_orchestrator(
            tmp_path,
            monkeypatch,
            iterations=4,
            trainer_factory=factory,
            steps_per_iteration=50,
            batch_size=32,
            learning_rate=0.005,
            checkpoint_interval=25,
            device="cpu",
        )

        orchestrator.run_iteration(3)

        (spec,) = specs
        assert spec.model_dir == str(orchestrator.config.models_dir)
        assert spec.stats_path == str(orchestrator.config.stats_path)
        assert spec.env_id == "tictactoe"
        assert spec.total_steps == 50
        assert spec.start_step == 100  # (iteration - 1) * steps_per_iteration
        assert spec.batch_size == 32
        assert spec.learning_rate == 0.005
        assert spec.checkpoint_interval == 25
        assert spec.device == "cpu"
        assert spec.max_wait == 60.0
        assert spec.eval_interval == 0  # trainer's built-in eval stays off
        assert spec.lr_total_steps == 200  # iterations * steps_per_iteration
        assert spec.metrics_hook == orchestrator._train_metrics_hook
        # Live shutdown check, exactly like the actor runner's.
        assert spec.shutdown_check() is False
        orchestrator._shutdown_requested = True
        assert spec.shutdown_check() is True

    def test_lr_horizon_covers_every_step_of_a_resumed_run(self, tmp_path, monkeypatch):
        # `iterations` counts this invocation's iterations, so resuming at 3
        # with iterations=4 runs 3..6. The horizon used to be computed as if the
        # run began at 1, leaving the tail of every resumed run past the end of
        # the host's LR schedule.
        StatsManager(LoopConfig(data_dir=tmp_path)).save_loop_stats(
            [make_iteration_stats(1), make_iteration_stats(2)]
        )
        specs = []

        def factory(spec):
            specs.append(spec)
            return FakeTrainer(spec)

        orchestrator, _ = make_orchestrator(
            tmp_path,
            monkeypatch,
            iterations=4,
            trainer_factory=factory,
            steps_per_iteration=50,
            eval_interval=0,
        )
        assert orchestrator.config.start_iteration == 3

        orchestrator.run()

        assert [s.start_step for s in specs] == [100, 150, 200, 250]
        for spec in specs:
            assert spec.start_step + spec.total_steps <= spec.lr_total_steps
        # Horizon follows the final iteration (6), not the count (4).
        assert {s.lr_total_steps for s in specs} == {300}

    def test_lr_horizon_unchanged_for_a_fresh_run(self, tmp_path, monkeypatch):
        specs = []
        orchestrator, _ = make_orchestrator(
            tmp_path,
            monkeypatch,
            iterations=4,
            trainer_factory=lambda spec: specs.append(spec) or FakeTrainer(spec),
            steps_per_iteration=50,
        )

        orchestrator.run_iteration(1)

        assert specs[0].lr_total_steps == 200  # iterations * steps_per_iteration

    def test_horizon_breach_aborts_the_run_and_releases_the_buffer(
        self, tmp_path, monkeypatch
    ):
        # Guards the invariant itself. A breach means the LR schedule is wrong,
        # so it propagates rather than being folded into the "trainer failed"
        # path: continuing would silently mis-train for the rest of the run.
        trainers = []
        buffer = FakeReplayBuffer()
        orchestrator, _ = make_orchestrator(
            tmp_path,
            monkeypatch,
            iterations=2,
            replay_buffer_factory=lambda: buffer,
            trainer_factory=lambda spec: trainers.append(spec) or FakeTrainer(spec),
            steps_per_iteration=50,
        )
        monkeypatch.setattr(orchestrator, "_lr_total_steps", lambda: 10)

        with pytest.raises(AssertionError, match="does not cover steps"):
            orchestrator.run()

        assert trainers == []  # never constructed on a bad schedule
        assert buffer.close_calls == 1  # and the run still cleans up

    def test_trainspec_defaults_mirror_orchestrator_constants(self):
        spec = TrainSpec(
            model_dir="m",
            stats_path="s",
            env_id="e",
            total_steps=1,
            start_step=0,
            batch_size=1,
            learning_rate=0.1,
            checkpoint_interval=1,
            device="cpu",
        )

        assert spec.max_wait == 60.0
        assert spec.eval_interval == 0
        assert spec.lr_total_steps == 0
        assert spec.shutdown_check is None
        assert spec.metrics_hook is None

    def test_trace_starter_called_per_iteration_and_forwarded_to_actor(
        self, tmp_path, monkeypatch
    ):
        traces = []

        def starter():
            traces.append(f"trace-{len(traces) + 1}")
            return traces[-1]

        actors = []

        def actor_factory(config, shutdown_check=None):
            actors.append(FakeActorRunner(config, shutdown_check))
            return actors[-1]

        orchestrator, _ = make_orchestrator(
            tmp_path,
            monkeypatch,
            iterations=2,
            trace_starter=starter,
            actor_runner_factory=actor_factory,
            eval_interval=0,
            episodes_per_iteration=7,
        )

        orchestrator.run()

        assert traces == ["trace-1", "trace-2"]
        (actor,) = actors
        assert actor.run_calls == [(7, 1, "trace-1"), (7, 2, "trace-2")]


class TestReplayBufferLifecycle:
    """The shared transition store is a real connection; it must always close."""

    def test_closed_once_on_normal_completion(self, tmp_path, monkeypatch):
        buffer = FakeReplayBuffer()
        orchestrator, _ = make_orchestrator(
            tmp_path, monkeypatch, iterations=0, replay_buffer_factory=lambda: buffer
        )

        orchestrator.run()

        assert buffer.close_calls == 1

    def test_closed_when_iteration_raises(self, tmp_path, monkeypatch):
        # The exception must still propagate -- cleanup, not suppression.
        buffer = FakeReplayBuffer()
        orchestrator, _ = make_orchestrator(
            tmp_path,
            monkeypatch,
            iterations=1,
            replay_buffer_factory=lambda: buffer,
        )
        monkeypatch.setattr(
            orchestrator, "run_iteration", lambda i: (_ for _ in ()).throw(OSError("x"))
        )

        with pytest.raises(OSError):
            orchestrator.run()

        assert buffer.close_calls == 1

    def test_closed_when_actor_runner_raises_missing_binary(
        self, tmp_path, monkeypatch
    ):
        # The commonest misconfiguration: find_binary() raises before the
        # ActorRunner's own try block, so it propagates all the way out.
        buffer = FakeReplayBuffer()

        class MissingBinaryActorRunner(FakeActorRunner):
            def run(self, num_episodes, iteration, trace_id=None):
                raise FileNotFoundError("Actor binary not found")

        orchestrator, _ = make_orchestrator(
            tmp_path,
            monkeypatch,
            iterations=2,
            replay_buffer_factory=lambda: buffer,
            actor_runner_factory=MissingBinaryActorRunner,
        )

        with pytest.raises(FileNotFoundError):
            orchestrator.run()

        assert buffer.close_calls == 1

    def test_closed_when_construction_fails_after_buffer_created(
        self, tmp_path, monkeypatch
    ):
        # The caller never gets the instance, so nothing else could close it.
        buffer = FakeReplayBuffer()

        def exploding_eval_runner_factory(config, wandb_logger=None):
            raise RuntimeError("eval runner wiring is wrong")

        with pytest.raises(RuntimeError, match="eval runner wiring"):
            make_orchestrator(
                tmp_path,
                monkeypatch,
                replay_buffer_factory=lambda: buffer,
                eval_runner_factory=exploding_eval_runner_factory,
            )

        assert buffer.close_calls == 1

    def test_close_failure_does_not_mask_the_original_exception(
        self, tmp_path, monkeypatch, caplog
    ):
        class UncloseableBuffer(FakeReplayBuffer):
            def close(self):
                super().close()
                raise OSError("connection already dropped")

        buffer = UncloseableBuffer()
        orchestrator, _ = make_orchestrator(
            tmp_path,
            monkeypatch,
            iterations=1,
            replay_buffer_factory=lambda: buffer,
        )
        monkeypatch.setattr(
            orchestrator,
            "run_iteration",
            lambda i: (_ for _ in ()).throw(ValueError("the real problem")),
        )

        with caplog.at_level(logging.ERROR, logger=orchestrator_module.__name__):
            with pytest.raises(ValueError, match="the real problem"):
                orchestrator.run()

        assert "Failed to close the replay buffer" in caplog.text

    def test_close_is_idempotent_across_paths(self, tmp_path, monkeypatch):
        buffer = FakeReplayBuffer()
        orchestrator, _ = make_orchestrator(
            tmp_path, monkeypatch, iterations=0, replay_buffer_factory=lambda: buffer
        )

        orchestrator.run()
        orchestrator._close_replay_buffer()

        assert buffer.close_calls == 1


class TestShutdownControls:
    def test_default_installs_sigint_and_sigterm_handlers(self, tmp_path, monkeypatch):
        installed = []
        monkeypatch.setattr(
            orchestrator_module.signal,
            "signal",
            lambda signum, handler: installed.append((signum, handler)),
        )

        orchestrator, _ = make_orchestrator(tmp_path, monkeypatch)

        assert [signum for signum, _ in installed] == [signal.SIGINT, signal.SIGTERM]
        assert all(handler == orchestrator._signal_handler for _, handler in installed)

    def test_opt_out_installs_no_handlers(self, tmp_path, monkeypatch):
        installed = []
        monkeypatch.setattr(
            orchestrator_module.signal,
            "signal",
            lambda signum, handler: installed.append(signum),
        )

        make_orchestrator(tmp_path, monkeypatch, install_signal_handlers=False)

        assert installed == []

    def test_off_main_thread_construction_skips_handlers(
        self, tmp_path, monkeypatch, caplog
    ):
        # signal.signal raises ValueError off the main thread; construction
        # must skip installation with a warning instead of propagating it.
        results = {}

        def construct():
            try:
                results["orchestrator"], _ = make_orchestrator(tmp_path, monkeypatch)
            except Exception as e:  # pragma: no cover - failure path
                results["error"] = e

        with caplog.at_level(logging.WARNING, logger=orchestrator_module.__name__):
            thread = threading.Thread(target=construct)
            thread.start()
            thread.join()

        assert "error" not in results
        assert "skipping SIGINT/SIGTERM handler installation" in caplog.text

    def test_request_shutdown_stops_run_before_first_iteration(
        self, tmp_path, monkeypatch
    ):
        actors = []

        def actor_factory(config, shutdown_check=None):
            actors.append(FakeActorRunner(config, shutdown_check))
            return actors[-1]

        orchestrator, recorder = make_orchestrator(
            tmp_path,
            monkeypatch,
            iterations=3,
            actor_runner_factory=actor_factory,
            install_signal_handlers=False,
        )

        orchestrator.request_shutdown()
        orchestrator.run()

        (actor,) = actors
        assert actor.run_calls == []
        assert orchestrator.iteration_history == []
        assert recorder.finish_calls == 1  # W&B still closed out cleanly


class TestTrainMetricsHook:
    def test_partial_payload_forwards_present_keys_and_warns_once_per_key(
        self, tmp_path, monkeypatch, caplog
    ):
        orchestrator, recorder = make_orchestrator(tmp_path, monkeypatch)
        payload = {"total_loss": 1.5, "samples_seen": 64}  # 3 expected keys missing

        with caplog.at_level(logging.WARNING, logger=orchestrator_module.__name__):
            orchestrator._train_metrics_hook(payload, 10)
            orchestrator._train_metrics_hook(payload, 20)

        assert recorder.logged == [
            ({"train/total_loss": 1.5, "train/samples_seen": 64}, 10),
            ({"train/total_loss": 1.5, "train/samples_seen": 64}, 20),
        ]
        # One warning per missing expected key for the whole run, not per step.
        warnings = [
            r.getMessage()
            for r in caplog.records
            if "missing expected key" in r.getMessage()
        ]
        assert sorted(w.split("'")[1] for w in warnings) == [
            "learning_rate",
            "policy_loss",
            "value_loss",
        ]

    def test_foreign_payload_logs_nothing(self, tmp_path, monkeypatch):
        orchestrator, recorder = make_orchestrator(tmp_path, monkeypatch)

        orchestrator._train_metrics_hook({"unrelated": 1.0}, 5)
        orchestrator._train_metrics_hook({}, 6)

        assert recorder.logged == []

    def test_missing_grad_norm_is_silently_optional(
        self, tmp_path, monkeypatch, caplog
    ):
        orchestrator, recorder = make_orchestrator(tmp_path, monkeypatch)
        payload = {
            "total_loss": 1.5,
            "value_loss": 0.5,
            "policy_loss": 1.0,
            "learning_rate": 0.001,
            "samples_seen": 1024,
        }

        with caplog.at_level(logging.WARNING, logger=orchestrator_module.__name__):
            orchestrator._train_metrics_hook(payload, 10)

        (logged,) = recorder.logged
        assert "train/grad_norm" not in logged[0]
        assert not [
            r for r in caplog.records if "missing expected key" in r.getMessage()
        ]


class TestIterationFlow:
    def test_one_iteration_runs_and_persists_loop_stats(self, tmp_path, monkeypatch):
        orchestrator, recorder = make_orchestrator(
            tmp_path,
            monkeypatch,
            iterations=1,
            episodes_per_iteration=6,
            steps_per_iteration=40,
        )

        orchestrator.run()

        assert [s.iteration for s in orchestrator.iteration_history] == [1]
        stats = orchestrator.iteration_history[0]
        assert stats.episodes_generated == 6
        assert stats.training_steps == 40
        assert stats.eval_win_rate == 0.6  # from FakeEvalRunner
        with open(orchestrator.config.loop_stats_path) as f:
            saved = json.load(f)
        assert [it["iteration"] for it in saved["iterations"]] == [1]
        # loop/ metrics land on the global-training-step x-axis.
        loop_logs = [(m, s) for m, s in recorder.logged if "loop/iteration" in m]
        assert len(loop_logs) == 1
        metrics, step = loop_logs[0]
        assert step == 40  # iteration * steps_per_iteration
        assert metrics["loop/episodes"] == 6
        assert metrics["loop/transitions"] == 0
        assert recorder.finish_calls == 1

    def test_eval_results_flow_to_stats_json(self, tmp_path, monkeypatch):
        class PromotingEvalRunner(FakeEvalRunner):
            def run(self, iteration, eval_history):
                self.best_iteration = iteration
                eval_history.append({"iteration": iteration, "vs_best_win_rate": 0.6})
                return super().run(iteration, eval_history)

        orchestrator, _ = make_orchestrator(
            tmp_path, monkeypatch, iterations=1, eval_runner_factory=PromotingEvalRunner
        )

        orchestrator.run()

        # eval_runner.best_iteration feeds the frontend stats update.
        with open(orchestrator.config.stats_path) as f:
            stats = json.load(f)
        assert stats["best_model"]["iteration"] == 1
        with open(orchestrator.config.eval_stats_path) as f:
            evals = json.load(f)
        assert evals["evaluations"] == [{"iteration": 1, "vs_best_win_rate": 0.6}]

    def test_trainer_failure_logs_traceback_and_aborts_iteration(
        self, tmp_path, monkeypatch, caplog
    ):
        def exploding_trainer_factory(spec):
            raise RuntimeError("trainer exploded")

        orchestrator, _ = make_orchestrator(
            tmp_path, monkeypatch, trainer_factory=exploding_trainer_factory
        )

        with caplog.at_level(logging.ERROR, logger=orchestrator_module.__name__):
            stats = orchestrator.run_iteration(1)

        assert stats is None
        # logger.exception attaches the full traceback, not just str(e).
        assert "Trainer failed" in caplog.text
        assert "Traceback" in caplog.text
        assert "trainer exploded" in caplog.text

    def test_actor_failure_aborts_iteration_without_stats(self, tmp_path, monkeypatch):
        class FailingActorRunner(FakeActorRunner):
            def run(self, num_episodes, iteration, trace_id=None):
                super().run(num_episodes, iteration, trace_id)
                return False, 0.1

        trainers = []

        def trainer_factory(spec):
            trainers.append(FakeTrainer(spec))
            return trainers[-1]

        orchestrator, _ = make_orchestrator(
            tmp_path,
            monkeypatch,
            iterations=1,
            actor_runner_factory=FailingActorRunner,
            trainer_factory=trainer_factory,
        )

        orchestrator.run()

        assert orchestrator.iteration_history == []
        assert trainers == []  # trainer never built when the actor fails
