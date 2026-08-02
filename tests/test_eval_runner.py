"""Tests for the orchestrator's EvalRunner (solver metrics + promotion).

Moved from Cartridge2 and converted from module-level monkeypatching to
constructor injection: policies, head-to-head eval, game config, and solver
scoring all arrive through EvalRunner's seams, so these tests double as the
seam contract. Solver results are duck-typed stand-ins mirroring Cartridge2's
``SolverEvalResults`` (crucible ships no solver); Cartridge2 keeps one
end-to-end composition test proving its shim writes the real
solver_stats.json file.
"""

import json
import logging
from pathlib import Path
from types import SimpleNamespace

from crucible.orchestrator.config import LoopConfig
from crucible.orchestrator.eval_runner import EVAL_TEMPERATURE, EvalRunner


class RecordingLogger:
    enabled = True

    def __init__(self):
        self.logged = []

    def log(self, metrics, step=None):
        self.logged.append((dict(metrics), step))

    def finish(self):
        pass


class StubPolicy:
    def __init__(self, model_path, temperature=0.0):
        self.model_path = str(model_path)
        self.temperature = temperature

    @property
    def name(self):
        return f"Stub({self.model_path})"

    def select_action(self, state, config):
        return state.legal_moves()[0]


def stub_eval_results(win_rate: float):
    return SimpleNamespace(
        player1_win_rate=win_rate,
        player2_win_rate=1.0 - win_rate,
        draw_rate=0.0,
    )


def make_solver_results(value_optimal_rate: float, positions: int = 10):
    """Duck-typed solver results with a chosen overall value-optimal rate.

    Mirrors the shape Cartridge2's real SolverEvalResults built in the
    pre-move test via judge_move: optimal moves count as exact-best too, the
    rest are win-to-loss blunders, and the rate is optimal/positions after
    rounding (0.605 over 10 positions lands on 0.6, exactly as before).
    """
    optimal = round(positions * value_optimal_rate)
    blunders = positions - optimal
    overall = SimpleNamespace(
        positions=positions,
        value_optimal_rate=optimal / positions,
        exact_best_rate=optimal / positions,
        blunder_rate=blunders / positions,
        blunders_win_to_draw=0,
        blunders_win_to_loss=blunders,
        blunders_draw_to_loss=0,
    )
    return SimpleNamespace(
        overall=overall,
        model_wins=4,
        games=6,
        wall_time_seconds=0.0,
        to_dict=lambda: {"value_optimal_rate": optimal / positions, "games": 6},
    )


class RecordingSolverHooks:
    """SolverHooks stand-in: canned results plus a record of every call."""

    def __init__(self, results_factory):
        self._results_factory = results_factory
        self.scorers_made = 0
        self.evaluate_calls = []

    def make_scorer(self):
        self.scorers_made += 1
        return object()

    def evaluate(self, **kwargs):
        self.evaluate_calls.append(kwargs)
        return self._results_factory(**kwargs)


def make_solver_hooks(solver_rate):
    """Hooks returning a fixed-rate result for any model evaluated.

    solver_rate=None yields hooks whose evaluate() is a test failure: they
    stand in for the pre-move tests that left the solver unstubbed because
    the gate was expected to keep it from ever running.
    """

    def factory(**kwargs):
        if solver_rate is None:
            raise AssertionError("solver must not be invoked when gated off")
        return make_solver_results(solver_rate)

    return RecordingSolverHooks(factory)


def path_aware_hooks(rates: dict):
    """Hooks returning a rate keyed by the evaluated model's filename."""

    def factory(**kwargs):
        name = Path(kwargs["model"].model_path).name
        return make_solver_results(rates[name])

    return RecordingSolverHooks(factory)


_UNSET = object()


def make_runner(
    tmp_path,
    env_id="connect4",
    vs_best_win_rate=0.4,
    solver_rate=0.6,
    with_best=True,
    logger=None,
    policy_loader=StubPolicy,
    baseline_policy_factory=lambda: StubPolicy("random"),
    run_eval=None,
    game_config_getter=lambda env_id: SimpleNamespace(env_id=env_id),
    solver=_UNSET,
    **config_overrides,
):
    """EvalRunner with every seam injected; latest.onnx (and best.onnx) touched.

    solver_rate picks the canned rate of the default RecordingSolverHooks;
    pass solver=... (e.g. None or path_aware_hooks(...)) to override them.
    """
    config = LoopConfig(
        data_dir=tmp_path, env_id=env_id, eval_games=4, **config_overrides
    )
    config.models_dir.mkdir(parents=True, exist_ok=True)
    (config.models_dir / "latest.onnx").touch()
    if with_best:
        (config.models_dir / "best.onnx").touch()

    if solver is _UNSET:
        solver = make_solver_hooks(solver_rate)
    return EvalRunner(
        config,
        wandb_logger=logger,
        policy_loader=policy_loader,
        baseline_policy_factory=baseline_policy_factory,
        run_eval=run_eval or (lambda **kwargs: stub_eval_results(vs_best_win_rate)),
        game_config_getter=game_config_getter,
        solver=solver,
    )


class TestSolverMetricsInEval:
    def test_eval_record_carries_solver_metrics(self, tmp_path):
        runner = make_runner(tmp_path, solver_rate=0.6)
        history = []

        runner.run(iteration=3, eval_history=history)

        assert len(history) == 1
        record = history[0]
        assert record["solver_value_optimal_rate"] == 0.6
        assert record["solver_blunder_rate"] == 0.4
        assert record["solver_positions"] == 10

    def test_solver_history_reaches_injected_appender(self, tmp_path):
        # Pre-move this asserted solver_stats.json on disk; crucible's
        # default appender is a no-op, so here an injected appender pins the
        # exact entry run() forwards. Cartridge2 keeps the real-file version
        # as its shim composition test.
        runner = make_runner(tmp_path, solver_rate=0.6)
        appended = []
        runner._solver_stats_appender = lambda entry, path: appended.append(
            (entry, path)
        )

        runner.run(iteration=3, eval_history=[])

        assert len(appended) == 1
        entry, path = appended[0]
        assert path == runner.config.solver_stats_path
        assert entry["iteration"] == 3
        assert entry["context"] == "loop"
        assert entry["global_step"] == 3 * runner.config.steps_per_iteration
        assert entry["value_optimal_rate"] == 0.6  # to_dict() payload kept

    def test_wandb_gets_eval_and_solver_metrics(self, tmp_path):
        logger = RecordingLogger()
        runner = make_runner(tmp_path, solver_rate=0.6, logger=logger)

        runner.run(iteration=3, eval_history=[])

        assert len(logger.logged) == 1
        metrics, step = logger.logged[0]
        assert step == 3 * runner.config.steps_per_iteration
        assert metrics["eval/vs_best_win_rate"] == 0.4
        assert metrics["solver/value_optimal_rate"] == 0.6
        assert metrics["solver/positions_scored"] == 10
        assert "solver/model_win_rate_vs_random" in metrics

    def test_non_connect4_skips_solver(self, tmp_path):
        runner = make_runner(tmp_path, env_id="tictactoe", solver_rate=None)
        history = []

        runner.run(iteration=1, eval_history=history)

        assert history[0]["solver_value_optimal_rate"] is None
        assert runner._solver.evaluate_calls == []

    def test_solver_games_zero_disables(self, tmp_path):
        runner = make_runner(tmp_path, solver_rate=0.6, solver_games=0)
        history = []

        runner.run(iteration=1, eval_history=history)

        assert history[0]["solver_value_optimal_rate"] is None
        assert runner._solver.evaluate_calls == []

    def test_solver_failure_disables_permanently(self, tmp_path):
        runner = make_runner(tmp_path, solver_rate=0.6)

        def raising_scorer():
            raise ImportError("bitbully is required")

        runner._solver.make_scorer = raising_scorer
        history = []

        runner.run(iteration=1, eval_history=history)
        assert history[0]["solver_value_optimal_rate"] is None
        assert runner._solver_disabled

        # Second run must not try to construct the scorer again.
        calls = []
        runner._solver.make_scorer = lambda: calls.append(1) or object()
        runner.run(iteration=2, eval_history=history)
        assert calls == []

    def test_first_eval_promotes_and_still_scores_solver(self, tmp_path):
        runner = make_runner(tmp_path, solver_rate=0.6, with_best=False)
        history = []

        runner.run(iteration=1, eval_history=history)

        assert history[0]["became_new_best"] is True
        assert history[0]["solver_value_optimal_rate"] == 0.6
        assert runner.config.best_model_path.exists()


class TestSolverOptimalPromotion:
    def test_promotes_when_candidate_beats_best_by_margin(self, tmp_path):
        runner = make_runner(
            tmp_path,
            promotion_metric="solver_optimal",
            vs_best_win_rate=0.4,
            solver=path_aware_hooks({"latest.onnx": 0.7, "best.onnx": 0.6}),
        )
        history = []

        runner.run(iteration=2, eval_history=history)

        # Win rate 0.4 would NOT promote; solver_optimal does.
        assert history[0]["became_new_best"] is True
        assert history[0]["promotion_metric"] == "solver_optimal"
        assert runner.best_solver_rate == 0.7

    def test_rejects_within_margin(self, tmp_path):
        runner = make_runner(
            tmp_path,
            promotion_metric="solver_optimal",
            vs_best_win_rate=0.9,  # would promote under win_rate
            solver=path_aware_hooks({"latest.onnx": 0.605, "best.onnx": 0.6}),
        )
        history = []

        runner.run(iteration=2, eval_history=history)

        assert history[0]["became_new_best"] is False

    def test_backfills_legacy_best_rate_once(self, tmp_path):
        runner = make_runner(
            tmp_path,
            promotion_metric="solver_optimal",
            vs_best_win_rate=0.4,
            solver=path_aware_hooks({"latest.onnx": 0.7, "best.onnx": 0.6}),
        )
        runner.config.best_model_info_path.write_text(
            json.dumps({"iteration": 5, "win_rate_when_promoted": 1.0})
        )
        runner.best_solver_rate = None

        runner.run(iteration=2, eval_history=[])

        # Backfill wrote the best rate before promotion replaced it.
        assert runner.best_solver_rate == 0.7  # promoted candidate is the new best
        with open(runner.config.best_model_info_path) as f:
            data = json.load(f)
        assert data["solver_value_optimal_rate"] == 0.7

    def test_tictactoe_falls_back_to_win_rate(self, tmp_path):
        runner = make_runner(
            tmp_path,
            env_id="tictactoe",
            solver_rate=None,
            promotion_metric="solver_optimal",
            vs_best_win_rate=0.7,
        )
        history = []

        runner.run(iteration=2, eval_history=history)

        # Solver unavailable for tictactoe -> effective metric is win_rate,
        # and 0.7 > 0.55 promotes.
        assert history[0]["promotion_metric"] == "win_rate"
        assert history[0]["became_new_best"] is True


class TestEvalRecordSchema:
    def test_eval_record_key_set_is_frozen(self, tmp_path):
        """The record schema is consumed by the frontend — guard the key set."""
        runner = make_runner(tmp_path)
        history = []

        runner.run(iteration=2, eval_history=history)

        assert set(history[0]) == {
            "iteration",
            "step",
            "vs_best_win_rate",
            "vs_best_draw_rate",
            "vs_best_opponent_iteration",
            "became_new_best",
            "vs_random_win_rate",
            "vs_random_draw_rate",
            "solver_value_optimal_rate",
            "solver_exact_best_rate",
            "solver_blunder_rate",
            "solver_positions",
            "promotion_metric",
            "games",
            "timestamp",
        }

    def test_vs_random_disabled_leaves_fields_none(self, tmp_path):
        runner = make_runner(tmp_path, eval_vs_random=False)
        history = []

        runner.run(iteration=1, eval_history=history)

        assert history[0]["vs_random_win_rate"] is None
        assert history[0]["vs_random_draw_rate"] is None

    def test_wandb_drops_none_valued_metrics(self, tmp_path):
        logger = RecordingLogger()
        runner = make_runner(
            tmp_path,
            env_id="tictactoe",
            solver_rate=None,
            logger=logger,
            eval_vs_random=False,
        )

        runner.run(iteration=1, eval_history=[])

        metrics, _ = logger.logged[0]
        assert "eval/vs_random_win_rate" not in metrics
        assert not any(key.startswith("solver/") for key in metrics)
        assert metrics["eval/vs_best_win_rate"] == 0.4


class TestEvalFailurePaths:
    def test_missing_model_skips_eval(self, tmp_path):
        runner = make_runner(tmp_path)
        runner.config.latest_model_path.unlink()
        history = []

        result = runner.run(iteration=1, eval_history=history)

        assert result == (None, None, 0.0)
        assert history == []

    def test_eval_exception_yields_none_rates_and_no_record(self, tmp_path):
        def boom(**kwargs):
            raise RuntimeError("eval exploded")

        runner = make_runner(tmp_path, run_eval=boom)
        history = []

        win_rate, draw_rate, elapsed = runner.run(iteration=1, eval_history=history)

        assert win_rate is None
        assert draw_rate is None
        assert elapsed >= 0.0
        assert history == []

    def test_unloadable_best_model_is_reported_as_such(self, tmp_path, caplog):
        # A corrupt best.onnx breaks the gatekeeper permanently: nothing
        # rewrites best.onnx except a promotion, and promotions run through
        # the evaluation this failure aborts. It must not read as one more
        # generic "Evaluation failed".
        def loader(path, temperature):
            if Path(path).name == "best.onnx":
                raise ValueError("invalid ONNX protobuf")
            return StubPolicy(path, temperature)

        runner = make_runner(
            tmp_path, env_id="tictactoe", solver=None, policy_loader=loader
        )
        history = []

        with caplog.at_level(logging.ERROR):
            result = runner.run(iteration=2, eval_history=history)

        assert result[:2] == (None, None)
        assert history == []
        assert "could not be loaded" in caplog.text
        assert "no promotion decision was made" in caplog.text
        assert "invalid ONNX protobuf" in caplog.text  # traceback preserved

    def test_unloadable_candidate_model_does_not_promote(self, tmp_path):
        def loader(path, temperature):
            raise ValueError("invalid ONNX protobuf")

        runner = make_runner(
            tmp_path, env_id="tictactoe", solver=None, policy_loader=loader
        )

        result = runner.run(iteration=2, eval_history=[])

        assert result[:2] == (None, None)
        assert runner.best_model_iteration is None

    def test_promote_without_latest_model_keeps_state(self, tmp_path):
        runner = make_runner(tmp_path)
        runner.best_model_iteration = 3
        runner.config.latest_model_path.unlink()

        runner.promote_to_best(9, 0.9)

        assert runner.best_model_iteration == 3
        assert not runner.config.best_model_info_path.exists()


class TestPromotionIsTheLastDurableAct:
    """Nothing on disk changes until every evaluation has succeeded.

    Promotion used to happen inside the vs-best step, before the vs-random
    match and before the eval record existed. A failure in between left
    best.onnx replaced and best_model.json rewritten with nothing recording
    why -- and stats.json never updated, since that only happens when a
    record exists. The two files disagreed permanently.
    """

    def _failing_vs_random_runner(self, tmp_path):
        calls = {"n": 0}

        def run_eval(**kwargs):
            calls["n"] += 1
            if calls["n"] == 2:  # the vs-random match
                raise RuntimeError("opponent pool unavailable")
            return stub_eval_results(0.9)  # 0.9 > 0.55: would promote

        return make_runner(tmp_path, env_id="tictactoe", solver=None, run_eval=run_eval)

    def test_later_failure_leaves_best_model_untouched(self, tmp_path):
        runner = self._failing_vs_random_runner(tmp_path)
        runner.config.latest_model_path.write_text("NEW-MODEL")
        runner.config.best_model_path.write_text("OLD-MODEL")

        result = runner.run(iteration=4, eval_history=[])

        assert result[:2] == (None, None)
        assert runner.config.best_model_path.read_text() == "OLD-MODEL"
        assert not runner.config.best_model_info_path.exists()
        assert runner.best_model_iteration is None

    def test_later_failure_records_nothing(self, tmp_path):
        runner = self._failing_vs_random_runner(tmp_path)
        history = []

        runner.run(iteration=4, eval_history=history)

        # Neither a promotion nor a record: the durable state is simply
        # unchanged, which is reconstructible. The old ordering produced a
        # promotion with no record, which is not.
        assert history == []

    def test_a_promotion_always_has_a_matching_record(self, tmp_path):
        runner = make_runner(
            tmp_path, env_id="tictactoe", solver=None, vs_best_win_rate=0.9
        )
        history = []

        runner.run(iteration=4, eval_history=history)

        assert runner.best_model_iteration == 4
        assert len(history) == 1
        assert history[0]["became_new_best"] is True
        assert history[0]["iteration"] == 4

    def test_opponent_iteration_names_the_model_played_against(self, tmp_path):
        # The record is built before the promotion is applied, so this field
        # is the opponent's iteration. Previously the promotion had already
        # moved best_model_iteration to the candidate, so a winning candidate
        # recorded itself as its own opponent.
        runner = make_runner(
            tmp_path, env_id="tictactoe", solver=None, vs_best_win_rate=0.9
        )
        runner.best_model_iteration = 3
        history = []

        runner.run(iteration=7, eval_history=history)

        assert history[0]["vs_best_opponent_iteration"] == 3
        assert runner.best_model_iteration == 7  # promotion still applied


class TestSeamWiring:
    """Pins the constructor-injection seams to today's Cartridge2 call shapes."""

    def test_policy_loader_receives_paths_and_temperatures(self, tmp_path):
        loads = []

        def loader(path, temperature):
            loads.append((path, temperature))
            return StubPolicy(path, temperature)

        runner = make_runner(tmp_path, policy_loader=loader)

        runner.run(iteration=1, eval_history=[])

        latest = str(runner.config.latest_model_path)
        best = str(runner.config.best_model_path)
        # Candidate and gatekeeper load at EVAL_TEMPERATURE; the solver's
        # copy of the candidate loads greedy (0.0). Paths arrive as str.
        assert loads == [
            (latest, EVAL_TEMPERATURE),
            (latest, 0.0),
            (best, EVAL_TEMPERATURE),
        ]

    def test_run_eval_receives_exact_keyword_call(self, tmp_path):
        calls = []
        token = SimpleNamespace()

        def recording_eval(**kwargs):
            calls.append(kwargs)
            return stub_eval_results(0.8)

        runner = make_runner(
            tmp_path, run_eval=recording_eval, game_config_getter=lambda env_id: token
        )

        runner.run(iteration=1, eval_history=[])

        assert [sorted(call) for call in calls] == [
            ["config", "env_id", "num_games", "player1", "player2", "verbose"]
        ] * 2
        vs_best, vs_random = calls
        assert vs_best["env_id"] == "connect4"
        assert vs_best["config"] is token
        assert vs_best["num_games"] == runner.config.eval_games
        assert vs_best["verbose"] is False
        assert vs_best["player1"].model_path == str(runner.config.latest_model_path)
        assert vs_best["player2"].model_path == str(runner.config.best_model_path)
        assert vs_random["player1"] is vs_best["player1"]  # candidate reused
        assert vs_random["player2"].model_path == "random"

    def test_game_config_fetched_once_and_passed_to_solver(self, tmp_path):
        fetches = []
        token = SimpleNamespace()

        def getter(env_id):
            fetches.append(env_id)
            return token

        runner = make_runner(tmp_path, game_config_getter=getter)

        runner.run(iteration=1, eval_history=[])

        assert fetches == ["connect4"]
        assert [call["config"] for call in runner._solver.evaluate_calls] == [token]

    def test_baseline_factory_supplies_solver_and_random_opponents(self, tmp_path):
        made = []

        def factory():
            policy = StubPolicy("baseline")
            made.append(policy)
            return policy

        eval_calls = []

        def recording_eval(**kwargs):
            eval_calls.append(kwargs)
            return stub_eval_results(0.4)

        runner = make_runner(
            tmp_path, baseline_policy_factory=factory, run_eval=recording_eval
        )

        runner.run(iteration=1, eval_history=[])

        # One fresh baseline per use site, exactly as RandomPolicy() was
        # constructed before the move: solver opponent, then vs-random.
        assert len(made) == 2
        assert runner._solver.evaluate_calls[0]["opponent"] is made[0]
        assert eval_calls[1]["player2"] is made[1]
        assert made[0] is not made[1]

    def test_scorer_constructed_once_and_reused_across_iterations(self, tmp_path):
        runner = make_runner(tmp_path, solver_rate=0.6)

        runner.run(iteration=1, eval_history=[])
        runner.run(iteration=2, eval_history=[])

        hooks = runner._solver
        assert hooks.scorers_made == 1
        scorers = [call["scorer"] for call in hooks.evaluate_calls]
        assert len(scorers) == 2
        assert scorers[0] is scorers[1]

    def test_solver_none_disables_solver_and_falls_back_with_warning(
        self, tmp_path, caplog
    ):
        # The seam's None contract: no solver hooks means every solver path
        # is off, and promotion_metric=solver_optimal degrades to win_rate
        # with the same warning the disabled-solver path always produced.
        runner = make_runner(
            tmp_path,
            solver=None,
            promotion_metric="solver_optimal",
            vs_best_win_rate=0.7,
        )
        history = []

        with caplog.at_level(logging.WARNING):
            runner.run(iteration=1, eval_history=history)

        record = history[0]
        assert record["solver_value_optimal_rate"] is None
        assert record["promotion_metric"] == "win_rate"
        assert record["became_new_best"] is True  # 0.7 > 0.55 under win_rate
        assert "promotion_metric=solver_optimal" in caplog.text
        assert "using win_rate" in caplog.text
