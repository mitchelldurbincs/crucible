"""Tests for EvalReportingMixin's solver-stats appender injection seam.

Before extraction this mixin called Cartridge2's ``append_solver_stats``
directly; the seam replaces that module-level import. These tests pin the
seam's contract: the default appender records nothing, and an injected
appender receives exactly the (entry, path) call the old code made.
"""

from types import SimpleNamespace

from training_core.orchestrator.config import LoopConfig
from training_core.orchestrator.eval_reporting import EvalReportingMixin


class ReportingHost(EvalReportingMixin):
    """Minimal EvalRunner stand-in: the attribute surface the mixin relies on."""

    def __init__(self, config, wandb_logger=None):
        self.config = config
        self.wandb_logger = wandb_logger
        self.best_model_iteration = None


def make_solver_results(payload):
    """Duck-typed results exposing to_dict(), all _append_solver_history uses."""
    return SimpleNamespace(to_dict=lambda: dict(payload))


class TestSolverStatsAppenderSeam:
    def test_default_appender_is_noop(self, tmp_path):
        host = ReportingHost(LoopConfig(data_dir=tmp_path))

        host._append_solver_history(
            make_solver_results({"value_optimal_rate": 0.6}), iteration=3
        )

        # No solver-stats store in training-core: nothing persisted, no error.
        assert not host.config.solver_stats_path.exists()

    def test_none_results_never_reach_the_appender(self, tmp_path):
        calls = []
        host = ReportingHost(LoopConfig(data_dir=tmp_path))
        host._solver_stats_appender = lambda entry, path: calls.append((entry, path))

        host._append_solver_history(None, iteration=1)

        assert calls == []

    def test_injected_appender_receives_exact_legacy_call(self, tmp_path):
        # The pre-extraction code called
        # append_solver_stats(results.to_dict() + iteration/global_step/context,
        # config.solver_stats_path); the injected appender must see the same.
        calls = []
        host = ReportingHost(LoopConfig(data_dir=tmp_path))
        host._solver_stats_appender = lambda entry, path: calls.append((entry, path))

        host._append_solver_history(
            make_solver_results({"value_optimal_rate": 0.6}), iteration=3
        )

        assert len(calls) == 1
        entry, path = calls[0]
        assert path == host.config.solver_stats_path
        assert entry == {
            "value_optimal_rate": 0.6,
            "iteration": 3,
            "global_step": 3 * host.config.steps_per_iteration,
            "context": "loop",
        }

    def test_subclass_staticmethod_override_is_honored(self, tmp_path):
        # The pattern Cartridge2's shim uses to restore its real appender:
        # a subclass pinning _solver_stats_appender via staticmethod.
        calls = []

        def recorder(entry, path):
            calls.append((entry, path))

        class RecordingHost(ReportingHost):
            _solver_stats_appender = staticmethod(recorder)

        host = RecordingHost(LoopConfig(data_dir=tmp_path))

        host._append_solver_history(make_solver_results({"games": 6}), iteration=2)

        assert len(calls) == 1
        entry, path = calls[0]
        assert path == host.config.solver_stats_path
        assert entry["games"] == 6
        assert entry["iteration"] == 2
