"""Tests for promotion decisions and best-model bookkeeping.

``TestShouldPromote`` pins the pure decision function. ``TestBestModelInfo``
exercises ``PromotionMixin`` through a minimal host exposing the attribute
surface the mixin documents (in Cartridge2 that host is ``EvalRunner``).
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from crucible import atomic_io
from crucible.orchestrator.config import LoopConfig
from crucible.orchestrator.promotion import PromotionMixin, should_promote


class PromotionHost(PromotionMixin):
    """Minimal EvalRunner stand-in: the attribute surface the mixin relies on."""

    def __init__(self, config: LoopConfig):
        self.config = config
        self.best_model_iteration: int | None = None
        self.best_solver_rate: float | None = None
        self._solver_disabled = False
        self._promotion_fallback_warned = False
        self._load_best_model_info()

    def _solver_enabled(self) -> bool:
        return False


def make_host(tmp_path, with_best=True, **config_overrides) -> PromotionHost:
    """PromotionHost over a data dir with latest.onnx (and best.onnx) touched."""
    config = LoopConfig(data_dir=tmp_path, **config_overrides)
    config.models_dir.mkdir(parents=True, exist_ok=True)
    (config.models_dir / "latest.onnx").touch()
    if with_best:
        (config.models_dir / "best.onnx").touch()
    return PromotionHost(config)


class TestShouldPromote:
    """Pure decision-function matrix."""

    def _call(self, **overrides):
        defaults = dict(
            promotion_metric="win_rate",
            vs_best_win_rate=0.6,
            win_threshold=0.55,
            candidate_solver_rate=None,
            best_solver_rate=None,
            margin=0.01,
        )
        defaults.update(overrides)
        return should_promote(**defaults)

    def test_win_rate_above_threshold_promotes(self):
        promote, reason = self._call(vs_best_win_rate=0.6)
        assert promote
        assert "win_rate" in reason

    def test_win_rate_at_threshold_rejects(self):
        promote, _ = self._call(vs_best_win_rate=0.55)
        assert not promote

    def test_win_rate_none_rejects(self):
        promote, reason = self._call(vs_best_win_rate=None)
        assert not promote
        assert "no vs-best result" in reason

    def test_solver_optimal_promotes_above_margin(self):
        promote, reason = self._call(
            promotion_metric="solver_optimal",
            candidate_solver_rate=0.611,
            best_solver_rate=0.58,
        )
        assert promote
        assert "solver_optimal" in reason

    def test_solver_optimal_rejects_within_margin(self):
        promote, _ = self._call(
            promotion_metric="solver_optimal",
            candidate_solver_rate=0.585,
            best_solver_rate=0.58,
        )
        assert not promote

    def test_solver_optimal_missing_candidate_falls_back(self):
        promote, reason = self._call(
            promotion_metric="solver_optimal",
            candidate_solver_rate=None,
            best_solver_rate=0.58,
            vs_best_win_rate=0.7,
        )
        assert promote
        assert "falling back" in reason

    def test_solver_optimal_missing_best_falls_back(self):
        promote, reason = self._call(
            promotion_metric="solver_optimal",
            candidate_solver_rate=0.6,
            best_solver_rate=None,
            vs_best_win_rate=0.4,
        )
        assert not promote
        assert "falling back" in reason

    def test_unknown_metric_falls_back(self):
        promote, reason = self._call(promotion_metric="elo", vs_best_win_rate=0.7)
        assert promote
        assert "unknown metric" in reason


class TestBestModelInfo:
    def test_promote_writes_new_schema_and_reload(self, tmp_path):
        host = make_host(tmp_path)

        host.promote_to_best(7, 0.62, solver_rate=0.611, metric="solver_optimal")

        with open(host.config.best_model_info_path) as f:
            data = json.load(f)
        assert data["iteration"] == 7
        assert data["win_rate_when_promoted"] == 0.62
        assert data["solver_value_optimal_rate"] == 0.611
        assert data["promotion_metric"] == "solver_optimal"

        # A fresh host loads the stored rate.
        reloaded = PromotionHost(host.config)
        assert reloaded.best_solver_rate == 0.611
        assert reloaded.best_model_iteration == 7

    def test_unreadable_info_is_not_overwritten_by_backfill(self, tmp_path):
        # `iteration` is the only record of which training iteration best.onnx
        # came from and cannot be recovered from the model file, so a failed
        # read must never lead to a rewrite from an empty dict.
        host = make_host(tmp_path)
        partial = '{"iteration": 7, "win_rate_when_pro'
        host.config.best_model_info_path.write_text(partial)
        host._solver_enabled = lambda: True
        host._run_solver_eval = lambda path, cfg: SimpleNamespace(
            overall=SimpleNamespace(value_optimal_rate=0.42)
        )
        host.best_solver_rate = None

        rate = host._ensure_best_solver_rate(game_config=None)

        # The rate is usable for this run's decision...
        assert rate == 0.42
        assert host.best_solver_rate == 0.42
        # ...but the unreadable file is left exactly as it was.
        assert host.config.best_model_info_path.read_text() == partial

    def test_readable_info_keeps_all_fields_through_backfill(self, tmp_path):
        host = make_host(tmp_path)
        host.config.best_model_info_path.write_text(
            json.dumps(
                {
                    "iteration": 5,
                    "win_rate_when_promoted": 0.8,
                    "promotion_metric": "win_rate",
                    "timestamp": "t",
                }
            )
        )
        host._solver_enabled = lambda: True
        host._run_solver_eval = lambda path, cfg: SimpleNamespace(
            overall=SimpleNamespace(value_optimal_rate=0.42)
        )
        host.best_solver_rate = None

        host._ensure_best_solver_rate(game_config=None)

        data = json.loads(host.config.best_model_info_path.read_text())
        assert data == {
            "iteration": 5,
            "win_rate_when_promoted": 0.8,
            "promotion_metric": "win_rate",
            "timestamp": "t",
            "solver_value_optimal_rate": 0.42,
        }

    def test_promotion_leaves_no_temp_files(self, tmp_path):
        # Model copy and metadata write both go through atomic_io, which writes
        # a temp file in the destination directory and renames it away.
        host = make_host(tmp_path)
        host.config.latest_model_path.write_bytes(b"\x00ONNX-V2")

        host.promote_to_best(4, 0.9)

        assert host.config.best_model_path.read_bytes() == b"\x00ONNX-V2"
        assert {p.name for p in host.config.models_dir.iterdir()} == {
            "latest.onnx",
            "best.onnx",
        }
        assert {p.name for p in tmp_path.iterdir()} == {"models", "best_model.json"}

    def test_failed_model_copy_leaves_previous_best_intact(self, tmp_path, monkeypatch):
        host = make_host(tmp_path)
        host.config.best_model_path.write_bytes(b"GOOD-V1")
        host.config.latest_model_path.write_bytes(b"NEW-V2")

        def exploding_copy(src, dst):
            Path(dst).write_bytes(b"HALF")
            raise OSError("disk full")

        monkeypatch.setattr(atomic_io.shutil, "copy2", exploding_copy)

        with pytest.raises(OSError, match="disk full"):
            host.promote_to_best(4, 0.9)

        # A truncated best.onnx would poison the gatekeeper for the rest of the
        # run with no way back, so the old bytes must survive.
        assert host.config.best_model_path.read_bytes() == b"GOOD-V1"
        assert {p.name for p in host.config.models_dir.iterdir()} == {
            "latest.onnx",
            "best.onnx",
        }

    def test_legacy_info_loads_with_none_rate(self, tmp_path):
        host = make_host(tmp_path)
        # Legacy schema, as written before the solver-eval feature.
        host.config.best_model_info_path.write_text(
            json.dumps(
                {"iteration": 5, "win_rate_when_promoted": 1.0, "timestamp": "t"}
            )
        )

        reloaded = PromotionHost(host.config)

        assert reloaded.best_model_iteration == 5
        assert reloaded.best_solver_rate is None
