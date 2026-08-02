"""Tests for promotion decisions and best-model bookkeeping.

``TestShouldPromote`` pins the pure decision function. ``TestBestModelInfo``
exercises ``PromotionMixin`` through a minimal host exposing the attribute
surface the mixin documents (in Cartridge2 that host is ``EvalRunner``).
"""

import json
import logging
from pathlib import Path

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

    def test_failed_promotion_leaves_previous_best_model_intact(
        self, tmp_path, monkeypatch
    ):
        # A plain shutil.copy that dies partway leaves best.onnx truncated,
        # and nothing else ever rewrites best.onnx -- the gatekeeper would be
        # dead for the rest of the run with no way to recover automatically.
        host = make_host(tmp_path)
        host.config.latest_model_path.write_bytes(b"NEW-MODEL-BYTES")
        host.config.best_model_path.write_bytes(b"OLD-MODEL-BYTES")

        def half_copy(src, dst, *args, **kwargs):
            Path(dst).write_bytes(b"NEW-MOD")  # truncated
            raise OSError("no space left on device")

        monkeypatch.setattr(atomic_io.shutil, "copy2", half_copy)

        with pytest.raises(OSError, match="no space left"):
            host.promote_to_best(7, 0.62)

        assert host.config.best_model_path.read_bytes() == b"OLD-MODEL-BYTES"
        assert set(p.name for p in host.config.models_dir.iterdir()) == {
            "latest.onnx",
            "best.onnx",
        }

    def test_failed_info_write_leaves_previous_info_intact(self, tmp_path):
        host = make_host(tmp_path)
        host.promote_to_best(3, 0.9)
        good = host.config.best_model_info_path.read_text()

        # Serialization fails partway through writing the new metadata.
        with pytest.raises(TypeError):
            host.promote_to_best(9, object())

        assert host.config.best_model_info_path.read_text() == good
        assert json.loads(good)["iteration"] == 3

    def test_merge_preserves_existing_fields(self, tmp_path):
        host = make_host(tmp_path)
        host.promote_to_best(7, 0.62, metric="win_rate")

        host._merge_best_model_info({"solver_value_optimal_rate": 0.61})

        data = json.loads(host.config.best_model_info_path.read_text())
        assert data["solver_value_optimal_rate"] == 0.61
        assert data["iteration"] == 7  # not clobbered
        assert data["win_rate_when_promoted"] == 0.62
        assert data["promotion_metric"] == "win_rate"

    def test_merge_refuses_to_overwrite_an_unreadable_file(self, tmp_path, caplog):
        # The old code reset to {} on a read failure and wrote that back, so a
        # truncated best_model.json became {"solver_value_optimal_rate": x} --
        # losing `iteration`, which is what tells the next run which model
        # best.onnx is.
        host = make_host(tmp_path)
        damaged = '{"iteration": 7, "win_rate_when_promoted": 0.9, '
        host.config.best_model_info_path.write_text(damaged)

        with caplog.at_level(logging.ERROR):
            host._merge_best_model_info({"solver_value_optimal_rate": 0.61})

        assert host.config.best_model_info_path.read_text() == damaged
        assert "could not be read" in caplog.text

    def test_merge_refuses_a_non_object_payload(self, tmp_path, caplog):
        host = make_host(tmp_path)
        host.config.best_model_info_path.write_text("[1, 2, 3]")

        with caplog.at_level(logging.ERROR):
            host._merge_best_model_info({"solver_value_optimal_rate": 0.61})

        assert host.config.best_model_info_path.read_text() == "[1, 2, 3]"
        assert "expected a JSON object" in caplog.text

    def test_merge_creates_the_file_when_absent(self, tmp_path):
        host = make_host(tmp_path)
        assert not host.config.best_model_info_path.exists()

        host._merge_best_model_info({"solver_value_optimal_rate": 0.61})

        data = json.loads(host.config.best_model_info_path.read_text())
        assert data == {"solver_value_optimal_rate": 0.61}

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
