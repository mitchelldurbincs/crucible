"""Orchestrator support modules extracted from Cartridge2.

The loop coordinator itself (Orchestrator, CLI) is still being extracted;
this package provides its configuration, evaluation, and support components.
Host-specific pieces are injected: ``LoopConfig.wandb`` takes any
``WandbConfigLike``, ``EvalRunner`` takes its evaluation backends (policy
loading, baseline policies, the eval function, game configs, solver hooks)
by constructor, and ``EvalReportingMixin._solver_stats_appender`` is the
seam for persisting solver history.
"""

from .actor_runner import ActorRunner
from .config import IterationStats, LoopConfig
from .eval_reporting import EvalReportingMixin
from .eval_runner import EVAL_TEMPERATURE, EvalRunner
from .promotion import PromotionMixin, should_promote
from .stats_manager import StatsManager

__all__ = [
    "EVAL_TEMPERATURE",
    "ActorRunner",
    "EvalReportingMixin",
    "EvalRunner",
    "IterationStats",
    "LoopConfig",
    "PromotionMixin",
    "StatsManager",
    "should_promote",
]
