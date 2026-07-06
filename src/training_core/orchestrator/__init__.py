"""Orchestrator support modules extracted from Cartridge2.

The loop coordinator itself (Orchestrator, EvalRunner, CLI) is still being
extracted; this package currently provides its configuration and support
components. Host-specific pieces are injected: ``LoopConfig.wandb`` takes any
``WandbConfigLike``, and ``EvalReportingMixin._solver_stats_appender`` is the
seam for persisting solver history.
"""

from .actor_runner import ActorRunner
from .config import IterationStats, LoopConfig
from .eval_reporting import EvalReportingMixin
from .promotion import PromotionMixin, should_promote
from .stats_manager import StatsManager

__all__ = [
    "ActorRunner",
    "EvalReportingMixin",
    "IterationStats",
    "LoopConfig",
    "PromotionMixin",
    "StatsManager",
    "should_promote",
]
