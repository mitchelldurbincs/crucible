"""Orchestrator extracted from Cartridge2: the loop coordinator and its parts.

Host-specific pieces are injected: ``Orchestrator`` takes its backends
(replay buffer, trainer, actor/eval phase construction, trace context) as
required factory seams, ``LoopConfig.wandb`` takes any ``WandbConfigLike``,
``EvalRunner`` takes its evaluation backends (policy loading, baseline
policies, the eval function, game configs, solver hooks) by constructor,
and ``EvalReportingMixin._solver_stats_appender`` is the seam for
persisting solver history. The CLI stays host-side (argument defaults come
from Cartridge2's central config).
"""

from .actor_runner import ActorRunner
from .config import IterationStats, LoopConfig
from .eval_reporting import EvalReportingMixin
from .eval_runner import EVAL_TEMPERATURE, EvalRunner
from .orchestrator import Orchestrator, TrainSpec
from .promotion import PromotionMixin, should_promote
from .stats_manager import CorruptStateError, StatsManager

__all__ = [
    "EVAL_TEMPERATURE",
    "ActorRunner",
    "CorruptStateError",
    "EvalReportingMixin",
    "EvalRunner",
    "IterationStats",
    "LoopConfig",
    "Orchestrator",
    "PromotionMixin",
    "StatsManager",
    "TrainSpec",
    "should_promote",
]
