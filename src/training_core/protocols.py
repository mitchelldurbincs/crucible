"""Runtime-checkable structural interfaces for the training orchestrator.

Every Protocol here is decorated with ``@runtime_checkable``, so
``isinstance()`` checks verify only the *presence* of the listed methods and
attributes -- signatures and value types are NOT validated at runtime. Full
signatures are enforced statically by type checkers.
"""

from typing import Protocol, runtime_checkable

__all__ = ["ReplayBuffer", "WandbConfigLike"]


@runtime_checkable
class ReplayBuffer(Protocol):
    """Transition store the orchestrator manages between training phases."""

    def clear_transitions(self) -> int: ...

    def vacuum(self) -> None: ...

    def count(self, env_id: str) -> int: ...

    def close(self) -> None: ...


@runtime_checkable
class WandbConfigLike(Protocol):
    """Config surface duck-typed by Cartridge2's ``wandb_logger.make_logger``."""

    enabled: bool
    project: str
    entity: str
    group: str
    tags: list[str]
    init_timeout_seconds: float
    required: bool
