"""Tests for the structural interfaces in training_core.protocols."""

from training_core.protocols import ReplayBuffer, WandbConfigLike


class FakeBuffer:
    def clear_transitions(self) -> int:
        return 0

    def vacuum(self) -> None: ...

    def count(self, env_id: str) -> int:
        return 0

    def close(self) -> None: ...


def test_fake_buffer_satisfies_protocol():
    assert isinstance(FakeBuffer(), ReplayBuffer)


def test_replay_buffer_is_runtime_checkable():
    # isinstance() raises TypeError on a Protocol that is not decorated with
    # @runtime_checkable, so a clean False here proves both runtime
    # checkability and that the structural check actually inspects members.
    assert not isinstance(object(), ReplayBuffer)


class FakeWandbConfig:
    enabled = False
    project = "p"
    entity = "e"
    group = "g"
    tags: list[str] = []
    init_timeout_seconds = 5.0
    required = False


def test_fake_wandb_config_satisfies_protocol():
    assert isinstance(FakeWandbConfig(), WandbConfigLike)


def test_wandb_config_is_runtime_checkable():
    assert not isinstance(object(), WandbConfigLike)
