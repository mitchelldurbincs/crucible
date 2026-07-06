"""Tests for the structural interfaces in training_core.protocols."""

import typing

import pytest

from training_core.protocols import ReplayBuffer, WandbConfigLike

# Single source of truth for each Protocol's member list, used to derive the
# member-pinning parametrizations below. The complete-fake test proves no
# Protocol member is missing from these lists, and the missing-one-member
# test proves the lists contain no extras, so together they pin the lists to
# the Protocol definitions exactly.
REPLAY_BUFFER_MEMBERS = ("clear_transitions", "vacuum", "count", "close")
WANDB_CONFIG_MEMBERS = (
    "enabled",
    "project",
    "entity",
    "group",
    "tags",
    "init_timeout_seconds",
    "required",
)

# runtime_checkable isinstance() verifies member *presence* only (see the
# protocols module docstring), so any non-None value marks a member present.
_PRESENT = object()


def _fake_with(members) -> object:
    """Instance exposing exactly the given attribute names."""
    return type("Fake", (), {name: _PRESENT for name in members})()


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


@pytest.mark.parametrize(
    ("protocol", "all_members"),
    [
        pytest.param(ReplayBuffer, REPLAY_BUFFER_MEMBERS, id="ReplayBuffer"),
        pytest.param(WandbConfigLike, WANDB_CONFIG_MEMBERS, id="WandbConfigLike"),
    ],
)
def test_fake_with_all_listed_members_satisfies_protocol(protocol, all_members):
    # Fails if the Protocol gains a member absent from the source-of-truth
    # list, keeping the missing-one-member parametrization complete.
    assert isinstance(_fake_with(all_members), protocol)


@pytest.mark.parametrize(
    ("protocol", "all_members", "missing"),
    [
        pytest.param(proto, members, missing, id=f"{proto.__name__}-{missing}")
        for proto, members in (
            (ReplayBuffer, REPLAY_BUFFER_MEMBERS),
            (WandbConfigLike, WANDB_CONFIG_MEMBERS),
        )
        for missing in members
    ],
)
def test_fake_missing_one_member_fails_isinstance(protocol, all_members, missing):
    # Pins every member: dropping any single one must break conformance.
    # Also fails if the list carries an extra name the Protocol never had.
    fake = _fake_with(m for m in all_members if m != missing)
    assert not isinstance(fake, protocol)


def test_member_lists_match_protocol_definitions():
    get_protocol_members = getattr(typing, "get_protocol_members", None)
    if get_protocol_members is None:
        pytest.skip("typing.get_protocol_members requires Python 3.12+")
    assert set(REPLAY_BUFFER_MEMBERS) == set(get_protocol_members(ReplayBuffer))
    assert set(WANDB_CONFIG_MEMBERS) == set(get_protocol_members(WandbConfigLike))
