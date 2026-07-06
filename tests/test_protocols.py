"""Tests for the structural interfaces in training_core.protocols."""

import typing

import pytest

from training_core import protocols
from training_core.protocols import (
    ActorRunnerLike,
    EvalResultsLike,
    EvalRunnerLike,
    GameConfigLike,
    HeadToHeadEvalLike,
    PolicyLike,
    ReplayBuffer,
    SolverEvalResultsLike,
    SolverHooks,
    SolverOverallLike,
    TrainerLike,
    TrainStatsLike,
    WandbConfigLike,
)

# Single source of truth: every Protocol exported by training_core.protocols,
# mapped to its complete member list. This registry drives the complete-fake
# test, the missing-one-member parametrization, and the 3.12
# get_protocol_members cross-check below -- registering a future Protocol is
# one new dict entry. The complete-fake test proves no Protocol member is
# missing from these lists, and the missing-one-member test proves the lists
# contain no extras, so together they pin the lists to the Protocol
# definitions exactly. An empty tuple registers a deliberately member-free
# Protocol (see test_member_free_protocols_accept_any_object).
PROTOCOL_MEMBERS: dict[type, tuple[str, ...]] = {
    ActorRunnerLike: ("run",),
    EvalResultsLike: ("player1_win_rate", "player2_win_rate", "draw_rate"),
    EvalRunnerLike: ("run", "best_iteration"),
    GameConfigLike: (),
    # A __call__ Protocol's sole member IS __call__ (any callable conforms at
    # runtime; the six-keyword signature is a static contract, behaviorally
    # pinned by TestSeamWiring's keyword-set test in test_eval_runner.py).
    HeadToHeadEvalLike: ("__call__",),
    PolicyLike: (),
    ReplayBuffer: ("clear_transitions", "vacuum", "count", "close"),
    SolverEvalResultsLike: (
        "overall",
        "to_dict",
        "model_wins",
        "games",
        "wall_time_seconds",
    ),
    SolverHooks: ("make_scorer", "evaluate"),
    SolverOverallLike: (
        "positions",
        "value_optimal_rate",
        "exact_best_rate",
        "blunder_rate",
        "blunders_win_to_draw",
        "blunders_win_to_loss",
        "blunders_draw_to_loss",
    ),
    TrainerLike: ("train",),
    TrainStatsLike: ("total_loss",),
    WandbConfigLike: (
        "enabled",
        "project",
        "entity",
        "group",
        "tags",
        "init_timeout_seconds",
        "required",
    ),
}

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


def test_member_free_protocols_accept_any_object():
    # PolicyLike and GameConfigLike are deliberately member-free: EvalRunner
    # only passes these objects between its injected callables and never
    # touches their attributes, so structurally *any* object conforms. This
    # also documents that isinstance() against them is not a useful runtime
    # guard -- they exist as annotation-level contracts.
    assert isinstance(object(), PolicyLike)
    assert isinstance(object(), GameConfigLike)


@pytest.mark.parametrize(
    ("protocol", "all_members"),
    [
        pytest.param(proto, members, id=proto.__name__)
        for proto, members in PROTOCOL_MEMBERS.items()
    ],
)
def test_fake_with_all_listed_members_satisfies_protocol(protocol, all_members):
    # Fails if the Protocol gains a member absent from the source-of-truth
    # registry, keeping the missing-one-member parametrization complete.
    assert isinstance(_fake_with(all_members), protocol)


@pytest.mark.parametrize(
    ("protocol", "all_members", "missing"),
    [
        pytest.param(proto, members, missing, id=f"{proto.__name__}-{missing}")
        for proto, members in PROTOCOL_MEMBERS.items()
        for missing in members
    ],
)
def test_fake_missing_one_member_fails_isinstance(protocol, all_members, missing):
    # Pins every member: dropping any single one must break conformance.
    # Also fails if the registry carries an extra name the Protocol never had.
    fake = _fake_with(m for m in all_members if m != missing)
    assert not isinstance(fake, protocol)


def test_registry_covers_every_exported_protocol():
    # Enforces the "adding a Protocol = one dict entry" rule: any Protocol
    # exported by the module must be registered in PROTOCOL_MEMBERS.
    exported = {getattr(protocols, name) for name in protocols.__all__}
    assert set(PROTOCOL_MEMBERS) == exported


def test_member_lists_match_protocol_definitions():
    get_protocol_members = getattr(typing, "get_protocol_members", None)
    if get_protocol_members is None:
        pytest.skip("typing.get_protocol_members requires Python 3.12+")
    for protocol, members in PROTOCOL_MEMBERS.items():
        assert set(members) == set(get_protocol_members(protocol))
