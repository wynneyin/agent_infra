from __future__ import annotations

from dataclasses import replace
import math

import pytest

from agent_infra import (
    AgentAwareEvictionConfig,
    AgentAwareEvictionPolicy,
    AgentMetadata,
    AgentPrompt,
    BlockKey,
    CacheNamespace,
    ContextSpan,
    ContextType,
    LRUEvictionPolicy,
    SessionActivityTracker,
    SharedKVBlock,
    SharedPrefixIndex,
    SharingScope,
)


NAMESPACE = CacheNamespace("model", None, "bf16", "rope")


def _block(
    *,
    slot: int,
    context_type: ContextType,
    last_access_at: float = 10.0,
    ref_count: int = 0,
    access_count: int = 1,
    agents: tuple[str, ...] = ("agent-a",),
    sessions: tuple[tuple[str, str], ...] = (("agent-a", "session-a"),),
) -> SharedKVBlock:
    block_hash = bytes([slot]) * 32
    return SharedKVBlock(
        key=BlockKey(None, slot, NAMESPACE, "global:test"),
        block_hash=block_hash,
        physical_slot=slot,
        ref_count=ref_count,
        created_at=0.0,
        last_access_at=last_access_at,
        access_count=access_count,
        accessing_agents=set(agents),
        accessing_sessions=set(sessions),
        context_access_counts={context_type: access_count},
    )


def _prompt(token_ids: tuple[int, ...]) -> AgentPrompt:
    return AgentPrompt(
        token_ids=token_ids,
        spans=(
            ContextSpan(
                0,
                len(token_ids),
                ContextType.SYSTEM,
                SharingScope.GLOBAL,
                "system:v1",
            ),
        ),
        metadata=AgentMetadata("agent-a", "session-a", 0, "act"),
    )


def test_lru_ranks_oldest_unref_block_with_stable_slot_tiebreak() -> None:
    policy = LRUEvictionPolicy()
    blocks = [
        _block(slot=3, context_type=ContextType.SYSTEM, last_access_at=5.0),
        _block(slot=2, context_type=ContextType.SYSTEM, last_access_at=5.0),
        _block(slot=1, context_type=ContextType.SYSTEM, last_access_at=1.0),
        _block(
            slot=0,
            context_type=ContextType.SYSTEM,
            last_access_at=0.0,
            ref_count=1,
        ),
    ]

    assert policy.rank(blocks, now=10.0) == [
        blocks[2].block_hash,
        blocks[1].block_hash,
        blocks[0].block_hash,
    ]


def test_index_evicts_only_unref_leaves() -> None:
    index = SharedPrefixIndex(NAMESPACE, clock=lambda: 1.0)
    prompt = _prompt((1, 2, 3))
    index.insert(prompt, (10, 11, 12), cacheable_len=3)
    lease = index.acquire(prompt)

    assert index.evict(3) == (12,)
    assert index.evictable_size == 0
    assert index.protected_size == 2

    index.release(lease)
    assert index.evict(3) == (11, 10)
    assert index.block_count == 0


def test_agent_aware_weights_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="weights must sum to 1.0"):
        AgentAwareEvictionConfig(recency_weight=0.5)


def test_agent_aware_scores_are_normalized_and_keep_shared_system_longer() -> None:
    tracker = SessionActivityTracker(tau_seconds=100.0)
    tracker.touch("agent-a", "session-a", now=90.0)
    policy = AgentAwareEvictionPolicy(
        config=AgentAwareEvictionConfig(),
        session_tracker=tracker,
    )
    system = _block(
        slot=1,
        context_type=ContextType.SYSTEM,
        agents=("agent-a", "agent-b", "agent-c"),
        access_count=3,
    )
    reasoning = _block(
        slot=2,
        context_type=ContextType.REASONING,
        agents=("agent-z",),
        sessions=(("agent-z", "cold"),),
    )

    breakdown = policy.score_breakdown((system, reasoning), now=100.0)

    assert all(
        0.0 <= value <= 1.0
        for scores in breakdown.values()
        for name, value in scores.items()
        if name != "keep_score"
    )
    assert breakdown[system.block_hash]["keep_score"] > breakdown[reasoning.block_hash][
        "keep_score"
    ]
    assert policy.rank((system, reasoning), now=100.0) == [
        reasoning.block_hash,
        system.block_hash,
    ]


def test_session_hotness_uses_exponential_decay_without_sleep() -> None:
    tracker = SessionActivityTracker(tau_seconds=10.0)
    tracker.touch("agent-a", "session-a", now=20.0)

    assert tracker.hotness("agent-a", "session-a", now=20.0) == 1.0
    assert tracker.hotness("agent-a", "session-a", now=30.0) == pytest.approx(
        math.exp(-1.0)
    )
    assert tracker.hotness("missing", "missing", now=30.0) == 0.0


def test_agent_aware_policy_can_eventually_evict_every_unref_leaf() -> None:
    policy = AgentAwareEvictionPolicy()
    index = SharedPrefixIndex(NAMESPACE, eviction_policy=policy, clock=lambda: 5.0)
    system = _prompt((1,))
    reasoning = replace(
        _prompt((9,)),
        spans=(
            ContextSpan(
                0,
                1,
                ContextType.REASONING,
                SharingScope.SESSION,
                "session:session-a",
            ),
        ),
    )
    index.insert(system, (20,), cacheable_len=1)
    index.insert(reasoning, (21,), cacheable_len=1)

    assert set(index.evict(2)) == {20, 21}
    assert index.block_count == 0
