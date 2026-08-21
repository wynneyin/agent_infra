from __future__ import annotations

from dataclasses import replace

import pytest

from agent_infra import (
    AgentMetadata,
    AgentPrompt,
    CacheLease,
    CacheNamespace,
    ContextSpan,
    ContextType,
    SharedPrefixIndex,
    SharingScope,
    build_block_hashes,
)


NAMESPACE = CacheNamespace(
    model_fingerprint="model-a",
    adapter_id=None,
    kv_dtype="bfloat16",
    rope_fingerprint="rope:v1",
)


def _prompt(
    token_ids: tuple[int, ...] = (10, 11, 12, 13),
    *,
    agent_id: str = "agent-a",
    session_id: str = "session-a",
    shared_end: int = 2,
    shared_domain: str = "system:v1",
    tail_scope: SharingScope = SharingScope.SESSION,
    tail_domain: str | None = None,
) -> AgentPrompt:
    spans = [
        ContextSpan(
            start_token=0,
            end_token=shared_end,
            context_type=ContextType.SYSTEM,
            sharing_scope=SharingScope.GLOBAL,
            sharing_domain=shared_domain,
        )
    ]
    if shared_end < len(token_ids):
        spans.append(
            ContextSpan(
                start_token=shared_end,
                end_token=len(token_ids),
                context_type=ContextType.REASONING,
                sharing_scope=tail_scope,
                sharing_domain=tail_domain or f"session:{session_id}",
            )
        )
    return AgentPrompt(
        token_ids=token_ids,
        spans=tuple(spans),
        metadata=AgentMetadata(
            agent_id=agent_id,
            session_id=session_id,
            step_id=0,
            phase="act",
        ),
    )


def test_hash_chain_is_deterministic_and_namespaced() -> None:
    prompt = _prompt()

    hashes = build_block_hashes(prompt, NAMESPACE)

    assert hashes == build_block_hashes(prompt, NAMESPACE)
    assert hashes != build_block_hashes(
        prompt, replace(NAMESPACE, model_fingerprint="model-b")
    )
    assert hashes != build_block_hashes(
        prompt, replace(NAMESPACE, layout_version=2)
    )
    assert hashes != build_block_hashes(
        _prompt(shared_domain="system:v2"), NAMESPACE
    )


def test_exact_partial_and_missing_prefix_lookup() -> None:
    index = SharedPrefixIndex(NAMESPACE)
    prompt = _prompt()
    result = index.insert(prompt, (100, 101, 102, 103), cacheable_len=4)

    exact = index.acquire(prompt)
    extended = index.acquire(_prompt(token_ids=(10, 11, 12, 13, 14)))
    partial = index.acquire(_prompt(token_ids=(10, 99, 98)))
    missing = index.acquire(_prompt(token_ids=(99, 98)))

    assert result.inserted_tokens == 4
    assert result.duplicate_slots == ()
    assert exact.cached_len == 3
    assert exact.physical_slots == (100, 101, 102)
    assert extended.cached_len == 4
    assert extended.physical_slots == (100, 101, 102, 103)
    assert partial.cached_len == 1
    assert missing == CacheLease.empty()

    for lease in (exact, extended, partial, missing):
        index.release(lease)
    index.check_integrity()


def test_session_barrier_uses_metadata_identity() -> None:
    index = SharedPrefixIndex(NAMESPACE)
    first = _prompt(tail_domain="shared-looking-domain")
    second = _prompt(
        agent_id="agent-b",
        session_id="session-b",
        tail_domain="shared-looking-domain",
    )
    index.insert(first, (10, 11, 12, 13), cacheable_len=4)

    lease = index.acquire(second)

    assert lease.cached_len == 2
    assert lease.physical_slots == (10, 11)
    index.release(lease)


def test_private_span_and_descendants_are_not_cacheable() -> None:
    index = SharedPrefixIndex(NAMESPACE)
    prompt = _prompt(tail_scope=SharingScope.PRIVATE, tail_domain="private")

    result = index.insert(prompt, (20, 21, 22, 23), cacheable_len=4)
    lease = index.acquire(prompt)

    assert index.cacheable_length(prompt) == 2
    assert result.inserted_tokens == 2
    assert lease.cached_len == 2
    assert index.block_count == 2
    index.release(lease)


def test_lease_reference_counts_and_double_release_are_checked() -> None:
    index = SharedPrefixIndex(NAMESPACE)
    prompt = _prompt(token_ids=(10, 11, 12, 13, 14))
    index.insert(prompt, (30, 31, 32, 33, 34), cacheable_len=5)

    lease = index.acquire(prompt)

    assert all(index.ref_count(block_hash) == 1 for block_hash in lease.block_hashes)
    index.release(lease)
    assert all(index.ref_count(block_hash) == 0 for block_hash in lease.block_hashes)
    with pytest.raises(ValueError, match="unknown or already released cache lease"):
        index.release(lease)


def test_duplicate_insert_keeps_canonical_slots() -> None:
    index = SharedPrefixIndex(NAMESPACE)
    prompt = _prompt()
    index.insert(prompt, (40, 41, 42, 43), cacheable_len=4)

    duplicate = index.insert(prompt, (50, 51, 52, 53), cacheable_len=4)
    lease = index.acquire(_prompt(token_ids=(10, 11, 12, 13, 14)))

    assert duplicate.inserted_tokens == 0
    assert duplicate.duplicate_slots == (50, 51, 52, 53)
    assert lease.physical_slots == (40, 41, 42, 43)
    index.release(lease)
    index.check_integrity()


def test_slot_ownership_and_reset_integrity() -> None:
    index = SharedPrefixIndex(NAMESPACE)
    prompt = _prompt()
    index.insert(prompt, (60, 61, 62, 63), cacheable_len=4)

    with pytest.raises(ValueError, match="physical slot 60 is already owned"):
        index.insert(_prompt(token_ids=(99, 98)), (60, 70), cacheable_len=2)

    lease = index.acquire(prompt)
    with pytest.raises(RuntimeError, match="active cache leases"):
        index.reset()
    index.release(lease)

    assert index.reset() == (60, 61, 62, 63)
    assert index.block_count == 0
    index.check_integrity()


def test_eviction_records_bounded_content_free_diagnostics() -> None:
    index = SharedPrefixIndex(NAMESPACE)
    prompt = _prompt(token_ids=(10, 11, 12))
    index.insert(prompt, (70, 71, 72), cacheable_len=3)

    assert index.evict(1) == (72,)

    event = index.eviction_events_snapshot()[-1]
    assert index.eviction_event_count == 1
    assert event["physical_slot"] == 72
    assert event["policy"] == "LRUEvictionPolicy"
    assert event["eviction_reason"] == "least_recently_used_leaf"
    assert event["recompute_cost"] == 1.0
    assert "token_ids" not in event
    assert "prompt" not in event
    index.check_integrity()

    index.reset()
    assert index.eviction_events_snapshot() == ()
    assert index.eviction_event_count == 1


def test_recompute_cost_is_descendant_depth_and_exposed_leaf_resets() -> None:
    index = SharedPrefixIndex(NAMESPACE)
    prompt = _prompt(token_ids=(10, 11, 12, 13))
    hashes = build_block_hashes(prompt, NAMESPACE)
    index.insert(prompt, (90, 91, 92, 93), cacheable_len=4)

    assert [index.get_block(block_hash).recompute_cost for block_hash in hashes] == [
        4.0,
        3.0,
        2.0,
        1.0,
    ]

    assert index.evict(1) == (93,)
    assert index.get_block(hashes[-2]).recompute_cost == 1.0


def test_policy_switch_requires_no_active_lease() -> None:
    from agent_infra import LRUEvictionPolicy, SessionActivityTracker

    index = SharedPrefixIndex(NAMESPACE)
    prompt = _prompt()
    index.insert(prompt, (80, 81, 82, 83), cacheable_len=4)
    lease = index.acquire(prompt)

    with pytest.raises(RuntimeError, match="active cache leases"):
        index.set_eviction_policy(LRUEvictionPolicy(), SessionActivityTracker())

    index.release(lease)
    index.set_eviction_policy(LRUEvictionPolicy(), SessionActivityTracker())


def test_state_fingerprint_tracks_control_state_not_rank_local_slots_or_time() -> None:
    first = SharedPrefixIndex(NAMESPACE, clock=lambda: 1.0)
    second = SharedPrefixIndex(NAMESPACE, clock=lambda: 999.0)
    prompt = _prompt()
    first.insert(prompt, (100, 101, 102, 103), cacheable_len=4)
    second.insert(prompt, (200, 201, 202, 203), cacheable_len=4)

    assert first.state_fingerprint() == second.state_fingerprint()

    lease = first.acquire(prompt)
    first.release(lease)
    assert first.state_fingerprint() != second.state_fingerprint()
