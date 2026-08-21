from __future__ import annotations

import pytest
import torch

from agent_infra import (
    AgentMetadata,
    AgentPrompt,
    CacheNamespace,
    ContextSpan,
    ContextType,
    SharingScope,
)
from aios.core import Req, SamplingParams
from aios.scheduler.cache import CacheManager


NAMESPACE = CacheNamespace("model", None, "bf16", "rope")


def _prompt(token_ids: tuple[int, ...] = (10, 11, 12, 13)) -> AgentPrompt:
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


def _req(token_ids: tuple[int, ...], table_idx: int = 0) -> Req:
    return Req(
        input_ids=torch.tensor(token_ids, dtype=torch.int64),
        table_idx=table_idx,
        cached_len=0,
        output_len=1,
        uid=0,
        sampling_params=SamplingParams(ignore_eos=True, max_tokens=1),
    )


def _manager(num_pages: int = 8) -> CacheManager:
    return CacheManager(
        num_pages=num_pages,
        page_size=1,
        page_table=torch.zeros((2, 16), dtype=torch.int32),
        enable_prefix_cache=True,
        cache_namespace=NAMESPACE,
    )


def test_cache_disabled_finish_returns_all_request_slots() -> None:
    manager = CacheManager(
        num_pages=4,
        page_size=1,
        page_table=torch.zeros((1, 8), dtype=torch.int32),
    )
    req = _req((1, 2, 3))
    manager.allocate_paged([req])
    req.cached_len = 3

    manager.finish_request(req)

    assert manager.available_size == 4
    manager.check_integrity()


def test_prefix_slots_attach_without_returning_to_allocator() -> None:
    manager = _manager()
    prompt = _prompt()
    canonical_slots = manager.allocator.allocate(4)
    assert manager.prefix_index is not None
    manager.prefix_index.insert(prompt, canonical_slots, cacheable_len=4)

    lease = manager.match_prefix(prompt)
    manager.attach_prefix(table_idx=1, lease=lease)

    assert lease.cached_len == 3
    assert manager.page_table[1, :3].tolist() == list(canonical_slots[:3])
    assert manager.allocator.available_size == 4
    assert not any(manager.allocator.is_free(slot) for slot in canonical_slots)
    manager.release_prefix(lease)
    manager.check_integrity()


def test_allocation_evicts_prefix_leaf_when_free_pages_are_insufficient() -> None:
    manager = _manager(num_pages=4)
    prompt = _prompt(token_ids=(10, 11, 12))
    canonical_slots = manager.allocator.allocate(3)
    assert manager.prefix_index is not None
    manager.prefix_index.insert(prompt, canonical_slots, cacheable_len=3)
    req = _req((20, 21), table_idx=1)

    manager.allocate_paged([req])

    assert req.allocated_len == 2
    assert manager.prefix_index.block_count == 2
    assert manager.allocator.available_size == 0
    manager.abort_request(req)
    manager.check_integrity()


def test_protected_prefix_capacity_failure_is_atomic() -> None:
    manager = _manager(num_pages=4)
    prompt = _prompt(token_ids=(10, 11, 12))
    canonical_slots = manager.allocator.allocate(3)
    assert manager.prefix_index is not None
    manager.prefix_index.insert(prompt, canonical_slots, cacheable_len=3)
    lease = manager.match_prefix(prompt)
    before_slots = manager.prefix_index.resident_slots
    before_free = manager.allocator.available_size
    req = _req((20, 21, 22), table_idx=1)

    with pytest.raises(RuntimeError, match="KV cache exhausted"):
        manager.allocate_paged([req])

    assert manager.prefix_index.resident_slots == before_slots
    assert manager.allocator.available_size == before_free
    assert not hasattr(req, "allocated_len") or req.allocated_len == 0
    manager.release_prefix(lease)


def test_reset_rejects_active_lease_then_returns_all_prefix_slots() -> None:
    manager = _manager(num_pages=4)
    prompt = _prompt()
    slots = manager.allocator.allocate(4)
    assert manager.prefix_index is not None
    manager.prefix_index.insert(prompt, slots, cacheable_len=4)
    lease = manager.match_prefix(prompt)

    with pytest.raises(RuntimeError, match="active cache leases"):
        manager.reset_prefix_cache()

    manager.release_prefix(lease)
    manager.reset_prefix_cache()
    assert manager.allocator.available_size == 4
    assert manager.prefix_index.block_count == 0
    manager.check_integrity()


def test_cache_state_reports_capacity_occupancy_and_metadata() -> None:
    manager = _manager(num_pages=4)
    prompt = _prompt(token_ids=(10, 11, 12))
    slots = manager.allocator.allocate(3)
    assert manager.prefix_index is not None
    manager.prefix_index.insert(prompt, slots, cacheable_len=3)

    state = manager.state_snapshot()

    assert state["prefix_cache_capacity_tokens"] == 4
    assert state["prefix_cache_allocated_tokens"] == 3
    assert state["prefix_cache_resident_tokens"] == 3
    assert state["prefix_cache_free_tokens"] == 1
    assert state["prefix_cache_gpu_utilization"] == 0.75
    assert state["prefix_cache_cpu_metadata_bytes"] > 0
