from __future__ import annotations

import torch

from agent_infra import (
    AgentMetadata,
    AgentPrompt,
    CacheNamespace,
    ContextSpan,
    ContextType,
    SharingScope,
)
from aios.core import SamplingParams
from aios.scheduler.cache import CacheManager
from aios.scheduler.scheduler import Scheduler
from aios.scheduler.table import TableManager


NAMESPACE = CacheNamespace("model", None, "bf16", "rope")


class FakeAttention:
    def prepare_metadata(self, batch) -> None:
        batch.attn_metadata = None


class FakeSampler:
    def prepare(self, batch):
        return None


def _prompt(
    *,
    agent_id: str = "agent-a",
    session_id: str = "session-a",
    split_at: int | None = None,
) -> AgentPrompt:
    if split_at is None:
        spans = (
            ContextSpan(
                0,
                4,
                ContextType.SYSTEM,
                SharingScope.GLOBAL,
                "system:v1",
            ),
        )
    else:
        spans = (
            ContextSpan(
                0,
                split_at,
                ContextType.SYSTEM,
                SharingScope.GLOBAL,
                "system:v1",
            ),
            ContextSpan(
                split_at,
                4,
                ContextType.USER,
                SharingScope.SESSION,
                f"session:{session_id}",
            ),
        )
    return AgentPrompt(
        token_ids=(10, 11, 12, 13),
        spans=spans,
        metadata=AgentMetadata(agent_id, session_id, 0, "act"),
    )


def _run_generate_cycle(
    manager: CacheManager,
    page_table: torch.Tensor,
    prompt: AgentPrompt,
) -> tuple[int, tuple[int, ...]]:
    page_table.zero_()
    scheduler = Scheduler(
        table_manager=TableManager(1, page_table),
        cache_manager=manager,
        eos_token_id=0,
        device=torch.device("cpu"),
        attn_backend=FakeAttention(),
        sampler=FakeSampler(),
    )
    scheduler.add_request(
        torch.tensor(prompt.token_ids),
        SamplingParams(ignore_eos=True, max_tokens=1),
        agent_prompt=prompt,
    )
    forward_input = scheduler.schedule_next_batch()
    assert forward_input is not None
    req = forward_input.batch.reqs[0]
    cached_len = req.cached_len
    attached_slots = req.cache_lease.physical_slots
    req.complete_one()
    scheduler.process_batch_output(
        forward_input, torch.tensor([99], dtype=torch.int32)
    )
    return cached_len, attached_slots


def test_persistent_cache_manager_hits_across_two_generate_cycles_and_resets() -> None:
    page_table = torch.zeros((1, 16), dtype=torch.int32)
    manager = CacheManager(
        8,
        1,
        page_table,
        enable_prefix_cache=True,
        cache_namespace=NAMESPACE,
    )
    prompt = _prompt()

    first_cached, _ = _run_generate_cycle(manager, page_table, prompt)
    assert manager.prefix_index is not None
    canonical_slots = manager.prefix_index.resident_slots
    second_cached, attached_slots = _run_generate_cycle(manager, page_table, prompt)

    assert first_cached == 0
    assert second_cached == 3
    assert attached_slots == canonical_slots[:3]
    assert manager.prefix_index.resident_slots == canonical_slots
    metrics = manager.metrics_snapshot()
    assert metrics["prefix_cache_query_tokens"] == 8
    assert metrics["prefix_cache_hit_tokens"] == 3
    assert metrics["prefix_cache_miss_tokens"] == 5

    manager.reset_prefix_cache()
    assert manager.allocator.available_size == 8
    third_cached, _ = _run_generate_cycle(manager, page_table, prompt)
    assert third_cached == 0


def test_cache_off_repeated_cycles_remain_cold_and_free_all_slots() -> None:
    page_table = torch.zeros((1, 16), dtype=torch.int32)
    manager = CacheManager(8, 1, page_table)
    prompt = _prompt()

    first_cached, _ = _run_generate_cycle(manager, page_table, prompt)
    second_cached, _ = _run_generate_cycle(manager, page_table, prompt)

    assert (first_cached, second_cached) == (0, 0)
    assert manager.allocator.available_size == 8


def test_two_agents_share_authorized_global_slots_but_not_session_tail() -> None:
    page_table = torch.zeros((1, 16), dtype=torch.int32)
    manager = CacheManager(
        8,
        1,
        page_table,
        enable_prefix_cache=True,
        cache_namespace=NAMESPACE,
    )
    first = _prompt(agent_id="agent-a", session_id="session-a", split_at=2)
    second = _prompt(agent_id="agent-b", session_id="session-b", split_at=2)

    _run_generate_cycle(manager, page_table, first)
    first_global_slots = manager.prefix_index.resident_slots[:2]
    second_cached, second_slots = _run_generate_cycle(manager, page_table, second)

    assert second_cached == 2
    assert second_slots == first_global_slots
    assert manager.metrics_snapshot()["prefix_cache_cross_agent_hit_tokens"] == 2
