from __future__ import annotations

import torch

from agent_infra import (
    AgentMetadata,
    AgentPrompt,
    CacheNamespace,
    ContextSpan,
    ContextType,
    SharingScope,
    build_block_hashes,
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
    token_ids: tuple[int, ...] = (10, 11, 12, 13),
    *,
    agent_id: str = "agent-a",
    session_id: str = "session-a",
) -> AgentPrompt:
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
        metadata=AgentMetadata(agent_id, session_id, 0, "act"),
    )


def _runtime(*, num_pages: int = 12, max_running: int = 2):
    page_table = torch.zeros((max_running, 32), dtype=torch.int32)
    manager = CacheManager(
        num_pages=num_pages,
        page_size=1,
        page_table=page_table,
        enable_prefix_cache=True,
        cache_namespace=NAMESPACE,
    )
    scheduler = Scheduler(
        table_manager=TableManager(max_running, page_table),
        cache_manager=manager,
        eos_token_id=0,
        device=torch.device("cpu"),
        attn_backend=FakeAttention(),
        sampler=FakeSampler(),
    )
    return manager, scheduler


def _seed(manager: CacheManager, prompt: AgentPrompt) -> tuple[int, ...]:
    slots = manager.allocator.allocate(len(prompt.token_ids))
    assert manager.prefix_index is not None
    manager.prefix_index.insert(prompt, slots, cacheable_len=len(prompt.token_ids))
    return slots


def test_prefix_hit_attaches_slots_and_prefills_only_last_prompt_token() -> None:
    manager, scheduler = _runtime()
    prompt = _prompt()
    canonical_slots = _seed(manager, prompt)
    scheduler.add_request(
        torch.tensor(prompt.token_ids),
        SamplingParams(ignore_eos=True, max_tokens=1),
        agent_prompt=prompt,
    )

    forward_input = scheduler.schedule_next_batch()

    assert forward_input is not None
    req = forward_input.batch.reqs[0]
    assert req.cached_len == len(prompt.token_ids) - 1
    assert req.cache_lease.cached_len == len(prompt.token_ids) - 1
    assert manager.page_table[req.table_idx, : req.cached_len].tolist() == list(
        canonical_slots[:-1]
    )
    assert forward_input.batch.positions.tolist() == [3]
    assert forward_input.input_tuple[1].tolist() == [3]


def test_partial_hit_prefills_only_extended_tail() -> None:
    manager, scheduler = _runtime()
    _seed(manager, _prompt())
    extended = _prompt(token_ids=(10, 11, 12, 13, 14, 15))
    scheduler.add_request(
        torch.tensor(extended.token_ids),
        SamplingParams(ignore_eos=True, max_tokens=1),
        agent_prompt=extended,
    )

    forward_input = scheduler.schedule_next_batch()

    assert forward_input is not None
    assert forward_input.batch.reqs[0].cached_len == 4
    assert forward_input.batch.positions.tolist() == [4, 5]


def test_prefill_budget_counts_miss_tokens_for_multiple_requests() -> None:
    manager, scheduler = _runtime(num_pages=12, max_running=2)
    prompt = _prompt()
    _seed(manager, prompt)
    scheduler.prefill_budget = 2
    for agent_id in ("agent-a", "agent-b"):
        request_prompt = _prompt(agent_id=agent_id, session_id=agent_id)
        scheduler.add_request(
            torch.tensor(request_prompt.token_ids),
            SamplingParams(ignore_eos=True, max_tokens=1),
            agent_prompt=request_prompt,
        )

    forward_input = scheduler.schedule_next_batch()

    assert forward_input is not None
    assert forward_input.batch.size == 2
    assert [req.extend_len for req in forward_input.batch.reqs] == [1, 1]


def test_capacity_rejection_releases_candidate_lease() -> None:
    manager, scheduler = _runtime(num_pages=4, max_running=1)
    prompt = _prompt()
    _seed(manager, prompt)
    scheduler.add_request(
        torch.tensor(prompt.token_ids),
        SamplingParams(ignore_eos=True, max_tokens=4),
        agent_prompt=prompt,
    )

    assert scheduler.schedule_next_batch() is None
    assert manager.prefix_index is not None
    assert manager.prefix_index.protected_size == 0
    assert all(
        manager.prefix_index.ref_count(block_hash) == 0
        for block_hash in build_block_hashes(prompt, NAMESPACE)
    )


def test_budget_rejection_does_not_keep_second_lease() -> None:
    manager, scheduler = _runtime(num_pages=10, max_running=2)
    prompt = _prompt()
    _seed(manager, prompt)
    scheduler.prefill_budget = 2
    scheduler.add_request(
        torch.tensor(prompt.token_ids),
        SamplingParams(ignore_eos=True, max_tokens=1),
        agent_prompt=prompt,
    )
    second = _prompt(token_ids=(10, 11, 12, 99, 98))
    scheduler.add_request(
        torch.tensor(second.token_ids),
        SamplingParams(ignore_eos=True, max_tokens=1),
        agent_prompt=second,
    )

    forward_input = scheduler.schedule_next_batch()

    assert forward_input is not None
    assert forward_input.batch.size == 1
    assert manager.prefix_index is not None
    hashes = build_block_hashes(prompt, NAMESPACE)[:3]
    assert all(manager.prefix_index.ref_count(block_hash) == 1 for block_hash in hashes)


def test_two_admitted_requests_protect_shared_prefix_twice() -> None:
    manager, scheduler = _runtime(num_pages=12, max_running=2)
    prompt = _prompt()
    slots = _seed(manager, prompt)
    scheduler.prefill_budget = 2
    for _ in range(2):
        scheduler.add_request(
            torch.tensor(prompt.token_ids),
            SamplingParams(ignore_eos=True, max_tokens=1),
            agent_prompt=prompt,
        )

    forward_input = scheduler.schedule_next_batch()

    assert forward_input is not None
    assert manager.prefix_index is not None
    hashes = build_block_hashes(prompt, NAMESPACE)[:3]
    assert all(manager.prefix_index.ref_count(block_hash) == 2 for block_hash in hashes)
    assert manager.prefix_index.evict(4) == (slots[-1],)
