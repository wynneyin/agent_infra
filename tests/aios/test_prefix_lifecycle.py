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
    token_ids: tuple[int, ...] = (10, 11),
    *,
    private_from: int | None = None,
) -> AgentPrompt:
    if private_from is None:
        spans = (
            ContextSpan(
                0,
                len(token_ids),
                ContextType.SYSTEM,
                SharingScope.GLOBAL,
                "system:v1",
            ),
        )
    else:
        spans = (
            ContextSpan(
                0,
                private_from,
                ContextType.SYSTEM,
                SharingScope.GLOBAL,
                "system:v1",
            ),
            ContextSpan(
                private_from,
                len(token_ids),
                ContextType.USER,
                SharingScope.PRIVATE,
                "request:private",
            ),
        )
    return AgentPrompt(
        token_ids=token_ids,
        spans=spans,
        metadata=AgentMetadata("agent-a", "session-a", 0, "act"),
    )


def _runtime(*, num_pages: int = 12, max_running: int = 2):
    page_table = torch.zeros((max_running, 32), dtype=torch.int32)
    table_manager = TableManager(max_running, page_table)
    cache_manager = CacheManager(
        num_pages=num_pages,
        page_size=1,
        page_table=page_table,
        enable_prefix_cache=True,
        cache_namespace=NAMESPACE,
    )
    scheduler = Scheduler(
        table_manager=table_manager,
        cache_manager=cache_manager,
        eos_token_id=0,
        device=torch.device("cpu"),
        attn_backend=FakeAttention(),
        sampler=FakeSampler(),
    )
    return cache_manager, table_manager, scheduler


def _complete_forward(scheduler: Scheduler, next_tokens: tuple[int, ...]):
    forward_input = scheduler.schedule_next_batch()
    assert forward_input is not None
    for req in forward_input.batch.reqs:
        req.complete_one()
    scheduler.process_batch_output(
        forward_input, torch.tensor(next_tokens, dtype=torch.int32)
    )
    return forward_input


def test_completed_request_caches_only_forwarded_tokens_and_generated_session_tail() -> None:
    manager, _, scheduler = _runtime()
    prompt = _prompt()
    scheduler.add_request(
        torch.tensor(prompt.token_ids),
        SamplingParams(ignore_eos=True, max_tokens=3),
        agent_prompt=prompt,
    )

    _complete_forward(scheduler, (20,))
    _complete_forward(scheduler, (21,))
    _complete_forward(scheduler, (22,))

    assert manager.prefix_index is not None
    assert manager.prefix_index.block_count == 4
    future = AgentPrompt(
        token_ids=(10, 11, 20, 21, 22, 99),
        spans=(
            ContextSpan(
                0,
                2,
                ContextType.SYSTEM,
                SharingScope.GLOBAL,
                "system:v1",
            ),
            ContextSpan(
                2,
                6,
                ContextType.ASSISTANT,
                SharingScope.SESSION,
                "session:session-a",
            ),
        ),
        metadata=replace_step(prompt, 1),
    )
    lease = manager.match_prefix(future)
    assert lease.cached_len == 4
    manager.release_prefix(lease)
    manager.check_integrity()


def replace_step(prompt: AgentPrompt, step_id: int) -> AgentMetadata:
    metadata = prompt.metadata
    return AgentMetadata(
        metadata.agent_id,
        metadata.session_id,
        step_id,
        metadata.phase,
        metadata.priority,
    )


def test_duplicate_completed_requests_merge_physical_slots() -> None:
    manager, table_manager, scheduler = _runtime(num_pages=8, max_running=2)
    prompt = _prompt()
    for _ in range(2):
        scheduler.add_request(
            torch.tensor(prompt.token_ids),
            SamplingParams(ignore_eos=True, max_tokens=1),
            agent_prompt=prompt,
        )

    _complete_forward(scheduler, (90, 91))

    assert manager.prefix_index is not None
    assert manager.prefix_index.block_count == 2
    assert manager.allocator.available_size == 6
    assert table_manager.available_size == 2
    manager.check_integrity()


def test_private_prompt_does_not_cache_private_or_generated_tail() -> None:
    manager, _, scheduler = _runtime()
    prompt = _prompt(private_from=1)
    scheduler.add_request(
        torch.tensor(prompt.token_ids),
        SamplingParams(ignore_eos=True, max_tokens=2),
        agent_prompt=prompt,
    )

    _complete_forward(scheduler, (20,))
    _complete_forward(scheduler, (21,))

    assert manager.prefix_index is not None
    assert manager.prefix_index.block_count == 1
    assert manager.allocator.available_size == manager.num_pages - 1
    manager.check_integrity()


def test_abort_before_forward_releases_request_slots_and_table_row() -> None:
    manager, table_manager, scheduler = _runtime(num_pages=6, max_running=1)
    prompt = _prompt(token_ids=(10, 11, 12))
    scheduler.add_request(
        torch.tensor(prompt.token_ids),
        SamplingParams(ignore_eos=True, max_tokens=2),
        agent_prompt=prompt,
    )
    assert scheduler.schedule_next_batch() is not None
    assert manager.allocator.available_size == 3

    scheduler.abort_all()

    assert manager.allocator.available_size == 6
    assert table_manager.available_size == 1
    assert not scheduler.has_work
    scheduler.abort_all()
    manager.check_integrity()


def test_abort_during_decode_releases_every_allocated_page() -> None:
    manager, table_manager, scheduler = _runtime(num_pages=6, max_running=1)
    prompt = _prompt()
    scheduler.add_request(
        torch.tensor(prompt.token_ids),
        SamplingParams(ignore_eos=True, max_tokens=3),
        agent_prompt=prompt,
    )
    _complete_forward(scheduler, (20,))
    assert scheduler.schedule_next_batch() is not None

    scheduler.abort_all()

    assert manager.allocator.available_size == 6
    assert table_manager.available_size == 1
    manager.check_integrity()


def test_abort_releases_an_attached_prefix_lease_without_freeing_canonical_slots() -> None:
    manager, table_manager, scheduler = _runtime(num_pages=6, max_running=1)
    prompt = _prompt(token_ids=(10, 11, 12))
    canonical_slots = manager.allocator.allocate(3)
    assert manager.prefix_index is not None
    manager.prefix_index.insert(prompt, canonical_slots, cacheable_len=3)
    scheduler.add_request(
        torch.tensor(prompt.token_ids),
        SamplingParams(ignore_eos=True, max_tokens=1),
        agent_prompt=prompt,
    )
    assert scheduler.schedule_next_batch() is not None
    assert manager.prefix_index.protected_size == 2

    scheduler.abort_all()

    assert manager.prefix_index.protected_size == 0
    assert manager.prefix_index.resident_slots == canonical_slots
    assert manager.allocator.available_size == 3
    assert table_manager.available_size == 1
    manager.check_integrity()


def test_prefill_construction_failure_releases_lease_and_table_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, table_manager, scheduler = _runtime(num_pages=6, max_running=1)
    prompt = _prompt(token_ids=(10, 11, 12))
    canonical_slots = manager.allocator.allocate(3)
    assert manager.prefix_index is not None
    manager.prefix_index.insert(prompt, canonical_slots, cacheable_len=3)
    scheduler.add_request(
        torch.tensor(prompt.token_ids),
        SamplingParams(ignore_eos=True, max_tokens=1),
        agent_prompt=prompt,
    )

    def fail_attach(table_idx: int, lease) -> None:
        del table_idx, lease
        raise RuntimeError("injected prefill construction failure")

    monkeypatch.setattr(manager, "attach_prefix", fail_attach)

    with pytest.raises(RuntimeError, match="injected prefill construction failure"):
        scheduler.schedule_next_batch()

    assert manager.prefix_index.protected_size == 0
    assert manager.prefix_index.resident_slots == canonical_slots
    assert manager.allocator.available_size == 3
    assert table_manager.available_size == 1
    assert not scheduler.has_work
    manager.check_integrity()


def test_eos_completion_reuses_table_row_but_keeps_prefix_slot_resident() -> None:
    manager, table_manager, scheduler = _runtime(num_pages=5, max_running=1)
    prompt = _prompt()
    scheduler.add_request(
        torch.tensor(prompt.token_ids),
        SamplingParams(ignore_eos=False, max_tokens=3),
        agent_prompt=prompt,
    )

    _complete_forward(scheduler, (0,))

    assert table_manager.available_size == 1
    assert manager.prefix_index is not None
    assert manager.prefix_index.block_count == 2
    assert manager.allocator.available_size == 3
    assert not any(
        manager.allocator.is_free(slot)
        for slot in manager.prefix_index.resident_slots
    )
