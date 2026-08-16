from __future__ import annotations

import torch

from aios.core import SamplingParams
from aios.scheduler.cache import CacheManager
from aios.scheduler.scheduler import Scheduler
from aios.scheduler.table import TableManager


class FakeAttention:
    def prepare_metadata(self, batch) -> None:
        batch.attn_metadata = None


class FakeSampler:
    def prepare(self, batch):
        return None


def test_cache_off_prefills_full_prompt_and_returns_all_pages() -> None:
    page_table = torch.zeros((1, 16), dtype=torch.int32)
    cache_manager = CacheManager(num_pages=8, page_size=1, page_table=page_table)
    scheduler = Scheduler(
        table_manager=TableManager(max_running_reqs=1, page_table=page_table),
        cache_manager=cache_manager,
        eos_token_id=0,
        device=torch.device("cpu"),
        attn_backend=FakeAttention(),
        sampler=FakeSampler(),
    )
    scheduler.add_request(
        torch.tensor([10, 11, 12], dtype=torch.int64),
        SamplingParams(ignore_eos=True, max_tokens=1),
    )

    forward_input = scheduler.schedule_next_batch()

    assert forward_input is not None
    req = forward_input.batch.reqs[0]
    assert req.cached_len == 0
    assert forward_input.batch.positions.tolist() == [0, 1, 2]
    assert cache_manager.available_size == 5

    req.complete_one()
    scheduler.process_batch_output(
        forward_input, torch.tensor([99], dtype=torch.int32)
    )

    assert not scheduler.has_work
    assert cache_manager.available_size == 8
