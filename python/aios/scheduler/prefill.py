from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List

import torch

from ..core import Batch, Req, SamplingParams
from .common import PendingReq

if TYPE_CHECKING:
    from .cache import CacheManager
    from .decode import DecodeManager
    from .table import TableManager


@dataclass
class PrefillManager:
    """Holds pending requests and admits one varlen prefill batch."""

    cache_manager: "CacheManager"
    table_manager: "TableManager"
    decode_manager: "DecodeManager"
    pending_list: List[PendingReq] = field(default_factory=list)

    def add_one_req(self, pending: PendingReq) -> None:
        self.pending_list.append(pending)

    @property
    def runnable(self) -> bool:
        return bool(self.pending_list)

    def _can_admit(
        self,
        pending: PendingReq,
        miss_len: int,
        scheduled_count: int = 0,
        scheduled_reserved: int = 0,
    ) -> bool:
        # Running requests keep their table slots, so table availability is
        # also the max-running admission limit, as in mini-sglang.
        if self.table_manager.available_size - scheduled_count <= 0:
            return False
        needed = miss_len + pending.output_len
        reserved = self.decode_manager.inflight_tokens + scheduled_reserved
        return (needed + reserved) <= self.cache_manager.available_size

    def schedule_next_batch(self, prefill_budget: int) -> Batch | None:
        if not self.pending_list:
            return None

        selected: List[PendingReq] = []
        scheduled_tokens = 0
        scheduled_reserved = 0
        for pending in self.pending_list:
            if self.table_manager.available_size - len(selected) <= 0:
                break
            lease = self.cache_manager.match_prefix(pending.agent_prompt)
            miss_len = pending.input_len - lease.cached_len
            if selected and scheduled_tokens + miss_len > prefill_budget:
                self.cache_manager.release_prefix(lease)
                break
            if not self._can_admit(
                pending, miss_len, len(selected), scheduled_reserved
            ):
                self.cache_manager.release_prefix(lease)
                break
            pending.cache_lease = lease
            selected.append(pending)
            scheduled_tokens += miss_len
            scheduled_reserved += miss_len + pending.output_len
            if scheduled_tokens >= prefill_budget:
                break

        if not selected:
            return None
        self.pending_list = self.pending_list[len(selected) :]

        reqs: List[Req] = []
        allocated_table_indices: list[int] = []
        try:
            for pending in selected:
                # Allocate table slot and write prompt tokens. KV pages are allocated
                # later in Scheduler._prepare_batch, matching mini-sglang's flow.
                table_idx = self.table_manager.allocate()
                allocated_table_indices.append(table_idx)
                self.cache_manager.attach_prefix(table_idx, pending.cache_lease)
                prompt_len = pending.input_len
                device_ids = self.table_manager.token_pool[table_idx, :prompt_len]
                host_ids = pending.input_ids.to(torch.int32)
                if device_ids.device.type == "cuda" and not host_ids.is_pinned():
                    host_ids = host_ids.pin_memory()
                device_ids.copy_(host_ids, non_blocking=True)

                req = Req(
                    input_ids=pending.input_ids,
                    table_idx=table_idx,
                    cached_len=pending.cache_lease.cached_len,
                    output_len=pending.output_len,
                    uid=pending.uid,
                    sampling_params=pending.sampling_params,
                    agent_prompt=pending.agent_prompt,
                    cache_lease=pending.cache_lease,
                    prompt_len=prompt_len,
                    allocated_len=pending.cache_lease.cached_len,
                )
                reqs.append(req)
        except BaseException:
            # The selected requests have already left pending_list but are not yet
            # visible in Scheduler.active_reqs, so this layer owns rollback.
            for pending in selected:
                self.cache_manager.release_prefix(pending.cache_lease)
                pending.cache_lease = type(pending.cache_lease).empty()
            for table_idx in allocated_table_indices:
                self.table_manager.free(table_idx)
            raise

        return Batch(reqs=reqs, phase="prefill")
