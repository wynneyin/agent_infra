from __future__ import annotations

import heapq
import hashlib
import json
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, List, Tuple

import torch

from agent_infra import (
    AgentPrompt,
    CacheLease,
    CacheMetrics,
    CacheNamespace,
    SessionActivityTracker,
    SharedPrefixIndex,
    extend_prompt_for_cache,
)

from ..core import Req

if TYPE_CHECKING:
    from agent_infra.cache import EvictionPolicy


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


class _LogicalClock:
    """Deterministic clock for replicated TP prefix-cache policy decisions."""

    def __init__(self) -> None:
        self._tick = 0

    def __call__(self) -> float:
        self._tick += 1
        return float(self._tick)


class PageAllocator:
    """Single owner for free physical KV pages, represented by token offsets."""

    def __init__(self, num_pages: int, page_size: int) -> None:
        if num_pages <= 0 or page_size <= 0:
            raise ValueError("num_pages and page_size must be positive")
        self.num_pages = num_pages
        self.page_size = page_size
        self._free_pages = list(range(num_pages))
        heapq.heapify(self._free_pages)
        self._free_set = set(range(num_pages))

    @property
    def available_pages(self) -> int:
        return len(self._free_pages)

    @property
    def available_size(self) -> int:
        return self.available_pages * self.page_size

    def allocate(self, page_count: int) -> tuple[int, ...]:
        if type(page_count) is not int or page_count < 0:
            raise ValueError("page_count must be a non-negative integer")
        if page_count > self.available_pages:
            raise RuntimeError(
                f"KV cache exhausted: need {page_count} pages, "
                f"have {self.available_pages}"
            )
        pages = tuple(heapq.heappop(self._free_pages) for _ in range(page_count))
        self._free_set.difference_update(pages)
        return tuple(page * self.page_size for page in pages)

    def free(self, physical_slots: Sequence[int]) -> None:
        pages: list[int] = []
        seen: set[int] = set()
        max_slot = self.num_pages * self.page_size
        for slot in physical_slots:
            if type(slot) is not int:
                raise ValueError(f"physical slot must be an integer: {slot!r}")
            if slot < 0 or slot >= max_slot:
                raise ValueError(f"physical slot {slot} is outside allocator range")
            if slot % self.page_size != 0:
                raise ValueError(
                    f"physical slot {slot} is not aligned to page_size={self.page_size}"
                )
            page = slot // self.page_size
            if page in seen:
                raise ValueError(f"physical slot {slot} appears more than once")
            if page in self._free_set:
                raise ValueError(f"physical slot {slot} is already free")
            seen.add(page)
            pages.append(page)

        for page in pages:
            heapq.heappush(self._free_pages, page)
            self._free_set.add(page)

    def is_free(self, physical_slot: int) -> bool:
        if physical_slot % self.page_size != 0:
            return False
        return physical_slot // self.page_size in self._free_set

    def check_integrity(self) -> None:
        if len(self._free_pages) != len(self._free_set):
            raise RuntimeError("page allocator free heap contains duplicates")
        if set(self._free_pages) != self._free_set:
            raise RuntimeError("page allocator heap/set mismatch")
        if any(not 0 <= page < self.num_pages for page in self._free_pages):
            raise RuntimeError("page allocator contains an out-of-range page")


class CacheManager:
    """Coordinate request allocation with an optional persistent prefix index."""

    def __init__(
        self,
        num_pages: int,
        page_size: int,
        page_table: torch.Tensor,
        *,
        enable_prefix_cache: bool = False,
        cache_namespace: CacheNamespace | None = None,
        eviction_policy: "EvictionPolicy | None" = None,
        session_tracker: SessionActivityTracker | None = None,
        metrics: CacheMetrics | None = None,
        deterministic_clock: bool = False,
    ) -> None:
        if enable_prefix_cache and page_size != 1:
            raise ValueError("prefix cache MVP requires page_size == 1")
        if enable_prefix_cache and cache_namespace is None:
            raise ValueError("cache_namespace is required when prefix cache is enabled")
        self.device = page_table.device
        self.num_pages = num_pages
        self.page_table = page_table
        self.page_size = page_size
        self._clock = _LogicalClock() if deterministic_clock else None
        self.allocator = PageAllocator(num_pages=num_pages, page_size=page_size)
        self.prefix_index = (
            SharedPrefixIndex(
                cache_namespace,
                clock=self._clock if self._clock is not None else time.monotonic,
                eviction_policy=eviction_policy,
                session_tracker=session_tracker,
                metrics=metrics,
            )
            if enable_prefix_cache and cache_namespace is not None
            else None
        )

    @property
    def available_size(self) -> int:
        evictable = self.prefix_index.evictable_size if self.prefix_index else 0
        return self.allocator.available_size + evictable

    def match_prefix(self, prompt: AgentPrompt | None) -> CacheLease:
        if self.prefix_index is None or prompt is None:
            return CacheLease.empty()
        return self.prefix_index.acquire(prompt)

    def release_prefix(self, lease: CacheLease) -> None:
        if self.prefix_index is None:
            if lease != CacheLease.empty():
                raise ValueError("cache lease provided while prefix cache is disabled")
            return
        self.prefix_index.release(lease)

    def attach_prefix(self, table_idx: int, lease: CacheLease) -> None:
        if lease.cached_len == 0:
            return
        if self.prefix_index is None:
            raise RuntimeError("cannot attach a prefix while cache is disabled")
        slots = torch.tensor(
            lease.physical_slots,
            dtype=torch.int32,
            device=self.page_table.device,
        )
        self.page_table[table_idx, : lease.cached_len] = slots

    def allocate_paged(self, reqs: List[Req]) -> None:
        needed_pages = 0
        allocation_info: List[Tuple[int, int, int]] = []
        for req in reqs:
            first_page = _div_ceil(req.cached_len, self.page_size)
            last_page = _div_ceil(req.device_len, self.page_size)
            if last_page > first_page:
                needed_pages += last_page - first_page
                allocation_info.append((req.table_idx, first_page, last_page))

        if needed_pages == 0:
            return
        self._ensure_free_pages(needed_pages)
        allocated_pages = self.allocator.allocate(needed_pages)
        allocated = self._page_to_token(allocated_pages)
        try:
            _write_page_table(
                self.page_table, allocated, allocation_info, self.page_size
            )
        except Exception:
            self.allocator.free(allocated_pages)
            raise
        for req, (_, _, last_page) in zip(
            (req for req in reqs if _div_ceil(req.device_len, self.page_size) > _div_ceil(req.cached_len, self.page_size)),
            allocation_info,
        ):
            req.allocated_len = max(
                getattr(req, "allocated_len", req.cached_len),
                last_page * self.page_size,
            )

    def free_req(self, req: Req) -> None:
        self.finish_request(req)

    def finish_request(self, req: Req) -> None:
        if self.prefix_index is None or req.agent_prompt is None:
            self.abort_request(req)
            return

        lease = req.cache_lease
        computed_len = min(req.cached_len, req.allocated_len, len(req.input_ids))
        runtime_tokens = tuple(
            int(token_id) for token_id in req.input_ids[:computed_len].tolist()
        )
        runtime_prompt = extend_prompt_for_cache(req.agent_prompt, runtime_tokens)
        cacheable_len = min(
            computed_len,
            self.prefix_index.cacheable_length(runtime_prompt),
        )
        computed_slots = tuple(
            int(item)
            for item in self.page_table[req.table_idx, :computed_len].cpu().tolist()
        )
        result = self.prefix_index.insert(
            runtime_prompt,
            computed_slots,
            cacheable_len=cacheable_len,
        )
        if result.duplicate_slots:
            self.allocator.free(result.duplicate_slots)

        uncacheable_start = max(cacheable_len, lease.cached_len)
        if req.allocated_len > uncacheable_start:
            tail_slots = tuple(
                int(item)
                for item in self.page_table[
                    req.table_idx,
                    uncacheable_start : req.allocated_len : self.page_size,
                ]
                .cpu()
                .tolist()
            )
            if tail_slots:
                self.allocator.free(tail_slots)
        self.release_prefix(lease)
        req.cache_lease = CacheLease.empty()
        req.allocated_len = cacheable_len

    def abort_request(self, req: Req) -> None:
        lease = getattr(req, "cache_lease", CacheLease.empty())
        if lease is None:
            lease = CacheLease.empty()
        allocated_len = getattr(req, "allocated_len", req.cached_len)
        owned_start = lease.cached_len
        if allocated_len > owned_start:
            indices = self.page_table[
                req.table_idx, owned_start:allocated_len:self.page_size
            ]
            self.allocator.free(tuple(int(item) for item in indices.cpu().tolist()))
        if lease != CacheLease.empty():
            self.release_prefix(lease)
            req.cache_lease = CacheLease.empty()
        req.allocated_len = owned_start

    def reset_prefix_cache(self) -> None:
        if self.prefix_index is None:
            return
        slots = self.prefix_index.reset()
        self.allocator.free(slots)

    def metrics_snapshot(self) -> dict[str, int | float]:
        if self.prefix_index is None:
            return CacheMetrics().snapshot()
        return self.prefix_index.metrics.snapshot()

    def state_snapshot(self) -> dict[str, int | float]:
        resident_pages = self.prefix_index.block_count if self.prefix_index else 0
        protected_pages = self.prefix_index.protected_size if self.prefix_index else 0
        capacity_tokens = self.num_pages * self.page_size
        allocated_tokens = capacity_tokens - self.allocator.available_size
        return {
            "prefix_cache_allocated_tokens": allocated_tokens,
            "prefix_cache_capacity_tokens": capacity_tokens,
            "prefix_cache_cpu_metadata_bytes": (
                self.prefix_index.metadata_bytes if self.prefix_index else 0
            ),
            "prefix_cache_free_tokens": self.allocator.available_size,
            "prefix_cache_gpu_utilization": (
                allocated_tokens / capacity_tokens if capacity_tokens else 0.0
            ),
            "prefix_cache_protected_tokens": protected_pages * self.page_size,
            "prefix_cache_resident_tokens": resident_pages * self.page_size,
        }

    def set_prefix_cache_policy(self, eviction_policy, session_tracker) -> None:
        if self.prefix_index is None:
            raise RuntimeError("Agent prefix cache is disabled")
        self.prefix_index.set_eviction_policy(eviction_policy, session_tracker)

    def eviction_events_snapshot(self) -> tuple[dict[str, object], ...]:
        if self.prefix_index is None:
            return ()
        return self.prefix_index.eviction_events_snapshot()

    def eviction_event_count(self) -> int:
        if self.prefix_index is None:
            return 0
        return self.prefix_index.eviction_event_count

    def check_integrity(self) -> None:
        self.allocator.check_integrity()
        if self.prefix_index is None:
            return
        self.prefix_index.check_integrity()
        overlapping = [
            slot
            for slot in self.prefix_index.resident_slots
            if self.allocator.is_free(slot)
        ]
        if overlapping:
            raise RuntimeError(
                f"prefix index slots also appear in allocator free list: {overlapping}"
            )

    def control_plane_fingerprint(self) -> int:
        """Digest state that must remain replicated across tensor-parallel ranks."""

        prefix_fingerprint = (
            self.prefix_index.state_fingerprint() if self.prefix_index else 0
        )
        payload = json.dumps(
            {
                "available_pages": self.allocator.available_pages,
                "num_pages": self.num_pages,
                "page_size": self.page_size,
                "prefix": prefix_fingerprint,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=True)

    def _ensure_free_pages(self, needed_pages: int) -> None:
        if needed_pages <= self.allocator.available_pages:
            return
        shortage = needed_pages - self.allocator.available_pages
        reclaimable_pages = (
            self.prefix_index.evictable_size if self.prefix_index else 0
        )
        if shortage > reclaimable_pages:
            raise RuntimeError(
                f"KV cache exhausted: need {needed_pages} pages, "
                f"have {self.allocator.available_pages} free and "
                f"{reclaimable_pages} evictable"
            )
        assert self.prefix_index is not None
        evicted_slots = self.prefix_index.evict(shortage)
        if len(evicted_slots) != shortage:
            raise RuntimeError("prefix index evicted fewer pages than advertised")
        self.allocator.free(evicted_slots)

    def _page_to_token(self, pages: Sequence[int]) -> torch.Tensor:
        pages_tensor = torch.tensor(
            pages, dtype=torch.int32, device=self.device
        )
        if self.page_size == 1:
            return pages_tensor
        offsets = torch.arange(
            self.page_size, device=self.device, dtype=torch.int32
        )
        return (pages_tensor.unsqueeze(1) + offsets).flatten()


def _write_page_table(
    page_table: torch.Tensor,
    allocated: torch.Tensor,
    allocation_info: List[Tuple[int, int, int]],
    page_size: int,
) -> None:
    needed_tokens = len(allocated)
    pin_memory = page_table.device.type == "cuda"
    table_idx_host = torch.empty(
        needed_tokens, dtype=torch.int64, pin_memory=pin_memory
    )
    positions_host = torch.empty(
        needed_tokens, dtype=torch.int64, pin_memory=pin_memory
    )
    offset = 0
    for table_idx, first_page, last_page in allocation_info:
        first_pos, last_pos = first_page * page_size, last_page * page_size
        length = last_pos - first_pos
        table_idx_host[offset : offset + length].fill_(table_idx)
        torch.arange(
            first_pos,
            last_pos,
            out=positions_host[offset : offset + length],
        )
        offset += length
    assert offset == needed_tokens
    table_idxs = table_idx_host.to(page_table.device, non_blocking=True)
    positions = positions_host.to(page_table.device, non_blocking=True)
    page_table[table_idxs, positions] = allocated
