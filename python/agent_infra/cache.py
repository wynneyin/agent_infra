"""Content-addressed, engine-neutral shared prefix index."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import struct
import sys
import time
from typing import Protocol

from .contracts import AgentPrompt, ContextSpan, ContextType, SharingScope
from .metrics import CacheMetrics
from .prompt import normalize_agent_prompt
from .session import SessionActivityTracker


@dataclass(frozen=True)
class CacheNamespace:
    """Execution properties that must match before KV can be reused."""

    model_fingerprint: str
    adapter_id: str | None
    kv_dtype: str
    rope_fingerprint: str
    layout_version: int = 1


@dataclass(frozen=True)
class BlockKey:
    parent_hash: bytes | None
    token_id: int
    namespace: CacheNamespace
    sharing_barrier: str | None


@dataclass(frozen=True)
class CacheLease:
    block_hashes: tuple[bytes, ...]
    physical_slots: tuple[int, ...]
    cached_len: int
    lease_id: int | None = None

    @classmethod
    def empty(cls) -> "CacheLease":
        return cls(block_hashes=(), physical_slots=(), cached_len=0, lease_id=None)


@dataclass(frozen=True)
class InsertResult:
    inserted_tokens: int
    duplicate_slots: tuple[int, ...]


@dataclass
class SharedKVBlock:
    key: BlockKey
    block_hash: bytes
    physical_slot: int
    ref_count: int
    created_at: float
    last_access_at: float
    access_count: int
    recompute_cost: float = 1.0
    accessing_agents: set[str] = field(default_factory=set)
    accessing_sessions: set[tuple[str, str]] = field(default_factory=set)
    context_access_counts: dict[ContextType, int] = field(default_factory=dict)
    children: set[bytes] = field(default_factory=set)


@dataclass(frozen=True)
class _BlockDescriptor:
    key: BlockKey
    block_hash: bytes
    context_type: ContextType


class EvictionPolicy(Protocol):
    def rank(self, blocks: Sequence[SharedKVBlock], now: float) -> list[bytes]: ...


def build_block_hashes(
    prompt: AgentPrompt, namespace: CacheNamespace
) -> tuple[bytes, ...]:
    """Build the deterministic cache hash chain for a validated prompt."""

    return tuple(
        descriptor.block_hash for descriptor in _build_descriptors(prompt, namespace)
    )


def extend_prompt_for_cache(
    prompt: AgentPrompt, token_ids: Sequence[int]
) -> AgentPrompt:
    """Append forwarded model output as a deterministic SESSION/ASSISTANT span."""

    normalized = normalize_agent_prompt(prompt)
    runtime_tokens = tuple(token_ids)
    prompt_len = len(normalized.token_ids)
    if len(runtime_tokens) < prompt_len:
        raise ValueError("runtime token sequence is shorter than the AgentPrompt")
    if runtime_tokens[:prompt_len] != normalized.token_ids:
        raise ValueError("runtime token sequence does not start with AgentPrompt tokens")
    if len(runtime_tokens) == prompt_len:
        return normalized
    if normalized.spans[-1].sharing_scope is SharingScope.PRIVATE:
        return normalized

    last_span = normalized.spans[-1]
    if last_span.sharing_scope is SharingScope.SESSION:
        session_domain = last_span.sharing_domain
    else:
        session_domain = f"session:{normalized.metadata.session_id}"
    output_span = ContextSpan(
        start_token=prompt_len,
        end_token=len(runtime_tokens),
        context_type=ContextType.ASSISTANT,
        sharing_scope=SharingScope.SESSION,
        sharing_domain=session_domain,
    )
    return normalize_agent_prompt(
        AgentPrompt(
            token_ids=runtime_tokens,
            spans=normalized.spans + (output_span,),
            metadata=normalized.metadata,
        )
    )


class SharedPrefixIndex:
    """Maps exact token-prefix hashes to canonical physical KV slots."""

    def __init__(
        self,
        namespace: CacheNamespace,
        *,
        clock: Callable[[], float] = time.monotonic,
        timer: Callable[[], float] = time.perf_counter,
        eviction_policy: EvictionPolicy | None = None,
        session_tracker: SessionActivityTracker | None = None,
        metrics: CacheMetrics | None = None,
    ) -> None:
        if eviction_policy is None:
            from .eviction import LRUEvictionPolicy

            eviction_policy = LRUEvictionPolicy()
        self.namespace = namespace
        self._clock = clock
        self._timer = timer
        self.eviction_policy = eviction_policy
        self.session_tracker = session_tracker or SessionActivityTracker()
        self.metrics = metrics or CacheMetrics()
        self._blocks: dict[bytes, SharedKVBlock] = {}
        self._slot_owners: dict[int, bytes] = {}
        self._active_leases: dict[int, CacheLease] = {}
        self._next_lease_id = 1
        self._eviction_events: deque[dict[str, object]] = deque(maxlen=512)
        self._eviction_event_count = 0

    @property
    def block_count(self) -> int:
        return len(self._blocks)

    @property
    def evictable_size(self) -> int:
        return len(self._blocks) - len(self._protected_tree())

    @property
    def protected_size(self) -> int:
        return len(self._protected_tree())

    @property
    def resident_slots(self) -> tuple[int, ...]:
        return tuple(sorted(self._slot_owners))

    @property
    def metadata_bytes(self) -> int:
        """Approximate owned CPU metadata bytes without exposing prompt content."""

        total = sum(
            sys.getsizeof(value)
            for value in (
                self._blocks,
                self._slot_owners,
                self._active_leases,
                self._eviction_events,
            )
        )
        seen_bytes: set[int] = set()
        seen_strings: set[int] = set()

        def add_bytes(value: bytes | None) -> int:
            if value is None or id(value) in seen_bytes:
                return 0
            seen_bytes.add(id(value))
            return sys.getsizeof(value)

        def add_string(value: str | None) -> int:
            if value is None or id(value) in seen_strings:
                return 0
            seen_strings.add(id(value))
            return sys.getsizeof(value)

        for block_hash, block in self._blocks.items():
            total += add_bytes(block_hash)
            total += sys.getsizeof(block) + sys.getsizeof(block.key)
            total += add_bytes(block.key.parent_hash)
            total += add_string(block.key.sharing_barrier)
            total += sys.getsizeof(block.children)
            total += sum(add_bytes(child) for child in block.children)
            total += sys.getsizeof(block.accessing_agents)
            total += sum(add_string(agent) for agent in block.accessing_agents)
            total += sys.getsizeof(block.accessing_sessions)
            for agent_id, session_id in block.accessing_sessions:
                total += sys.getsizeof((agent_id, session_id))
                total += add_string(agent_id) + add_string(session_id)
            total += sys.getsizeof(block.context_access_counts)
        for lease in self._active_leases.values():
            total += sys.getsizeof(lease)
            total += sys.getsizeof(lease.block_hashes)
            total += sum(add_bytes(block_hash) for block_hash in lease.block_hashes)
            total += sys.getsizeof(lease.physical_slots)
        for event in self._eviction_events:
            total += sys.getsizeof(event)
            total += sum(sys.getsizeof(value) for value in event.values())
        return total

    def set_eviction_policy(
        self,
        eviction_policy: EvictionPolicy,
        session_tracker: SessionActivityTracker,
    ) -> None:
        if self._active_leases:
            raise RuntimeError("cannot change eviction policy with active cache leases")
        self.eviction_policy = eviction_policy
        self.session_tracker = session_tracker

    def eviction_events_snapshot(self) -> tuple[dict[str, object], ...]:
        return tuple(deepcopy(event) for event in self._eviction_events)

    @property
    def eviction_event_count(self) -> int:
        return self._eviction_event_count

    def cacheable_length(self, prompt: AgentPrompt) -> int:
        normalized = normalize_agent_prompt(prompt)
        for span in normalized.spans:
            if span.sharing_scope is SharingScope.PRIVATE:
                return span.start_token
        return len(normalized.token_ids)

    def acquire(self, prompt: AgentPrompt) -> CacheLease:
        lookup_started = self._timer()
        normalized = normalize_agent_prompt(prompt)
        reusable_limit = min(
            self.cacheable_length(normalized), max(0, len(normalized.token_ids) - 1)
        )
        descriptors = _build_descriptors(
            normalized, self.namespace, limit=reusable_limit
        )
        matched: list[tuple[_BlockDescriptor, SharedKVBlock]] = []
        for descriptor in descriptors:
            block = self._blocks.get(descriptor.block_hash)
            if block is None:
                break
            self._verify_collision(block, descriptor.key)
            matched.append((descriptor, block))

        if not matched:
            self.metrics.record_query(
                query_tokens=len(normalized.token_ids),
                hit_tokens=0,
            )
            self.metrics.add_lookup_seconds(self._timer() - lookup_started)
            return CacheLease.empty()

        now = self._clock()
        cross_agent_hits = sum(
            bool(block.accessing_agents)
            and normalized.metadata.agent_id not in block.accessing_agents
            for _, block in matched
        )
        for descriptor, block in matched:
            block.ref_count += 1
            self._record_access(block, normalized, descriptor.context_type, now)

        lease_id = self._next_lease_id
        self._next_lease_id += 1
        lease = CacheLease(
            block_hashes=tuple(block.block_hash for _, block in matched),
            physical_slots=tuple(block.physical_slot for _, block in matched),
            cached_len=len(matched),
            lease_id=lease_id,
        )
        self._active_leases[lease_id] = lease
        self.metrics.record_query(
            query_tokens=len(normalized.token_ids),
            hit_tokens=len(matched),
            cross_agent_hit_tokens=cross_agent_hits,
        )
        self.metrics.add_lookup_seconds(self._timer() - lookup_started)
        return lease

    def release(self, lease: CacheLease) -> None:
        if lease.lease_id is None:
            if lease != CacheLease.empty():
                raise ValueError("invalid empty cache lease")
            return
        active = self._active_leases.get(lease.lease_id)
        if active != lease:
            raise ValueError("unknown or already released cache lease")
        for block_hash in lease.block_hashes:
            block = self._blocks.get(block_hash)
            if block is None or block.ref_count <= 0:
                raise RuntimeError("cache lease references an invalid block")
            block.ref_count -= 1
        del self._active_leases[lease.lease_id]

    def insert(
        self,
        prompt: AgentPrompt,
        slots: Sequence[int],
        cacheable_len: int,
    ) -> InsertResult:
        normalized = normalize_agent_prompt(prompt)
        if type(cacheable_len) is not int or cacheable_len < 0:
            raise ValueError("cacheable_len must be a non-negative integer")
        limit = min(cacheable_len, self.cacheable_length(normalized))
        if limit > len(normalized.token_ids) or limit > len(slots):
            raise ValueError("cacheable_len exceeds prompt tokens or physical slots")
        descriptors = _build_descriptors(normalized, self.namespace, limit=limit)
        incoming_slots = tuple(slots[: len(descriptors)])
        self._preflight_insert(descriptors, incoming_slots)

        now = self._clock()
        inserted_tokens = 0
        duplicate_slots: list[int] = []
        for descriptor, slot in zip(descriptors, incoming_slots):
            block = self._blocks.get(descriptor.block_hash)
            if block is not None:
                self._verify_collision(block, descriptor.key)
                if block.physical_slot != slot:
                    duplicate_slots.append(slot)
                self._record_access(block, normalized, descriptor.context_type, now)
                continue

            block = SharedKVBlock(
                key=descriptor.key,
                block_hash=descriptor.block_hash,
                physical_slot=slot,
                ref_count=0,
                created_at=now,
                last_access_at=now,
                access_count=0,
            )
            self._record_access(block, normalized, descriptor.context_type, now)
            self._blocks[descriptor.block_hash] = block
            self._slot_owners[slot] = descriptor.block_hash
            if descriptor.key.parent_hash is not None:
                self._blocks[descriptor.key.parent_hash].children.add(
                    descriptor.block_hash
                )
            inserted_tokens += 1

        # Descriptors form one root-to-leaf path.  Refreshing it once in reverse
        # keeps the descendant-depth proxy exact in O(prompt length); walking all
        # ancestors after every inserted token would make cold insertion O(n²).
        if inserted_tokens:
            for descriptor in reversed(descriptors):
                block = self._blocks[descriptor.block_hash]
                block.recompute_cost = 1.0 + max(
                    (self._blocks[child].recompute_cost for child in block.children),
                    default=0.0,
                )

        result = InsertResult(
            inserted_tokens=inserted_tokens,
            duplicate_slots=tuple(duplicate_slots),
        )
        self.metrics.record_insert(inserted_tokens)
        return result

    def evict(self, size: int) -> tuple[int, ...]:
        if size < 0:
            raise ValueError("eviction size must be non-negative")
        evicted: list[int] = []
        while len(evicted) < size:
            leaves = [
                block
                for block in self._blocks.values()
                if block.ref_count == 0 and not block.children
            ]
            if not leaves:
                break
            policy_started = self._timer()
            now = self._clock()
            ranked = self.eviction_policy.rank(leaves, now)
            if not ranked:
                self.metrics.add_policy_seconds(self._timer() - policy_started)
                break
            victim = self._blocks[ranked[0]]
            score_breakdown = getattr(self.eviction_policy, "score_breakdown", None)
            scores = (
                score_breakdown(leaves, now).get(victim.block_hash, {})
                if callable(score_breakdown)
                else {}
            )
            self.metrics.add_policy_seconds(self._timer() - policy_started)
            self._eviction_events.append(
                {
                    "access_count": victim.access_count,
                    "accessing_agent_count": len(victim.accessing_agents),
                    "context_access_counts": {
                        context_type.value: count
                        for context_type, count in sorted(
                            victim.context_access_counts.items(),
                            key=lambda item: item[0].value,
                        )
                    },
                    "eviction_reason": (
                        "lowest_agent_aware_keep_score"
                        if scores
                        else "least_recently_used_leaf"
                    ),
                    "last_access_age_seconds": max(0.0, now - victim.last_access_at),
                    "physical_slot": victim.physical_slot,
                    "policy": type(self.eviction_policy).__name__,
                    "recompute_cost": victim.recompute_cost,
                    "scores": scores,
                }
            )
            self._eviction_event_count += 1
            evicted.append(self._remove_leaf(victim.block_hash))
        self.metrics.record_evict(len(evicted))
        return tuple(evicted)

    def reset(self) -> tuple[int, ...]:
        if self._active_leases or any(
            block.ref_count > 0 for block in self._blocks.values()
        ):
            raise RuntimeError("cannot reset prefix index with active cache leases")
        slots = self.resident_slots
        self._blocks.clear()
        self._slot_owners.clear()
        self._eviction_events.clear()
        return slots

    def ref_count(self, block_hash: bytes) -> int:
        try:
            return self._blocks[block_hash].ref_count
        except KeyError as exc:
            raise KeyError("unknown cache block") from exc

    def get_block(self, block_hash: bytes) -> SharedKVBlock:
        try:
            return self._blocks[block_hash]
        except KeyError as exc:
            raise KeyError("unknown cache block") from exc

    def check_integrity(self) -> None:
        if len(self._slot_owners) != len(self._blocks):
            raise RuntimeError("cache block and physical slot counts differ")
        lease_refs: Counter[bytes] = Counter()
        for lease_id, lease in self._active_leases.items():
            if lease.lease_id != lease_id:
                raise RuntimeError("active lease id mismatch")
            lease_refs.update(lease.block_hashes)

        for block_hash, block in self._blocks.items():
            if block.block_hash != block_hash:
                raise RuntimeError("cache block hash mismatch")
            if self._slot_owners.get(block.physical_slot) != block_hash:
                raise RuntimeError("cache physical slot ownership mismatch")
            if block.ref_count != lease_refs[block_hash]:
                raise RuntimeError("cache block ref count mismatch")
            parent_hash = block.key.parent_hash
            if parent_hash is not None:
                parent = self._blocks.get(parent_hash)
                if parent is None or block_hash not in parent.children:
                    raise RuntimeError("cache parent/child relationship mismatch")
            for child_hash in block.children:
                child = self._blocks.get(child_hash)
                if child is None or child.key.parent_hash != block_hash:
                    raise RuntimeError("cache child/parent relationship mismatch")

    def state_fingerprint(self) -> int:
        """Return a stable digest of scheduling-relevant replicated state.

        Timing metrics and physical slot numbers are deliberately excluded.  TP
        ranks own different KV shards, so slot identity is local; the hash-chain,
        access history, leases, and eviction policy must nevertheless agree.
        """

        blocks = []
        for block_hash, block in sorted(self._blocks.items()):
            blocks.append(
                {
                    "hash": block_hash.hex(),
                    "parent": (
                        block.key.parent_hash.hex()
                        if block.key.parent_hash is not None
                        else None
                    ),
                    "ref_count": block.ref_count,
                    "access_count": block.access_count,
                    "agents": sorted(block.accessing_agents),
                    "sessions": sorted(block.accessing_sessions),
                    "context": sorted(
                        (context.value, count)
                        for context, count in block.context_access_counts.items()
                    ),
                    "children": sorted(child.hex() for child in block.children),
                    "recompute_cost": block.recompute_cost,
                }
            )
        leases = [
            {
                "cached_len": lease.cached_len,
                "hashes": [value.hex() for value in lease.block_hashes],
            }
            for _, lease in sorted(self._active_leases.items())
        ]
        payload = json.dumps(
            {
                "blocks": blocks,
                "leases": leases,
                "next_lease_id": self._next_lease_id,
                "policy": type(self.eviction_policy).__name__,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=True)

    def _preflight_insert(
        self,
        descriptors: Sequence[_BlockDescriptor],
        slots: Sequence[int],
    ) -> None:
        incoming_owners: dict[int, bytes] = {}
        for descriptor, slot in zip(descriptors, slots):
            if type(slot) is not int or slot < 0:
                raise ValueError(f"invalid physical slot: {slot!r}")
            previous_incoming = incoming_owners.get(slot)
            if previous_incoming is not None and previous_incoming != descriptor.block_hash:
                raise ValueError(f"physical slot {slot} appears more than once")
            incoming_owners[slot] = descriptor.block_hash

            existing = self._blocks.get(descriptor.block_hash)
            if existing is not None:
                self._verify_collision(existing, descriptor.key)
            current_owner = self._slot_owners.get(slot)
            if current_owner is not None and current_owner != descriptor.block_hash:
                raise ValueError(f"physical slot {slot} is already owned")

    def _record_access(
        self,
        block: SharedKVBlock,
        prompt: AgentPrompt,
        context_type: ContextType,
        now: float,
    ) -> None:
        block.last_access_at = now
        block.access_count += 1
        block.accessing_agents.add(prompt.metadata.agent_id)
        block.accessing_sessions.add(
            (prompt.metadata.agent_id, prompt.metadata.session_id)
        )
        self.session_tracker.touch(
            prompt.metadata.agent_id,
            prompt.metadata.session_id,
            now,
        )
        block.context_access_counts[context_type] = (
            block.context_access_counts.get(context_type, 0) + 1
        )

    def _verify_collision(self, block: SharedKVBlock, key: BlockKey) -> None:
        if block.key != key:
            raise RuntimeError("prefix cache hash collision detected")

    def _remove_leaf(self, block_hash: bytes) -> int:
        block = self._blocks[block_hash]
        if block.ref_count > 0 or block.children:
            raise RuntimeError("only unreferenced leaf blocks can be evicted")
        parent_hash = block.key.parent_hash
        if parent_hash is not None:
            parent = self._blocks[parent_hash]
            parent.children.remove(block_hash)
            # Policies only rank leaves.  A newly exposed leaf has no cached
            # descendants, so its exact candidate recompute cost is immediately 1.
            if not parent.children:
                parent.recompute_cost = 1.0
        del self._slot_owners[block.physical_slot]
        del self._blocks[block_hash]
        return block.physical_slot

    def _protected_tree(self) -> set[bytes]:
        protected = {
            block_hash
            for block_hash, block in self._blocks.items()
            if block.ref_count > 0
        }
        frontier = list(protected)
        while frontier:
            block_hash = frontier.pop()
            parent_hash = self._blocks[block_hash].key.parent_hash
            if parent_hash is not None and parent_hash not in protected:
                protected.add(parent_hash)
                frontier.append(parent_hash)
        return protected


def _build_descriptors(
    prompt: AgentPrompt,
    namespace: CacheNamespace,
    *,
    limit: int | None = None,
) -> tuple[_BlockDescriptor, ...]:
    normalized = normalize_agent_prompt(prompt)
    cacheable_len = len(normalized.token_ids)
    for span in normalized.spans:
        if span.sharing_scope is SharingScope.PRIVATE:
            cacheable_len = span.start_token
            break
    if limit is not None:
        if limit < 0:
            raise ValueError("descriptor limit must be non-negative")
        cacheable_len = min(cacheable_len, limit)

    namespace_bytes = json.dumps(
        {
            "adapter_id": namespace.adapter_id,
            "kv_dtype": namespace.kv_dtype,
            "layout_version": namespace.layout_version,
            "model_fingerprint": namespace.model_fingerprint,
            "rope_fingerprint": namespace.rope_fingerprint,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    descriptors: list[_BlockDescriptor] = []
    parent_hash: bytes | None = None
    span_index = 0
    previous_identity: tuple[SharingScope, str] | None = None
    for token_index, token_id in enumerate(normalized.token_ids[:cacheable_len]):
        while token_index >= normalized.spans[span_index].end_token:
            span_index += 1
        span = normalized.spans[span_index]
        identity = (span.sharing_scope, span.sharing_domain)
        barrier = None
        if identity != previous_identity:
            barrier = _sharing_barrier(span, normalized)
        key = BlockKey(
            parent_hash=parent_hash,
            token_id=token_id,
            namespace=namespace,
            sharing_barrier=barrier,
        )
        block_hash = _hash_block(key, namespace_bytes)
        descriptors.append(
            _BlockDescriptor(
                key=key,
                block_hash=block_hash,
                context_type=span.context_type,
            )
        )
        parent_hash = block_hash
        previous_identity = identity
    return tuple(descriptors)


def _sharing_barrier(span: ContextSpan, prompt: AgentPrompt) -> str:
    scope = span.sharing_scope
    parts = [scope.value]
    if scope is SharingScope.AGENT:
        parts.append(prompt.metadata.agent_id)
    elif scope is SharingScope.SESSION:
        parts.extend((prompt.metadata.agent_id, prompt.metadata.session_id))
    parts.append(span.sharing_domain)
    return "\x1f".join(parts)


def _hash_block(key: BlockKey, namespace_bytes: bytes) -> bytes:
    digest = hashlib.sha256()
    _update_hash_field(digest, b"agent-infra-prefix-v1")
    _update_hash_field(digest, namespace_bytes)
    _update_hash_field(digest, key.parent_hash or b"")
    _update_hash_field(digest, struct.pack(">Q", key.token_id))
    _update_hash_field(
        digest,
        b"" if key.sharing_barrier is None else key.sharing_barrier.encode("utf-8"),
    )
    return digest.digest()


def _update_hash_field(digest, value: bytes) -> None:
    digest.update(struct.pack(">I", len(value)))
    digest.update(value)
