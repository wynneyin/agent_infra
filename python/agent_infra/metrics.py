"""In-process counters for Agent prefix cache behavior."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CacheMetrics:
    query_tokens: int = 0
    hit_tokens: int = 0
    miss_tokens: int = 0
    insert_tokens: int = 0
    evict_tokens: int = 0
    cross_agent_hit_tokens: int = 0
    lookup_seconds: float = 0.0
    policy_seconds: float = 0.0

    def record_query(
        self,
        *,
        query_tokens: int,
        hit_tokens: int,
        cross_agent_hit_tokens: int = 0,
    ) -> None:
        if not 0 <= hit_tokens <= query_tokens:
            raise ValueError("hit_tokens must be within query_tokens")
        if not 0 <= cross_agent_hit_tokens <= hit_tokens:
            raise ValueError("cross_agent_hit_tokens must be within hit_tokens")
        self.query_tokens += query_tokens
        self.hit_tokens += hit_tokens
        self.miss_tokens += query_tokens - hit_tokens
        self.cross_agent_hit_tokens += cross_agent_hit_tokens

    def record_insert(self, token_count: int) -> None:
        self.insert_tokens += token_count

    def record_evict(self, token_count: int) -> None:
        self.evict_tokens += token_count

    def add_lookup_seconds(self, seconds: float) -> None:
        self.lookup_seconds += seconds

    def add_policy_seconds(self, seconds: float) -> None:
        self.policy_seconds += seconds

    def snapshot(self) -> dict[str, int | float]:
        return {
            "prefix_cache_cross_agent_hit_tokens": self.cross_agent_hit_tokens,
            "prefix_cache_evict_tokens": self.evict_tokens,
            "prefix_cache_hit_tokens": self.hit_tokens,
            "prefix_cache_insert_tokens": self.insert_tokens,
            "prefix_cache_lookup_seconds": self.lookup_seconds,
            "prefix_cache_miss_tokens": self.miss_tokens,
            "prefix_cache_policy_seconds": self.policy_seconds,
            "prefix_cache_query_tokens": self.query_tokens,
        }
