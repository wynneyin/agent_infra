"""Deterministic LRU and Agent-aware prefix eviction policies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from .cache import SharedKVBlock
from .contracts import ContextType
from .session import SessionActivityTracker


_SEMANTIC_PRIORS = {
    ContextType.SYSTEM: 1.00,
    ContextType.TOOL_DEFINITION: 0.95,
    ContextType.REPOSITORY_CONTEXT: 0.75,
    ContextType.ASSISTANT: 0.65,
    ContextType.REASONING: 0.45,
    ContextType.USER: 0.40,
    ContextType.TOOL_RESULT: 0.35,
    ContextType.UNKNOWN: 0.20,
}


class LRUEvictionPolicy:
    def rank(self, blocks: Sequence[SharedKVBlock], now: float) -> list[bytes]:
        del now
        candidates = (block for block in blocks if block.ref_count == 0)
        return [
            block.block_hash
            for block in sorted(
                candidates,
                key=lambda block: (block.last_access_at, block.physical_slot),
            )
        ]


@dataclass(frozen=True)
class AgentAwareEvictionConfig:
    recency_weight: float = 0.25
    semantic_weight: float = 0.25
    frequency_weight: float = 0.15
    session_weight: float = 0.15
    recompute_weight: float = 0.10
    cross_agent_weight: float = 0.10
    recency_tau_seconds: float = 300.0

    def __post_init__(self) -> None:
        weights = (
            self.recency_weight,
            self.semantic_weight,
            self.frequency_weight,
            self.session_weight,
            self.recompute_weight,
            self.cross_agent_weight,
        )
        if any(weight < 0.0 for weight in weights):
            raise ValueError("agent-aware eviction weights must be non-negative")
        if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("agent-aware eviction weights must sum to 1.0")
        if self.recency_tau_seconds <= 0:
            raise ValueError("recency_tau_seconds must be positive")


class AgentAwareEvictionPolicy:
    def __init__(
        self,
        config: AgentAwareEvictionConfig | None = None,
        session_tracker: SessionActivityTracker | None = None,
    ) -> None:
        self.config = config or AgentAwareEvictionConfig()
        self.session_tracker = session_tracker or SessionActivityTracker()

    def rank(self, blocks: Sequence[SharedKVBlock], now: float) -> list[bytes]:
        candidates = tuple(block for block in blocks if block.ref_count == 0)
        breakdown = self.score_breakdown(candidates, now)
        return [
            block.block_hash
            for block in sorted(
                candidates,
                key=lambda block: (
                    breakdown[block.block_hash]["keep_score"],
                    block.last_access_at,
                    block.physical_slot,
                ),
            )
        ]

    def score_breakdown(
        self, blocks: Sequence[SharedKVBlock], now: float
    ) -> dict[bytes, dict[str, float]]:
        if not blocks:
            return {}
        max_log_access = max(math.log1p(block.access_count) for block in blocks)
        max_recompute = max(block.recompute_cost for block in blocks)
        max_log_agents = max(math.log1p(len(block.accessing_agents)) for block in blocks)
        result: dict[bytes, dict[str, float]] = {}
        for block in blocks:
            recency = math.exp(
                -max(0.0, now - block.last_access_at)
                / self.config.recency_tau_seconds
            )
            semantic = _semantic_score(block)
            frequency = _safe_ratio(math.log1p(block.access_count), max_log_access)
            session = max(
                (
                    self.session_tracker.hotness(agent_id, session_id, now)
                    for agent_id, session_id in block.accessing_sessions
                ),
                default=0.0,
            )
            recompute = _safe_ratio(block.recompute_cost, max_recompute)
            cross_agent = _safe_ratio(
                math.log1p(len(block.accessing_agents)), max_log_agents
            )
            keep_score = (
                self.config.recency_weight * recency
                + self.config.semantic_weight * semantic
                + self.config.frequency_weight * frequency
                + self.config.session_weight * session
                + self.config.recompute_weight * recompute
                + self.config.cross_agent_weight * cross_agent
            )
            result[block.block_hash] = {
                "recency_score": recency,
                "semantic_score": semantic,
                "frequency_score": frequency,
                "session_hotness": session,
                "recompute_cost_score": recompute,
                "cross_agent_score": cross_agent,
                "keep_score": keep_score,
            }
        return result


def _semantic_score(block: SharedKVBlock) -> float:
    total = sum(block.context_access_counts.values())
    if total == 0:
        return 0.0
    weighted = sum(
        count * _SEMANTIC_PRIORS[context_type]
        for context_type, count in block.context_access_counts.items()
    )
    return weighted / total


def _safe_ratio(value: float, denominator: float) -> float:
    if denominator <= 0.0:
        return 0.0
    return min(1.0, max(0.0, value / denominator))
