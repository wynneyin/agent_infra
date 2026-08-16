"""Offline upper-bound analysis for exact Agent prefix reuse."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

from .contracts import AgentPrompt, ContextSpan, SharingScope
from .prompt import normalize_agent_prompt


@dataclass(frozen=True)
class TraceAnalysis:
    """Aggregate token metrics for an ordered Agent trace."""

    request_count: int
    query_tokens: int
    baseline_effective_prefill_tokens: int
    ideal_session_reuse_tokens: int
    ideal_cross_agent_reuse_tokens: int
    ideal_effective_prefill_tokens: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def longest_common_prefix(left: Sequence[int], right: Sequence[int]) -> int:
    """Return the number of token-exact matching items from position zero."""

    for index, (left_token, right_token) in enumerate(zip(left, right)):
        if left_token != right_token:
            return index
    return min(len(left), len(right))


def analyze_trace(prompts: Sequence[AgentPrompt]) -> TraceAnalysis:
    """Calculate theoretical exact-prefix reuse for an ordered trace.

    These metrics are an offline upper bound. They do not represent actual KV
    cache hits because no physical cache state or capacity limit is modeled.
    """

    normalized = tuple(normalize_agent_prompt(prompt) for prompt in prompts)
    query_tokens = sum(len(prompt.token_ids) for prompt in normalized)
    session_reuse = 0
    cross_agent_reuse = 0
    effective_prefill = 0

    previous_prompts: list[AgentPrompt] = []
    for prompt in normalized:
        best_session_hit = 0
        best_cross_agent_hit = 0
        for previous in previous_prompts:
            hit_length = _longest_authorized_prefix(previous, prompt)
            if _same_session(previous, prompt):
                best_session_hit = max(best_session_hit, hit_length)
            elif previous.metadata.agent_id != prompt.metadata.agent_id:
                best_cross_agent_hit = max(best_cross_agent_hit, hit_length)

        session_reuse += best_session_hit
        cross_agent_reuse += best_cross_agent_hit
        effective_prefill += len(prompt.token_ids) - max(
            best_session_hit, best_cross_agent_hit
        )
        previous_prompts.append(prompt)

    return TraceAnalysis(
        request_count=len(normalized),
        query_tokens=query_tokens,
        baseline_effective_prefill_tokens=query_tokens,
        ideal_session_reuse_tokens=session_reuse,
        ideal_cross_agent_reuse_tokens=cross_agent_reuse,
        ideal_effective_prefill_tokens=effective_prefill,
    )


def _longest_authorized_prefix(left: AgentPrompt, right: AgentPrompt) -> int:
    common_length = longest_common_prefix(left.token_ids, right.token_ids)
    left_span_index = 0
    right_span_index = 0
    for token_index in range(common_length):
        left_span_index = _span_index_at(left.spans, left_span_index, token_index)
        right_span_index = _span_index_at(right.spans, right_span_index, token_index)
        left_span = left.spans[left_span_index]
        right_span = right.spans[right_span_index]
        if not _can_share_token(left, left_span, right, right_span):
            return token_index
    return common_length


def _span_index_at(
    spans: tuple[ContextSpan, ...], current_index: int, token_index: int
) -> int:
    while token_index >= spans[current_index].end_token:
        current_index += 1
    return current_index


def _can_share_token(
    left: AgentPrompt,
    left_span: ContextSpan,
    right: AgentPrompt,
    right_span: ContextSpan,
) -> bool:
    if (
        left_span.sharing_scope != right_span.sharing_scope
        or left_span.sharing_domain != right_span.sharing_domain
    ):
        return False

    scope = left_span.sharing_scope
    if scope is SharingScope.PRIVATE:
        return False
    if scope is SharingScope.SESSION:
        return _same_session(left, right)
    if scope is SharingScope.AGENT:
        return left.metadata.agent_id == right.metadata.agent_id
    return True


def _same_session(left: AgentPrompt, right: AgentPrompt) -> bool:
    return (
        left.metadata.agent_id == right.metadata.agent_id
        and left.metadata.session_id == right.metadata.session_id
    )
