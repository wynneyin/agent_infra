from __future__ import annotations

from agent_infra import (
    AgentMetadata,
    AgentPrompt,
    ContextSpan,
    ContextType,
    SharingScope,
    analyze_trace,
    longest_common_prefix,
)


def _prompt(
    *,
    agent_id: str,
    session_id: str,
    step_id: int,
    token_ids: tuple[int, ...],
    shared_end: int,
    tool_domain: str = "tools:v1",
) -> AgentPrompt:
    spans = [
        ContextSpan(
            start_token=0,
            end_token=2,
            context_type=ContextType.SYSTEM,
            sharing_scope=SharingScope.GLOBAL,
            sharing_domain="system:v1",
        )
    ]
    if shared_end > 2:
        spans.append(
            ContextSpan(
                start_token=2,
                end_token=shared_end,
                context_type=ContextType.TOOL_DEFINITION,
                sharing_scope=SharingScope.TOOLSET,
                sharing_domain=tool_domain,
            )
        )
    if shared_end < len(token_ids):
        spans.append(
            ContextSpan(
                start_token=shared_end,
                end_token=len(token_ids),
                context_type=ContextType.USER,
                sharing_scope=SharingScope.SESSION,
                sharing_domain=f"session:{session_id}",
            )
        )
    return AgentPrompt(
        token_ids=token_ids,
        spans=tuple(spans),
        metadata=AgentMetadata(
            agent_id=agent_id,
            session_id=session_id,
            step_id=step_id,
            phase="act",
        ),
    )


def test_longest_common_prefix_is_token_exact() -> None:
    assert longest_common_prefix((1, 2, 3), (1, 2, 4, 5)) == 2
    assert longest_common_prefix((1, 2), (1, 2, 3)) == 2
    assert longest_common_prefix((1,), (2,)) == 0


def test_same_session_incremental_prompt_counts_reuse() -> None:
    first = _prompt(
        agent_id="agent-a",
        session_id="alpha",
        step_id=0,
        token_ids=(10, 11, 20, 21),
        shared_end=2,
    )
    second = _prompt(
        agent_id="agent-a",
        session_id="alpha",
        step_id=1,
        token_ids=(10, 11, 20, 21, 30),
        shared_end=2,
    )

    result = analyze_trace((first, second))

    assert result.request_count == 2
    assert result.query_tokens == 9
    assert result.baseline_effective_prefill_tokens == 9
    assert result.ideal_session_reuse_tokens == 4
    assert result.ideal_cross_agent_reuse_tokens == 0
    assert result.ideal_effective_prefill_tokens == 5


def test_cross_agent_reuse_stops_before_session_private_tail() -> None:
    first = _prompt(
        agent_id="agent-a",
        session_id="alpha",
        step_id=0,
        token_ids=(10, 11, 20, 21, 30),
        shared_end=4,
    )
    second = _prompt(
        agent_id="agent-b",
        session_id="beta",
        step_id=0,
        token_ids=(10, 11, 20, 21, 30),
        shared_end=4,
    )

    result = analyze_trace((first, second))

    assert result.ideal_cross_agent_reuse_tokens == 4
    assert result.ideal_effective_prefill_tokens == 6


def test_same_tokens_with_different_domain_do_not_cross_agent_barrier() -> None:
    first = _prompt(
        agent_id="agent-a",
        session_id="alpha",
        step_id=0,
        token_ids=(10, 11, 20, 21, 30),
        shared_end=4,
        tool_domain="tools:v1",
    )
    second = _prompt(
        agent_id="agent-b",
        session_id="beta",
        step_id=0,
        token_ids=(10, 11, 20, 21, 30),
        shared_end=4,
        tool_domain="tools:v2",
    )

    result = analyze_trace((first, second))

    assert result.ideal_cross_agent_reuse_tokens == 2


def test_analysis_result_has_stable_metric_dictionary() -> None:
    prompt = _prompt(
        agent_id="agent-a",
        session_id="alpha",
        step_id=0,
        token_ids=(10, 11, 20),
        shared_end=2,
    )

    assert analyze_trace((prompt,)).to_dict() == {
        "baseline_effective_prefill_tokens": 3,
        "ideal_cross_agent_reuse_tokens": 0,
        "ideal_effective_prefill_tokens": 3,
        "ideal_session_reuse_tokens": 0,
        "query_tokens": 3,
        "request_count": 1,
    }
