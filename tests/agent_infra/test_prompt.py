from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from agent_infra import (
    AgentMetadata,
    AgentPrompt,
    AgentPromptValidationError,
    ContextSpan,
    ContextType,
    SharingScope,
    barrier_positions,
    normalize_agent_prompt,
    scope_rank,
    validate_agent_prompt,
)


def _metadata(*, priority: int = 0) -> AgentMetadata:
    return AgentMetadata(
        agent_id="agent-1",
        session_id="session-1",
        step_id=2,
        phase="tool",
        priority=priority,
    )


def _span(
    start: int,
    end: int,
    scope: SharingScope = SharingScope.GLOBAL,
    domain: str = "system:v1",
) -> ContextSpan:
    return ContextSpan(
        start_token=start,
        end_token=end,
        context_type=ContextType.SYSTEM,
        sharing_scope=scope,
        sharing_domain=domain,
    )


def _prompt(
    token_ids: tuple[int, ...] = (10, 11, 12, 13),
    spans: tuple[ContextSpan, ...] | None = None,
    *,
    priority: int = 0,
) -> AgentPrompt:
    if spans is None:
        spans = (_span(0, len(token_ids)),)
    return AgentPrompt(token_ids=token_ids, spans=spans, metadata=_metadata(priority=priority))


@pytest.mark.parametrize(
    ("prompt", "message"),
    [
        (_prompt(token_ids=(), spans=()), "prompt must contain at least one token"),
        (_prompt(token_ids=(10, -1)), "token index 1"),
        (_prompt(token_ids=(10, "11")), "token index 1"),
        (_prompt(spans=()), "at least one context span"),
        (_prompt(spans=(_span(1, 4),)), "gap before span 0"),
        (
            _prompt(spans=(_span(0, 1), _span(2, 4, SharingScope.SESSION, "s:1"))),
            "gap before span 1",
        ),
        (
            _prompt(spans=(_span(0, 3), _span(2, 4, SharingScope.SESSION, "s:1"))),
            "overlap at span 1",
        ),
        (_prompt(spans=(_span(0, 5),)), "exceeds token length"),
        (_prompt(spans=(_span(0, 0), _span(0, 4))), "empty or reversed span 0"),
        (_prompt(spans=(_span(0, 4, domain="  "),)), "empty sharing_domain"),
        (
            _prompt(
                spans=(
                    _span(0, 2, SharingScope.SESSION, "session:1"),
                    _span(2, 4, SharingScope.GLOBAL, "system:v1"),
                )
            ),
            "sharing scope widens at span 1",
        ),
    ],
)
def test_invalid_prompts_are_rejected(prompt: AgentPrompt, message: str) -> None:
    with pytest.raises(AgentPromptValidationError) as exc_info:
        validate_agent_prompt(prompt)

    error = str(exc_info.value)
    assert "agent=agent-1" in error
    assert "session=session-1" in error
    assert message in error


def test_scope_rank_encodes_monotonic_sharing_order() -> None:
    assert scope_rank(SharingScope.GLOBAL) < scope_rank(SharingScope.TENANT)
    assert scope_rank(SharingScope.TOOLSET) == scope_rank(SharingScope.REPOSITORY)
    assert scope_rank(SharingScope.AGENT) < scope_rank(SharingScope.SESSION)
    assert scope_rank(SharingScope.SESSION) < scope_rank(SharingScope.PRIVATE)


def test_valid_scope_transitions_produce_deterministic_barriers() -> None:
    prompt = _prompt(
        token_ids=(10, 11, 12, 13, 14, 15, 16, 17),
        spans=(
            _span(0, 2, SharingScope.GLOBAL, "system:v1"),
            _span(2, 4, SharingScope.TOOLSET, "tools:v3"),
            _span(4, 6, SharingScope.REPOSITORY, "repo:alpha"),
            _span(6, 8, SharingScope.SESSION, "session:1"),
        ),
    )

    validate_agent_prompt(prompt)

    assert barrier_positions(prompt) == (0, 2, 4, 6)


def test_context_change_without_scope_or_domain_change_is_not_a_barrier() -> None:
    prompt = _prompt(
        spans=(
            _span(0, 2),
            replace(_span(2, 4), context_type=ContextType.TOOL_DEFINITION),
        )
    )

    assert barrier_positions(prompt) == (0,)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("token_ids", [10, 11, 12, 13], "token_ids must be a tuple"),
        ("spans", [_span(0, 4)], "spans must be a tuple"),
        ("context_type", "system", "invalid context_type at span 0"),
        ("sharing_scope", "global", "invalid sharing_scope at span 0"),
        ("sharing_domain", 123, "sharing_domain must be a string at span 0"),
    ],
)
def test_mutable_or_mistyped_contract_fields_are_rejected(
    field: str, value: Any, message: str
) -> None:
    prompt = _prompt()
    if field in {"token_ids", "spans"}:
        prompt = replace(prompt, **{field: value})
    else:
        prompt = replace(prompt, spans=(replace(prompt.spans[0], **{field: value}),))

    with pytest.raises(AgentPromptValidationError, match=message):
        validate_agent_prompt(prompt)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("agent_id", "", "agent_id must be a non-empty string"),
        ("session_id", "", "session_id must be a non-empty string"),
        ("step_id", -1, "step_id must be a non-negative integer"),
        ("phase", "", "phase must be a non-empty string"),
        ("priority", "high", "priority must be an integer"),
    ],
)
def test_invalid_metadata_is_rejected(field: str, value: Any, message: str) -> None:
    prompt = _prompt()
    prompt = replace(prompt, metadata=replace(prompt.metadata, **{field: value}))

    with pytest.raises(AgentPromptValidationError, match=message):
        normalize_agent_prompt(prompt)


@pytest.mark.parametrize(
    ("priority", "expected"),
    [(-100, -10), (-10, -10), (3, 3), (10, 10), (100, 10)],
)
def test_normalization_clamps_priority_without_mutating_input(
    priority: int, expected: int
) -> None:
    prompt = _prompt(priority=priority)

    normalized = normalize_agent_prompt(prompt)

    assert normalized.metadata.priority == expected
    assert prompt.metadata.priority == priority
    if priority == expected:
        assert normalized is prompt
    else:
        assert normalized is not prompt
