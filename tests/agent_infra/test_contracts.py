from dataclasses import FrozenInstanceError

import pytest

from agent_infra import (
    AgentMetadata,
    AgentPrompt,
    ContextSpan,
    ContextType,
    SharingScope,
)


def test_context_type_values_are_stable() -> None:
    assert {context.value for context in ContextType} == {
        "system",
        "tool_definition",
        "repository_context",
        "user",
        "assistant",
        "tool_result",
        "reasoning",
        "unknown",
    }


def test_sharing_scope_values_are_stable() -> None:
    assert {scope.value for scope in SharingScope} == {
        "global",
        "tenant",
        "toolset",
        "repository",
        "agent",
        "session",
        "private",
    }


def test_agent_contracts_are_immutable_and_keep_token_tuple() -> None:
    metadata = AgentMetadata(
        agent_id="agent-1",
        session_id="session-1",
        step_id=0,
        phase="planning",
    )
    span = ContextSpan(
        start_token=0,
        end_token=3,
        context_type=ContextType.SYSTEM,
        sharing_scope=SharingScope.GLOBAL,
        sharing_domain="system:v1",
    )
    prompt = AgentPrompt(
        token_ids=(101, 102, 103),
        spans=(span,),
        metadata=metadata,
    )

    assert prompt.token_ids == (101, 102, 103)
    assert isinstance(prompt.token_ids, tuple)
    assert isinstance(prompt.spans, tuple)

    with pytest.raises(FrozenInstanceError):
        metadata.step_id = 1
    with pytest.raises(FrozenInstanceError):
        span.end_token = 2
    with pytest.raises(FrozenInstanceError):
        prompt.token_ids = (999,)
