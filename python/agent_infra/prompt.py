"""Validation and normalization for engine-neutral Agent prompts."""

from __future__ import annotations

from dataclasses import replace

from .contracts import AgentPrompt, SharingScope


MIN_PRIORITY = -10
MAX_PRIORITY = 10

_SCOPE_RANK = {
    SharingScope.GLOBAL: 0,
    SharingScope.TENANT: 1,
    SharingScope.TOOLSET: 2,
    SharingScope.REPOSITORY: 2,
    SharingScope.AGENT: 3,
    SharingScope.SESSION: 4,
    SharingScope.PRIVATE: 5,
}


class AgentPromptValidationError(ValueError):
    """Raised when an Agent prompt would violate cache identity invariants."""


def scope_rank(scope: SharingScope) -> int:
    """Return the sharing strictness rank used for monotonicity checks."""

    try:
        return _SCOPE_RANK[scope]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"unknown sharing scope: {scope!r}") from exc


def validate_agent_prompt(prompt: AgentPrompt) -> None:
    """Validate token coverage and monotonically tightening sharing scopes."""

    if not prompt.token_ids:
        raise _error(prompt, "prompt must contain at least one token")
    for token_index, token_id in enumerate(prompt.token_ids):
        if type(token_id) is not int or token_id < 0:
            raise _error(
                prompt,
                f"invalid token at token index {token_index}: {token_id!r}",
            )

    if not prompt.spans:
        raise _error(prompt, "prompt must contain at least one context span")

    expected_start = 0
    previous_rank = -1
    token_count = len(prompt.token_ids)
    for span_index, span in enumerate(prompt.spans):
        if span.start_token >= span.end_token:
            raise _error(prompt, f"empty or reversed span {span_index}")
        if span.start_token < 0:
            raise _error(prompt, f"span {span_index} starts before token 0")
        if span.end_token > token_count:
            raise _error(
                prompt,
                f"span {span_index} exceeds token length {token_count}",
            )
        if span.start_token > expected_start:
            raise _error(
                prompt,
                f"gap before span {span_index} at token {expected_start}",
            )
        if span.start_token < expected_start:
            raise _error(
                prompt,
                f"overlap at span {span_index} near token {span.start_token}",
            )
        if not span.sharing_domain.strip():
            raise _error(prompt, f"empty sharing_domain at span {span_index}")

        current_rank = scope_rank(span.sharing_scope)
        if current_rank < previous_rank:
            raise _error(
                prompt,
                f"sharing scope widens at span {span_index} near token {span.start_token}",
            )

        expected_start = span.end_token
        previous_rank = current_rank

    if expected_start != token_count:
        raise _error(
            prompt,
            f"gap after span {len(prompt.spans) - 1} at token {expected_start}",
        )


def normalize_agent_prompt(prompt: AgentPrompt) -> AgentPrompt:
    """Clamp policy-only metadata and return a validated immutable prompt."""

    priority = prompt.metadata.priority
    if type(priority) is not int:
        raise _error(prompt, f"priority must be an integer, got {priority!r}")
    normalized_priority = min(MAX_PRIORITY, max(MIN_PRIORITY, priority))
    if normalized_priority == priority:
        normalized = prompt
    else:
        normalized = replace(
            prompt,
            metadata=replace(prompt.metadata, priority=normalized_priority),
        )
    validate_agent_prompt(normalized)
    return normalized


def barrier_positions(prompt: AgentPrompt) -> tuple[int, ...]:
    """Return token offsets where cache sharing identity must be tightened."""

    validate_agent_prompt(prompt)
    positions: list[int] = []
    previous_identity: tuple[SharingScope, str] | None = None
    for span in prompt.spans:
        identity = (span.sharing_scope, span.sharing_domain)
        if identity != previous_identity:
            positions.append(span.start_token)
        previous_identity = identity
    return tuple(positions)


def _error(prompt: AgentPrompt, message: str) -> AgentPromptValidationError:
    metadata = prompt.metadata
    return AgentPromptValidationError(
        f"agent={metadata.agent_id} session={metadata.session_id}: {message}"
    )
