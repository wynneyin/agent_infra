"""Engine-neutral data contracts for Agent inference requests."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ContextType(str, Enum):
    """Semantic role of a contiguous token span."""

    SYSTEM = "system"
    TOOL_DEFINITION = "tool_definition"
    REPOSITORY_CONTEXT = "repository_context"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL_RESULT = "tool_result"
    REASONING = "reasoning"
    UNKNOWN = "unknown"


class SharingScope(str, Enum):
    """Maximum audience allowed to reuse a token span's KV state."""

    GLOBAL = "global"
    TENANT = "tenant"
    TOOLSET = "toolset"
    REPOSITORY = "repository"
    AGENT = "agent"
    SESSION = "session"
    PRIVATE = "private"


@dataclass(frozen=True)
class AgentMetadata:
    """Identity and lifecycle metadata for one Agent inference step."""

    agent_id: str
    session_id: str
    step_id: int
    phase: str
    priority: int = 0


@dataclass(frozen=True)
class ContextSpan:
    """A left-closed, right-open semantic range over prompt tokens."""

    start_token: int
    end_token: int
    context_type: ContextType
    sharing_scope: SharingScope
    sharing_domain: str


@dataclass(frozen=True)
class AgentPrompt:
    """An immutable, pre-tokenized Agent request accepted by the control plane."""

    token_ids: tuple[int, ...]
    spans: tuple[ContextSpan, ...]
    metadata: AgentMetadata
