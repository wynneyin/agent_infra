"""Public API for the engine-neutral Agent Infra control plane."""

from .contracts import (
    AgentMetadata,
    AgentPrompt,
    ContextSpan,
    ContextType,
    SharingScope,
)
from .prompt import (
    AgentPromptValidationError,
    barrier_positions,
    normalize_agent_prompt,
    scope_rank,
    validate_agent_prompt,
)

__all__ = [
    "AgentMetadata",
    "AgentPrompt",
    "AgentPromptValidationError",
    "ContextSpan",
    "ContextType",
    "SharingScope",
    "barrier_positions",
    "normalize_agent_prompt",
    "scope_rank",
    "validate_agent_prompt",
]
