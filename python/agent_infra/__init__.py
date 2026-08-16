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
from .trace import (
    TRACE_SCHEMA_VERSION,
    TraceFormatError,
    prompt_from_dict,
    prompt_to_dict,
    read_trace,
    write_trace,
)

__all__ = [
    "AgentMetadata",
    "AgentPrompt",
    "AgentPromptValidationError",
    "ContextSpan",
    "ContextType",
    "SharingScope",
    "TRACE_SCHEMA_VERSION",
    "TraceFormatError",
    "barrier_positions",
    "normalize_agent_prompt",
    "prompt_from_dict",
    "prompt_to_dict",
    "read_trace",
    "scope_rank",
    "validate_agent_prompt",
    "write_trace",
]
