"""Public API for the engine-neutral Agent Infra control plane."""

from .analysis import TraceAnalysis, analyze_trace, longest_common_prefix
from .cache import (
    BlockKey,
    CacheLease,
    CacheNamespace,
    InsertResult,
    SharedKVBlock,
    SharedPrefixIndex,
    build_block_hashes,
)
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
    "BlockKey",
    "CacheLease",
    "CacheNamespace",
    "ContextSpan",
    "ContextType",
    "InsertResult",
    "SharedKVBlock",
    "SharedPrefixIndex",
    "SharingScope",
    "TRACE_SCHEMA_VERSION",
    "TraceAnalysis",
    "TraceFormatError",
    "analyze_trace",
    "barrier_positions",
    "build_block_hashes",
    "longest_common_prefix",
    "normalize_agent_prompt",
    "prompt_from_dict",
    "prompt_to_dict",
    "read_trace",
    "scope_rank",
    "validate_agent_prompt",
    "write_trace",
]
