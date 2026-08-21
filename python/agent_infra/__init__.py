"""Public API for the engine-neutral Agent Infra control plane."""

from .analysis import TraceAnalysis, analyze_trace, longest_common_prefix
from .canonical import (
    canonical_json,
    canonical_system_prompt,
    canonical_tool_definitions,
    content_fingerprint,
)
from .cache import (
    BlockKey,
    CacheLease,
    CacheNamespace,
    InsertResult,
    SharedKVBlock,
    SharedPrefixIndex,
    build_block_hashes,
    extend_prompt_for_cache,
)
from .contracts import (
    AgentMetadata,
    AgentPrompt,
    ContextSpan,
    ContextType,
    SharingScope,
)
from .eviction import (
    AgentAwareEvictionConfig,
    AgentAwareEvictionPolicy,
    LRUEvictionPolicy,
)
from .metrics import CacheMetrics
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
from .session import SessionActivityTracker

__all__ = [
    "AgentMetadata",
    "AgentAwareEvictionConfig",
    "AgentAwareEvictionPolicy",
    "AgentPrompt",
    "AgentPromptValidationError",
    "BlockKey",
    "CacheLease",
    "CacheMetrics",
    "CacheNamespace",
    "ContextSpan",
    "ContextType",
    "InsertResult",
    "LRUEvictionPolicy",
    "SessionActivityTracker",
    "SharedKVBlock",
    "SharedPrefixIndex",
    "SharingScope",
    "TRACE_SCHEMA_VERSION",
    "TraceAnalysis",
    "TraceFormatError",
    "analyze_trace",
    "canonical_json",
    "canonical_system_prompt",
    "canonical_tool_definitions",
    "content_fingerprint",
    "barrier_positions",
    "build_block_hashes",
    "extend_prompt_for_cache",
    "longest_common_prefix",
    "normalize_agent_prompt",
    "prompt_from_dict",
    "prompt_to_dict",
    "read_trace",
    "scope_rank",
    "validate_agent_prompt",
    "write_trace",
]
