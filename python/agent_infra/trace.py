"""Strict JSONL codec for replayable Agent prompt traces."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .contracts import (
    AgentMetadata,
    AgentPrompt,
    ContextSpan,
    ContextType,
    SharingScope,
)
from .prompt import AgentPromptValidationError, normalize_agent_prompt


TRACE_SCHEMA_VERSION = 1

_TOP_LEVEL_FIELDS = {"schema_version", "token_ids", "spans", "metadata"}
_METADATA_FIELDS = {"agent_id", "session_id", "step_id", "phase", "priority"}
_SPAN_FIELDS = {
    "start_token",
    "end_token",
    "context_type",
    "sharing_scope",
    "sharing_domain",
}


class TraceFormatError(ValueError):
    """Raised when a trace record does not match the exact supported schema."""


def prompt_to_dict(prompt: AgentPrompt) -> dict[str, object]:
    """Encode a validated Agent prompt as JSON-compatible data."""

    normalized = normalize_agent_prompt(prompt)
    return {
        "schema_version": TRACE_SCHEMA_VERSION,
        "token_ids": list(normalized.token_ids),
        "spans": [
            {
                "start_token": span.start_token,
                "end_token": span.end_token,
                "context_type": span.context_type.value,
                "sharing_scope": span.sharing_scope.value,
                "sharing_domain": span.sharing_domain,
            }
            for span in normalized.spans
        ],
        "metadata": {
            "agent_id": normalized.metadata.agent_id,
            "session_id": normalized.metadata.session_id,
            "step_id": normalized.metadata.step_id,
            "phase": normalized.metadata.phase,
            "priority": normalized.metadata.priority,
        },
    }


def prompt_from_dict(value: Mapping[str, object]) -> AgentPrompt:
    """Decode and validate one exact-version trace record."""

    try:
        record = _mapping(value, "record")
        _require_exact_fields(record, _TOP_LEVEL_FIELDS, "record")
        version = record["schema_version"]
        if type(version) is not int or version != TRACE_SCHEMA_VERSION:
            raise TraceFormatError(
                f"unsupported schema_version {version!r}; expected {TRACE_SCHEMA_VERSION}"
            )

        token_values = _list(record["token_ids"], "token_ids")
        token_ids = tuple(_integer(item, f"token_ids[{index}]") for index, item in enumerate(token_values))

        metadata_value = _mapping(record["metadata"], "metadata")
        _require_exact_fields(metadata_value, _METADATA_FIELDS, "metadata")
        metadata = AgentMetadata(
            agent_id=_string(metadata_value["agent_id"], "metadata.agent_id"),
            session_id=_string(metadata_value["session_id"], "metadata.session_id"),
            step_id=_integer(metadata_value["step_id"], "metadata.step_id"),
            phase=_string(metadata_value["phase"], "metadata.phase"),
            priority=_integer(metadata_value["priority"], "metadata.priority"),
        )

        span_values = _list(record["spans"], "spans")
        spans: list[ContextSpan] = []
        for index, raw_span in enumerate(span_values):
            name = f"spans[{index}]"
            span_value = _mapping(raw_span, name)
            _require_exact_fields(span_value, _SPAN_FIELDS, name)
            context_value = _string(span_value["context_type"], f"{name}.context_type")
            scope_value = _string(span_value["sharing_scope"], f"{name}.sharing_scope")
            try:
                context_type = ContextType(context_value)
            except ValueError as exc:
                raise TraceFormatError(
                    f"unknown {name}.context_type: {context_value!r}"
                ) from exc
            try:
                sharing_scope = SharingScope(scope_value)
            except ValueError as exc:
                raise TraceFormatError(
                    f"unknown {name}.sharing_scope: {scope_value!r}"
                ) from exc
            spans.append(
                ContextSpan(
                    start_token=_integer(span_value["start_token"], f"{name}.start_token"),
                    end_token=_integer(span_value["end_token"], f"{name}.end_token"),
                    context_type=context_type,
                    sharing_scope=sharing_scope,
                    sharing_domain=_string(
                        span_value["sharing_domain"], f"{name}.sharing_domain"
                    ),
                )
            )

        return normalize_agent_prompt(
            AgentPrompt(token_ids=token_ids, spans=tuple(spans), metadata=metadata)
        )
    except TraceFormatError:
        raise
    except AgentPromptValidationError as exc:
        raise TraceFormatError(str(exc)) from exc


def write_trace(path: Path, prompts: Iterable[AgentPrompt]) -> None:
    """Write prompts as deterministic one-record-per-line JSON."""

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for prompt in prompts:
            value = prompt_to_dict(prompt)
            handle.write(json.dumps(value, sort_keys=True, separators=(",", ":")))
            handle.write("\n")


def read_trace(path: Path) -> tuple[AgentPrompt, ...]:
    """Read a JSONL trace and attach source line information to all errors."""

    prompts: list[AgentPrompt] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise TraceFormatError(
                    f"{path}: line {line_number}: blank lines are not allowed"
                )
            try:
                value = json.loads(line)
                prompts.append(prompt_from_dict(value))
            except (json.JSONDecodeError, TraceFormatError) as exc:
                raise TraceFormatError(f"{path}: line {line_number}: {exc}") from exc
    return tuple(prompts)


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TraceFormatError(f"{name} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise TraceFormatError(f"{name} keys must be strings")
    return value


def _list(value: object, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise TraceFormatError(f"{name} must be an array")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TraceFormatError(f"{name} must be a string")
    return value


def _integer(value: object, name: str) -> int:
    if type(value) is not int:
        raise TraceFormatError(f"{name} must be an integer")
    return value


def _require_exact_fields(
    value: Mapping[str, object], expected: set[str], name: str
) -> None:
    actual = set(value)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing fields {missing}")
        if extra:
            details.append(f"unknown fields {extra}")
        raise TraceFormatError(f"{name} has {' and '.join(details)}")
