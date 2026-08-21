"""Deterministic text and tool serialization for shareable Agent prefixes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from typing import Any


def canonical_json(value: Any) -> str:
    """Serialize JSON-compatible data with a stable byte representation."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_system_prompt(sections: Sequence[str]) -> str:
    """Normalize line endings and join complete System Prompt sections."""

    normalized: list[str] = []
    for index, section in enumerate(sections):
        if not isinstance(section, str):
            raise TypeError(f"system section {index} must be a string")
        text = section.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            raise ValueError(f"system section {index} must not be empty")
        normalized.append("\n".join(line.rstrip() for line in text.splitlines()))
    if not normalized:
        raise ValueError("system prompt must contain at least one section")
    return "\n\n".join(normalized) + "\n"


def canonical_tool_definitions(
    tools: Sequence[Mapping[str, Any]],
    *,
    registry_order: Sequence[str] | None = None,
) -> str:
    """Serialize a tool bundle in deterministic registry/name order."""

    copied = [dict(tool) for tool in tools]
    names: list[str] = []
    for index, tool in enumerate(copied):
        name = tool.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"tool {index} must have a non-empty string name")
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError("tool names must be unique")

    if registry_order is None:
        rank = {name: index for index, name in enumerate(sorted(names))}
    else:
        order = tuple(registry_order)
        if len(order) != len(set(order)):
            raise ValueError("registry_order must not contain duplicates")
        missing = sorted(set(names) - set(order))
        if missing:
            raise ValueError(f"registry_order is missing tools: {missing}")
        rank = {name: index for index, name in enumerate(order)}

    copied.sort(key=lambda tool: (rank[tool["name"]], tool["name"]))
    return canonical_json(copied)


def content_fingerprint(text: str, *, version: str) -> str:
    """Return a versioned SHA-256 domain fingerprint without prompt content."""

    if not isinstance(text, str):
        raise TypeError("fingerprinted content must be text")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("fingerprint version must be non-empty")
    digest = hashlib.sha256()
    digest.update(version.encode("utf-8"))
    digest.update(b"\0")
    digest.update(text.encode("utf-8"))
    return f"{version}:{digest.hexdigest()}"
