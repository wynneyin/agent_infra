from __future__ import annotations

import pytest

from agent_infra import (
    canonical_json,
    canonical_system_prompt,
    canonical_tool_definitions,
    content_fingerprint,
)


def test_canonical_json_ignores_mapping_insertion_order() -> None:
    assert canonical_json({"b": 2, "a": 1}) == canonical_json({"a": 1, "b": 2})
    assert canonical_json({"b": 2, "a": 1}) == '{"a":1,"b":2}'


def test_canonical_tool_definitions_use_registry_order_and_stable_keys() -> None:
    left = [
        {"description": "search", "name": "search", "parameters": {"b": 2, "a": 1}},
        {"parameters": {}, "name": "read"},
    ]
    right = [
        {"name": "read", "parameters": {}},
        {"name": "search", "parameters": {"a": 1, "b": 2}, "description": "search"},
    ]

    assert canonical_tool_definitions(
        left, registry_order=("read", "search")
    ) == canonical_tool_definitions(right, registry_order=("read", "search"))


def test_canonical_tool_definitions_reject_missing_registry_entry() -> None:
    with pytest.raises(ValueError, match="missing tools"):
        canonical_tool_definitions([{"name": "read"}], registry_order=("search",))


def test_canonical_system_prompt_normalizes_newlines_and_trailing_space() -> None:
    assert canonical_system_prompt((" first  \r\nline ", "second")) == (
        "first\nline\n\nsecond\n"
    )


def test_content_fingerprint_is_versioned_and_deterministic() -> None:
    first = content_fingerprint("tools", version="toolset:v1")
    assert first == content_fingerprint("tools", version="toolset:v1")
    assert first != content_fingerprint("tools", version="toolset:v2")
