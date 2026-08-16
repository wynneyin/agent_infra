from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from agent_infra import (
    AgentMetadata,
    AgentPrompt,
    ContextSpan,
    ContextType,
    SharingScope,
    TraceFormatError,
    prompt_from_dict,
    prompt_to_dict,
    read_trace,
    write_trace,
)


def _sample_prompt(*, step_id: int = 0) -> AgentPrompt:
    return AgentPrompt(
        token_ids=(101, 102, 201, 202),
        spans=(
            ContextSpan(
                start_token=0,
                end_token=2,
                context_type=ContextType.SYSTEM,
                sharing_scope=SharingScope.GLOBAL,
                sharing_domain="system:v1",
            ),
            ContextSpan(
                start_token=2,
                end_token=4,
                context_type=ContextType.USER,
                sharing_scope=SharingScope.SESSION,
                sharing_domain="session:alpha",
            ),
        ),
        metadata=AgentMetadata(
            agent_id="agent-1",
            session_id="session-alpha",
            step_id=step_id,
            phase="reasoning",
            priority=2,
        ),
    )


def test_prompt_dict_round_trip_is_lossless() -> None:
    prompt = _sample_prompt()

    encoded = prompt_to_dict(prompt)

    assert encoded["schema_version"] == 1
    assert prompt_from_dict(encoded) == prompt


def test_jsonl_round_trip_preserves_request_order(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    prompts = (_sample_prompt(step_id=0), _sample_prompt(step_id=1))

    write_trace(path, prompts)

    assert read_trace(path) == prompts
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert all(json.loads(line)["schema_version"] == 1 for line in lines)


def _invalid_payload(case: str) -> dict[str, object]:
    payload = copy.deepcopy(prompt_to_dict(_sample_prompt()))
    if case == "unknown_context_type":
        payload["spans"][0]["context_type"] = "developer"
    elif case == "missing_metadata_field":
        del payload["metadata"]["step_id"]
    elif case == "extra_top_level_field":
        payload["prompt_text"] = "must never be accepted"
    elif case == "extra_span_field":
        payload["spans"][0]["weight"] = 100
    elif case == "invalid_span":
        payload["spans"][0]["sharing_scope"] = "session"
        payload["spans"][0]["sharing_domain"] = "session:alpha"
        payload["spans"][1]["sharing_scope"] = "global"
        payload["spans"][1]["sharing_domain"] = "system:v1"
    else:
        raise AssertionError(f"unknown test case: {case}")
    return payload


@pytest.mark.parametrize(
    "case",
    [
        "unknown_context_type",
        "missing_metadata_field",
        "extra_top_level_field",
        "extra_span_field",
        "invalid_span",
    ],
)
def test_invalid_jsonl_reports_source_line(tmp_path: Path, case: str) -> None:
    path = tmp_path / "invalid.jsonl"
    valid = json.dumps(prompt_to_dict(_sample_prompt()), sort_keys=True)
    invalid = json.dumps(_invalid_payload(case), sort_keys=True)
    path.write_text(f"{valid}\n{invalid}\n", encoding="utf-8")

    with pytest.raises(TraceFormatError) as exc_info:
        read_trace(path)

    error = str(exc_info.value)
    assert str(path) in error
    assert "line 2" in error


def test_blank_jsonl_line_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "blank.jsonl"
    valid = json.dumps(prompt_to_dict(_sample_prompt()), sort_keys=True)
    path.write_text(f"{valid}\n\n", encoding="utf-8")

    with pytest.raises(TraceFormatError, match="line 2.*blank lines are not allowed"):
        read_trace(path)
