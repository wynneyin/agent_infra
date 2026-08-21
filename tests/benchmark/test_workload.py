from __future__ import annotations

import json
from pathlib import Path

from agent_infra import SharingScope, read_trace, validate_agent_prompt
from benchmark.agent_cache.workload import (
    AGENT_ROLES,
    _clean_text,
    build_amplified_workload,
    build_real_workload,
    save_workload,
    select_cross_repo_rows,
)


def _rows():
    return [
        {
            "instance_id": "repo-a__1",
            "repo": "org/repo-a",
            "base_commit": "a1",
            "problem_statement": "Fix parser behavior A.",
            "hints_text": "Inspect parser tests.",
        },
        {
            "instance_id": "repo-a__2",
            "repo": "org/repo-a",
            "base_commit": "a2",
            "problem_statement": "Fix parser behavior B.",
            "hints_text": "",
        },
        {
            "instance_id": "repo-b__1",
            "repo": "org/repo-b",
            "base_commit": "b1",
            "problem_statement": "Fix scheduler cleanup.",
            "hints_text": "Inspect cancellation.",
        },
        {
            "instance_id": "repo-c__1",
            "repo": "org/repo-c",
            "base_commit": "c1",
            "problem_statement": "Fix cache accounting.",
            "hints_text": "Inspect metrics.",
        },
    ]


def test_cross_repo_selection_is_sorted_round_robin() -> None:
    selected = select_cross_repo_rows(tuple(reversed(_rows())), 4)

    assert [row["instance_id"] for row in selected] == [
        "repo-a__1",
        "repo-b__1",
        "repo-c__1",
        "repo-a__2",
    ]


def test_real_workload_uses_complete_growing_history(tmp_path: Path, fake_tokenizer) -> None:
    trajectory = {
        "info": {"problem_statement": "Real issue text."},
        "trajectory": [
            {"thought": "inspect", "action": "search", "observation": "found A"},
            {"thought": "patch", "action": "edit", "observation": "changed B"},
            {"thought": "verify", "action": "test", "observation": "passed"},
        ],
    }
    path = tmp_path / "trace.traj"
    path.write_text(json.dumps(trajectory), encoding="utf-8")

    workload = build_real_workload(
        path, fake_tokenizer, max_steps=3, max_input_tokens=10000
    )

    lengths = [len(request.prompt.token_ids) for request in workload.requests]
    assert lengths[0] < lengths[1] < lengths[2]
    assert all(request.removed_history_steps == 0 for request in workload.requests)
    for prompt in workload.prompts:
        validate_agent_prompt(prompt)
    assert workload.metadata["agent_count"] == 1
    assert workload.metadata["prompt_tokens"]["max"] == lengths[-1]


def test_real_workload_sanitizes_unsafe_control_characters(
    tmp_path: Path, fake_tokenizer
) -> None:
    trajectory = {
        "problem_statement": "Issue\x00text",
        "trajectory": [{"observation": "line\x07value"}],
    }
    path = tmp_path / "trace.traj"
    path.write_text(json.dumps(trajectory), encoding="utf-8")

    workload = build_real_workload(path, fake_tokenizer, max_input_tokens=10000)
    cleaned = _clean_text("Issue\x00text\nline\x07value\tend")

    assert workload.requests
    assert cleaned == "Issue\ufffdtext\nline\ufffdvalue\tend"


def test_amplified_agents_share_identical_public_prefix(fake_tokenizer) -> None:
    workload = build_amplified_workload(
        _rows(),
        fake_tokenizer,
        num_tasks=2,
        steps=1,
        target_prefix_tokens=100,
        max_input_tokens=10000,
    )

    assert len(workload.requests) == 2 * len(AGENT_ROLES)
    common = workload.metadata["common_prefix_tokens_by_agent"]
    assert len(set(common.values())) == 1
    prefix_len = next(iter(common.values()))
    first_prefix = workload.requests[0].prompt.token_ids[:prefix_len]
    assert all(
        request.prompt.token_ids[:prefix_len] == first_prefix
        for request in workload.requests
    )
    assert all(
        tuple(span.sharing_scope for span in request.prompt.spans)
        == (
            SharingScope.GLOBAL,
            SharingScope.TOOLSET,
            SharingScope.REPOSITORY,
            SharingScope.AGENT,
            SharingScope.SESSION,
        )
        for request in workload.requests
    )


def test_negative_profile_changes_only_tool_order_in_public_bundle(fake_tokenizer) -> None:
    workload = build_amplified_workload(
        _rows(),
        fake_tokenizer,
        profile="tool_order_negative",
        num_tasks=1,
        steps=1,
        target_prefix_tokens=100,
        max_input_tokens=10000,
    )

    orders = list(workload.metadata["tool_order_by_agent"].values())
    assert len({tuple(order) for order in orders}) == len(AGENT_ROLES)
    system_ends = [request.prompt.spans[0].end_token for request in workload.requests]
    assert len(set(system_ends)) == 1
    system_end = system_ends[0]
    system_prefixes = {
        request.prompt.token_ids[:system_end] for request in workload.requests
    }
    full_public_prefixes = {
        request.prompt.token_ids[: request.prompt.spans[1].end_token]
        for request in workload.requests
    }
    assert len(system_prefixes) == 1
    assert len(full_public_prefixes) > 1
    assert len(set(system_ends)) == 1


def test_save_workload_writes_trace_and_provenance(tmp_path: Path, fake_tokenizer) -> None:
    workload = build_amplified_workload(
        _rows(),
        fake_tokenizer,
        num_tasks=1,
        steps=1,
        target_prefix_tokens=100,
        max_input_tokens=10000,
    )

    output = save_workload(workload, tmp_path)
    provenance = json.loads((output / "provenance.json").read_text())

    assert read_trace(output / "trace.jsonl") == workload.prompts
    assert provenance["workload_hash"] == workload.workload_hash
    assert len(provenance["trace_sha256"]) == 64
