"""Build deterministic real and amplified Coding Agent workloads."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from agent_infra import (
    AgentMetadata,
    AgentPrompt,
    ContextSpan,
    ContextType,
    SharingScope,
    canonical_json,
    content_fingerprint,
    prompt_to_dict,
    write_trace,
)

from .sources import sha256_file
from .tools import (
    PUBLIC_RULE_SECTIONS,
    TOOL_REGISTRY_ORDER,
    public_system_text,
    tool_bundle_text,
)


WORKLOAD_SCHEMA_VERSION = 1
AGENT_ROLES = {
    "planner": "Plan a minimal, dependency-aware solution and identify verification gates.",
    "explorer": "Inspect relevant code paths, invariants, and existing tests before edits.",
    "fixer": "Implement the smallest correct patch while preserving unrelated behavior.",
    "reviewer": "Review correctness, isolation, cleanup, and test evidence for regressions.",
}


@dataclass(frozen=True)
class BenchmarkRequest:
    request_id: str
    task_id: str
    agent_id: str
    session_id: str
    step_id: int
    prompt: AgentPrompt
    removed_history_steps: int = 0


@dataclass(frozen=True)
class Workload:
    profile: str
    requests: tuple[BenchmarkRequest, ...]
    metadata: dict[str, Any]
    workload_hash: str
    schema_version: int = WORKLOAD_SCHEMA_VERSION

    @property
    def prompts(self) -> tuple[AgentPrompt, ...]:
        return tuple(request.prompt for request in self.requests)


def _encode(tokenizer, text: str) -> tuple[int, ...]:
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return tuple(int(token_id) for token_id in encoded)


def _segment(
    token_ids: tuple[int, ...],
    context_type: ContextType,
    sharing_scope: SharingScope,
    sharing_domain: str,
) -> tuple[tuple[int, ...], ContextType, SharingScope, str]:
    if not token_ids:
        raise ValueError(f"empty token segment for {context_type.value}")
    return token_ids, context_type, sharing_scope, sharing_domain


def _assemble_prompt(
    segments: Sequence[tuple[tuple[int, ...], ContextType, SharingScope, str]],
    metadata: AgentMetadata,
) -> AgentPrompt:
    tokens: list[int] = []
    spans: list[ContextSpan] = []
    for segment_ids, context_type, scope, domain in segments:
        start = len(tokens)
        tokens.extend(segment_ids)
        spans.append(
            ContextSpan(start, len(tokens), context_type, scope, domain)
        )
    return AgentPrompt(tuple(tokens), tuple(spans), metadata)


def _workload_hash(
    profile: str,
    requests: Sequence[BenchmarkRequest],
    metadata: Mapping[str, Any],
) -> str:
    payload = {
        "schema_version": WORKLOAD_SCHEMA_VERSION,
        "profile": profile,
        "metadata": metadata,
        "requests": [
            {
                "request_id": request.request_id,
                "task_id": request.task_id,
                "removed_history_steps": request.removed_history_steps,
                "prompt": prompt_to_dict(request.prompt),
            }
            for request in requests
        ],
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _finish_workload(
    profile: str,
    requests: Sequence[BenchmarkRequest],
    metadata: dict[str, Any],
) -> Workload:
    if not requests:
        raise ValueError("workload must contain at least one request")
    request_tuple = tuple(requests)
    prompt_lengths = [len(request.prompt.token_ids) for request in request_tuple]
    context_tokens: dict[str, int] = defaultdict(int)
    scope_tokens: dict[str, int] = defaultdict(int)
    for request in request_tuple:
        for span in request.prompt.spans:
            span_tokens = span.end_token - span.start_token
            context_tokens[span.context_type.value] += span_tokens
            scope_tokens[span.sharing_scope.value] += span_tokens
    metadata = {
        **metadata,
        "agent_count": len({request.agent_id for request in request_tuple}),
        "session_count": len({request.session_id for request in request_tuple}),
        "task_count": len({request.task_id for request in request_tuple}),
        "prompt_tokens": {
            "min": min(prompt_lengths),
            "max": max(prompt_lengths),
            "mean": sum(prompt_lengths) / len(prompt_lengths),
            "total": sum(prompt_lengths),
        },
        "context_tokens_total": dict(sorted(context_tokens.items())),
        "sharing_scope_tokens_total": dict(sorted(scope_tokens.items())),
    }
    return Workload(
        profile=profile,
        requests=request_tuple,
        metadata=metadata,
        workload_hash=_workload_hash(profile, request_tuple, metadata),
    )


def _extract_issue(payload: Mapping[str, Any]) -> str:
    info = payload.get("info")
    candidates = [
        payload.get("problem_statement"),
        payload.get("issue"),
        info.get("problem_statement") if isinstance(info, Mapping) else None,
        info.get("issue") if isinstance(info, Mapping) else None,
        info.get("task") if isinstance(info, Mapping) else None,
    ]
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return _clean_text(candidate).strip()
    raise ValueError("trajectory does not contain a problem statement")


def _format_trajectory_step(step: Mapping[str, Any], index: int) -> str:
    fields = []
    for name in ("thought", "action", "observation", "response", "state"):
        value = step.get(name)
        if value is None or value == "":
            continue
        text = _clean_text(value) if isinstance(value, str) else canonical_json(value)
        fields.append(f"<{name}>\n{text}\n</{name}>")
    if not fields:
        fields.append("<record>\n" + canonical_json(step) + "\n</record>")
    return f"<trajectory_step index={index}>\n" + "\n".join(fields) + "\n</trajectory_step>\n"


def _clean_text(value: str) -> str:
    """Replace C0/DEL controls that are unsafe in the explicit text protocol."""

    return "".join(
        character
        if character in "\n\t" or (ord(character) >= 32 and ord(character) != 127)
        else "\ufffd"
        for character in value
    )


def build_real_workload(
    trajectory_path: Path,
    tokenizer,
    *,
    max_steps: int = 16,
    max_input_tokens: int = 8192,
    source_provenance: Mapping[str, Any] | None = None,
) -> Workload:
    payload = json.loads(trajectory_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("trajectory root must be an object")
    raw_steps = payload.get("trajectory", payload.get("steps"))
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("trajectory must contain a non-empty step list")
    if any(not isinstance(step, Mapping) for step in raw_steps):
        raise ValueError("every trajectory step must be an object")

    issue = _extract_issue(payload)
    system_text = public_system_text(8)
    tools_text = tool_bundle_text()
    system_ids = _encode(tokenizer, system_text)
    tool_ids = _encode(tokenizer, tools_text)
    issue_ids = _encode(tokenizer, f"<issue>\n{issue}\n</issue>\n")
    role_ids = _encode(
        tokenizer,
        "<agent_role>Investigate and solve this issue using the recorded environment.</agent_role>\n",
    )
    fixed_len = len(system_ids) + len(tool_ids) + len(issue_ids) + len(role_ids)
    if fixed_len >= max_input_tokens:
        raise ValueError(
            f"real workload fixed context has {fixed_len} tokens, "
            f"limit is {max_input_tokens}"
        )

    task_id = "marshmallow-code__marshmallow-1867"
    agent_id = "swe-agent"
    session_id = task_id
    history_blocks = [
        _encode(tokenizer, _format_trajectory_step(step, index))
        for index, step in enumerate(raw_steps)
    ]
    requests: list[BenchmarkRequest] = []
    request_count = min(max_steps, len(raw_steps))
    for step_index in range(request_count):
        current_ids = _encode(
            tokenizer,
            f"<current_step index={step_index}>Continue from the complete prior "
            "trajectory records and choose the next coding action.</current_step>\n<assistant>\n",
        )
        kept = list(history_blocks[:step_index])
        removed = 0
        while fixed_len + sum(map(len, kept)) + len(current_ids) > max_input_tokens:
            if not kept:
                raise ValueError("current real trajectory step exceeds model input limit")
            kept.pop(0)
            removed += 1
        history_ids = tuple(token for block in kept for token in block) + current_ids
        metadata = AgentMetadata(agent_id, session_id, step_index, "act")
        prompt = _assemble_prompt(
            (
                _segment(system_ids, ContextType.SYSTEM, SharingScope.GLOBAL, "swe-agent-system:v1"),
                _segment(
                    tool_ids,
                    ContextType.TOOL_DEFINITION,
                    SharingScope.TOOLSET,
                    content_fingerprint(tools_text, version="coding-tools:v1"),
                ),
                _segment(
                    issue_ids,
                    ContextType.REPOSITORY_CONTEXT,
                    SharingScope.REPOSITORY,
                    f"repo:marshmallow-code@{task_id}",
                ),
                _segment(role_ids, ContextType.SYSTEM, SharingScope.AGENT, f"agent:{agent_id}"),
                _segment(history_ids, ContextType.USER, SharingScope.SESSION, f"session:{session_id}"),
            ),
            metadata,
        )
        requests.append(
            BenchmarkRequest(
                request_id=f"real:{step_index}",
                task_id=task_id,
                agent_id=agent_id,
                session_id=session_id,
                step_id=step_index,
                prompt=prompt,
                removed_history_steps=removed,
            )
        )

    workload_metadata = {
        "tokenizer": getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
        "max_input_tokens": max_input_tokens,
        "source": dict(source_provenance or {}),
        "system_tokens": len(system_ids),
        "tool_tokens": len(tool_ids),
        "issue_tokens": len(issue_ids),
        "trajectory_steps_available": len(raw_steps),
    }
    return _finish_workload("real", requests, workload_metadata)


def load_swebench_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required to parse SWE-bench parquet; install "
            "benchmark/agent_cache/requirements.txt"
        ) from exc
    required = (
        "instance_id",
        "repo",
        "base_commit",
        "problem_statement",
        "hints_text",
    )
    schema_names = set(pq.read_schema(path).names)
    missing = [name for name in required if name not in schema_names]
    if missing:
        raise ValueError(f"SWE-bench parquet is missing columns: {missing}")
    table = pq.read_table(path, columns=list(required))
    return [dict(row) for row in table.to_pylist()]


def select_cross_repo_rows(
    rows: Sequence[Mapping[str, Any]], count: int
) -> tuple[dict[str, Any], ...]:
    if count <= 0:
        raise ValueError("task count must be positive")
    grouped: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
    for row in sorted(rows, key=lambda item: (str(item["repo"]), str(item["instance_id"]))):
        grouped[str(row["repo"])].append(dict(row))
    selected: list[dict[str, Any]] = []
    active = deque(sorted(grouped))
    while active and len(selected) < count:
        repo = active.popleft()
        selected.append(grouped[repo].popleft())
        if grouped[repo]:
            active.append(repo)
    if len(selected) < count:
        raise ValueError(f"requested {count} tasks but only {len(selected)} rows exist")
    return tuple(selected)


def _rotate_order(agent_index: int) -> tuple[str, ...]:
    offset = agent_index % len(TOOL_REGISTRY_ORDER)
    return TOOL_REGISTRY_ORDER[offset:] + TOOL_REGISTRY_ORDER[:offset]


def build_amplified_workload(
    rows: Sequence[Mapping[str, Any]],
    tokenizer,
    *,
    profile: str = "amplified",
    num_tasks: int = 8,
    steps: int = 2,
    target_prefix_tokens: int = 2048,
    max_input_tokens: int = 8192,
    source_provenance: Mapping[str, Any] | None = None,
) -> Workload:
    if profile not in {"amplified", "tool_order_negative"}:
        raise ValueError("profile must be amplified or tool_order_negative")
    if steps <= 0:
        raise ValueError("steps must be positive")
    selected = select_cross_repo_rows(rows, num_tasks)
    roles = tuple(AGENT_ROLES)
    orders_by_agent = {
        role: (
            TOOL_REGISTRY_ORDER
            if profile == "amplified"
            else _rotate_order(agent_index)
        )
        for agent_index, role in enumerate(roles)
    }
    tools_by_agent = {
        role: (tool_bundle_text(order), _encode(tokenizer, tool_bundle_text(order)))
        for role, order in orders_by_agent.items()
    }
    system_text = ""
    system_ids: tuple[int, ...] = ()
    for section_count in range(1, len(PUBLIC_RULE_SECTIONS) + 1):
        candidate_text = public_system_text(section_count)
        candidate_ids = _encode(tokenizer, candidate_text)
        if all(
            len(candidate_ids) + len(tool_ids) >= target_prefix_tokens
            for _, tool_ids in tools_by_agent.values()
        ):
            system_text, system_ids = candidate_text, candidate_ids
            break
    if not system_ids:
        raise ValueError(
            f"public rules and tools cannot reach target_prefix_tokens={target_prefix_tokens}"
        )

    public_by_agent = {}
    for role in roles:
        tools_text, tool_ids = tools_by_agent[role]
        public_by_agent[role] = (
            system_text,
            system_ids,
            tools_text,
            tool_ids,
            orders_by_agent[role],
        )

    requests: list[BenchmarkRequest] = []
    for task_index, row in enumerate(selected):
        instance_id = str(row["instance_id"])
        repo = str(row["repo"])
        base_commit = str(row["base_commit"])
        problem = str(row["problem_statement"])
        hints = str(row.get("hints_text") or "")
        repo_text = (
            f"<repository>\nname: {repo}\nbase_commit: {base_commit}\n"
            f"instance_id: {instance_id}\nproblem_statement:\n{problem}\n"
            f"hints:\n{hints}\n</repository>\n"
        )
        repo_ids = _encode(tokenizer, repo_text)
        for step_id in range(steps):
            for agent_index, role in enumerate(roles):
                system_text, system_ids, tools_text, tool_ids, order = public_by_agent[role]
                agent_id = f"{role}-{agent_index}"
                session_id = f"{instance_id}:{agent_id}"
                role_ids = _encode(
                    tokenizer,
                    f"<agent_role name={role}>\n{AGENT_ROLES[role]}\n</agent_role>\n",
                )
                prior = ""
                if step_id:
                    prior = (
                        "<prior_stage>\nThe previous stage inspected the issue and "
                        "recorded candidate files, invariants, and verification risks. "
                        "Continue without discarding that repository-specific context.\n"
                        "</prior_stage>\n"
                    )
                stage_ids = _encode(
                    tokenizer,
                    f"{prior}<stage step={step_id}>\n{AGENT_ROLES[role]} "
                    "Return one concise next action for this real issue.\n</stage>\n<assistant>\n",
                )
                total_len = (
                    len(system_ids)
                    + len(tool_ids)
                    + len(repo_ids)
                    + len(role_ids)
                    + len(stage_ids)
                )
                if total_len > max_input_tokens:
                    raise ValueError(
                        f"task {instance_id} prompt has {total_len} tokens, "
                        f"limit is {max_input_tokens}"
                    )
                prompt = _assemble_prompt(
                    (
                        _segment(
                            system_ids,
                            ContextType.SYSTEM,
                            SharingScope.GLOBAL,
                            "coding-agent-system:v1",
                        ),
                        _segment(
                            tool_ids,
                            ContextType.TOOL_DEFINITION,
                            SharingScope.TOOLSET,
                            content_fingerprint(tools_text, version="coding-tools:v1"),
                        ),
                        _segment(
                            repo_ids,
                            ContextType.REPOSITORY_CONTEXT,
                            SharingScope.REPOSITORY,
                            f"repo:{repo}@{base_commit}",
                        ),
                        _segment(
                            role_ids,
                            ContextType.SYSTEM,
                            SharingScope.AGENT,
                            f"agent:{agent_id}",
                        ),
                        _segment(
                            stage_ids,
                            ContextType.USER,
                            SharingScope.SESSION,
                            f"session:{session_id}",
                        ),
                    ),
                    AgentMetadata(agent_id, session_id, step_id, role),
                )
                requests.append(
                    BenchmarkRequest(
                        request_id=f"{profile}:{task_index}:{step_id}:{role}",
                        task_id=instance_id,
                        agent_id=agent_id,
                        session_id=session_id,
                        step_id=step_id,
                        prompt=prompt,
                    )
                )

    common_lengths = {
        role: len(public_by_agent[role][1]) + len(public_by_agent[role][3])
        for role in roles
    }
    workload_metadata = {
        "tokenizer": getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
        "max_input_tokens": max_input_tokens,
        "source": dict(source_provenance or {}),
        "selected_instance_ids": [str(row["instance_id"]) for row in selected],
        "selected_repositories": [str(row["repo"]) for row in selected],
        "steps": steps,
        "target_prefix_tokens": target_prefix_tokens,
        "common_prefix_tokens_by_agent": common_lengths,
        "tool_order_by_agent": {
            role: list(public_by_agent[role][4]) for role in roles
        },
    }
    return _finish_workload(profile, requests, workload_metadata)


def save_workload(workload: Workload, derived_root: Path) -> Path:
    output_dir = derived_root / f"{workload.profile}-{workload.workload_hash[:16]}"
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "trace.jsonl"
    write_trace(trace_path, workload.prompts)
    provenance = {
        "schema_version": workload.schema_version,
        "profile": workload.profile,
        "request_count": len(workload.requests),
        "workload_hash": workload.workload_hash,
        "trace_sha256": sha256_file(trace_path),
        "metadata": workload.metadata,
    }
    provenance_path = output_dir / "provenance.json"
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output_dir
