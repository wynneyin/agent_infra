"""Single-GPU benchmark for the persistent Agent Prefix KV cache.

This runner intentionally has no data-download or pytest dependency.  It uses
real repository text plus deterministic coding-tool schemas to build a long
shared prefix, then replays serial Agent requests through one loaded LLM.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Sequence

import torch

from agent_infra import (
    AgentMetadata,
    AgentPrompt,
    ContextSpan,
    ContextType,
    SharingScope,
)
from aios import LLM, SamplingParams


ROOT = Path(__file__).resolve().parents[1]


TOOLS = (
    {
        "name": "read_file",
        "description": "Read a UTF-8 source file with optional line bounds.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search",
        "description": "Search repository files for a regular expression.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "path": {"type": "string"},
                "glob": {"type": "string"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "apply_patch",
        "description": "Apply a bounded patch to files in the repository.",
        "parameters": {
            "type": "object",
            "properties": {"patch": {"type": "string"}},
            "required": ["patch"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_tests",
        "description": "Run a selected repository test command.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_seconds": {"type": "integer", "minimum": 1},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
)


TASKS = (
    "Inspect the prefix-cache admission path and identify one invariant to test.",
    "Review cache eviction accounting and propose a focused regression test.",
    "Trace how generated session tokens become eligible for later prefix reuse.",
    "Check scheduler cleanup when a request aborts during prefill.",
    "Explain how sharing domains prevent unauthorized cross-session KV reuse.",
    "Review page allocator ownership and look for double-free risks.",
    "Check whether cache metrics are measured as per-run deltas correctly.",
    "Inspect the greedy decode path and state how output parity should be tested.",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prefix-tokens", type=int, default=2048)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument(
        "--task-indices",
        default=None,
        help="Comma-separated TASKS indices; overrides --requests (diagnostics)",
    )
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--memory-ratio", type=float, default=0.5)
    parser.add_argument("--debug-topk", action="store_true")
    return parser.parse_args()


def _encode(tokenizer, text: str) -> tuple[int, ...]:
    return tuple(tokenizer.encode(text, add_special_tokens=False))


def _build_prompts(
    llm: LLM, *, target_prefix_tokens: int, task_indices: Sequence[int]
) -> tuple[AgentPrompt, ...]:
    if len(task_indices) < 2:
        raise ValueError("the workload must contain at least 2 requests")
    if any(index < 0 or index >= len(TASKS) for index in task_indices):
        raise ValueError(f"task indices must be between 0 and {len(TASKS) - 1}")

    tools_text = "<tools>\n" + json.dumps(
        TOOLS, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ) + "\n</tools>\n"
    tool_ids = _encode(llm.tokenizer, tools_text)
    if len(tool_ids) >= target_prefix_tokens:
        raise ValueError(
            f"--prefix-tokens={target_prefix_tokens} is too small for "
            f"the {len(tool_ids)}-token tool bundle"
        )

    source_text = "\n\n".join(
        (
            "You are a coding agent. Inspect before editing, preserve unrelated "
            "changes, keep patches bounded, and verify behavior with focused tests.",
            (ROOT / "README.md").read_text(encoding="utf-8"),
            (
                ROOT
                / "docs/superpowers/specs/2026-08-17-real-agent-cache-benchmark-design.md"
            ).read_text(encoding="utf-8"),
        )
    )
    system_budget = target_prefix_tokens - len(tool_ids)
    system_ids = _encode(llm.tokenizer, "<system>\n" + source_text)
    if len(system_ids) < system_budget:
        raise ValueError("repository text is too short for requested shared prefix")
    system_ids = system_ids[:system_budget]
    shared_ids = system_ids + tool_ids
    assert len(shared_ids) == target_prefix_tokens

    prompts = []
    for index, task_index in enumerate(task_indices):
        task = TASKS[task_index]
        tail_ids = _encode(
            llm.tokenizer,
            f"<task id={task_index}>\nRepository: agent_infra\n{task}\n<assistant>\n",
        )
        token_ids = shared_ids + tail_ids
        agent_id = f"agent-{index}"
        session_id = f"session-{index}"
        prompts.append(
            AgentPrompt(
                token_ids=token_ids,
                spans=(
                    ContextSpan(
                        0,
                        len(system_ids),
                        ContextType.SYSTEM,
                        SharingScope.GLOBAL,
                        "agent-infra-system:v1",
                    ),
                    ContextSpan(
                        len(system_ids),
                        len(shared_ids),
                        ContextType.TOOL_DEFINITION,
                        SharingScope.TOOLSET,
                        "agent-infra-tools:v1",
                    ),
                    ContextSpan(
                        len(shared_ids),
                        len(token_ids),
                        ContextType.USER,
                        SharingScope.SESSION,
                        f"session:{session_id}",
                    ),
                ),
                metadata=AgentMetadata(agent_id, session_id, 0, "act"),
            )
        )
    return tuple(prompts)


def _sync(device: torch.device) -> None:
    torch.cuda.synchronize(device)


def _run_requests(
    llm: LLM,
    prompts: Sequence[AgentPrompt],
    params: SamplingParams,
    *,
    cache_on: bool,
) -> tuple[list[float], list[tuple[int, ...]]]:
    latencies = []
    outputs = []
    for request_index, prompt in enumerate(prompts):
        request = [prompt] if cache_on else [list(prompt.token_ids)]
        llm._benchmark_request_label = {  # type: ignore[attr-defined]
            "cache_on": cache_on,
            "request_index": request_index,
        }
        _sync(llm.device)
        started = time.perf_counter()
        result = llm.generate(request, params)
        _sync(llm.device)
        latencies.append(time.perf_counter() - started)
        outputs.append(tuple(int(token) for token in result[0]["token_ids"]))
    return latencies, outputs


def _metric_delta(
    before: dict[str, int | float], after: dict[str, int | float]
) -> dict[str, int | float]:
    return {name: after[name] - before[name] for name in before}


def _nearest_rank(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def main() -> int:
    args = _parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    llm = LLM(
        args.model,
        device=args.device,
        max_running_reqs=1,
        memory_ratio=args.memory_ratio,
        enable_cuda_graph=False,
        enable_agent_prefix_cache=True,
        agent_cache_policy="lru",
    )
    try:
        topk_records: list[dict[str, object]] = []
        if args.debug_topk:
            original_sample = llm.engine.sampler.sample

            def recording_sample(logits, sample_args):
                label = getattr(llm, "_benchmark_request_label", None)
                if label is not None:
                    values, indices = torch.topk(logits[0].float(), k=5)
                    topk_records.append(
                        {
                            **label,
                            "token_ids": [int(item) for item in indices.tolist()],
                            "logits": [float(item) for item in values.tolist()],
                        }
                    )
                return original_sample(logits, sample_args)

            llm.engine.sampler.sample = recording_sample
        if args.task_indices is None:
            if args.requests > len(TASKS):
                raise ValueError(f"--requests must be at most {len(TASKS)}")
            task_indices = tuple(range(args.requests))
        else:
            task_indices = tuple(
                int(item.strip())
                for item in args.task_indices.split(",")
                if item.strip()
            )
        prompts = _build_prompts(
            llm,
            target_prefix_tokens=args.prefix_tokens,
            task_indices=task_indices,
        )
        params = SamplingParams(
            temperature=0.0,
            ignore_eos=True,
            max_tokens=args.max_tokens,
        )

        # Warm kernels without inserting anything into the Agent prefix index.
        warmup = [list(prompts[0].token_ids[:64])]
        for _ in range(2):
            llm.generate(warmup, params)
            _sync(llm.device)

        off_rounds: list[list[float]] = []
        on_rounds: list[list[float]] = []
        metric_totals: dict[str, int | float] | None = None
        outputs_identical = True
        mismatches: list[dict[str, object]] = []
        first_outputs_by_mode: dict[bool, list[tuple[int, ...]]] = {}
        outputs_stable_by_mode = {False: True, True: True}

        for repetition in range(args.repetitions):
            modes = (False, True) if repetition % 2 == 0 else (True, False)
            round_outputs: dict[bool, list[tuple[int, ...]]] = {}
            for cache_on in modes:
                llm.reset_prefix_cache()
                before = llm.prefix_cache_metrics()
                latencies, outputs = _run_requests(
                    llm, prompts, params, cache_on=cache_on
                )
                after = llm.prefix_cache_metrics()
                round_outputs[cache_on] = outputs
                if cache_on:
                    on_rounds.append(latencies)
                    delta = _metric_delta(before, after)
                    if metric_totals is None:
                        metric_totals = delta
                    else:
                        metric_totals = {
                            name: metric_totals[name] + delta[name]
                            for name in metric_totals
                        }
                else:
                    off_rounds.append(latencies)
                if cache_on not in first_outputs_by_mode:
                    first_outputs_by_mode[cache_on] = outputs
                else:
                    outputs_stable_by_mode[cache_on] &= (
                        first_outputs_by_mode[cache_on] == outputs
                    )
            for request_index, (off_output, on_output) in enumerate(
                zip(round_outputs[False], round_outputs[True], strict=True)
            ):
                if off_output == on_output:
                    continue
                outputs_identical = False
                mismatches.append(
                    {
                        "repetition": repetition,
                        "request_index": request_index,
                        "cache_off_token_ids": list(off_output),
                        "cache_on_token_ids": list(on_output),
                    }
                )

        assert metric_totals is not None
        off_samples = [value for round_ in off_rounds for value in round_]
        on_samples = [value for round_ in on_rounds for value in round_]
        off_totals = [sum(round_) for round_ in off_rounds]
        on_totals = [sum(round_) for round_ in on_rounds]
        cold_on_samples = [round_[0] for round_ in on_rounds]
        warm_on_samples = [value for round_ in on_rounds for value in round_[1:]]
        query_tokens = int(metric_totals["prefix_cache_query_tokens"])
        hit_tokens = int(metric_totals["prefix_cache_hit_tokens"])
        miss_tokens = int(metric_totals["prefix_cache_miss_tokens"])
        lookup_seconds = float(metric_totals["prefix_cache_lookup_seconds"])
        policy_seconds = float(metric_totals["prefix_cache_policy_seconds"])
        on_total_seconds = sum(on_samples)

        result = {
            "environment": {
                "device": torch.cuda.get_device_name(llm.device),
                "model": str(Path(args.model).resolve()),
                "torch": torch.__version__,
            },
            "workload": {
                "repetitions": args.repetitions,
                "requests_per_round": len(prompts),
                "task_indices": list(task_indices),
                "shared_prefix_tokens": args.prefix_tokens,
                "prompt_tokens_per_request": [
                    len(prompt.token_ids) for prompt in prompts
                ],
                "generated_tokens_per_request": args.max_tokens,
                "serial_agent_replay": True,
                "cuda_graph": False,
            },
            "correctness": {
                "outputs_identical": outputs_identical,
                "mismatch_count": len(mismatches),
                "first_mismatches": mismatches[:10],
                "cache_off_outputs_stable_across_rounds": outputs_stable_by_mode[
                    False
                ],
                "cache_on_outputs_stable_across_rounds": outputs_stable_by_mode[
                    True
                ],
            },
            "cache": {
                "query_tokens": query_tokens,
                "hit_tokens": hit_tokens,
                "miss_tokens": miss_tokens,
                "cross_agent_hit_tokens": int(
                    metric_totals["prefix_cache_cross_agent_hit_tokens"]
                ),
                "hit_ratio": hit_tokens / query_tokens,
                "effective_prefill_reduction": 1.0 - miss_tokens / query_tokens,
                "lookup_and_policy_overhead_ratio": (
                    lookup_seconds + policy_seconds
                )
                / on_total_seconds,
            },
            "latency_ms": {
                "cache_off_p50": statistics.median(off_samples) * 1000,
                "cache_off_p95": _nearest_rank(off_samples, 0.95) * 1000,
                "cache_on_p50": statistics.median(on_samples) * 1000,
                "cache_on_p95": _nearest_rank(on_samples, 0.95) * 1000,
                "cache_on_cold_p50": statistics.median(cold_on_samples) * 1000,
                "cache_on_warm_p50": statistics.median(warm_on_samples) * 1000,
            },
            "speedup": {
                "request_p50": statistics.median(off_samples)
                / statistics.median(on_samples),
                "end_to_end_median_round": statistics.median(off_totals)
                / statistics.median(on_totals),
            },
            "raw_round_total_ms": {
                "cache_off": [value * 1000 for value in off_totals],
                "cache_on": [value * 1000 for value in on_totals],
            },
        }
        if args.debug_topk:
            result["debug_topk"] = topk_records
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if outputs_identical and hit_tokens > 0 else 1
    finally:
        llm.close()


if __name__ == "__main__":
    raise SystemExit(main())
