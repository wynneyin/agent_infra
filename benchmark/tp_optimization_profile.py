#!/usr/bin/env python3
"""Profile FP8 KV and hierarchical Agent Prefix Cache under tensor parallelism."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.distributed as dist

from agent_infra import (
    AgentMetadata,
    AgentPrompt,
    ContextSpan,
    ContextType,
    SharingScope,
)
from aios import LLM, SamplingParams


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--kv-scale-path", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--prefix-tokens", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--baseline-repetitions", type=int, default=3)
    parser.add_argument("--profile-repetitions", type=int, default=3)
    parser.add_argument("--memory-ratio", type=float, default=0.72)
    parser.add_argument("--cache-max-tokens", type=int, default=8192)
    parser.add_argument("--include-calls", action="store_true")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _barrier(device: torch.device) -> None:
    if dist.is_initialized():
        assert device.index is not None
        dist.barrier(device_ids=[device.index])


def _gather(value: Any) -> list[Any]:
    if not dist.is_initialized():
        return [value]
    gathered: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, value)
    return gathered


def _stats(values: Sequence[float]) -> dict[str, Any]:
    ordered = sorted(float(value) for value in values)
    p95_index = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return {
        "p50": statistics.median(ordered),
        "p95": ordered[p95_index],
        "mean": statistics.mean(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "samples": list(values),
    }


def _metric_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    return {name: after[name] - before[name] for name in before}


def _fit_segment(tokenizer, seed: str, length: int) -> tuple[int, ...]:
    body = tokenizer.encode(seed, add_special_tokens=False)
    if not body:
        raise RuntimeError("tokenizer produced an empty benchmark segment")
    return tuple((body * ((length + len(body) - 1) // len(body)))[:length])


def _make_prompt(
    *,
    system_ids: tuple[int, ...],
    tool_ids: tuple[int, ...],
    repo_ids: tuple[int, ...],
    tail_ids: tuple[int, ...],
    tool_domain: str,
    repo_domain: str,
    agent_id: str,
    session_id: str,
    step_id: int,
) -> AgentPrompt:
    system_end = len(system_ids)
    tool_end = system_end + len(tool_ids)
    repo_end = tool_end + len(repo_ids)
    token_ids = system_ids + tool_ids + repo_ids + tail_ids
    return AgentPrompt(
        token_ids=token_ids,
        spans=(
            ContextSpan(
                0,
                system_end,
                ContextType.SYSTEM,
                SharingScope.GLOBAL,
                "aios-system:v1",
            ),
            ContextSpan(
                system_end,
                tool_end,
                ContextType.TOOL_DEFINITION,
                SharingScope.TOOLSET,
                tool_domain,
            ),
            ContextSpan(
                tool_end,
                repo_end,
                ContextType.REPOSITORY_CONTEXT,
                SharingScope.REPOSITORY,
                repo_domain,
            ),
            ContextSpan(
                repo_end,
                len(token_ids),
                ContextType.USER,
                SharingScope.SESSION,
                f"session:{session_id}",
            ),
        ),
        metadata=AgentMetadata(agent_id, session_id, step_id, "act"),
    )


def _build_workload(llm: LLM, prefix_tokens: int) -> list[dict[str, Any]]:
    if prefix_tokens < 256:
        raise ValueError("--prefix-tokens must be at least 256")
    system_len = prefix_tokens // 2
    tool_len = prefix_tokens // 4
    repo_len = prefix_tokens - system_len - tool_len
    tokenizer = llm.tokenizer
    system = _fit_segment(
        tokenizer,
        "You are an AIOS coding agent. Inspect state, use tools safely, preserve "
        "unrelated changes, and verify every inference-engine optimization. ",
        system_len,
    )
    tool_a = _fit_segment(
        tokenizer,
        "Toolset alpha: read_file search apply_patch run_tests profile_cuda. ",
        tool_len,
    )
    tool_b = _fit_segment(
        tokenizer,
        "Toolset beta: browse query_database execute_sql render_dashboard. ",
        tool_len,
    )
    repo_a = _fit_segment(
        tokenizer,
        "Repository agent_infra implements paged KV cache scheduling tensor "
        "parallel inference and semantic prompt sharing. ",
        repo_len,
    )
    repo_b = _fit_segment(
        tokenizer,
        "Repository analytics_service implements streaming ingestion feature "
        "aggregation alerting and report generation. ",
        repo_len,
    )

    def tail(label: str) -> tuple[int, ...]:
        return _fit_segment(
            tokenizer,
            f"Request {label}: inspect the implementation and report one invariant. ",
            48,
        )

    first = _make_prompt(
        system_ids=system,
        tool_ids=tool_a,
        repo_ids=repo_a,
        tail_ids=tail("A0"),
        tool_domain="tools:alpha",
        repo_domain="repo:agent_infra",
        agent_id="agent-a",
        session_id="session-a",
        step_id=0,
    )
    return [
        {"label": "cold", "prompt": first},
        {
            "label": "same_session_replay",
            "prompt": AgentPrompt(
                token_ids=first.token_ids,
                spans=first.spans,
                metadata=AgentMetadata("agent-a", "session-a", 1, "act"),
            ),
        },
        {
            "label": "cross_agent_same_stack",
            "prompt": _make_prompt(
                system_ids=system,
                tool_ids=tool_a,
                repo_ids=repo_a,
                tail_ids=tail("B0"),
                tool_domain="tools:alpha",
                repo_domain="repo:agent_infra",
                agent_id="agent-b",
                session_id="session-b",
                step_id=0,
            ),
        },
        {
            "label": "cross_toolset_system_only",
            "prompt": _make_prompt(
                system_ids=system,
                tool_ids=tool_b,
                repo_ids=repo_b,
                tail_ids=tail("C0"),
                tool_domain="tools:beta",
                repo_domain="repo:analytics_service",
                agent_id="agent-c",
                session_id="session-c",
                step_id=0,
            ),
        },
        {
            "label": "return_to_hot_stack",
            "prompt": _make_prompt(
                system_ids=system,
                tool_ids=tool_a,
                repo_ids=repo_a,
                tail_ids=tail("D0"),
                tool_domain="tools:alpha",
                repo_domain="repo:agent_infra",
                agent_id="agent-d",
                session_id="session-d",
                step_id=0,
            ),
        },
        {
            "label": "second_same_session_replay",
            "prompt": AgentPrompt(
                token_ids=first.token_ids,
                spans=first.spans,
                metadata=AgentMetadata("agent-a", "session-a", 2, "act"),
            ),
        },
    ]


def _run_sequence(
    llm: LLM,
    workload: Sequence[dict[str, Any]],
    sampling: SamplingParams,
    *,
    cache_mode: str,
    profiled: bool,
    include_calls: bool,
) -> dict[str, Any]:
    if cache_mode != "off":
        llm.set_prefix_cache_policy(cache_mode)
    else:
        llm.reset_prefix_cache()
    metrics_before = llm.prefix_cache_metrics()
    rank_requests = []
    outputs = []
    for item in workload:
        agent_prompt = item["prompt"]
        prompt = [list(agent_prompt.token_ids)] if cache_mode == "off" else [agent_prompt]
        _barrier(llm.device)
        torch.cuda.synchronize(llm.device)
        started = time.perf_counter()
        generated = llm.generate(
            prompt,
            sampling,
            max_running_reqs=1,
            collect_runtime_metrics=profiled,
            collect_communication_metrics=profiled,
            include_communication_calls=include_calls,
        )
        torch.cuda.synchronize(llm.device)
        wall_seconds = time.perf_counter() - started
        outputs.append([int(token) for token in generated[0]["token_ids"]])
        record: dict[str, Any] = {
            "label": item["label"],
            "wall_seconds": wall_seconds,
        }
        if profiled:
            record["runtime_metrics"] = llm.last_generate_metrics()
            record["communication_profile"] = llm.last_communication_profile()
        rank_requests.append(record)
    metrics_after = llm.prefix_cache_metrics()
    return {
        "rank": llm.tensor_parallel_rank,
        "requests": rank_requests,
        "outputs": outputs,
        "cache_metrics": _metric_delta(metrics_before, metrics_after),
        "cache_state": llm.prefix_cache_state(),
        "kv_metrics": llm.kv_cache_metrics(),
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(llm.device),
    }


def _critical_requests(repetition: dict[str, Any]) -> list[dict[str, Any]]:
    ranks = repetition["ranks"]
    result = []
    for request_index in range(len(ranks[0]["requests"])):
        rank_records = [rank["requests"][request_index] for rank in ranks]
        critical = max(rank_records, key=lambda item: float(item["wall_seconds"]))
        result.append(
            {
                "label": critical["label"],
                "wall_seconds": max(float(item["wall_seconds"]) for item in rank_records),
                "ranks": rank_records,
            }
        )
    return result


def _summarize(
    baseline: Sequence[dict[str, Any]], profiled: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    baseline_critical = [_critical_requests(item) for item in baseline]
    profiled_critical = [_critical_requests(item) for item in profiled]
    labels = [item["label"] for item in baseline_critical[0]]
    per_request: dict[str, Any] = {}
    for request_index, label in enumerate(labels):
        baseline_walls = [
            repetition[request_index]["wall_seconds"]
            for repetition in baseline_critical
        ]
        profiled_walls = [
            repetition[request_index]["wall_seconds"]
            for repetition in profiled_critical
        ]
        rank_summaries = {}
        for rank_index in range(len(profiled[0]["ranks"])):
            records = [
                repetition["ranks"][rank_index]["requests"][request_index]
                for repetition in profiled
            ]
            runtime = [
                float(record["runtime_metrics"]["prefill_gpu_seconds"])
                + float(record["runtime_metrics"]["decode_gpu_seconds"])
                + float(record["runtime_metrics"].get("control_gpu_seconds", 0.0))
                for record in records
            ]
            communication = [
                float(record["communication_profile"]["total_gpu_seconds"])
                for record in records
            ]
            rank_summaries[str(rank_index)] = {
                "runtime_gpu_seconds": _stats(runtime),
                "communication_gpu_seconds": _stats(communication),
                "non_communication_gpu_seconds": _stats(
                    [max(0.0, run - comm) for run, comm in zip(runtime, communication)]
                ),
                "communication_fraction": _stats(
                    [comm / run if run else 0.0 for run, comm in zip(runtime, communication)]
                ),
                "prefill_gpu_seconds": _stats(
                    [float(record["runtime_metrics"]["prefill_gpu_seconds"]) for record in records]
                ),
                "decode_gpu_seconds": _stats(
                    [float(record["runtime_metrics"]["decode_gpu_seconds"]) for record in records]
                ),
                "control_gpu_seconds": _stats(
                    [
                        float(
                            record["runtime_metrics"].get(
                                "control_gpu_seconds", 0.0
                            )
                        )
                        for record in records
                    ]
                ),
                "prefill_tokens": int(records[0]["runtime_metrics"]["prefill_tokens"]),
                "decode_tokens": int(records[0]["runtime_metrics"]["decode_tokens"]),
                "collective_calls": int(records[0]["communication_profile"]["total_calls"]),
                "collective_input_bytes": int(
                    records[0]["communication_profile"]["total_input_bytes"]
                ),
                "by_phase": {
                    phase: {
                        "gpu_seconds": _stats(
                            [
                                float(
                                    record["communication_profile"]["by_phase"]
                                    .get(phase, {})
                                    .get("gpu_seconds", 0.0)
                                )
                                for record in records
                            ]
                        )
                    }
                    for phase in ("prefill", "decode", "control")
                },
                "by_operation": {
                    operation: {
                        "gpu_seconds": _stats(
                            [
                                float(
                                    record["communication_profile"]["by_operation"]
                                    .get(operation, {})
                                    .get("gpu_seconds", 0.0)
                                )
                                for record in records
                            ]
                        ),
                        "calls": int(
                            records[0]["communication_profile"]["by_operation"]
                            .get(operation, {})
                            .get("calls", 0)
                        ),
                    }
                    for operation in ("all_reduce", "all_gather", "broadcast")
                },
            }
        per_request[label] = {
            "baseline_critical_wall_seconds": _stats(baseline_walls),
            "profiled_critical_wall_seconds": _stats(profiled_walls),
            "ranks": rank_summaries,
        }

    baseline_totals = [
        sum(float(request["wall_seconds"]) for request in repetition)
        for repetition in baseline_critical
    ]
    profiled_totals = [
        sum(float(request["wall_seconds"]) for request in repetition)
        for repetition in profiled_critical
    ]
    manual_model: dict[str, Any] = {"formula": "host_gap + compute + multiplier * communication"}
    for multiplier in (0.0, 0.25, 0.5, 0.75, 1.0):
        estimates = []
        for repetition in profiled_critical:
            sequence_total = 0.0
            for request in repetition:
                rank_estimates = []
                for rank in request["ranks"]:
                    runtime = (
                        float(rank["runtime_metrics"]["prefill_gpu_seconds"])
                        + float(rank["runtime_metrics"]["decode_gpu_seconds"])
                        + float(
                            rank["runtime_metrics"].get("control_gpu_seconds", 0.0)
                        )
                    )
                    communication = float(
                        rank["communication_profile"]["total_gpu_seconds"]
                    )
                    compute = max(0.0, runtime - communication)
                    host_gap = max(0.0, float(rank["wall_seconds"]) - runtime)
                    rank_estimates.append(host_gap + compute + multiplier * communication)
                sequence_total += max(rank_estimates)
            estimates.append(sequence_total)
        manual_model[f"communication_multiplier_{multiplier:.2f}"] = _stats(estimates)

    first_profile = profiled[0]["ranks"][0]
    cache_metrics = first_profile["cache_metrics"]
    query_tokens = int(cache_metrics["prefix_cache_query_tokens"])
    hit_tokens = int(cache_metrics["prefix_cache_hit_tokens"])
    return {
        "baseline_sequence_wall_seconds": _stats(baseline_totals),
        "profiled_sequence_wall_seconds": _stats(profiled_totals),
        "instrumentation_wall_overhead_fraction": (
            statistics.median(profiled_totals) / statistics.median(baseline_totals) - 1.0
        ),
        "per_request": per_request,
        "cache": {
            "query_tokens": query_tokens,
            "hit_tokens": hit_tokens,
            "miss_tokens": int(cache_metrics["prefix_cache_miss_tokens"]),
            "cross_agent_hit_tokens": int(
                cache_metrics["prefix_cache_cross_agent_hit_tokens"]
            ),
            "hit_ratio": hit_tokens / query_tokens if query_tokens else 0.0,
            "state": first_profile["cache_state"],
        },
        "kv": first_profile["kv_metrics"],
        "manual_communication_model": manual_model,
    }


def _run_configuration(
    llm: LLM,
    workload: Sequence[dict[str, Any]],
    sampling: SamplingParams,
    *,
    cache_mode: str,
    warmups: int,
    baseline_repetitions: int,
    profile_repetitions: int,
    include_calls: bool,
) -> dict[str, Any]:
    for _ in range(warmups):
        _run_sequence(
            llm,
            workload[:1],
            sampling,
            cache_mode=cache_mode,
            profiled=False,
            include_calls=False,
        )
    baseline = []
    expected_outputs = None
    for repetition in range(baseline_repetitions):
        local = _run_sequence(
            llm,
            workload,
            sampling,
            cache_mode=cache_mode,
            profiled=False,
            include_calls=False,
        )
        if expected_outputs is None:
            expected_outputs = local["outputs"]
        elif local["outputs"] != expected_outputs:
            raise RuntimeError(f"outputs changed in {cache_mode} baseline repetitions")
        baseline.append({"repetition": repetition, "ranks": _gather(local)})
    profiled = []
    for repetition in range(profile_repetitions):
        local = _run_sequence(
            llm,
            workload,
            sampling,
            cache_mode=cache_mode,
            profiled=True,
            include_calls=include_calls,
        )
        if local["outputs"] != expected_outputs:
            raise RuntimeError(f"profiled outputs differ in {cache_mode}")
        profiled.append({"repetition": repetition, "ranks": _gather(local)})
    return {
        "cache_mode": cache_mode,
        "outputs": expected_outputs,
        "summary": _summarize(baseline, profiled),
        "baseline_repetitions": baseline,
        "profiled_repetitions": profiled,
    }


def _correctness(configurations: dict[str, Any]) -> dict[str, Any]:
    reference = configurations["bf16_off"]["outputs"]
    reference_flat = [token for request in reference for token in request]
    result = {}
    for name, configuration in configurations.items():
        candidate = configuration["outputs"]
        candidate_flat = [token for request in candidate for token in request]
        exact_tokens = sum(
            left == right for left, right in zip(reference_flat, candidate_flat)
        )
        result[name] = {
            "exact_request_fraction": sum(
                left == right for left, right in zip(reference, candidate)
            )
            / len(reference),
            "exact_token_fraction": exact_tokens / len(reference_flat),
            "reference_token_count": len(reference_flat),
        }
    return result


def main() -> None:
    args = _parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    tp_size = args.tensor_parallel_size or int(os.environ.get("WORLD_SIZE", "1"))
    owns_process_group = False
    if tp_size > 1 and not dist.is_initialized():
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        owns_process_group = True
    configurations: dict[str, Any] = {}
    devices = None
    workload_description = None
    for dtype_name in ("bf16", "fp8_e4m3"):
        llm = LLM(
            args.model,
            dtype=torch.bfloat16,
            tensor_parallel_size=tp_size,
            kv_cache_dtype=dtype_name,
            kv_scale_path=args.kv_scale_path if dtype_name == "fp8_e4m3" else None,
            memory_ratio=args.memory_ratio,
            max_running_reqs=1,
            enable_cuda_graph=False,
            enable_agent_prefix_cache=True,
            agent_cache_policy="lru",
            agent_cache_max_tokens=args.cache_max_tokens,
            verify_tensor_parallel_prefix_cache=True,
        )
        try:
            workload = _build_workload(llm, args.prefix_tokens)
            sampling = SamplingParams(
                temperature=0.0,
                max_tokens=args.max_tokens,
                ignore_eos=True,
            )
            if devices is None:
                devices = _gather(
                    {
                        "rank": llm.tensor_parallel_rank,
                        "name": torch.cuda.get_device_name(llm.device),
                        "pcie_peer_access": bool(
                            torch.cuda.can_device_access_peer(0, 1)
                            if torch.cuda.device_count() > 1
                            else False
                        ),
                    }
                )
                workload_description = [
                    {
                        "label": item["label"],
                        "prompt_tokens": len(item["prompt"].token_ids),
                        "spans": [
                            {
                                "tokens": span.end_token - span.start_token,
                                "context_type": span.context_type.value,
                                "sharing_scope": span.sharing_scope.value,
                                "sharing_domain": span.sharing_domain,
                            }
                            for span in item["prompt"].spans
                        ],
                    }
                    for item in workload
                ]
            for cache_mode in ("off", "lru", "agent_aware"):
                key = f"{'fp8' if dtype_name == 'fp8_e4m3' else 'bf16'}_{cache_mode}"
                configurations[key] = _run_configuration(
                    llm,
                    workload,
                    sampling,
                    cache_mode=cache_mode,
                    warmups=args.warmups,
                    baseline_repetitions=args.baseline_repetitions,
                    profile_repetitions=args.profile_repetitions,
                    include_calls=args.include_calls,
                )
                configurations[key]["kv_cache_dtype"] = dtype_name
        finally:
            is_rank_zero = llm.tensor_parallel_rank == 0
            llm.close()
            del llm
            gc.collect()
            torch.cuda.empty_cache()
            _barrier(torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}"))

    result = {
        "schema_version": 1,
        "measurement": "real_gpu_tp_optimization_ablation",
        "model": os.path.realpath(args.model),
        "tensor_parallel_size": tp_size,
        "devices": devices,
        "workload": {
            "hierarchy": workload_description,
            "shared_prefix_tokens": args.prefix_tokens,
            "generated_tokens_per_request": args.max_tokens,
            "requests_per_sequence": len(workload_description or []),
            "baseline_repetitions": args.baseline_repetitions,
            "profile_repetitions": args.profile_repetitions,
            "cache_max_tokens": args.cache_max_tokens,
            "prefix_state_guard": True,
        },
        "configurations": configurations,
        "correctness": _correctness(configurations),
        "methodology": {
            "wall_timer": "perf_counter around generate plus device synchronization",
            "runtime_timer": "CUDA events around each TP schedule guard plus Engine.forward_batch, and a separate final state-guard control span",
            "communication_timer": "CUDA events around every inline collective",
            "compute_definition": "guarded batch/control CUDA span minus every profiled collective; CPU fingerprint/hash time remains in host_gap",
            "communication_payload": "logical local tensor bytes, not link counters",
            "manual_model": "per rank host_gap + compute + multiplier * measured communication; request latency is max rank",
            "overlap": "none; Tensor Parallel V1 collectives are synchronous on the execution dependency chain",
        },
    }
    if is_rank_zero:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        )
        concise = {
            name: {
                "wall_ms": value["summary"]["baseline_sequence_wall_seconds"]["p50"]
                * 1000,
                "hit_ratio": value["summary"]["cache"]["hit_ratio"],
                "kv_bytes_per_token": value["summary"]["kv"]["kv_bytes_per_token"],
            }
            for name, value in configurations.items()
        }
        print(json.dumps({"output": str(output.resolve()), "summary": concise}, indent=2))
    if owns_process_group:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
