#!/usr/bin/env python3
"""Profile TP communication by phase, collective, component, layer, and rank."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from tp_model_bench import _build_prompt


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * quantile))]


def _stats(values: list[float]) -> dict[str, float | list[float]]:
    return {
        "p50": statistics.median(values),
        "p95": _percentile(values, 0.95),
        "mean": statistics.mean(values),
        "min": min(values),
        "max": max(values),
        "samples": values,
    }


def _barrier(device: torch.device) -> None:
    if dist.is_initialized():
        assert device.index is not None
        dist.barrier(device_ids=[device.index])


def _gather(value: dict[str, Any]) -> list[dict[str, Any]]:
    if not dist.is_initialized():
        return [value]
    gathered: list[dict[str, Any] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, value)
    return [item for item in gathered if item is not None]


def _runtime_total(runtime: dict[str, int | float]) -> float:
    return (
        float(runtime["prefill_gpu_seconds"])
        + float(runtime["decode_gpu_seconds"])
        + float(runtime.get("control_gpu_seconds", 0.0))
    )


def _name_component(name: str) -> str:
    if name == "embedding":
        return "embedding_all_reduce"
    if name.startswith("attention_o."):
        return "attention_o_all_reduce"
    if name.startswith("mlp_down."):
        return "mlp_down_all_reduce"
    if name == "lm_head_logits":
        return "lm_head_all_gather"
    if name == "sampled_token":
        return "token_broadcast"
    return "other"


def _component_values(profile: dict[str, Any]) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    for name, values in profile["by_name"].items():
        component = _name_component(name)
        current = result.setdefault(
            component,
            {"gpu_seconds": 0.0, "calls": 0, "input_bytes": 0, "output_bytes": 0},
        )
        current["gpu_seconds"] += float(values["gpu_seconds"])
        current["calls"] += int(values["calls"])
        current["input_bytes"] += int(values["input_bytes"])
        current["output_bytes"] += int(values["output_bytes"])
    return result


def _summarize_profiled_repetitions(
    repetitions: list[dict[str, Any]], world_size: int
) -> dict[str, Any]:
    result: dict[str, Any] = {"ranks": {}}
    critical_wall = [
        max(float(rank["wall_seconds"]) for rank in repetition["ranks"])
        for repetition in repetitions
    ]
    result["critical_wall_seconds"] = _stats(critical_wall)

    for rank_index in range(world_size):
        rank_runs = [
            next(rank for rank in repetition["ranks"] if rank["rank"] == rank_index)
            for repetition in repetitions
        ]
        runtime_totals = [_runtime_total(run["runtime_metrics"]) for run in rank_runs]
        communication_totals = [
            float(run["communication_profile"]["total_gpu_seconds"])
            for run in rank_runs
        ]
        ratios = [
            communication / runtime
            for communication, runtime in zip(communication_totals, runtime_totals)
        ]
        rank_summary: dict[str, Any] = {
            "wall_seconds": _stats([float(run["wall_seconds"]) for run in rank_runs]),
            "runtime_gpu_seconds": _stats(runtime_totals),
            "communication_gpu_seconds": _stats(communication_totals),
            "communication_fraction": _stats(ratios),
            "non_communication_gpu_seconds": _stats(
                [
                    max(0.0, runtime - communication)
                    for runtime, communication in zip(
                        runtime_totals, communication_totals
                    )
                ]
            ),
            "phases": {},
            "operations": {},
            "components": {},
            "layers": {},
        }
        for phase in ("prefill", "decode"):
            runtime_values = [
                float(run["runtime_metrics"][f"{phase}_gpu_seconds"])
                for run in rank_runs
            ]
            communication_values = [
                float(
                    run["communication_profile"]["by_phase"]
                    .get(phase, {})
                    .get("gpu_seconds", 0.0)
                )
                for run in rank_runs
            ]
            rank_summary["phases"][phase] = {
                "runtime_gpu_seconds": _stats(runtime_values),
                "communication_gpu_seconds": _stats(communication_values),
                "communication_fraction": _stats(
                    [
                        communication / runtime if runtime > 0.0 else 0.0
                        for communication, runtime in zip(
                            communication_values, runtime_values
                        )
                    ]
                ),
            }
        operation_names = sorted(
            {
                operation
                for run in rank_runs
                for operation in run["communication_profile"]["by_operation"]
            }
        )
        for operation in operation_names:
            timings = [
                float(
                    run["communication_profile"]["by_operation"]
                    .get(operation, {})
                    .get("gpu_seconds", 0.0)
                )
                for run in rank_runs
            ]
            first = rank_runs[0]["communication_profile"]["by_operation"][operation]
            rank_summary["operations"][operation] = {
                "gpu_seconds": _stats(timings),
                "calls_per_generation": int(first["calls"]),
                "input_bytes_per_generation": int(first["input_bytes"]),
                "output_bytes_per_generation": int(first["output_bytes"]),
            }
        component_runs = [
            _component_values(run["communication_profile"]) for run in rank_runs
        ]
        component_names = sorted(
            {component for components in component_runs for component in components}
        )
        for component in component_names:
            timings = [
                float(components.get(component, {}).get("gpu_seconds", 0.0))
                for components in component_runs
            ]
            first = component_runs[0][component]
            rank_summary["components"][component] = {
                "gpu_seconds": _stats(timings),
                "share_of_communication": _stats(
                    [
                        timing / total if total > 0.0 else 0.0
                        for timing, total in zip(timings, communication_totals)
                    ]
                ),
                "calls_per_generation": int(first["calls"]),
                "input_bytes_per_generation": int(first["input_bytes"]),
                "output_bytes_per_generation": int(first["output_bytes"]),
            }
        layer_names = sorted(
            {
                name
                for run in rank_runs
                for name in run["communication_profile"]["by_name"]
                if name.startswith(("attention_o.", "mlp_down."))
            }
        )
        for name in layer_names:
            timings = [
                float(run["communication_profile"]["by_name"][name]["gpu_seconds"])
                for run in rank_runs
            ]
            phase_timings = {}
            for phase in ("prefill", "decode"):
                phase_timings[phase] = _stats(
                    [
                        float(
                            run["communication_profile"]["by_phase_and_name"][phase][
                                name
                            ]["gpu_seconds"]
                        )
                        for run in rank_runs
                    ]
                )
            rank_summary["layers"][name] = {
                "gpu_seconds": _stats(timings),
                "phases": phase_timings,
            }
        result["ranks"][str(rank_index)] = rank_summary
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--requests", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--baseline-repetitions", type=int, default=5)
    parser.add_argument("--profile-repetitions", type=int, default=5)
    parser.add_argument("--memory-ratio", type=float, default=0.85)
    parser.add_argument("--include-calls", action="store_true")
    parser.add_argument("--cuda-profiler-capture", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if args.cuda_profiler_capture and args.profile_repetitions != 1:
        raise SystemExit("--cuda-profiler-capture requires --profile-repetitions=1")
    tp_size = args.tensor_parallel_size or int(os.environ.get("WORLD_SIZE", "1"))

    from aios import LLM, SamplingParams

    llm = LLM(
        args.model,
        dtype=torch.bfloat16,
        tensor_parallel_size=tp_size,
        kv_cache_dtype="bf16",
        memory_ratio=args.memory_ratio,
        max_running_reqs=args.requests,
        enable_cuda_graph=False,
        enable_agent_prefix_cache=False,
    )
    prompts = [
        _build_prompt(llm.tokenizer, args.prompt_tokens, request_id)
        for request_id in range(args.requests)
    ]
    sampling = SamplingParams(
        temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True
    )
    for _ in range(args.warmups):
        llm.generate(prompts, sampling, max_running_reqs=args.requests)

    baseline_repetitions = []
    expected_outputs: list[list[int]] | None = None
    for repetition in range(args.baseline_repetitions):
        _barrier(llm.device)
        torch.cuda.synchronize(llm.device)
        started = time.perf_counter()
        outputs = llm.generate(prompts, sampling, max_running_reqs=args.requests)
        torch.cuda.synchronize(llm.device)
        wall_seconds = time.perf_counter() - started
        token_ids = [output["token_ids"] for output in outputs]
        if expected_outputs is None:
            expected_outputs = token_ids
        elif token_ids != expected_outputs:
            raise RuntimeError("Baseline outputs changed across repetitions")
        baseline_repetitions.append(
            {
                "repetition": repetition,
                "ranks": _gather(
                    {
                        "rank": llm.tensor_parallel_rank,
                        "wall_seconds": wall_seconds,
                    }
                ),
            }
        )

    profiled_repetitions = []
    for repetition in range(args.profile_repetitions):
        _barrier(llm.device)
        torch.cuda.synchronize(llm.device)
        if args.cuda_profiler_capture:
            torch.cuda.profiler.start()
            _barrier(llm.device)
            torch.cuda.synchronize(llm.device)
        started = time.perf_counter()
        with torch.cuda.nvtx.range("tp_profile_generation"):
            outputs = llm.generate(
                prompts,
                sampling,
                max_running_reqs=args.requests,
                collect_runtime_metrics=True,
                collect_communication_metrics=True,
                include_communication_calls=args.include_calls,
            )
        torch.cuda.synchronize(llm.device)
        wall_seconds = time.perf_counter() - started
        if args.cuda_profiler_capture:
            torch.cuda.profiler.stop()
        token_ids = [output["token_ids"] for output in outputs]
        if token_ids != expected_outputs:
            raise RuntimeError("Profiled output differs from unprofiled output")
        profiled_repetitions.append(
            {
                "repetition": repetition,
                "ranks": _gather(
                    {
                        "rank": llm.tensor_parallel_rank,
                        "wall_seconds": wall_seconds,
                        "runtime_metrics": llm.last_generate_metrics(),
                        "communication_profile": llm.last_communication_profile(),
                    }
                ),
            }
        )

    baseline_critical = [
        max(float(rank["wall_seconds"]) for rank in repetition["ranks"])
        for repetition in baseline_repetitions
    ]
    profiled_summary = _summarize_profiled_repetitions(profiled_repetitions, tp_size)
    baseline_summary = _stats(baseline_critical)
    profiled_wall = profiled_summary["critical_wall_seconds"]
    result = {
        "schema_version": 1,
        "measurement": "cuda_event_collective_profile",
        "model": os.path.realpath(args.model),
        "tensor_parallel_size": tp_size,
        "devices": _gather(
            {
                "rank": llm.tensor_parallel_rank,
                "name": torch.cuda.get_device_name(llm.device),
                "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(
                    llm.device
                ),
            }
        ),
        "workload": {
            "prompt_tokens": args.prompt_tokens,
            "max_tokens": args.max_tokens,
            "requests": args.requests,
            "warmups": args.warmups,
            "baseline_repetitions": args.baseline_repetitions,
            "profile_repetitions": args.profile_repetitions,
            "memory_ratio": args.memory_ratio,
        },
        "outputs": expected_outputs,
        "baseline": {
            "critical_wall_seconds": baseline_summary,
            "repetitions": baseline_repetitions,
        },
        "profiled": {
            "summary": profiled_summary,
            "instrumentation_wall_overhead_fraction": (
                float(profiled_wall["p50"]) / float(baseline_summary["p50"]) - 1.0
            ),
            "repetitions": profiled_repetitions,
        },
        "methodology": {
            "communication_timer": "CUDA events around synchronous torch.distributed collectives",
            "runtime_timer": "CUDA events around each full Engine.forward_batch",
            "communication_fraction_denominator": "prefill + decode Engine GPU critical-path seconds",
            "payload_bytes": "logical local tensor bytes; not PCIe/NVLink hardware counters",
            "overlap": "none in TP V1; collectives are inline on the model execution dependency chain",
        },
    }
    is_rank_zero = llm.tensor_parallel_rank == 0
    llm.close()
    if is_rank_zero:
        payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
        if args.output:
            Path(args.output).write_text(payload + "\n")
            print(
                json.dumps(
                    {
                        "output": os.path.realpath(args.output),
                        "baseline_p50_seconds": baseline_summary["p50"],
                        "profiled_p50_seconds": profiled_wall["p50"],
                        "instrumentation_wall_overhead_fraction": result["profiled"][
                            "instrumentation_wall_overhead_fraction"
                        ],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(payload)


if __name__ == "__main__":
    main()
