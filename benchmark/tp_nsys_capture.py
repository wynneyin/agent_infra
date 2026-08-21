#!/usr/bin/env python3
"""Minimal-overhead workload capture for Nsight Systems validation."""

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


def _barrier(device: torch.device) -> None:
    assert device.index is not None
    dist.barrier(device_ids=[device.index])


def _gather(value: dict[str, Any]) -> list[dict[str, Any]]:
    gathered: list[dict[str, Any] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, value)
    return [item for item in gathered if item is not None]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, required=True)
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--requests", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--baseline-repetitions", type=int, default=3)
    parser.add_argument("--memory-ratio", type=float, default=0.85)
    parser.add_argument("--output")
    args = parser.parse_args()

    from aios import LLM, SamplingParams

    llm = LLM(
        args.model,
        dtype=torch.bfloat16,
        tensor_parallel_size=args.tensor_parallel_size,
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

    baseline_samples = []
    expected_outputs = None
    for _ in range(args.baseline_repetitions):
        _barrier(llm.device)
        torch.cuda.synchronize(llm.device)
        started = time.perf_counter()
        outputs = llm.generate(prompts, sampling, max_running_reqs=args.requests)
        torch.cuda.synchronize(llm.device)
        elapsed = time.perf_counter() - started
        token_ids = [output["token_ids"] for output in outputs]
        if expected_outputs is None:
            expected_outputs = token_ids
        elif token_ids != expected_outputs:
            raise RuntimeError("Outputs changed across baseline repetitions")
        baseline_samples.append(
            max(
                float(item["wall_seconds"])
                for item in _gather(
                    {"rank": llm.tensor_parallel_rank, "wall_seconds": elapsed}
                )
            )
        )

    torch.cuda.profiler.start()
    _barrier(llm.device)
    torch.cuda.synchronize(llm.device)
    started = time.perf_counter()
    with torch.cuda.nvtx.range("tp_nsys_generation"):
        outputs = llm.generate(
            prompts,
            sampling,
            max_running_reqs=args.requests,
            collect_runtime_metrics=True,
        )
    torch.cuda.synchronize(llm.device)
    wall_seconds = time.perf_counter() - started
    torch.cuda.profiler.stop()
    token_ids = [output["token_ids"] for output in outputs]
    if token_ids != expected_outputs:
        raise RuntimeError("Nsight capture changed generated output")
    captured_ranks = _gather(
        {
            "rank": llm.tensor_parallel_rank,
            "wall_seconds": wall_seconds,
            "runtime_metrics": llm.last_generate_metrics(),
        }
    )
    result = {
        "schema_version": 1,
        "model": os.path.realpath(args.model),
        "tensor_parallel_size": args.tensor_parallel_size,
        "workload": {
            "prompt_tokens": args.prompt_tokens,
            "max_tokens": args.max_tokens,
            "requests": args.requests,
            "warmups": args.warmups,
            "baseline_repetitions": args.baseline_repetitions,
        },
        "baseline_critical_wall_seconds": {
            "p50": statistics.median(baseline_samples),
            "samples": baseline_samples,
        },
        "captured_ranks": captured_ranks,
        "outputs": expected_outputs,
        "nvtx_filter": "tp_nsys_generation",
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
                        "baseline_p50_seconds": result[
                            "baseline_critical_wall_seconds"
                        ]["p50"],
                        "captured_critical_wall_seconds": max(
                            item["wall_seconds"] for item in captured_ranks
                        ),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(payload)


if __name__ == "__main__":
    main()
