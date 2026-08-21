#!/usr/bin/env python3
"""Run one real Qwen3 tensor-parallel generation under torchrun."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import torch
import torch.distributed as dist


BASE_TEXT = """
You are reviewing a production inference engine that uses tensor parallelism.
Explain why column-parallel QKV projections are paired with row-parallel output
projections, and identify the collective communication required between them.
Keep the answer concise and technically precise.
""".strip()


def _build_prompt(tokenizer, target_tokens: int, request_id: int) -> list[int]:
    body = tokenizer.encode(BASE_TEXT, add_special_tokens=False)
    suffix = tokenizer.encode(
        f"\nRequest {request_id}: discuss sharding correctness and synchronization.",
        add_special_tokens=False,
    )
    keep = max(1, target_tokens - len(suffix))
    repeated = (body * ((keep + len(body) - 1) // len(body)))[:keep]
    return repeated + suffix


def _gather_rank_stats(stats: dict[str, Any]) -> list[dict[str, Any]]:
    if not dist.is_initialized():
        return [stats]
    gathered: list[dict[str, Any] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, stats)
    return [item for item in gathered if item is not None]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--requests", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--memory-ratio", type=float, default=0.9)
    parser.add_argument("--kv-cache-dtype", default="bf16")
    parser.add_argument("--kv-scale-path")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    tp_size = args.tensor_parallel_size or int(os.environ.get("WORLD_SIZE", "1"))

    from aios import LLM, SamplingParams

    torch.cuda.reset_peak_memory_stats()
    load_started = time.perf_counter()
    llm = LLM(
        args.model,
        dtype=torch.bfloat16,
        tensor_parallel_size=tp_size,
        kv_cache_dtype=args.kv_cache_dtype,
        kv_scale_path=args.kv_scale_path,
        memory_ratio=args.memory_ratio,
        max_running_reqs=args.requests,
        enable_cuda_graph=False,
        enable_agent_prefix_cache=False,
    )
    torch.cuda.synchronize(llm.device)
    load_seconds = time.perf_counter() - load_started
    prompts = [
        _build_prompt(llm.tokenizer, args.prompt_tokens, request_id)
        for request_id in range(args.requests)
    ]
    sampling = SamplingParams(
        temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True
    )

    for _ in range(args.warmups):
        llm.generate(
            prompts,
            sampling,
            max_running_reqs=args.requests,
        )
    if dist.is_initialized():
        assert llm.device.index is not None
        dist.barrier(device_ids=[llm.device.index])
    torch.cuda.synchronize(llm.device)

    started = time.perf_counter()
    outputs = llm.generate(
        prompts,
        sampling,
        max_running_reqs=args.requests,
        collect_runtime_metrics=True,
    )
    torch.cuda.synchronize(llm.device)
    latency_seconds = time.perf_counter() - started

    rank_stats = _gather_rank_stats(
        {
            "rank": llm.tensor_parallel_rank,
            "device": torch.cuda.get_device_name(llm.device),
            "load_seconds": load_seconds,
            "latency_seconds": latency_seconds,
            "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(llm.device),
            "model_memory_bytes": llm.kv_cache_metrics()["model_memory_bytes_per_rank"],
            "kv_allocated_bytes": llm.kv_cache_metrics()["kv_allocated_bytes"],
        }
    )
    result = {
        "schema_version": 1,
        "model": os.path.realpath(args.model),
        "tensor_parallel_size": tp_size,
        "workload": {
            "prompt_tokens": args.prompt_tokens,
            "max_tokens": args.max_tokens,
            "requests": args.requests,
            "warmups": args.warmups,
            "memory_ratio": args.memory_ratio,
            "kv_cache_dtype": args.kv_cache_dtype,
        },
        "critical_path": {
            "load_seconds": max(item["load_seconds"] for item in rank_stats),
            "latency_seconds": max(item["latency_seconds"] for item in rank_stats),
            "output_tokens_per_second": sum(
                len(output["token_ids"]) for output in outputs
            )
            / max(item["latency_seconds"] for item in rank_stats),
        },
        "outputs": [output["token_ids"] for output in outputs],
        "runtime_metrics": llm.last_generate_metrics(),
        "kv_metrics": llm.kv_cache_metrics(),
        "rank_stats": rank_stats,
    }
    is_rank_zero = llm.tensor_parallel_rank == 0
    llm.close()
    if is_rank_zero:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
