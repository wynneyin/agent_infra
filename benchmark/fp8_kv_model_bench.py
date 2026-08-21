#!/usr/bin/env python3
"""Compare AIOS BF16 and physical FP8 KV cache on one local model."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from typing import Any

import torch


BASE_TEXT = """
You are reviewing a production inference engine. The scheduler owns a paged KV
cache, admits continuous batches, and reuses authorized agent prefixes. Explain
why a cache page must not be recycled while an active request still holds a
lease. Include the failure mode, the invariant, and one focused test. The answer
must be concise and technically precise.
""".strip()


def _p95(values: list[float]) -> float:
    return sorted(values)[min(len(values) - 1, int(len(values) * 0.95))]


def _build_prompt(tokenizer, target_tokens: int, request_id: int) -> list[int]:
    body = tokenizer.encode(BASE_TEXT, add_special_tokens=False)
    suffix = tokenizer.encode(
        f"\nRequest variant {request_id}: focus on ownership and deterministic cleanup.",
        add_special_tokens=False,
    )
    keep = max(1, target_tokens - len(suffix))
    repeated = (body * ((keep + len(body) - 1) // len(body)))[:keep]
    return repeated + suffix


def _run_configuration(args, kv_cache_dtype: str) -> dict[str, Any]:
    from aios import LLM, SamplingParams

    torch.cuda.reset_peak_memory_stats()
    load_started = time.perf_counter()
    llm = LLM(
        args.model,
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        kv_scale_path=args.kv_scale_path if kv_cache_dtype == "fp8_e4m3" else None,
        memory_ratio=args.memory_ratio,
        max_running_reqs=1,
        enable_cuda_graph=False,
    )
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_started
    prompts = [
        _build_prompt(llm.tokenizer, args.prompt_tokens, index)
        for index in range(args.requests)
    ]
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        ignore_eos=True,
    )

    # Compile/warm the exact prefill/decode shapes outside reported samples.
    for _ in range(args.warmups):
        llm.generate([prompts[0]], sampling)
    torch.cuda.synchronize()

    outputs: list[list[int]] = []
    latencies = []
    prefill_gpu_seconds = 0.0
    decode_gpu_seconds = 0.0
    for prompt in prompts:
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = llm.generate(
            [prompt],
            sampling,
            max_running_reqs=1,
            collect_runtime_metrics=True,
        )[0]
        torch.cuda.synchronize()
        latencies.append(time.perf_counter() - started)
        outputs.append(result["token_ids"])
        runtime = llm.last_generate_metrics()
        prefill_gpu_seconds += float(runtime["prefill_gpu_seconds"])
        decode_gpu_seconds += float(runtime["decode_gpu_seconds"])

    result = {
        "kv_cache_dtype": kv_cache_dtype,
        "load_seconds": load_seconds,
        "latency_seconds": {
            "p50": statistics.median(latencies),
            "p95": _p95(latencies),
            "mean": statistics.mean(latencies),
            "samples": latencies,
        },
        "gpu_seconds": {
            "prefill": prefill_gpu_seconds,
            "decode": decode_gpu_seconds,
            "total": prefill_gpu_seconds + decode_gpu_seconds,
        },
        "outputs": outputs,
        "kv_metrics": llm.kv_cache_metrics(),
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    llm.close()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--kv-scale-path")
    parser.add_argument("--prompt-tokens", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--memory-ratio", type=float, default=0.65)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    bf16 = _run_configuration(args, "bf16")
    fp8 = _run_configuration(args, "fp8_e4m3")
    reference = [token for output in bf16["outputs"] for token in output]
    candidate = [token for output in fp8["outputs"] for token in output]
    compared = min(len(reference), len(candidate))
    agreements = sum(a == b for a, b in zip(reference, candidate))
    exact = sum(a == b for a, b in zip(bf16["outputs"], fp8["outputs"]))
    result = {
        "schema_version": 1,
        "device": torch.cuda.get_device_name(),
        "model": args.model,
        "workload": {
            "prompt_tokens": args.prompt_tokens,
            "max_tokens": args.max_tokens,
            "requests": args.requests,
            "memory_ratio": args.memory_ratio,
            "cuda_graph": False,
        },
        "bf16": bf16,
        "fp8_e4m3": fp8,
        "comparison": {
            "exact_request_outputs": exact,
            "total_requests": len(bf16["outputs"]),
            "token_agreement": agreements / compared if compared else 1.0,
            "bf16_over_fp8_latency": bf16["latency_seconds"]["p50"]
            / fp8["latency_seconds"]["p50"],
            "page_capacity_multiplier": fp8["kv_metrics"]["kv_num_pages"]
            / bf16["kv_metrics"]["kv_num_pages"],
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
