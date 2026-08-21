#!/usr/bin/env python3
"""GPU smoke/measurement for AIOS's fused FP8 KV cache write path."""

from __future__ import annotations

import argparse
import json
import statistics

import torch

from aios.kernel import store_cache


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(q * len(ordered)))
    return ordered[index]


def _time_store(
    *,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_scale: float | None,
    v_scale: float | None,
    warmups: int,
    repetitions: int,
) -> list[float]:
    for _ in range(warmups):
        store_cache(k_cache, v_cache, indices, k, v, k_scale, v_scale)
    torch.cuda.synchronize()
    timings = []
    for _ in range(repetitions):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        store_cache(k_cache, v_cache, indices, k, v, k_scale, v_scale)
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end) * 1000.0)
    return timings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--slots", type=int, default=8192)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--scale", type=float, default=0.02)
    parser.add_argument("--std", type=float, default=1.5)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=100)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(0)
    device = torch.device("cuda")
    shape = (args.tokens, args.heads, args.head_dim)
    cache_shape = (args.slots, args.heads, args.head_dim)
    k = torch.randn(shape, device=device, dtype=torch.bfloat16) * args.std
    v = torch.randn(shape, device=device, dtype=torch.bfloat16) * args.std
    indices = torch.arange(args.tokens, device=device, dtype=torch.int32)
    bf16_k = torch.empty(cache_shape, device=device, dtype=torch.bfloat16)
    bf16_v = torch.empty_like(bf16_k)
    fp8_k = torch.empty(cache_shape, device=device, dtype=torch.float8_e4m3fn)
    fp8_v = torch.empty_like(fp8_k)

    bf16_us = _time_store(
        k_cache=bf16_k,
        v_cache=bf16_v,
        indices=indices,
        k=k,
        v=v,
        k_scale=None,
        v_scale=None,
        warmups=args.warmups,
        repetitions=args.repetitions,
    )
    fp8_us = _time_store(
        k_cache=fp8_k,
        v_cache=fp8_v,
        indices=indices,
        k=k,
        v=v,
        k_scale=args.scale,
        v_scale=args.scale,
        warmups=args.warmups,
        repetitions=args.repetitions,
    )

    restored_k = fp8_k[: args.tokens].float() * args.scale
    original_k = k.float()
    abs_error = (restored_k - original_k).abs()
    clip_limit = 448.0 * args.scale
    unclipped = original_k.abs() <= clip_limit
    signal = original_k[unclipped].abs().mean()
    result = {
        "schema_version": 1,
        "device": torch.cuda.get_device_name(device),
        "compute_capability": ".".join(
            str(part) for part in torch.cuda.get_device_capability(device)
        ),
        "shape": {
            "tokens": args.tokens,
            "kv_heads": args.heads,
            "head_dim": args.head_dim,
        },
        "configuration": {
            "input_dtype": str(k.dtype),
            "kv_cache_dtype": str(fp8_k.dtype),
            "scale_scheme": "static_per_layer_kv",
            "scale": args.scale,
            "input_std": args.std,
        },
        "storage": {
            "bf16_bytes": bf16_k.numel() * bf16_k.element_size() * 2,
            "fp8_bytes": fp8_k.numel() * fp8_k.element_size() * 2,
            "reduction_ratio": 1.0 - fp8_k.element_size() / bf16_k.element_size(),
            "capacity_multiplier": bf16_k.element_size() / fp8_k.element_size(),
        },
        "fused_store_latency_us": {
            "bf16_p50": statistics.median(bf16_us),
            "bf16_p95": _percentile(bf16_us, 0.95),
            "fp8_p50": statistics.median(fp8_us),
            "fp8_p95": _percentile(fp8_us, 0.95),
            "fp8_vs_bf16_p50": statistics.median(fp8_us)
            / statistics.median(bf16_us),
        },
        "quantization_error": {
            "mae": abs_error.mean().item(),
            "relative_mae": (abs_error[unclipped].mean() / signal).item(),
            "max_abs_error": abs_error.max().item(),
            "clipped_fraction": (~unclipped).float().mean().item(),
            "nonfinite_count": int((~torch.isfinite(restored_k)).sum().item()),
        },
        "checks": {
            "physical_fp8_storage": fp8_k.dtype == torch.float8_e4m3fn,
            "storage_halved": fp8_k.element_size() * 2 == bf16_k.element_size(),
            "finite_output": bool(torch.isfinite(restored_k).all().item()),
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
