#!/usr/bin/env python3
"""Calibrate AIOS static per-layer K/V scales with the serving engine.

For tensor parallel runs every process observes its local KV-head shard, then
the per-layer maxima are reduced across ranks.  Launch with ``torchrun`` and set
``--tensor-parallel-size`` to the process count.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from aios import LLM, SamplingParams
from aios.kvcache import FP8_E4M3_MAX, build_scale_artifact


CALIBRATION_TEXTS = (
    "Large language model inference has prefill and decode phases. Paged KV "
    "cache allocation prevents fragmentation while leases protect live pages.",
    "大语言模型推理需要同时观测首 token 延迟、解码吞吐、KV 缓存利用率和长上下文准确率。",
    "def release_page(page, leases):\n"
    "    if leases[page] != 0:\n"
    "        raise RuntimeError('page is still active')\n"
    "    free_list.append(page)\n",
    "A coding agent repeatedly sends a stable system prompt, tool definitions, "
    "repository context, user input, tool output, and an updated reasoning trace.",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--headroom", type=float, default=1.05)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--memory-ratio", type=float, default=0.65)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if args.headroom < 1.0:
        raise SystemExit("--headroom must be at least 1.0")

    llm = LLM(
        args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_running_reqs=1,
        memory_ratio=args.memory_ratio,
        enable_cuda_graph=False,
        enable_agent_prefix_cache=False,
        kv_cache_dtype="bf16",
    )
    rank = llm.tensor_parallel_rank
    token_count = 0
    try:
        llm.start_kv_calibration()
        params = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=1)
        for text in CALIBRATION_TEXTS:
            body = llm.tokenizer.encode(text, add_special_tokens=False)
            token_ids = (body * ((args.max_length + len(body) - 1) // len(body)))[
                : args.max_length
            ]
            token_count += len(token_ids)
            llm.generate([token_ids], params)
        observed = llm.finish_kv_calibration()
        k_absmax = observed["k_absmax"]
        v_absmax = observed["v_absmax"]
        local_kv_heads = llm.engine.local_num_kv_heads
    finally:
        llm.close()

    k_scales = [max(value, 1e-9) * args.headroom / FP8_E4M3_MAX for value in k_absmax]
    v_scales = [max(value, 1e-9) * args.headroom / FP8_E4M3_MAX for value in v_absmax]
    artifact = build_scale_artifact(
        model_path=args.model,
        k_scales=k_scales,
        v_scales=v_scales,
    )
    artifact["calibration"] = {
        "corpus": "builtin_en_zh_code_agent_v1",
        "tokens": token_count,
        "headroom": args.headroom,
        "engine": "aios_serving_path",
        "tensor_parallel_size": args.tensor_parallel_size,
        "local_kv_heads_per_rank": local_kv_heads,
        "rank_reduction": "max",
        "k_absmax_min": min(k_absmax),
        "k_absmax_max": max(k_absmax),
        "v_absmax_min": min(v_absmax),
        "v_absmax_max": max(v_absmax),
    }
    output_path = Path(args.output)
    if rank == 0:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        )
        print(
            json.dumps(
                {"output": str(output_path), **artifact["calibration"]}, indent=2
            )
        )


if __name__ == "__main__":
    main()
