#!/usr/bin/env python3
"""Part 1 #1/#3/#4 + Part 5 Q4: where prefill and decode actually sit on the roofline.

For each (phase, batch size, context length) it reports:
  * analytic arithmetic intensity  (FLOP / HBM byte)
  * achieved FLOP/s  -> MFU  (vs measured dense-GEMM ceiling)
  * achieved  byte/s -> MBU  (vs measured HBM copy ceiling)

Run it twice so you can quote both numbers in an interview:
  python 01_roofline.py --model Qwen/Qwen3-0.6B
  python 01_roofline.py --model Qwen/Qwen3-0.6B --cuda-graph --tag graph

MFU under eager mode is polluted by host launch overhead; the --cuda-graph run
isolates the pure device-side ceiling. The gap between them is exactly the
launch overhead that Part 3 is about.
"""

from __future__ import annotations

import argparse

import torch

from _common import (
    banner,
    build_llm,
    decode_flops_bytes,
    fresh_scheduler,
    add_requests,
    kv,
    make_requests,
    measure_gemm_tflops,
    measure_hbm_bandwidth,
    param_counts,
    percentile,
    prefill_flops_bytes,
    require_cuda,
    save_json,
    step_loop,
    kv_bytes_per_token,
)


def measure_decode(llm, bs: int, ctx: int, warmup: int, measure: int, budget: int):
    """Median wall time of a steady-state decode step at (bs, ~ctx) tokens of context."""
    out_len = warmup + measure + 2
    reqs = make_requests(bs, ctx, out_len, seed=bs * 1000 + ctx)
    scheduler, table_manager = fresh_scheduler(llm, bs, prefill_token_budget=budget)
    add_requests(scheduler, reqs)

    decode_ms, sizes = [], []
    for rec in step_loop(llm, scheduler, table_manager):
        if rec.phase != "decode":
            continue
        decode_ms.append(rec.wall_ms)
        sizes.append(rec.size)
        if len(decode_ms) >= warmup + measure:
            break
    steady = decode_ms[warmup:]
    return {
        "batch_size": bs,
        "decode_batch_size_observed": max(sizes) if sizes else 0,
        "ctx_len": ctx + warmup + measure // 2,
        "p50_ms": percentile(steady, 0.5),
        "p10_ms": percentile(steady, 0.1),
        "n_steps": len(steady),
    }


def measure_prefill(llm, tokens: int, reps: int, ):
    """Median wall time of a single prefill step covering `tokens` prompt tokens."""
    samples = []
    for r in range(reps):
        reqs = make_requests(1, tokens, 2, seed=tokens + r)
        scheduler, table_manager = fresh_scheduler(llm, 1)
        add_requests(scheduler, reqs)
        for rec in step_loop(llm, scheduler, table_manager, max_steps=1):
            if rec.phase == "prefill":
                samples.append(rec.wall_ms)
    return {
        "tokens": tokens,
        "p50_ms": percentile(samples, 0.5),
        "p10_ms": percentile(samples, 0.1),
        "n": len(samples),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--decode-bs", default="1,4,16,32,64")
    ap.add_argument("--decode-ctx", type=int, default=1024)
    ap.add_argument("--prefill-tokens", default="256,512,1024,2048,4096")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--measure", type=int, default=24)
    ap.add_argument("--prefill-reps", type=int, default=5)
    ap.add_argument("--prefill-budget", type=int, default=4096)
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--tag", default="eager")
    args = ap.parse_args()
    require_cuda()

    bs_list = [int(x) for x in args.decode_bs.split(",") if x]
    tok_list = [int(x) for x in args.prefill_tokens.split(",") if x]
    max_bs = max(bs_list)

    banner("Roofline ceilings")
    peak_bw = measure_hbm_bandwidth()
    peak_flops = measure_gemm_tflops(dtype=torch.bfloat16)
    kv("achievable HBM bandwidth", peak_bw / 1e9, "GB/s")
    kv("achievable bf16 GEMM", peak_flops / 1e12, "TFLOP/s")
    kv("ridge point", peak_flops / peak_bw, "FLOP/byte")

    llm = build_llm(
        args.model,
        max_running_reqs=max_bs,
        cuda_graph=args.cuda_graph,
        cuda_graph_max_bs=max_bs if args.cuda_graph else None,
    )
    cfg = llm.engine.model_config
    itemsize = llm.dtype.itemsize
    counts = param_counts(cfg)

    banner("Model shape")
    kv("layers / q heads / kv heads / head_dim",
       f"{cfg.num_layers} / {cfg.num_qo_heads} / {cfg.num_kv_heads} / {cfg.head_dim}")
    kv("GQA group size (q per kv)", cfg.num_qo_heads // cfg.num_kv_heads)
    kv("params total", counts["total"] / 1e9, "B")
    kv("weights streamed per decode step", counts["matmul_weights"] * itemsize / 1e9, "GB")
    kv("KV bytes / token (all layers)", kv_bytes_per_token(cfg, itemsize) / 1024, "KiB")
    kv("engine KV pages", f"{llm.engine.num_pages:,}")

    results = {"decode": [], "prefill": [], "peak": {
        "hbm_bytes_per_s": peak_bw, "gemm_flops_per_s": peak_flops,
        "ridge_flop_per_byte": peak_flops / peak_bw}}

    banner(f"DECODE  (ctx~{args.decode_ctx}, tag={args.tag})")
    print(f"  {'bs':>4} {'AI':>8} {'p50 ms':>9} {'tok/s':>10} {'MFU':>7} {'MBU':>7}")
    for bs in bs_list:
        need_pages = bs * (args.decode_ctx + args.warmup + args.measure + 4)
        if need_pages > llm.engine.num_pages:
            print(f"  {bs:>4}  [skip] needs {need_pages:,} pages > {llm.engine.num_pages:,}")
            continue
        m = measure_decode(llm, bs, args.decode_ctx, args.warmup, args.measure,
                           args.prefill_budget)
        model = decode_flops_bytes(cfg, bs, m["ctx_len"], itemsize)
        secs = m["p50_ms"] / 1e3
        mfu = model["flops"] / secs / peak_flops
        mbu = model["bytes"] / secs / peak_bw
        row = {**m, **model, "mfu": mfu, "mbu": mbu, "tok_per_s": bs / secs}
        results["decode"].append(row)
        print(f"  {bs:>4} {model['arithmetic_intensity']:>8.2f} {m['p50_ms']:>9.3f} "
              f"{bs / secs:>10.1f} {mfu * 100:>6.2f}% {mbu * 100:>6.2f}%")

    banner(f"PREFILL  (tag={args.tag})")
    print(f"  {'tokens':>7} {'AI':>9} {'p50 ms':>9} {'tok/s':>10} {'MFU':>7} {'MBU':>7}")
    for tokens in tok_list:
        if tokens + 4 > llm.max_seq_len or tokens > llm.engine.num_pages:
            print(f"  {tokens:>7}  [skip] exceeds max_seq_len/pages")
            continue
        m = measure_prefill(llm, tokens, args.prefill_reps)
        model = prefill_flops_bytes(cfg, tokens, itemsize)
        secs = m["p50_ms"] / 1e3
        mfu = model["flops"] / secs / peak_flops
        mbu = model["bytes"] / secs / peak_bw
        row = {**m, **model, "mfu": mfu, "mbu": mbu, "tok_per_s": tokens / secs}
        results["prefill"].append(row)
        print(f"  {tokens:>7} {model['arithmetic_intensity']:>9.1f} {m['p50_ms']:>9.3f} "
              f"{tokens / secs:>10.1f} {mfu * 100:>6.2f}% {mbu * 100:>6.2f}%")

    print(
        "\n  How to read this:\n"
        "   * decode AI is O(1) in seq_len and grows only with batch size -> it is\n"
        "     pinned to the memory-bound slope of the roofline.\n"
        "   * prefill AI grows with token count -> it crosses the ridge point and\n"
        "     becomes compute-bound, which is why MFU there is 10-100x higher.\n"
        "   * decode MBU is the number that matters. If MBU is far below ~70-80%%,\n"
        "     the bottleneck is host launch overhead, not bandwidth (see 02)."
    )
    llm.close()
    save_json(f"01_roofline_{args.tag}", {"args": vars(args), **results})


if __name__ == "__main__":
    main()
