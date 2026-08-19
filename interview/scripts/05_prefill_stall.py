#!/usr/bin/env python3
"""Part 2.1 Q1/Q2/Q3: how badly does a long prefill stall an in-flight decode batch?

aios uses prefill-first scheduling with no chunked prefill
(python/aios/scheduler/scheduler.py:91-97, and the documented simplification at
scheduler.py:40-45). This script quantifies the resulting TPOT spike:

  1. bring N requests into steady-state decode
  2. inject one long prompt
  3. record every step's wall time

It then verifies that --prefill-budget does NOT fix it (the budget only limits how
many *requests* share a prefill batch, never splits one prompt -- see
python/aios/scheduler/prefill.py:54-68), and projects what chunked prefill would
give you, using the measured prefill-latency-vs-token-count curve.

  python 05_prefill_stall.py --model Qwen/Qwen3-0.6B --decode-reqs 32 --long-prompt 8192
"""

from __future__ import annotations

import argparse

import torch

from _common import (
    add_requests,
    banner,
    build_llm,
    fresh_scheduler,
    kv,
    make_requests,
    percentile,
    require_cuda,
    save_json,
    step_loop,
    summarize,
)


def measure_prefill_curve(llm, token_counts, reps=3) -> dict[int, float]:
    """Median single-request prefill step latency at each prompt length."""
    curve = {}
    for tokens in token_counts:
        if tokens + 4 > llm.max_seq_len:
            continue
        samples = []
        for r in range(reps):
            reqs = make_requests(1, tokens, 2, seed=tokens + r)
            scheduler, table_manager = fresh_scheduler(llm, 1)
            add_requests(scheduler, reqs)
            for rec in step_loop(llm, scheduler, table_manager, max_steps=1):
                samples.append(rec.wall_ms)
        curve[tokens] = percentile(samples, 0.5)
    return curve


def run_injection(llm, n_decode, decode_prompt, decode_out, long_prompt,
                  settle_steps, tail_steps, prefill_budget):
    reqs = make_requests(n_decode, decode_prompt, decode_out, seed=11)
    scheduler, table_manager = fresh_scheduler(
        llm, n_decode + 1, prefill_token_budget=prefill_budget
    )
    add_requests(scheduler, reqs)

    long_ids, long_out = make_requests(1, long_prompt, 8, seed=99)[0]
    gen = step_loop(llm, scheduler, table_manager)

    trace, injected_at, decode_seen = [], None, 0
    for rec in gen:
        trace.append(rec.as_dict())
        if rec.phase == "decode":
            decode_seen += 1
        if injected_at is None and decode_seen >= settle_steps:
            add_requests(scheduler, [(long_ids, long_out)])
            injected_at = len(trace)  # index of the first step AFTER injection
        if injected_at is not None and len(trace) - injected_at >= tail_steps:
            break
    return trace, injected_at


def analyse(trace, injected_at) -> dict:
    before = [s["wall_ms"] for s in trace[:injected_at] if s["phase"] == "decode"]
    after = trace[injected_at:]
    stall_steps = [s for s in after if s["phase"] == "prefill"]
    after_decode = [s["wall_ms"] for s in after if s["phase"] == "decode"]
    stall_ms = sum(s["wall_ms"] for s in stall_steps)
    tpot = percentile(before, 0.5) if before else float("nan")
    return {
        "tpot_before": summarize(before),
        "tpot_after": summarize(after_decode),
        "stall_steps": len(stall_steps),
        "stall_ms": stall_ms,
        "stall_tokens": sum(s["tokens"] for s in stall_steps),
        "steady_tpot_ms": tpot,
        "stall_in_tpot_multiples": stall_ms / tpot if tpot else None,
        "tpot_p99_over_window": percentile(
            before + after_decode + [s["wall_ms"] for s in stall_steps], 0.99
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--decode-reqs", type=int, default=32)
    ap.add_argument("--decode-prompt", type=int, default=128)
    ap.add_argument("--decode-out", type=int, default=400)
    ap.add_argument("--long-prompt", type=int, default=8192)
    ap.add_argument("--settle-steps", type=int, default=40)
    ap.add_argument("--tail-steps", type=int, default=40)
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--tag", default="eager")
    args = ap.parse_args()
    require_cuda()

    llm = build_llm(
        args.model,
        max_running_reqs=args.decode_reqs + 1,
        cuda_graph=args.cuda_graph,
        cuda_graph_max_bs=args.decode_reqs + 1 if args.cuda_graph else None,
    )

    banner("Prefill latency vs prompt length (for the chunked-prefill projection)")
    counts = [c for c in (128, 256, 512, 1024, 2048, 4096, args.long_prompt)
              if c <= args.long_prompt]
    curve = measure_prefill_curve(llm, sorted(set(counts)))
    for tokens, ms in curve.items():
        kv(f"prefill {tokens:>6} tokens", ms, "ms")

    banner("A. prefill-first, unlimited budget: inject a long prompt into decode")
    trace_a, inj_a = run_injection(
        llm, args.decode_reqs, args.decode_prompt, args.decode_out, args.long_prompt,
        args.settle_steps, args.tail_steps, prefill_budget=None,
    )
    stats_a = analyse(trace_a, inj_a)
    kv("steady-state TPOT (p50, bs=%d)" % args.decode_reqs, stats_a["steady_tpot_ms"], "ms")
    kv("stall: prefill steps", stats_a["stall_steps"])
    kv("stall: total blocked time", stats_a["stall_ms"], "ms")
    kv("stall expressed in lost decode steps", stats_a["stall_in_tpot_multiples"])
    kv("TPOT p99 over the window", stats_a["tpot_p99_over_window"], "ms")
    kv("per-request latency hit for the %d decoders" % args.decode_reqs,
       f"{stats_a['stall_ms']:.1f} ms each")

    banner(f"B. same test with --prefill-budget {args.chunk_size} (does it help?)")
    trace_b, inj_b = run_injection(
        llm, args.decode_reqs, args.decode_prompt, args.decode_out, args.long_prompt,
        args.settle_steps, args.tail_steps, prefill_budget=args.chunk_size,
    )
    stats_b = analyse(trace_b, inj_b)
    kv("stall: prefill steps", stats_b["stall_steps"])
    kv("stall: tokens prefilled in those steps", stats_b["stall_tokens"])
    kv("stall: total blocked time", stats_b["stall_ms"], "ms")
    print(
        "\n  Expected result: identical to A. prefill.py:56-59 breaks the selection loop\n"
        "  when a prompt exceeds the budget only if something is ALREADY selected; a\n"
        "  single oversized prompt is still admitted whole. Token budget != chunking.\n"
        "  Saying this in the interview is worth more than pretending you have chunking."
    )

    banner(f"C. projection: chunked prefill at chunk={args.chunk_size}")
    n_chunks = -(-args.long_prompt // args.chunk_size)
    chunk_ms = curve.get(args.chunk_size)
    tpot = stats_a["steady_tpot_ms"]
    projection = None
    if chunk_ms is not None:
        mixed_step_ms = tpot + chunk_ms  # upper bound: no kernel fusion benefit
        projection = {
            "chunks": n_chunks,
            "chunk_prefill_ms": chunk_ms,
            "projected_mixed_step_ms": mixed_step_ms,
            "projected_tpot_p99_ms": mixed_step_ms,
            "measured_tpot_p99_ms": stats_a["tpot_p99_over_window"],
            "p99_improvement_x": stats_a["tpot_p99_over_window"] / mixed_step_ms,
            "ttft_penalty_ms": n_chunks * mixed_step_ms - stats_a["stall_ms"],
        }
        kv("chunks needed", n_chunks)
        kv("projected mixed step (decode + 1 chunk)", mixed_step_ms, "ms")
        kv("projected TPOT p99", mixed_step_ms, "ms")
        kv("=> TPOT p99 improvement", projection["p99_improvement_x"], "x")
        kv("=> TTFT paid for that long request", n_chunks * mixed_step_ms, "ms")
        kv("   (vs %0.1f ms unchunked -> TTFT regression)" % stats_a["stall_ms"],
           projection["ttft_penalty_ms"], "ms")
        print("\n  This is the Q2/Q3 trade-off in numbers: chunking converts one huge\n"
              "  TPOT spike into a uniformly slower-but-bounded TPOT, at the cost of\n"
              "  TTFT for the long request. The budget should be chosen so that\n"
              "  decode_tokens + chunk_tokens keeps the step under your TPOT SLA.")

    llm.close()
    save_json(
        f"05_prefill_stall_{args.tag}",
        {
            "args": vars(args),
            "prefill_curve_ms": curve,
            "unlimited_budget": stats_a,
            "with_budget": stats_b,
            "chunked_projection": projection,
            "trace_unlimited": trace_a,
        },
    )


if __name__ == "__main__":
    main()
