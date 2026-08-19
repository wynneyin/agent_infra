#!/usr/bin/env python3
"""Part 2.3 Q9: decompose the "20x throughput" claim into per-optimization factors.

Runs the SAME workload (same seed, same prompts, same output lengths) through a
ladder of engine configurations and reports goodput (real output tokens / s):

  L0 seq     : max_running_reqs=1               -> no batching at all
  L1 static  : batches of B, every request in a batch padded to the batch's
               longest output length, batch admitted and retired together
  L2 cont    : continuous batching, per-request output lengths, immediate admission
  L3 cont+g  : L2 + decode CUDA graph replay   (run this one with --cuda-graph)

Factors are then  L1/L0 (batching), L2/L1 (continuous), L3/L2 (CUDA graph).
It also prints the paged-vs-reserved KV capacity ratio, which is where paged KV
cache actually contributes (it raises the achievable B, it does not speed up a step).

  python 03_throughput_ablation.py --modes seq,static,cont
  python 03_throughput_ablation.py --modes cont --cuda-graph --tag graph
"""

from __future__ import annotations

import argparse
import time

from _common import (
    banner,
    build_llm,
    kv,
    make_requests,
    require_cuda,
    save_json,
)


def run_generate(llm, prompts, out_lens, max_running_reqs, temperature=0.0):
    from aios.core import SamplingParams

    params = [
        SamplingParams(temperature=temperature, ignore_eos=True, max_tokens=n)
        for n in out_lens
    ]
    t0 = time.perf_counter()
    llm.generate(prompts, params, max_running_reqs=max_running_reqs)
    return time.perf_counter() - t0


def mode_seq(llm, reqs):
    prompts = [ids.tolist() for ids, _ in reqs]
    out_lens = [n for _, n in reqs]
    secs = run_generate(llm, prompts, out_lens, max_running_reqs=1)
    return secs, sum(out_lens), sum(out_lens)


def mode_static(llm, reqs, batch_size):
    """Static batching: uniform output length per batch, batch retires together."""
    secs = 0.0
    real, issued = 0, 0
    for i in range(0, len(reqs), batch_size):
        chunk = reqs[i : i + batch_size]
        prompts = [ids.tolist() for ids, _ in chunk]
        true_lens = [n for _, n in chunk]
        padded = max(true_lens)
        secs += run_generate(
            llm, prompts, [padded] * len(chunk), max_running_reqs=len(chunk)
        )
        real += sum(true_lens)
        issued += padded * len(chunk)
    return secs, real, issued


def mode_cont(llm, reqs, batch_size):
    prompts = [ids.tolist() for ids, _ in reqs]
    out_lens = [n for _, n in reqs]
    secs = run_generate(llm, prompts, out_lens, max_running_reqs=batch_size)
    return secs, sum(out_lens), sum(out_lens)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--modes", default="seq,static,cont")
    ap.add_argument("--num-seqs", type=int, default=64)
    ap.add_argument("--input-lo", type=int, default=128)
    ap.add_argument("--input-hi", type=int, default=1024)
    ap.add_argument("--output-lo", type=int, default=64)
    ap.add_argument("--output-hi", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32, help="B for static / continuous")
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--tag", default="eager")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    require_cuda()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    reqs = make_requests(
        args.num_seqs,
        (args.input_lo, args.input_hi),
        (args.output_lo, args.output_hi),
        seed=args.seed,
    )
    total_in = sum(len(ids) for ids, _ in reqs)
    total_out = sum(n for _, n in reqs)

    banner("Workload")
    kv("requests", args.num_seqs)
    kv("prompt tokens (total / mean)", f"{total_in:,} / {total_in / args.num_seqs:.0f}")
    kv("output tokens (total / mean)", f"{total_out:,} / {total_out / args.num_seqs:.0f}")
    kv("output length spread (min..max)",
       f"{min(n for _, n in reqs)}..{max(n for _, n in reqs)}")

    llm = build_llm(
        args.model,
        max_running_reqs=args.batch_size,
        cuda_graph=args.cuda_graph,
        cuda_graph_max_bs=args.batch_size if args.cuda_graph else None,
    )

    # ---- KV capacity: what paged allocation buys over per-request reservation
    cfg = llm.engine.model_config
    num_pages = llm.engine.num_pages
    lens = [len(ids) + n for ids, n in reqs]
    avg_total, max_total = sum(lens) / len(lens), max(lens)
    capacity = {
        "kv_slots": num_pages,
        "avg_seq_len": avg_total,
        "max_seq_len_workload": max_total,
        "engine_max_seq_len": llm.max_seq_len,
        "concurrency_paged_exact": num_pages / avg_total,
        "concurrency_reserve_workload_max": num_pages / max_total,
        "concurrency_reserve_model_max": num_pages / llm.max_seq_len,
        "gain_vs_workload_max": max_total / avg_total,
        "gain_vs_model_max": llm.max_seq_len / avg_total,
    }
    banner("KV capacity model (this is paged KV cache's real contribution)")
    kv("KV slots available (page_size=1)", f"{num_pages:,}")
    kv("concurrency, paged (alloc == used)", capacity["concurrency_paged_exact"])
    kv("concurrency, reserve workload max per req",
       capacity["concurrency_reserve_workload_max"])
    kv("concurrency, reserve model max_seq_len per req",
       capacity["concurrency_reserve_model_max"])
    kv("=> paged gain vs workload-max reservation", capacity["gain_vs_workload_max"], "x")
    kv("=> paged gain vs model-max reservation", capacity["gain_vs_model_max"], "x")

    rows = {}
    for mode in modes:
        banner(f"Running mode: {mode}  (graph={args.cuda_graph})")
        if mode == "seq":
            secs, real, issued = mode_seq(llm, reqs)
        elif mode == "static":
            secs, real, issued = mode_static(llm, reqs, args.batch_size)
        elif mode == "cont":
            secs, real, issued = mode_cont(llm, reqs, args.batch_size)
        else:
            raise SystemExit(f"unknown mode {mode!r}")
        rows[mode] = {
            "seconds": secs,
            "real_output_tokens": real,
            "issued_output_tokens": issued,
            "goodput_tok_s": real / secs,
            "issued_tok_s": issued / secs,
            "wasted_fraction": 1.0 - real / issued,
            "e2e_tok_s_incl_prompt": (real + total_in) / secs,
        }
        kv("wall time", secs, "s")
        kv("goodput (real output tokens/s)", rows[mode]["goodput_tok_s"], "tok/s")
        kv("issued tokens/s (incl. padded waste)", rows[mode]["issued_tok_s"], "tok/s")
        kv("padded waste", f"{100 * rows[mode]['wasted_fraction']:.1f}%")

    banner("Ladder")
    order = [m for m in ("seq", "static", "cont") if m in rows]
    for i, m in enumerate(order):
        base = rows[order[0]]["goodput_tok_s"]
        kv(f"{m:<8} goodput", rows[m]["goodput_tok_s"], "tok/s")
        if i:
            prev = rows[order[i - 1]]["goodput_tok_s"]
            kv(f"   x vs {order[i-1]}", rows[m]["goodput_tok_s"] / prev, "x")
            kv("   x vs baseline", rows[m]["goodput_tok_s"] / base, "x")

    print(
        "\n  Note on honesty: this static-batching baseline still uses aios' varlen\n"
        "  prefill, so prompts are NOT padded -- only output lengths are. A real\n"
        "  padded-prompt static baseline is worse, so the continuous-batching factor\n"
        "  measured here is a LOWER bound. Say that out loud in the interview."
    )

    llm.close()
    save_json(
        f"03_ablation_{args.tag}",
        {"args": vars(args), "workload": {"total_in": total_in, "total_out": total_out},
         "capacity": capacity, "modes": rows},
    )


if __name__ == "__main__":
    main()
