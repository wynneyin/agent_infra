#!/usr/bin/env python3
"""Part 2.2 Q5, Part 4.2 Q9, Part 5 Q3: where the HBM actually goes, and why
"KV halves so concurrency doubles" is only approximately true.

Three blocks:

  A. real device-memory census of a live aios engine (weights / KV pool / page
     table / token pool / graph buffers / everything else)
  B. block-table (page-table) overhead as a function of block_size and of the
     number of concurrent requests -- the Q5 number, computed against aios'
     actual page_table shape (max_running_reqs+1, aligned_max_seq_len)
  C. the concurrency multiplier: capacity-side (exact, 2.00x) vs
     throughput-side (measured, < 2x, because a 2x batch reads 2x KV per step)

  python 09_mem_accounting.py --model Qwen/Qwen3-0.6B --max-bs 32
  python 09_mem_accounting.py --model Qwen/Qwen3-0.6B --max-bs 32 --cuda-graph
"""

from __future__ import annotations

import argparse
import time

import torch

from _common import (
    add_requests,
    banner,
    build_llm,
    fresh_scheduler,
    kv,
    kv_bytes_per_token,
    make_requests,
    param_counts,
    percentile,
    require_cuda,
    save_json,
    step_loop,
)

MiB = 1 << 20
GiB = 1 << 30


def tensor_bytes(t) -> int:
    if t is None or not torch.is_tensor(t):
        return 0
    return t.numel() * t.element_size()


def decode_step_ms(llm, bs: int, ctx: int, warmup: int, measure: int) -> float:
    reqs = make_requests(bs, ctx, warmup + measure + 2, seed=1000 + bs)
    scheduler, table_manager = fresh_scheduler(llm, bs, prefill_token_budget=8192)
    add_requests(scheduler, reqs)
    times = []
    for rec in step_loop(llm, scheduler, table_manager):
        if rec.phase != "decode":
            continue
        times.append(rec.wall_ms)
        if len(times) >= warmup + measure:
            break
    return percentile(times[warmup:], 0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--max-bs", type=int, default=32)
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--bs-sweep", default="4,8,16,32,64")
    ap.add_argument("--concurrency-points", default="32,128,512,1000")
    ap.add_argument("--avg-seq-len", type=int, default=1024,
                    help="average prompt+output length assumed for capacity math")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    device = require_cuda()
    tag = args.tag or ("graph" if args.cuda_graph else "eager")

    from aios.engine.graph import get_free_memory

    props = torch.cuda.get_device_properties(0)
    total = props.total_memory
    free_at_start = get_free_memory(device)

    llm = build_llm(
        args.model,
        max_running_reqs=args.max_bs,
        cuda_graph=args.cuda_graph,
        cuda_graph_max_bs=args.max_bs if args.cuda_graph else None,
    )
    torch.cuda.synchronize(device)
    free_after_init = get_free_memory(device)

    cfg = llm.engine.model_config
    itemsize = llm.dtype.itemsize
    page_size = llm.engine.ctx.page_size
    num_pages = llm.engine.num_pages
    bpt_fp16 = kv_bytes_per_token(cfg, itemsize)
    bpt_fp8 = kv_bytes_per_token(cfg, 1)
    cache_per_page = bpt_fp16 * page_size

    weight_bytes = sum(p.numel() * p.element_size() for p in llm.model.parameters())
    weight_bytes += sum(b.numel() * b.element_size() for b in llm.model.buffers())
    kvpool_bytes = num_pages * cache_per_page
    pt_bytes = tensor_bytes(getattr(llm, "page_table", None))
    tm = getattr(llm, "table_manager", None)
    tp_bytes = tensor_bytes(getattr(tm, "token_pool", None)) if tm else 0
    graph_bytes = 0
    if llm.graph_runner is not None:
        gb = getattr(llm.graph_runner, "buffer", None)
        graph_bytes = sum(
            tensor_bytes(getattr(gb, name, None))
            for name in dir(gb) if not name.startswith("_")
        ) if gb is not None else 0

    # ------------------------------------------------------------------ A. census
    banner("A. device memory census (live engine)")
    kv("GPU", f"{props.name}  {total / GiB:.2f} GiB total")
    kv("free before engine init", f"{free_at_start / GiB:.3f} GiB")
    kv("free after engine init", f"{free_after_init / GiB:.3f} GiB")
    consumed = free_at_start - free_after_init
    kv("consumed by the engine", f"{consumed / GiB:.3f} GiB")
    print()
    census = {
        "model weights": weight_bytes,
        "KV pool": kvpool_bytes,
        "page_table (block tables)": pt_bytes,
        "token_pool": tp_bytes,
        "graph static buffers (visible tensors)": graph_bytes,
    }
    accounted = sum(census.values())
    census["unaccounted (workspace / ctx / graph pool / frag)"] = max(0, consumed - accounted)
    for name, b in census.items():
        kv(f"  {name}", f"{b / MiB:>10,.1f} MiB  ({100 * b / max(consumed, 1):>5.1f}% of engine)")
    kv("torch allocator: allocated / reserved",
       f"{torch.cuda.memory_allocated() / GiB:.3f} / "
       f"{torch.cuda.memory_reserved() / GiB:.3f} GiB")

    p = param_counts(cfg)
    kv("param count (computed)", f"{p['total'] / 1e9:.3f} B")
    kv("matmul weights streamed per decode step",
       f"{p['matmul_weights'] * itemsize / MiB:,.1f} MiB")
    print()
    kv("KV bytes/token  fp16", f"{bpt_fp16:,}")
    kv("KV bytes/token  fp8", f"{bpt_fp8:,}")
    kv("KV slots (pages x page_size)", f"{num_pages * page_size:,}")
    kv("KV pool", f"{kvpool_bytes / GiB:.3f} GiB")

    # ----------------------------------------------------- B. block-table overhead
    banner("B. block-table overhead (Part 2 Q5)")
    conc_points = [int(x) for x in args.concurrency_points.split(",") if x]
    max_seq = llm.engine.aligned_max_seq_len
    kv("aios page_size", page_size)
    kv("aios page_table shape", tuple(llm.page_table.shape))
    kv("aios page_table dtype/bytes",
       f"{llm.page_table.dtype}  {pt_bytes / MiB:,.2f} MiB "
       f"for max_running_reqs={args.max_bs}")
    print(f"\n  {'reqs':>6} {'blk=1':>12} {'blk=16':>11} {'blk=32':>11} "
          f"{'blk=16 %KV':>11}")
    table_rows = []
    for n in conc_points:
        row = {"reqs": n}
        for bsz in (1, 16, 32):
            entries = -(-max_seq // bsz)
            row[f"block_{bsz}_bytes"] = n * entries * 4
        kv_for_n = n * args.avg_seq_len * bpt_fp16
        row["kv_bytes_for_workload"] = kv_for_n
        row["block16_pct_of_kv"] = 100.0 * row["block_16_bytes"] / max(kv_for_n, 1)
        table_rows.append(row)
        print(f"  {n:>6} {row['block_1_bytes'] / MiB:>11,.1f}M "
              f"{row['block_16_bytes'] / MiB:>10,.2f}M "
              f"{row['block_32_bytes'] / MiB:>10,.2f}M "
              f"{row['block16_pct_of_kv']:>10.3f}%")
    print(
        f"\n  Rows assume a fully-provisioned table of max_seq_len={max_seq:,} per\n"
        f"  request (that is what aios preallocates, page_size=1 --> the 'blk=1'\n"
        f"  column IS aios' page_table). vLLM's block_size=16 shrinks the same table\n"
        f"  16x; note the real vLLM table is sized max_num_blocks_per_seq, not\n"
        f"  max_model_len, so treat blk=16 here as an upper bound.\n"
        f"  Internal fragmentation, for comparison: a 100-token request with\n"
        f"  block_size=16 rounds up to 112 slots -> "
        f"{100 * (112 - 100) / 112:.1f}% of its KV wasted, i.e. "
        f"{(112 - 100) * bpt_fp16 / 1024:.1f} KiB."
    )

    # -------------------------------------------------- C. concurrency multiplier
    banner("C. does 50% KV saving give 2x concurrency?")
    avg = args.avg_seq_len
    fixed = consumed - kvpool_bytes  # everything that does NOT shrink with fp8
    budget_for_kv = kvpool_bytes  # the pool aios carved out of free memory
    conc_fp16 = budget_for_kv / (avg * bpt_fp16)
    conc_fp8 = budget_for_kv / (avg * bpt_fp8)
    kv("fixed (non-KV) engine memory", f"{fixed / GiB:.3f} GiB")
    kv("KV budget", f"{budget_for_kv / GiB:.3f} GiB")
    kv(f"concurrency @avg_len={avg}, fp16 KV", conc_fp16)
    kv(f"concurrency @avg_len={avg}, fp8 KV", conc_fp8)
    kv("capacity multiplier (exact, by construction)", conc_fp8 / conc_fp16, "x")
    print(
        "\n  That 2.00x is the easy half. What eats it in practice:\n"
        "    1. the KV budget is not all of free memory -- fixed costs above stay put,\n"
        "       so if you instead ask 'how much MORE total concurrency does the GPU\n"
        "       support', the answer is 2x only in the limit KV >> fixed.\n"
        f"       here fixed/KV = {fixed / max(budget_for_kv, 1):.3f}\n"
        "    2. per-request non-KV state scales with batch size (block table, logits,\n"
        "       sampling workspace, graph buffers) -- see the numbers below\n"
        "    3. max_running_reqs / graph bucket ceiling may cap you first\n"
        "    4. a 2x batch reads 2x KV per decode step, so step time rises: capacity\n"
        "       doubling != throughput doubling. measured next.\n"
        "    5. dequant is not free: fp8 KV must be converted before the FA math\n"
        "       unless the kernel consumes fp8 natively"
    )
    per_req = {
        "page_table_row_bytes": max_seq * 4,
        "logits_row_bytes": cfg.vocab_size * 4,
        "kv_bytes_at_avg_len_fp16": avg * bpt_fp16,
        "kv_bytes_at_avg_len_fp8": avg * bpt_fp8,
    }
    print()
    for k_, v_ in per_req.items():
        kv(f"  per-request {k_}", f"{v_ / 1024:,.1f} KiB")
    kv("  non-KV per-request overhead as % of fp8 KV",
       f"{100 * (per_req['page_table_row_bytes'] + per_req['logits_row_bytes']) / per_req['kv_bytes_at_avg_len_fp8']:.2f}%")

    banner("C2. measured decode step time vs batch size (fixed ctx)")
    sweep = [b for b in (int(x) for x in args.bs_sweep.split(",") if x) if b <= args.max_bs]
    lat = {}
    print(f"  {'bs':>5} {'ms/step':>9} {'tok/s':>10} {'ms/step per req':>16}")
    for bs in sweep:
        ms = decode_step_ms(llm, bs, args.ctx, 6, 20)
        lat[bs] = {"ms": ms, "tok_s": bs / (ms / 1e3)}
        print(f"  {bs:>5} {ms:>9.3f} {lat[bs]['tok_s']:>10.1f} {ms / bs:>16.4f}")
    if len(sweep) >= 2:
        lo, hi = sweep[0], sweep[-1]
        scale = (hi / lo)
        got = lat[hi]["tok_s"] / lat[lo]["tok_s"]
        kv(f"batch {lo} -> {hi}  ({scale:.0f}x requests)", f"{got:.2f}x throughput")
        kv("=> throughput efficiency of the extra concurrency", got / scale)
        print(
            "\n  Use this to state Q9 correctly: 'FP8 KV doubles the number of requests\n"
            "  I can hold; it multiplies throughput by less than 2 because each decode\n"
            "  step now reads twice as much KV, and it stops helping entirely once the\n"
            "  step becomes compute-bound or the batch hits max_running_reqs.'"
        )

    llm.close()
    save_json(
        f"09_mem_accounting_{tag}",
        {
            "args": vars(args),
            "gpu_total_bytes": total,
            "engine_consumed_bytes": consumed,
            "census_bytes": census,
            "kv_bytes_per_token": {"fp16": bpt_fp16, "fp8": bpt_fp8},
            "num_pages": num_pages,
            "page_size": page_size,
            "aligned_max_seq_len": max_seq,
            "block_table_rows": table_rows,
            "concurrency": {
                "avg_seq_len": avg,
                "fp16": conc_fp16,
                "fp8": conc_fp8,
                "capacity_multiplier": conc_fp8 / conc_fp16,
                "fixed_over_kv": fixed / max(budget_for_kv, 1),
            },
            "per_request_bytes": per_req,
            "decode_latency_vs_bs": lat,
        },
    )


if __name__ == "__main__":
    main()
