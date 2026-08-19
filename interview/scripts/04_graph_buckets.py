#!/usr/bin/env python3
"""Part 3.2 Q5/Q6/Q7: the CUDA-graph bucket trade-off, measured.

One bucket configuration per process (FlashInferBackend.init_capture_graph can
only be called once per process, see python/aios/attention/fi.py:215-221), so
run it once per preset and let merge_report.py compare:

  python 04_graph_buckets.py --preset aios    --max-bs 32
  python 04_graph_buckets.py --preset pow2    --max-bs 32
  python 04_graph_buckets.py --preset coarse  --max-bs 32
  python 04_graph_buckets.py --preset dense   --max-bs 32

Reports per configuration:
  * capture wall time and TOTAL graph memory (static buffers + graph pool)
  * marginal memory per bucket (compare across presets)
  * for each real batch size: which bucket it lands in, the padded compute waste
    (bucket-bs)/bucket, the graph step latency, and the eager step latency at the
    exact size -> shows whether padding waste actually costs wall-clock time
  * end-to-end goodput on a mixed workload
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
    make_requests,
    percentile,
    require_cuda,
    save_json,
    step_loop,
)


def preset_buckets(name: str, max_bs: int) -> list[int]:
    if name == "aios":  # engine default: python/aios/engine/graph.py:62
        return [b for b in ([1, 2, 4] + list(range(8, max_bs + 1, 8))) if b <= max_bs]
    if name == "pow2":
        out, b = [], 1
        while b <= max_bs:
            out.append(b)
            b *= 2
        if out[-1] != max_bs:
            out.append(max_bs)
        return out
    if name == "coarse":
        return [max_bs]
    if name == "dense":
        return list(range(1, max_bs + 1))
    return sorted({int(x) for x in name.split(",") if x})


def decode_latency(llm, bs: int, ctx: int, warmup: int, measure: int) -> dict:
    reqs = make_requests(bs, ctx, warmup + measure + 2, seed=bs)
    scheduler, table_manager = fresh_scheduler(llm, bs, prefill_token_budget=4096)
    add_requests(scheduler, reqs)
    times, padded = [], bs
    for rec in step_loop(llm, scheduler, table_manager):
        if rec.phase != "decode":
            continue
        times.append(rec.wall_ms)
        padded = rec.padded_size
        if len(times) >= warmup + measure:
            break
    return {"p50_ms": percentile(times[warmup:], 0.5), "padded_size": padded}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--preset", default="aios",
                    help="aios | pow2 | coarse | dense | explicit comma list")
    ap.add_argument("--max-bs", type=int, default=32)
    ap.add_argument("--probe-bs", default="1,2,9,16,17,24,32")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--measure", type=int, default=20)
    ap.add_argument("--e2e-seqs", type=int, default=48)
    ap.add_argument("--skip-e2e", action="store_true")
    args = ap.parse_args()
    require_cuda()

    buckets = preset_buckets(args.preset, args.max_bs)
    probes = [b for b in (int(x) for x in args.probe_bs.split(",") if x) if b <= args.max_bs]

    banner(f"Bucket configuration: {args.preset}")
    kv("buckets", buckets)
    kv("bucket count", len(buckets))

    # Build WITHOUT graphs first so we can measure the capture cost ourselves.
    llm = build_llm(args.model, max_running_reqs=args.max_bs, cuda_graph=False)
    device = llm.device

    # ---- eager reference latencies (graph runner still absent)
    banner("Eager decode latency at exact batch size (reference)")
    eager = {}
    for bs in probes:
        eager[bs] = decode_latency(llm, bs, args.ctx, args.warmup, args.measure)["p50_ms"]
        kv(f"bs={bs}", eager[bs], "ms/step")

    # ---- capture
    from aios.engine.graph import GraphRunner, get_free_memory

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free_before = get_free_memory(device)
    t0 = time.perf_counter()
    graph_runner = GraphRunner(
        model=llm.model,
        attn_backend=llm.attn_backend,
        stream=llm.stream,
        device=device,
        vocab_size=llm.engine.model_config.vocab_size,
        max_seq_len=llm.engine.aligned_max_seq_len,
        dummy_req=llm.engine.dummy_req,
        free_memory=free_before,
        cuda_graph_bs=buckets,
    )
    torch.cuda.synchronize(device)
    capture_s = time.perf_counter() - t0
    free_after = get_free_memory(device)
    graph_bytes = free_before - free_after
    llm.graph_runner = graph_runner
    llm.engine.graph_runner = graph_runner

    banner("Capture cost")
    kv("capture + instantiate wall time", capture_s, "s")
    kv("total graph memory (buffers + pool)", graph_bytes / (1 << 20), "MiB")
    kv("memory per bucket (avg)", graph_bytes / len(buckets) / (1 << 20), "MiB")
    kv("== equivalent KV tokens given up",
       f"{graph_bytes // max(1, kv_bytes_per_token_of(llm)):,}")
    kv("== equivalent full 32K-context requests given up",
       graph_bytes / (kv_bytes_per_token_of(llm) * 32768))

    # ---- padded latency
    banner("Graph decode latency with bucket padding")
    print(f"  {'bs':>4} {'bucket':>7} {'pad waste':>10} {'graph ms':>9} "
          f"{'eager ms':>9} {'speedup':>8}")
    rows = []
    for bs in probes:
        m = decode_latency(llm, bs, args.ctx, args.warmup, args.measure)
        bucket = m["padded_size"]
        waste = (bucket - bs) / bucket if bucket else 0.0
        row = {
            "bs": bs,
            "bucket": bucket,
            "pad_compute_waste": waste,
            "graph_p50_ms": m["p50_ms"],
            "eager_p50_ms": eager[bs],
            "speedup": eager[bs] / m["p50_ms"],
        }
        rows.append(row)
        print(f"  {bs:>4} {bucket:>7} {100 * waste:>9.1f}% {m['p50_ms']:>9.3f} "
              f"{eager[bs]:>9.3f} {row['speedup']:>7.2f}x")

    # ---- end to end
    e2e = None
    if not args.skip_e2e:
        from aios.core import SamplingParams

        banner("End-to-end goodput (mixed workload)")
        reqs = make_requests(args.e2e_seqs, (128, 1024), (64, 256), seed=0)
        prompts = [ids.tolist() for ids, _ in reqs]
        params = [
            SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=n)
            for _, n in reqs
        ]
        t0 = time.perf_counter()
        llm.generate(prompts, params, max_running_reqs=args.max_bs)
        secs = time.perf_counter() - t0
        out_tokens = sum(n for _, n in reqs)
        e2e = {"seconds": secs, "output_tokens": out_tokens,
               "goodput_tok_s": out_tokens / secs}
        kv("wall time", secs, "s")
        kv("goodput", e2e["goodput_tok_s"], "tok/s")

    print(
        "\n  How to read the padding column: decode reads the whole weight matrix once\n"
        "  per step regardless of batch size, so padding 17 -> 32 wastes 47% of the\n"
        "  FLOPs but usually only a few percent of the wall clock, because the step is\n"
        "  bandwidth-bound on weights. That asymmetry is why coarse buckets are cheap\n"
        "  at small bs -- and why they stop being cheap once bs is large enough that\n"
        "  the GEMMs become compute-bound. Find your crossover in the table above."
    )

    save_json(
        f"04_buckets_{args.preset}",
        {
            "args": vars(args),
            "buckets": buckets,
            "capture_seconds": capture_s,
            "graph_bytes": graph_bytes,
            "graph_bytes_per_bucket": graph_bytes / len(buckets),
            "kv_bytes_per_token": kv_bytes_per_token_of(llm),
            "latency": rows,
            "e2e": e2e,
        },
    )
    llm.close()


def kv_bytes_per_token_of(llm) -> int:
    cfg = llm.engine.model_config
    return 2 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * llm.dtype.itemsize


if __name__ == "__main__":
    main()
