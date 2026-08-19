#!/usr/bin/env python3
"""Part 1 #9 + Part 3: how big is kernel-launch overhead, really?

Three measurements:

A. Micro-benchmark of one trivial kernel launch:
     - eager  : python dispatch + cudaLaunchKernel, no sync  (what an engine pays)
     - graph  : same N kernels captured and replayed          (per-node cost)
   The delta is the ceiling on what CUDA Graph can ever save you.

B. Kernel census of ONE REAL decode step, from a Chrome trace:
     - how many kernels get launched
     - total host time spent inside cudaLaunchKernel
     - total device time of those kernels
   host_launch_time / device_time > 1 means the step is launch-bound, which is
   the whole justification for CUDA Graph on decode.

C. Same census for prefill, to show the ratio inverts.

Run twice:
  python 02_launch_overhead.py --model Qwen/Qwen3-0.6B
  python 02_launch_overhead.py --model Qwen/Qwen3-0.6B --cuda-graph --tag graph
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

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

KERNEL_CATS = {"kernel", "gpu_memcpy", "gpu_memset", "Kernel"}
RUNTIME_CATS = {"cuda_runtime", "runtime", "cuda_driver"}
LAUNCH_NAMES = ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC")
GRAPH_LAUNCH_NAMES = ("cudaGraphLaunch", "cuGraphLaunch")


# ------------------------------------------------------------------ A. micro-bench


def micro_launch_overhead(n: int = 2000, reps: int = 5) -> dict:
    x = torch.zeros(1, device="cuda")

    def eager_round():
        torch.cuda.synchronize()
        import time

        t0 = time.perf_counter()
        for _ in range(n):
            x.add_(1.0)
        host = (time.perf_counter() - t0) * 1e6 / n  # us / launch, no sync
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) * 1e6 / n
        return host, wall

    for _ in range(3):
        eager_round()
    host_us = [eager_round() for _ in range(reps)]
    eager_host = percentile([h for h, _ in host_us], 0.5)
    eager_wall = percentile([w for _, w in host_us], 0.5)

    # Same N kernels, captured once, replayed.
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(n):
            x.add_(1.0)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        for _ in range(n):
            x.add_(1.0)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(reps):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    graph_per_kernel = start.elapsed_time(end) * 1e3 / (reps * n)  # us

    return {
        "n_kernels": n,
        "eager_host_us_per_launch": eager_host,
        "eager_wall_us_per_kernel": eager_wall,
        "graph_us_per_kernel": graph_per_kernel,
        "host_overhead_removed_us": eager_host - graph_per_kernel,
    }


# ---------------------------------------------------------------- B/C. trace census


def census(trace_path: Path, n_steps: int) -> dict:
    data = json.loads(trace_path.read_text())
    events = data.get("traceEvents", [])
    kernels = [e for e in events if e.get("cat") in KERNEL_CATS and "dur" in e]
    launches = [
        e
        for e in events
        if e.get("cat") in RUNTIME_CATS
        and any(nm in e.get("name", "") for nm in LAUNCH_NAMES)
    ]
    graph_launches = [
        e
        for e in events
        if e.get("cat") in RUNTIME_CATS
        and any(nm in e.get("name", "") for nm in GRAPH_LAUNCH_NAMES)
    ]
    dev_us = sum(e["dur"] for e in kernels)
    host_launch_us = sum(e.get("dur", 0) for e in launches)
    top = {}
    for e in kernels:
        top[e["name"]] = top.get(e["name"], 0.0) + e["dur"]
    top_kernels = sorted(top.items(), key=lambda kv_: -kv_[1])[:12]
    return {
        "kernels_per_step": len(kernels) / n_steps,
        "kernel_device_us_per_step": dev_us / n_steps,
        "cuda_launch_calls_per_step": len(launches) / n_steps,
        "cuda_launch_host_us_per_step": host_launch_us / n_steps,
        "graph_launch_calls_per_step": len(graph_launches) / n_steps,
        "host_launch_to_device_ratio": (host_launch_us / dev_us) if dev_us else None,
        "top_kernels_us_per_step": [(k, v / n_steps) for k, v in top_kernels],
    }


def profile_steps(llm, phase: str, bs: int, ctx: int, warmup: int, n_steps: int) -> dict:
    """Profile `n_steps` steps of `phase` after `warmup` steps of the same phase.

    decode : bs requests with a long output -> one decode step per token.
    prefill: warmup+n_steps independent requests with output_len=1 and a token
             budget equal to one prompt, so every scheduler step is exactly one
             prefill of `ctx` tokens and no decode step ever runs.
    """
    if phase == "decode":
        reqs = make_requests(bs, ctx, warmup + n_steps + 4, seed=7)
        scheduler, table_manager = fresh_scheduler(llm, bs, prefill_token_budget=4096)
    else:
        reqs = make_requests(warmup + n_steps, ctx, 1, seed=7)
        scheduler, table_manager = fresh_scheduler(
            llm, min(2, llm.max_running_reqs), prefill_token_budget=ctx
        )
    add_requests(scheduler, reqs)
    gen = step_loop(llm, scheduler, table_manager)

    wanted = phase
    seen = 0
    # warm up: drain until we have consumed `warmup` steps of the wanted phase
    for rec in gen:
        if rec.phase == wanted:
            seen += 1
            if seen >= warmup:
                break

    torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "trace.json"
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            got, walls = 0, []
            for rec in gen:
                if rec.phase != wanted:
                    continue
                walls.append(rec.wall_ms)
                got += 1
                if got >= n_steps:
                    break
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(path))
        stats = census(path, max(got, 1))
    stats["wall_ms_p50"] = percentile(walls, 0.5)
    stats["measured_steps"] = got
    stats["phase"] = wanted
    stats["batch_size"] = bs
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--decode-bs", default="1,8,32")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--prefill-tokens", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--tag", default="eager")
    args = ap.parse_args()
    require_cuda()

    bs_list = [int(x) for x in args.decode_bs.split(",") if x]

    banner("A. Trivial-kernel launch overhead")
    micro = micro_launch_overhead()
    kv("eager host cost per launch (py dispatch + cudaLaunchKernel)",
       micro["eager_host_us_per_launch"], "us")
    kv("eager wall cost per kernel (incl. device)", micro["eager_wall_us_per_kernel"], "us")
    kv("graph replay cost per kernel node", micro["graph_us_per_kernel"], "us")
    kv("=> host overhead a graph can remove", micro["host_overhead_removed_us"], "us/kernel")

    llm = build_llm(
        args.model,
        max_running_reqs=max(bs_list),
        cuda_graph=args.cuda_graph,
        cuda_graph_max_bs=max(bs_list) if args.cuda_graph else None,
    )

    results = {"micro": micro, "decode": [], "prefill": None}

    banner(f"B. Decode step census (tag={args.tag})")
    for bs in bs_list:
        st = profile_steps(llm, "decode", bs, args.ctx, args.warmup, args.steps)
        results["decode"].append(st)
        print(f"\n  bs={bs}")
        kv("kernels launched per step", st["kernels_per_step"])
        kv("cudaLaunchKernel calls per step", st["cuda_launch_calls_per_step"])
        kv("cudaGraphLaunch calls per step", st["graph_launch_calls_per_step"])
        kv("host time in launch APIs", st["cuda_launch_host_us_per_step"], "us/step")
        kv("device time of all kernels", st["kernel_device_us_per_step"], "us/step")
        kv("host-launch / device ratio", st["host_launch_to_device_ratio"])
        kv("wall clock", st["wall_ms_p50"], "ms/step")

    banner("C. Prefill step census (for contrast)")
    st = profile_steps(llm, "prefill", 1, args.prefill_tokens, 2, 5)
    results["prefill"] = st
    kv("prefill tokens", args.prefill_tokens)
    kv("kernels launched per step", st["kernels_per_step"])
    kv("host time in launch APIs", st["cuda_launch_host_us_per_step"], "us/step")
    kv("device time of all kernels", st["kernel_device_us_per_step"], "us/step")
    kv("host-launch / device ratio", st["host_launch_to_device_ratio"])

    print(
        "\n  Interview line: decode's per-step device work is O(100 us) while it needs\n"
        "  O(500) launches at O(2-5 us) of host cost each -> the CPU cannot feed the GPU.\n"
        "  Prefill's device time per step is 10-100x larger, so the same launch count is\n"
        "  amortized and CUDA Graph buys almost nothing there (Part 3.2 Q8)."
    )

    llm.close()
    save_json(f"02_launch_overhead_{args.tag}", {"args": vars(args), **results})


if __name__ == "__main__":
    main()
