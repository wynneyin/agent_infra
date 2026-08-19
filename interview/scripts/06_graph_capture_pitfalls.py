#!/usr/bin/env python3
"""Part 3.1 Q2/Q3/Q4, Part 3.3 Q9, Part 4.2 Q5, Part 6 (3)(8): what can and cannot
be captured into a CUDA graph -- verified on real hardware instead of asserted.

Every test runs in its own subprocess, because a failed stream capture can leave
the CUDA context unusable for later captures. Results are collected into JSON.

  python 06_graph_capture_pitfalls.py

Tests
  item_in_capture        .item() during capture                      -> expect FAIL
  bool_branch            `if tensor > 0:` during capture             -> expect FAIL
  sync_in_capture        torch.cuda.synchronize() during capture      -> expect FAIL
  dynamic_scale_gpu      absmax + FP8 quant, all on device, no sync   -> expect PASS
  dynamic_scale_host     absmax then .item() to build the scale       -> expect FAIL
  static_scale_cost      per-step cost: static vs device-dynamic scale
  rebind_vs_copy         `buf = new` vs `buf.copy_(new)`              -> address is frozen
  rng_in_capture         torch.rand inside a graph                    -> expect PASS, values differ
  sampling_in_capture    softmax + top-k + multinomial in a graph     -> expect PASS
  flashinfer_sampling    flashinfer top-k/top-p sampling in a graph
  stale_tail             padded tail of a static buffer is garbage    -> motivates dummy reqs
  input_copy_cost        cost of copy_-ing the static inputs each step
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import torch

from _common import banner, kv, require_cuda, save_json


# ------------------------------------------------------------------ capture helper


def capture(body, warmup: int = 3):
    """Warm up on a side stream (mandatory) then capture `body` into a graph."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            body()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    return g


def fp8_ok() -> bool:
    try:
        torch.zeros(8, device="cuda").to(torch.float8_e4m3fn)
        return True
    except Exception:
        return False


# ------------------------------------------------------------------------- tests


def t_item_in_capture():
    x = torch.ones(1024, device="cuda")
    y = torch.zeros((), device="cuda")

    def body():
        y.copy_(x.sum())
        _ = y.item()  # forces a device->host sync

    capture(body)
    return {"captured": True}


def t_bool_branch():
    x = torch.ones(1024, device="cuda")
    out = torch.zeros((), device="cuda")

    def body():
        s = x.sum()
        if s > 0:  # implicit .item()
            out.copy_(s)
        else:
            out.zero_()

    capture(body)
    return {"captured": True}


def t_sync_in_capture():
    x = torch.ones(1024, device="cuda")

    def body():
        x.mul_(1.0)
        torch.cuda.synchronize()

    capture(body)
    return {"captured": True}


def t_dynamic_scale_gpu():
    if not fp8_ok():
        return {"skipped": "no float8 support on this device"}
    x = torch.randn(4096, 128, device="cuda", dtype=torch.bfloat16)
    scale = torch.ones((), device="cuda", dtype=torch.float32)
    out = torch.empty(4096, 128, device="cuda", dtype=torch.float8_e4m3fn)

    def body():
        amax = x.abs().amax().float()
        scale.copy_(amax / 448.0)
        out.copy_((x.float() / scale).clamp_(-448.0, 448.0))

    g = capture(body)
    # Replay with 10x larger data: does the captured scale adapt?
    s1 = scale.clone()
    x.mul_(10.0)
    g.replay()
    torch.cuda.synchronize()
    s2 = scale.clone()
    return {
        "captured": True,
        "scale_before": s1.item(),
        "scale_after_10x_input": s2.item(),
        "scale_adapted": bool(s2.item() > 5 * s1.item()),
        "note": "device-side absmax IS capturable; the scale recomputes on every replay",
    }


def t_dynamic_scale_host():
    x = torch.randn(4096, 128, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x)

    def body():
        amax = x.abs().amax().float().item()  # <-- the actual killer
        out.copy_(x / amax)

    capture(body)
    return {"captured": True}


def t_static_scale_cost(iters: int = 200):
    if not fp8_ok():
        return {"skipped": "no float8 support"}
    x = torch.randn(8192, 128, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(8192, 128, device="cuda", dtype=torch.float8_e4m3fn)
    static_scale = torch.tensor(0.01, device="cuda")
    dyn_scale = torch.ones((), device="cuda", dtype=torch.float32)

    def static_body():
        out.copy_((x.float() / static_scale).clamp_(-448.0, 448.0))

    def dyn_body():
        dyn_scale.copy_(x.abs().amax().float() / 448.0)
        out.copy_((x.float() / dyn_scale).clamp_(-448.0, 448.0))

    res = {}
    for name, body in (("static", static_body), ("dynamic_device", dyn_body)):
        g = capture(body)
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            g.replay()
        end.record()
        torch.cuda.synchronize()
        res[f"{name}_us_per_replay"] = start.elapsed_time(end) * 1e3 / iters
    res["dynamic_overhead_us"] = (
        res["dynamic_device_us_per_replay"] - res["static_us_per_replay"]
    )
    res["dynamic_overhead_pct"] = (
        100.0 * res["dynamic_overhead_us"] / res["static_us_per_replay"]
    )
    res["note"] = (
        "per-layer, per-step absmax is capturable but adds a full read of K/V plus "
        "a reduce kernel per layer -- on a memory-bound decode step that is real time"
    )
    return res


def t_rebind_vs_copy():
    buf = torch.zeros(8, device="cuda")
    out = torch.zeros(8, device="cuda")

    def body():
        out.copy_(buf * 2.0)

    g = capture(body)

    buf.copy_(torch.ones(8, device="cuda"))
    g.replay()
    torch.cuda.synchronize()
    after_copy = out.clone().tolist()

    buf = torch.full((8,), 5.0, device="cuda")  # rebind the *python name*
    g.replay()
    torch.cuda.synchronize()
    after_rebind = out.clone().tolist()

    return {
        "captured": True,
        "after_copy_": after_copy,
        "after_rebind": after_rebind,
        "rebind_was_ignored": after_rebind == after_copy,
        "note": "the graph holds a device ADDRESS; only in-place copy_ is visible to it",
    }


def t_rng_in_capture():
    out = torch.zeros(8, device="cuda")

    def body():
        out.copy_(torch.rand(8, device="cuda"))

    g = capture(body)
    g.replay()
    torch.cuda.synchronize()
    a = out.clone().tolist()
    g.replay()
    torch.cuda.synchronize()
    b = out.clone().tolist()
    return {
        "captured": True,
        "replay1": a[:4],
        "replay2": b[:4],
        "values_differ_between_replays": a != b,
        "note": "PyTorch registers a graph-safe Philox state, so RNG is capturable",
    }


def t_sampling_in_capture():
    vocab, bs = 32000, 8
    logits = torch.randn(bs, vocab, device="cuda")
    out = torch.zeros(bs, dtype=torch.long, device="cuda")

    def body():
        probs = torch.softmax(logits / 0.7, dim=-1)
        topv, topi = torch.topk(probs, 50, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)
        pick = torch.multinomial(topv, 1)
        out.copy_(torch.gather(topi, 1, pick).squeeze(1))

    g = capture(body)
    g.replay()
    torch.cuda.synchronize()
    a = out.clone().tolist()
    g.replay()
    torch.cuda.synchronize()
    b = out.clone().tolist()
    return {
        "captured": True,
        "replay1": a,
        "replay2": b,
        "values_differ_between_replays": a != b,
        "note": "top-k + multinomial are fixed-shape kernels -> capturable; the reason "
                "engines keep sampling outside is per-request params and CPU-side "
                "post-processing, not capturability",
    }


def t_flashinfer_sampling():
    try:
        import flashinfer.sampling as sampling
    except Exception as exc:
        return {"skipped": f"flashinfer unavailable: {exc}"}
    vocab, bs = 32000, 8
    logits = torch.randn(bs, vocab, device="cuda")
    temps = torch.full((bs,), 0.7, device="cuda")
    top_k = torch.full((bs,), 50, dtype=torch.int32, device="cuda")
    out = torch.zeros(bs, dtype=torch.int32, device="cuda")

    def body():
        probs = sampling.softmax(logits, temps)
        out.copy_(sampling.top_k_sampling_from_probs(probs, top_k).to(torch.int32))

    g = capture(body)
    g.replay()
    torch.cuda.synchronize()
    return {"captured": True, "sample": out.clone().tolist()}


def t_stale_tail():
    """Why a padded graph needs dummy requests and an output slice."""
    max_bs = 8
    buf = torch.arange(max_bs, dtype=torch.float32, device="cuda")
    out = torch.zeros(max_bs, device="cuda")

    def body():
        out.copy_(buf * 10.0)

    g = capture(body)
    real_bs = 3
    buf[:real_bs].copy_(torch.tensor([1.0, 2.0, 3.0], device="cuda"))
    # tail deliberately NOT written -> holds whatever was there before
    g.replay()
    torch.cuda.synchronize()
    full = out.clone().tolist()
    return {
        "captured": True,
        "full_output": full,
        "valid_prefix": full[:real_bs],
        "garbage_tail": full[real_bs:],
        "note": "the graph always computes max_bs lanes; only [:real_bs] is meaningful, "
                "hence padded dummy requests + `static_output_buffer[:len(batch)]`",
    }


def t_input_copy_cost(bs: int = 256, vocab: int = 151936, iters: int = 500):
    """Part 3.1 Q4: is the pre-replay copy_ expensive enough to matter?"""
    dev = torch.device("cuda")
    host = {
        "input_ids": torch.zeros(bs, dtype=torch.int32, pin_memory=True),
        "positions": torch.zeros(bs, dtype=torch.int32, pin_memory=True),
        "out_loc": torch.zeros(bs, dtype=torch.int32, pin_memory=True),
    }
    dev_bufs = {k: torch.zeros_like(v, device=dev) for k, v in host.items()}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        for k, v in host.items():
            dev_bufs[k].copy_(v, non_blocking=True)
    torch.cuda.synchronize()
    per_step_us = (time.perf_counter() - t0) * 1e6 / iters
    return {
        "buffers": len(host),
        "batch_size": bs,
        "host_us_per_step": per_step_us,
        "launches_per_step": len(host),
        "note": f"{len(host)} H2D copies replace ~hundreds of kernel launches; the "
                "copies are also what lets the graph itself stay address-stable",
    }


TESTS = {
    "item_in_capture": (t_item_in_capture, "FAIL"),
    "bool_branch": (t_bool_branch, "FAIL"),
    "sync_in_capture": (t_sync_in_capture, "FAIL"),
    "dynamic_scale_gpu": (t_dynamic_scale_gpu, "PASS"),
    "dynamic_scale_host": (t_dynamic_scale_host, "FAIL"),
    "static_scale_cost": (t_static_scale_cost, "PASS"),
    "rebind_vs_copy": (t_rebind_vs_copy, "PASS"),
    "rng_in_capture": (t_rng_in_capture, "PASS"),
    "sampling_in_capture": (t_sampling_in_capture, "PASS"),
    "flashinfer_sampling": (t_flashinfer_sampling, "PASS"),
    "stale_tail": (t_stale_tail, "PASS"),
    "input_copy_cost": (t_input_copy_cost, "PASS"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=None, help="internal: run one test in-process")
    args = ap.parse_args()
    require_cuda()

    if args.test:
        fn, _ = TESTS[args.test]
        try:
            payload = {"status": "ok", "detail": fn()}
        except Exception as exc:  # noqa: BLE001
            payload = {"status": "error", "error_type": type(exc).__name__,
                       "error": str(exc)[:600]}
        print("RESULT:" + json.dumps(payload, default=str))
        return

    banner("CUDA Graph capture: what breaks and what does not")
    results = {}
    for name, (_, expectation) in TESTS.items():
        proc = subprocess.run(
            [sys.executable, __file__, "--test", name],
            capture_output=True, text=True,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        payload = {"status": "crashed", "stderr": proc.stderr[-600:]}
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT:"):
                payload = json.loads(line[len("RESULT:"):])
        got = "PASS" if payload.get("status") == "ok" else "FAIL"
        agree = "as expected" if got == expectation else "!! DIFFERS FROM EXPECTATION"
        results[name] = {"expected": expectation, "observed": got, **payload}
        print(f"\n  [{got:<4}] {name:<22} (expected {expectation}) {agree}")
        if got == "FAIL":
            print(f"         {payload.get('error_type')}: "
                  f"{str(payload.get('error', payload.get('stderr','')))[:200]}")
        else:
            for k, v in (payload.get("detail") or {}).items():
                if k == "note":
                    print(f"         note: {v}")
                else:
                    kv(f"    {k}", v)

    save_json("06_graph_capture_pitfalls", {"tests": results})


if __name__ == "__main__":
    main()
