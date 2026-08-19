#!/usr/bin/env python3
"""Part 1 #3/#4 anchors: measure the two roofline ceilings of THIS machine.

Outputs achievable HBM bandwidth and achievable dense-GEMM FLOP/s, plus the
roofline ridge point (FLOP/byte at which a kernel stops being memory-bound).
Everything else in this suite is interpreted against these two numbers.

  python 00_env_peak.py
"""

from __future__ import annotations

import argparse
import json

import torch

from _common import (
    banner,
    env_report,
    kv,
    measure_gemm_tflops,
    measure_hbm_bandwidth,
    require_cuda,
    save_json,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemm-n", type=int, default=8192)
    ap.add_argument("--copy-mib", type=int, default=512)
    args = ap.parse_args()
    require_cuda()

    banner("Environment")
    print(json.dumps(env_report(), indent=2, ensure_ascii=False))

    banner("Roofline ceilings (measured, not datasheet)")
    bw = measure_hbm_bandwidth(mib=args.copy_mib)
    kv("achievable HBM bandwidth", bw / 1e9, "GB/s")

    peaks = {}
    for name, dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
        try:
            peaks[name] = measure_gemm_tflops(args.gemm_n, dtype)
            kv(f"achievable GEMM ({name}, n={args.gemm_n})", peaks[name] / 1e12, "TFLOP/s")
        except RuntimeError as exc:  # OOM on small cards
            print(f"  [skip] {name} GEMM: {exc}")

    ridge = {k: v / bw for k, v in peaks.items()}
    for name, r in ridge.items():
        kv(f"roofline ridge point ({name})", r, "FLOP/byte")
    print(
        "\n  Reading: a kernel whose arithmetic intensity is BELOW the ridge point is\n"
        "  memory-bound; above it, compute-bound. Decode's AI is ~2 FLOP/byte -- see 01."
    )

    save_json(
        "00_env_peak",
        {
            "hbm_bandwidth_bytes_per_s": bw,
            "gemm_flops_per_s": peaks,
            "ridge_point_flop_per_byte": ridge,
        },
    )


if __name__ == "__main__":
    main()
