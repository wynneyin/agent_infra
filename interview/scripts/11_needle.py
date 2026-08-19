#!/usr/bin/env python3
"""Part 4.2 Q7/Q8 (long-context half): needle-in-a-haystack, fp16 KV vs FP8 KV.

Aggregate accuracy metrics (PPL, MMLU) are insensitive to exactly the failure mode
FP8 KV is suspected of: losing one specific token buried 20K tokens back. Needle
retrieval is the test that can see it, so it is the one worth running.

One process per KV dtype (vLLM's cache dtype is fixed at engine construction):

  python 11_needle.py --model /models/Qwen2.5-7B-Instruct --kv-cache-dtype auto
  python 11_needle.py --model /models/Qwen2.5-7B-Instruct --kv-cache-dtype fp8_e4m3

merge_report.py pairs the two result files and prints the accuracy delta per
(context length, depth) cell.
"""

from __future__ import annotations

import argparse
import re

from _common import banner, kv, load_raw_text, save_json

NEEDLE = ("Remember this: the aios engine's secret passcode is {code}. "
          "That number is the passcode.")
QUESTION = ("\n\nQuestion: what is the aios engine's secret passcode? "
            "Reply with the number only.\nAnswer:")


def build_case(filler_ids, tokenizer, length: int, depth_pct: int, code: str):
    """Insert the needle at `depth_pct` of a `length`-token haystack."""
    needle_ids = tokenizer(NEEDLE.format(code=code), add_special_tokens=False).input_ids
    q_ids = tokenizer(QUESTION, add_special_tokens=False).input_ids
    budget = length - len(needle_ids) - len(q_ids)
    if budget < 64:
        return None
    hay = filler_ids[:budget]
    cut = int(budget * depth_pct / 100)
    ids = hay[:cut] + needle_ids + hay[cut:] + q_ids
    return tokenizer.decode(ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--kv-cache-dtype", default="auto",
                    help="auto | fp8 | fp8_e4m3 | fp8_e5m2")
    ap.add_argument("--lengths", default="1024,4096,8192,16384,32768")
    ap.add_argument("--depths", default="0,25,50,75,100")
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--gpu-util", type=float, default=0.9)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--repeats", type=int, default=3,
                    help="different passcodes per cell; accuracy is over repeats")
    args = ap.parse_args()

    lengths = sorted(int(x) for x in args.lengths.split(",") if x)
    depths = sorted(int(x) for x in args.depths.split(",") if x)
    max_len = args.max_model_len or (max(lengths) + 256)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    banner(f"needle-in-a-haystack   kv_cache_dtype={args.kv_cache_dtype}")
    kv("model", args.model)
    kv("lengths", lengths)
    kv("depths (%)", depths)
    kv("max_model_len", max_len)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    text, provenance = load_raw_text(args.text_file, min_chars=8 * max(lengths))
    filler_ids = tokenizer(text, add_special_tokens=False).input_ids
    kv("filler corpus", provenance)
    kv("filler tokens available", f"{len(filler_ids):,}")
    if len(filler_ids) < max(lengths):
        print("  [warn] filler shorter than the longest requested context; "
              "long cells will be skipped rather than padded by repetition")

    llm = LLM(
        model=args.model,
        kv_cache_dtype=args.kv_cache_dtype,
        max_model_len=max_len,
        gpu_memory_utilization=args.gpu_util,
        tensor_parallel_size=args.tp,
        enforce_eager=False,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=16)

    cases, meta = [], []
    for length in lengths:
        if length > len(filler_ids):
            continue
        for depth in depths:
            for r in range(args.repeats):
                code = f"{(length * 7 + depth * 13 + r * 101) % 900000 + 100000}"
                prompt = build_case(filler_ids, tokenizer, length, depth, code)
                if prompt is None:
                    continue
                cases.append(prompt)
                meta.append({"length": length, "depth": depth, "code": code})

    kv("cases", len(cases))
    outs = llm.generate(cases, sampling)

    grid: dict = {}
    records = []
    for m, o in zip(meta, outs):
        text_out = o.outputs[0].text
        found = m["code"] in re.sub(r"[^0-9]", "", text_out)
        records.append({**m, "output": text_out.strip()[:80], "hit": bool(found)})
        cell = grid.setdefault((m["length"], m["depth"]), {"hit": 0, "n": 0})
        cell["hit"] += int(found)
        cell["n"] += 1

    banner("accuracy grid (rows = context length, cols = needle depth)")
    header = "  " + f"{'len':>8}" + "".join(f"{d:>8}%" for d in depths) + f"{'row':>9}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    rows = []
    for length in lengths:
        cells, hits, n = [], 0, 0
        line = f"  {length:>8}"
        for d in depths:
            c = grid.get((length, d))
            if c is None:
                line += f"{'-':>9}"
                cells.append(None)
                continue
            acc = c["hit"] / c["n"]
            hits += c["hit"]
            n += c["n"]
            cells.append(acc)
            line += f"{100 * acc:>8.0f}%"
        line += f"{(100 * hits / n if n else float('nan')):>8.0f}%"
        print(line)
        rows.append({"length": length, "per_depth": cells,
                     "row_accuracy": hits / n if n else None})

    overall = sum(r["hit"] for r in records) / max(len(records), 1)
    kv("overall accuracy", f"{100 * overall:.1f}%")
    print(
        "\n  Run this twice (kv_cache_dtype=auto, then fp8_e4m3) and diff the grids.\n"
        "  What to look for: a uniform small drop means generic precision loss; a drop\n"
        "  concentrated in the long rows means the error really does grow with context;\n"
        "  a drop concentrated at depth 0 means early tokens -- the ones whose keys sit\n"
        "  furthest from the query in RoPE phase -- are the ones the scale is failing."
    )

    save_json(
        f"11_needle_{args.kv_cache_dtype}",
        {
            "args": vars(args),
            "corpus": provenance,
            "overall_accuracy": overall,
            "grid": rows,
            "records": records,
        },
    )


if __name__ == "__main__":
    main()
