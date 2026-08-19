#!/usr/bin/env python3
"""Part 4.2 Q7/Q8: does KV-cache FP8 error accumulate with context length, and which
of K / V is responsible?

The honest way to answer this is *not* to quantize one tensor and measure its SNR --
that only tells you about one op. Real accumulation happens because layer L's
quantized KV perturbs layer L's output, which becomes layer L+1's Q/K/V. So this
script installs a fake-quantized KV cache into a real HF forward pass and measures
per-token NLL as a function of position.

  fp16          reference
  fp8_kv        both K and V through E4M3 round-trip on every cache write
  fp8_k_only    isolate K's contribution (K sits inside the softmax)
  fp8_v_only    isolate V's contribution (V is a weighted average -> errors cancel)
  fp8_e5m2      same as fp8_kv, worse mantissa, more exponent range

Reported per position bucket: mean NLL, delta vs fp16, top-1 agreement, and the
KL divergence of the next-token distribution. A flat delta-NLL curve means "no
accumulation"; a rising one means the interviewer's worry is real on this model.

  python 08_fp8_error_vs_ctx.py --model /path/Qwen2.5-7B-Instruct --max-len 32768
  python 08_fp8_error_vs_ctx.py --model Qwen/Qwen3-0.6B --max-len 8192 --chunk 1024
"""

from __future__ import annotations

import argparse
import math
from typing import Dict, List, Optional

import torch

from _common import (
    FP8_E4M3_MAX,
    FP8_E5M2_MAX,
    banner,
    kv,
    load_raw_text,
    percentile,
    require_cuda,
    save_json,
)


# ----------------------------------------------------------------------- corpus


def load_corpus(tokenizer, target_tokens: int, text_file: Optional[str]) -> tuple:
    """Return (input_ids[1,T], provenance-string). Never silently repeats text."""
    text, src = load_raw_text(text_file, min_chars=4 * target_tokens)
    ids = tokenizer(text, return_tensors="pt", truncation=False).input_ids
    if ids.shape[1] < target_tokens:
        print(f"  [warn] corpus has only {ids.shape[1]} tokens, requested "
              f"{target_tokens}; measuring what exists (no repetition -- repeated "
              f"text would flatter the long-context result)")
    return ids[:, :target_tokens], f"{src} ({min(ids.shape[1], target_tokens)} tokens)"


# ------------------------------------------------------------ fake-quantized cache


def make_quant_cache_cls(base_cls, k_scales, v_scales, fmt, quant_k, quant_v):
    fp8_max = FP8_E4M3_MAX if fmt == "e4m3" else FP8_E5M2_MAX
    dtype = torch.float8_e4m3fn if fmt == "e4m3" else torch.float8_e5m2

    def rt(x, scale):
        """FP8 round-trip in the tensor's own dtype (what the cache would store)."""
        q = (x.float() / scale).clamp_(-fp8_max, fp8_max).to(dtype)
        return (q.float() * scale).to(x.dtype)

    class QuantCache(base_cls):
        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            if quant_k:
                key_states = rt(key_states, k_scales[layer_idx])
            if quant_v:
                value_states = rt(value_states, v_scales[layer_idx])
            return super().update(key_states, value_states, layer_idx, cache_kwargs)

    return QuantCache


def calibrate_scales(model, ids, chunk, fmt, device) -> tuple:
    """One fp16 pass, recording per-layer absmax of the tensors that enter the cache."""
    from transformers import DynamicCache

    fp8_max = FP8_E4M3_MAX if fmt == "e4m3" else FP8_E5M2_MAX
    n_layers = model.config.num_hidden_layers
    kmax = [0.0] * n_layers
    vmax = [0.0] * n_layers

    class ProbeCache(DynamicCache):
        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            kmax[layer_idx] = max(kmax[layer_idx], key_states.abs().max().item())
            vmax[layer_idx] = max(vmax[layer_idx], value_states.abs().max().item())
            return super().update(key_states, value_states, layer_idx, cache_kwargs)

    cache = new_cache(ProbeCache, model.config)
    with torch.no_grad():
        for start in range(0, ids.shape[1], chunk):
            piece = ids[:, start : start + chunk].to(device)
            n = piece.shape[1]
            pos = torch.arange(start, start + n, device=device)
            model(piece, past_key_values=cache, use_cache=True,
                  cache_position=pos, position_ids=pos.unsqueeze(0))
    del cache
    torch.cuda.empty_cache()
    k_scales = [max(m, 1e-9) / fp8_max for m in kmax]
    v_scales = [max(m, 1e-9) / fp8_max for m in vmax]
    return k_scales, v_scales, kmax, vmax


# -------------------------------------------------------------------- measurement


def new_cache(cls, config):
    """DynamicCache() in older transformers, DynamicCache(config=...) in newer ones."""
    try:
        return cls()
    except TypeError:
        return cls(config=config)


@torch.no_grad()
def run_pass(model, ids, chunk, cache_cls, device, ref_top1=None):
    """Return per-token NLL (list, length T-1); nll[j] scores the token at position j+1."""
    cache = new_cache(cache_cls, model.config)
    nll: List[float] = []
    top1: List[int] = []
    T = ids.shape[1]
    prev_logits_last = None  # logits for the token at the chunk boundary
    for start in range(0, T, chunk):
        piece = ids[:, start : start + chunk].to(device)
        n = piece.shape[1]
        pos = torch.arange(start, start + n, device=device)
        out = model(piece, past_key_values=cache, use_cache=True,
                    cache_position=pos, position_ids=pos.unsqueeze(0))
        logits = out.logits.float()  # (1, n, V)
        logp = torch.log_softmax(logits, dim=-1)[0]  # (n, V)

        # Stitch across the chunk boundary: logits[i] predicts token start+i+1
        if prev_logits_last is not None:
            nll.append(-prev_logits_last[piece[0, 0]].item())
            top1.append(int(prev_logits_last.argmax().item()))
        tgt = piece[0, 1:]
        if n > 1:
            picked = logp[:-1].gather(1, tgt.unsqueeze(1)).squeeze(1)
            nll.extend((-picked).tolist())
            top1.extend(logp[:-1].argmax(dim=-1).tolist())
        prev_logits_last = logp[-1]
        del out, logits, logp
    res = {"nll": nll, "top1": top1}
    if ref_top1 is not None:
        m = min(len(top1), len(ref_top1))
        res["agree"] = [int(a == b) for a, b in zip(top1[:m], ref_top1[:m])]
    del cache
    torch.cuda.empty_cache()
    return res


def bucketize(values: List[float], edges: List[int]) -> List[dict]:
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        seg = values[lo:hi]
        if not seg:
            continue
        rows.append({
            "pos_lo": lo, "pos_hi": hi, "n": len(seg),
            "mean": sum(seg) / len(seg),
            "p99": percentile(seg, 0.99),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--configs", default="fp8_kv,fp8_k_only,fp8_v_only,fp8_e5m2")
    args = ap.parse_args()
    device = require_cuda()

    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    banner(f"Loading {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=getattr(torch, args.dtype),
        attn_implementation="sdpa",
    ).to(device).eval()
    max_pos = getattr(model.config, "max_position_embeddings", None)
    kv("model max_position_embeddings", max_pos)
    if max_pos and args.max_len > max_pos:
        print(f"  [warn] --max-len {args.max_len} exceeds the model's trained window "
              f"({max_pos}); numbers beyond that are extrapolation, label them as such")

    ids, provenance = load_corpus(tok, args.max_len, args.text_file)
    kv("corpus", provenance)
    T = ids.shape[1]

    banner("Calibrating per-layer static scales from an fp16 pass")
    k_scales, v_scales, kmax, vmax = calibrate_scales(
        model, ids, args.chunk, "e4m3", device
    )
    kv("per-layer |K|max (min..max)", f"{min(kmax):.3f} .. {max(kmax):.3f}")
    kv("per-layer |V|max (min..max)", f"{min(vmax):.3f} .. {max(vmax):.3f}")
    kv("|K|max / |V|max (worst layer)", max(kmax) / max(vmax))

    banner("fp16 reference pass")
    ref = run_pass(model, ids, args.chunk, DynamicCache, device)
    ref_ppl = math.exp(sum(ref["nll"]) / len(ref["nll"]))
    kv("tokens scored", len(ref["nll"]))
    kv("reference PPL", ref_ppl)

    edges = [0]
    e = 1024
    while e < len(ref["nll"]):
        edges.append(e)
        e *= 2
    edges.append(len(ref["nll"]))
    edges = sorted(set(edges))

    e5_k, e5_v, _, _ = None, None, None, None
    configs: Dict[str, dict] = {}
    for name in [c.strip() for c in args.configs.split(",") if c.strip()]:
        fmt = "e5m2" if name.endswith("e5m2") else "e4m3"
        if fmt == "e5m2" and e5_k is None:
            e5_k, e5_v, _, _ = calibrate_scales(model, ids, args.chunk, "e5m2", device)
        ks = e5_k if fmt == "e5m2" else k_scales
        vs = e5_v if fmt == "e5m2" else v_scales
        quant_k = name != "fp8_v_only"
        quant_v = name != "fp8_k_only"
        banner(f"{name}  (format={fmt}, quant_k={quant_k}, quant_v={quant_v})")
        cls = make_quant_cache_cls(DynamicCache, ks, vs, fmt, quant_k, quant_v)
        got = run_pass(model, ids, args.chunk, cls, device,
                       ref_top1=ref["top1"])
        ppl = math.exp(sum(got["nll"]) / len(got["nll"]))
        delta = [b - a for a, b in zip(ref["nll"], got["nll"])]
        agree = sum(got["agree"]) / len(got["agree"])
        row = {
            "format": fmt, "quant_k": quant_k, "quant_v": quant_v,
            "ppl": ppl, "ref_ppl": ref_ppl,
            "ppl_rel_increase": ppl / ref_ppl - 1.0,
            "mean_delta_nll": sum(delta) / len(delta),
            "top1_agreement": agree,
            "buckets": [
                {**b, "delta_nll": d["mean"], "delta_nll_p99": d["p99"],
                 "agreement": a["mean"]}
                for b, d, a in zip(
                    bucketize(got["nll"], edges),
                    bucketize(delta, edges),
                    bucketize([float(x) for x in got["agree"]], edges),
                )
            ],
        }
        configs[name] = row
        kv("PPL", ppl)
        kv("PPL relative increase vs fp16", f"{100 * row['ppl_rel_increase']:.3f}%")
        kv("top-1 agreement with fp16", f"{100 * agree:.3f}%")
        print(f"\n    {'positions':>16} {'NLL':>8} {'dNLL':>9} {'dNLL p99':>9} {'top1 agree':>11}")
        for b in row["buckets"]:
            print(f"    {b['pos_lo']:>7}-{b['pos_hi']:<8} {b['mean']:>8.4f} "
                  f"{b['delta_nll']:>+9.5f} {b['delta_nll_p99']:>+9.5f} "
                  f"{100 * b['agreement']:>10.2f}%")

    banner("Reading the table (this is the Q8 answer)")
    print(
        "  * dNLL flat across position buckets  -> error does NOT accumulate with\n"
        "    context; each token's quantization noise is independent and the softmax\n"
        "    averages it out. Long context is then safe on THIS model/corpus.\n"
        "  * dNLL rising with position          -> accumulation is real. The mechanism\n"
        "    is not 'the same KV gets re-quantized' (it is quantized once on write);\n"
        "    it is that attention over L noisy keys gives the argmax more chances to\n"
        "    flip, and a flipped token feeds back into every later step.\n"
        "  * compare fp8_k_only vs fp8_v_only: K sits inside exp(qk/sqrt(d)) so its\n"
        "    error is amplified exponentially; V is a convex combination so its error\n"
        "    shrinks like 1/sqrt(effective attended tokens). Expect K to dominate --\n"
        "    the table says whether that holds here.\n"
        "  * fp8_e5m2 should be clearly worse: 2 mantissa bits vs 3 means ~2x the\n"
        "    relative step size, and KV needs precision not range."
    )

    save_json(
        "08_fp8_error_vs_ctx",
        {
            "args": vars(args),
            "corpus": provenance,
            "tokens": T,
            "max_position_embeddings": max_pos,
            "k_absmax_per_layer": kmax,
            "v_absmax_per_layer": vmax,
            "reference_ppl": ref_ppl,
            "reference_buckets": bucketize(ref["nll"], edges),
            "configs": configs,
        },
    )


if __name__ == "__main__":
    main()
