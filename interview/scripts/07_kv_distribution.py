#!/usr/bin/env python3
"""Part 1 #10, Part 4.1 Q1-Q4, Part 4.2 Q6: the real numerical evidence behind every
KV-cache FP8 claim.

Runs a calibration corpus through a HF model, collects the tensors that actually
land in the KV cache (post-RoPE K and V, taken from ``past_key_values``) plus
pre-RoPE K (from ``k_proj`` hooks), and then answers with measurements:

  Q1  quantize/dequantize round-trip error, per format
  Q3  per-tensor vs per-layer vs per-head vs per-channel scale: SNR / clip rate
  Q4  K vs V distribution asymmetry, and what RoPE does to K's per-channel range
  Q2  cross-domain calibration: scales fitted on EN applied to ZH / code
  Q6  outlier structure: absmax vs p99.9, per-head max/median ratio
  #10 E4M3 vs E5M2 on this data

  python 07_kv_distribution.py --model /path/Qwen2.5-7B-Instruct --max-len 1024
  python 07_kv_distribution.py --model Qwen/Qwen3-0.6B --max-len 512 --sample-tokens 4096
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

import torch

from _common import (
    FP8_E4M3_MAX,
    FP8_E5M2_MAX,
    banner,
    fake_quant,
    kv,
    rel_l2,
    require_cuda,
    save_json,
    snr_db,
)

CORPORA: Dict[str, List[str]] = {
    "en": [
        "The transformer architecture replaced recurrence with self-attention, which "
        "allowed training to be parallelized across sequence positions.",
        "In 1969 the Apollo program landed two astronauts on the Moon; the guidance "
        "computer had roughly 4 kilobytes of writable memory.",
        "Quarterly revenue grew 14% year over year, driven mainly by data-center "
        "demand, while gross margin contracted by 210 basis points.",
        "A patient presenting with sudden unilateral weakness should be evaluated for "
        "stroke with non-contrast CT before thrombolysis is considered.",
        "The court held that the statute was unconstitutional insofar as it burdened "
        "protected speech without a compelling government interest.",
        "Boil the pasta in heavily salted water until al dente, reserving a cup of the "
        "starchy cooking liquid before draining.",
    ],
    "zh": [
        "大语言模型推理分为 prefill 和 decode 两个阶段，前者是计算密集的，后者受显存带宽限制。",
        "一九四九年之后，长江流域的水利工程建设进入了一个新的历史阶段，沿岸城市的格局随之改变。",
        "本季度营业收入同比增长百分之十四，主要由数据中心业务驱动，毛利率下降了二百一十个基点。",
        "患者突发单侧肢体无力，应首先完成头颅非增强 CT 检查，排除出血后再考虑溶栓治疗。",
        "把面条放进加了足量盐的沸水里煮到有嚼劲，捞出前留一杯带淀粉的煮面水备用。",
        "《春江花月夜》以月为线索，写江天一色、白沙无痕，把游子思妇的离情写得极为空阔。",
    ],
    "code": [
        "def paged_attention(q, k_cache, v_cache, block_table, seq_lens):\n"
        "    out = torch.empty_like(q)\n"
        "    for i, n in enumerate(seq_lens):\n"
        "        blocks = block_table[i, : (n + 15) // 16]\n"
        "        out[i] = _attend(q[i], k_cache[blocks], v_cache[blocks], n)\n"
        "    return out\n",
        "template <int BLOCK>\n__global__ void store_kv(half* __restrict__ cache,\n"
        "                         const half* __restrict__ k, const int* slot) {\n"
        "  int t = blockIdx.x; int i = threadIdx.x;\n"
        "  cache[slot[t] * BLOCK + i] = k[t * BLOCK + i];\n}\n",
        "SELECT customer_id, SUM(amount) AS total\nFROM orders\nWHERE created_at >= "
        "DATE_TRUNC('month', NOW()) - INTERVAL '3 months'\nGROUP BY 1\nHAVING SUM(amount) > 1000\n"
        "ORDER BY total DESC\nLIMIT 50;",
        "apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: vllm-server\nspec:\n"
        "  replicas: 3\n  template:\n    spec:\n      containers:\n      - name: vllm\n"
        "        args: [\"--kv-cache-dtype\", \"fp8_e4m3\"]\n",
    ],
}


# --------------------------------------------------------------------- collection


def get_kv_from_cache(past, layer: int):
    """Post-RoPE K and V for `layer`, across several transformers cache APIs."""
    for getter in (
        lambda: (past.key_cache[layer], past.value_cache[layer]),
        lambda: (past.layers[layer].keys, past.layers[layer].values),
        lambda: (past[layer][0], past[layer][1]),
    ):
        try:
            k, v = getter()
            if k is not None and v is not None:
                return k, v
        except Exception:
            continue
    raise RuntimeError("could not read past_key_values from this transformers version")


class Stats:
    """Streaming absmax at several granularities + a token reservoir for SNR."""

    def __init__(self, num_layers: int, heads: int, dim: int, sample_tokens: int):
        z = lambda *s: torch.zeros(*s, dtype=torch.float32, device="cuda")  # noqa: E731
        self.layer = z(num_layers)
        self.head = z(num_layers, heads)
        self.chan = z(num_layers, dim)
        self.head_chan = z(num_layers, heads, dim)
        self.absvals: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
        self.reservoir: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
        self.sample_tokens = sample_tokens
        self.count = 0

    def add(self, layer: int, x: torch.Tensor) -> None:
        """x: (T, H, D) float32 on device."""
        a = x.abs()
        self.layer[layer] = torch.maximum(self.layer[layer], a.max())
        self.head[layer] = torch.maximum(self.head[layer], a.amax(dim=(0, 2)))
        self.chan[layer] = torch.maximum(self.chan[layer], a.amax(dim=(0, 1)))
        self.head_chan[layer] = torch.maximum(self.head_chan[layer], a.amax(dim=0))
        if layer == 0:
            self.count += x.shape[0]
        have = sum(t.shape[0] for t in self.reservoir[layer])
        if have < self.sample_tokens:
            take = min(x.shape[0], self.sample_tokens - have)
            idx = torch.randperm(x.shape[0], device=x.device)[:take]
            self.reservoir[layer].append(x[idx].to(torch.float16).cpu())
        # cheap tail sample for percentiles
        if len(self.absvals[layer]) < 64:
            flat = a.flatten()
            idx = torch.randint(0, flat.numel(), (min(200_000, flat.numel()),),
                                device=flat.device)
            self.absvals[layer].append(flat[idx].to(torch.float16).cpu())

    def sample(self, layer: int) -> torch.Tensor:
        return torch.cat(self.reservoir[layer]).float()

    def absvals_cat(self, layer: int) -> torch.Tensor:
        return torch.cat(self.absvals[layer]).float()


def collect(model, tokenizer, texts: List[str], max_len: int, sample_tokens: int,
            device) -> dict:
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_kv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)

    stats = {
        "k_post": Stats(n_layers, n_kv, dim, sample_tokens),
        "v": Stats(n_layers, n_kv, dim, sample_tokens),
        "k_pre": Stats(n_layers, n_kv, dim, sample_tokens),
    }

    pre_rope: Dict[int, torch.Tensor] = {}
    hooks = []
    layers = model.model.layers

    def mk_hook(i):
        def hook(_mod, _inp, out):
            t = out.detach()
            pre_rope[i] = t.reshape(t.shape[0], t.shape[1], n_kv, dim)
        return hook

    for i, layer in enumerate(layers):
        attn = layer.self_attn
        if hasattr(attn, "k_proj"):
            hooks.append(attn.k_proj.register_forward_hook(mk_hook(i)))

    with torch.no_grad():
        for text in texts:
            ids = tokenizer(text, return_tensors="pt", truncation=True,
                            max_length=max_len).input_ids.to(device)
            if ids.shape[1] < 8:
                continue
            pre_rope.clear()
            out = model(ids, use_cache=True)
            past = out.past_key_values
            for i in range(n_layers):
                k, v = get_kv_from_cache(past, i)
                # (B, H, T, D) -> (T, H, D), batch is 1
                stats["k_post"].add(i, k[0].transpose(0, 1).float())
                stats["v"].add(i, v[0].transpose(0, 1).float())
                if i in pre_rope:
                    stats["k_pre"].add(i, pre_rope[i][0].float())
            del out, past
            torch.cuda.empty_cache()

    for h in hooks:
        h.remove()
    return {"stats": stats, "n_layers": n_layers, "n_kv_heads": n_kv, "head_dim": dim}


# ------------------------------------------------------------------------ metrics


def scale_from_absmax(absmax: torch.Tensor, fmt: str) -> torch.Tensor:
    fp8_max = FP8_E4M3_MAX if fmt == "e4m3" else FP8_E5M2_MAX
    return (absmax / fp8_max).clamp_min(1e-12)


def eval_granularity(sample: torch.Tensor, stats: Stats, layer: int, gran: str,
                     fmt: str, global_absmax: float) -> dict:
    """sample: (T,H,D) fp32 on cpu/gpu. Returns SNR / clip / rel-L2 for one scale mode."""
    if gran == "global":
        absmax = torch.tensor(global_absmax, device=sample.device)
        scale = scale_from_absmax(absmax, fmt)
    elif gran == "per_layer":
        scale = scale_from_absmax(stats.layer[layer].to(sample.device), fmt)
    elif gran == "per_head":
        scale = scale_from_absmax(stats.head[layer].to(sample.device), fmt).view(1, -1, 1)
    elif gran == "per_channel":
        scale = scale_from_absmax(stats.chan[layer].to(sample.device), fmt).view(1, 1, -1)
    elif gran == "per_head_channel":
        scale = scale_from_absmax(stats.head_chan[layer].to(sample.device), fmt).unsqueeze(0)
    elif gran == "per_token_dynamic":
        amax = sample.abs().amax(dim=(1, 2), keepdim=True)
        scale = scale_from_absmax(amax, fmt)
    else:
        raise ValueError(gran)
    deq, clipped = fake_quant(sample, scale, fmt)
    return {
        "snr_db": snr_db(sample, deq),
        "clip_frac": clipped,
        "rel_l2": rel_l2(sample, deq),
        "n_scales": int(scale.numel()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--sample-tokens", type=int, default=4096)
    ap.add_argument("--layers-report", default="0,mid,last")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    args = ap.parse_args()
    device = require_cuda()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    banner(f"Loading {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=getattr(torch, args.dtype), device_map=None,
        attn_implementation="eager",
    ).to(device).eval()

    out: dict = {"args": vars(args), "domains": {}}
    collected = {}
    for domain, texts in CORPORA.items():
        banner(f"Collecting KV statistics: domain={domain} ({len(texts)} texts)")
        collected[domain] = collect(model, tokenizer, texts, args.max_len,
                                    args.sample_tokens, device)
        kv("tokens seen", collected[domain]["stats"]["k_post"].count)

    n_layers = collected["en"]["n_layers"]
    n_kv = collected["en"]["n_kv_heads"]
    dim = collected["en"]["head_dim"]
    kv("layers / kv_heads / head_dim", f"{n_layers} / {n_kv} / {dim}")
    kv("KV bytes per token @fp16", 2 * n_layers * n_kv * dim * 2)
    kv("KV bytes per token @fp8", 2 * n_layers * n_kv * dim * 1)
    out["model_shape"] = {"num_layers": n_layers, "num_kv_heads": n_kv, "head_dim": dim}

    named = {"first": 0, "mid": n_layers // 2, "last": n_layers - 1}
    report_layers = sorted(
        {
            int(spec) if spec.strip().lstrip("-").isdigit() else named.get(spec.strip(), 0)
            for spec in args.layers_report.split(",")
            if spec.strip()
        }
    )
    report_layers = [i for i in report_layers if 0 <= i < n_layers] or [0]
    kv("layers reported in detail", report_layers)

    del model
    torch.cuda.empty_cache()

    # ---------------------------------------------------------- Q4: K vs V, and RoPE
    banner("Q4  K vs V absmax per layer, and what RoPE does to K")
    st = collected["en"]["stats"]
    print(f"  {'layer':>5} {'|K|max pre':>11} {'|K|max post':>12} {'|V|max':>9} "
          f"{'K/V ratio':>10} {'RoPE ratio':>11}")
    kv_layers = []
    for i in range(n_layers):
        kpre = st["k_pre"].layer[i].item() if st["k_pre"].layer[i] > 0 else float("nan")
        kpost = st["k_post"].layer[i].item()
        vmax = st["v"].layer[i].item()
        row = {"layer": i, "k_pre_absmax": kpre, "k_post_absmax": kpost,
               "v_absmax": vmax, "k_over_v": kpost / vmax,
               "rope_ratio": kpost / kpre if kpre == kpre else None}
        kv_layers.append(row)
        if i in report_layers or n_layers <= 8:
            print(f"  {i:>5} {kpre:>11.3f} {kpost:>12.3f} {vmax:>9.3f} "
                  f"{row['k_over_v']:>10.2f} "
                  f"{(row['rope_ratio'] or float('nan')):>11.3f}")
    out["k_v_per_layer"] = kv_layers
    all_k = max(r["k_post_absmax"] for r in kv_layers)
    all_v = max(r["v_absmax"] for r in kv_layers)
    kv("global |K| absmax (all layers)", all_k)
    kv("global |V| absmax (all layers)", all_v)
    kv("=> K needs a scale this many x larger than V", all_k / all_v)
    kv("layer with max |K|", max(kv_layers, key=lambda r: r["k_post_absmax"])["layer"])
    kv("layer with min |K|", min(kv_layers, key=lambda r: r["k_post_absmax"])["layer"])
    kv("across-layer |K| spread (max/min)",
       all_k / min(r["k_post_absmax"] for r in kv_layers))

    # ---------------------------------------------------- Q6: outlier structure
    banner("Q6  outlier structure (why a static scale can be surprised)")
    outliers = []
    for i in report_layers:
        for tag in ("k_post", "v"):
            s = collected["en"]["stats"][tag]
            av = s.absvals_cat(i)
            head_max = s.head[i].cpu()
            chan_max = s.chan[i].cpu()
            row = {
                "layer": i, "tensor": tag,
                "absmax": s.layer[i].item(),
                "p99_9": torch.quantile(av[:200000], 0.999).item(),
                "p99_99": torch.quantile(av[:200000], 0.9999).item(),
                "median": av.median().item(),
                "absmax_over_p99_9": s.layer[i].item()
                / max(torch.quantile(av[:200000], 0.999).item(), 1e-9),
                "head_max_over_median": (head_max.max() / head_max.median()).item(),
                "chan_max_over_median": (chan_max.max() / chan_max.median()).item(),
            }
            outliers.append(row)
            print(f"\n  layer {i} {tag}")
            kv("absmax", row["absmax"])
            kv("p99.9 / p99.99 of |x|", f"{row['p99_9']:.4g} / {row['p99_99']:.4g}")
            kv("absmax / p99.9  (outlier headroom wasted)", row["absmax_over_p99_9"])
            kv("per-head absmax  max/median", row["head_max_over_median"])
            kv("per-channel absmax max/median", row["chan_max_over_median"])
    out["outliers"] = outliers

    # ------------------------------------------- Q3 / #10: granularity x format
    banner("Q3 + #10  scale granularity x FP8 format")
    grans = ["global", "per_layer", "per_head", "per_channel", "per_head_channel",
             "per_token_dynamic"]
    table = []
    for tag, gmax in (("k_post", all_k), ("v", all_v)):
        for fmt in ("e4m3", "e5m2"):
            print(f"\n  tensor={tag}  format={fmt}")
            print(f"    {'granularity':<20} {'#scales':>8} {'SNR dB':>8} "
                  f"{'clip%':>8} {'relL2':>9}")
            for gran in grans:
                accum = {"snr_db": [], "clip_frac": [], "rel_l2": [], "n_scales": 0}
                for i in report_layers:
                    s = collected["en"]["stats"][tag]
                    sample = s.sample(i).to(device)
                    m = eval_granularity(sample, s, i, gran, fmt, gmax)
                    for k_ in ("snr_db", "clip_frac", "rel_l2"):
                        accum[k_].append(m[k_])
                    accum["n_scales"] = m["n_scales"]
                    del sample
                row = {
                    "tensor": tag, "format": fmt, "granularity": gran,
                    "n_scales_per_layer": accum["n_scales"],
                    "snr_db": sum(accum["snr_db"]) / len(accum["snr_db"]),
                    "clip_frac": sum(accum["clip_frac"]) / len(accum["clip_frac"]),
                    "rel_l2": sum(accum["rel_l2"]) / len(accum["rel_l2"]),
                }
                table.append(row)
                print(f"    {gran:<20} {row['n_scales_per_layer']:>8} "
                      f"{row['snr_db']:>8.2f} {100 * row['clip_frac']:>7.3f}% "
                      f"{row['rel_l2']:>9.4f}")
    out["granularity_table"] = table

    # ------------------------------------------------- Q2: cross-domain calibration
    banner("Q2  cross-domain calibration (fit scales on EN, run on ZH / code)")
    cross = []
    for fmt in ("e4m3",):
        for gran in ("per_layer", "per_head"):
            for tag in ("k_post", "v"):
                for domain in CORPORA:
                    src = collected["en"]["stats"][tag]  # scales from EN
                    dst = collected[domain]["stats"][tag]  # data from `domain`
                    snrs, clips, absratio = [], [], []
                    for i in report_layers:
                        sample = dst.sample(i).to(device)
                        m = eval_granularity(sample, src, i, gran, fmt,
                                             all_k if tag == "k_post" else all_v)
                        snrs.append(m["snr_db"])
                        clips.append(m["clip_frac"])
                        absratio.append(
                            (dst.layer[i] / src.layer[i].clamp_min(1e-9)).item()
                        )
                        del sample
                    row = {
                        "format": fmt, "granularity": gran, "tensor": tag,
                        "eval_domain": domain,
                        "snr_db": sum(snrs) / len(snrs),
                        "clip_frac": sum(clips) / len(clips),
                        "absmax_ratio_vs_en": sum(absratio) / len(absratio),
                    }
                    cross.append(row)
                    print(f"  {gran:<12} {tag:<7} eval={domain:<5} "
                          f"SNR={row['snr_db']:>7.2f} dB  "
                          f"clip={100 * row['clip_frac']:>6.3f}%  "
                          f"absmax(domain)/absmax(EN)={row['absmax_ratio_vs_en']:.3f}")
    out["cross_domain"] = cross
    print(
        "\n  Read this for Q2: if absmax(domain)/absmax(EN) > 1 the EN-fitted scale is\n"
        "  too small and the new domain CLIPS. clip% is the number to alert on in\n"
        "  production -- it is computable online without any labels."
    )

    save_json("07_kv_distribution", out)


if __name__ == "__main__":
    main()
