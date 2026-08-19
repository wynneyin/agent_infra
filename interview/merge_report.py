#!/usr/bin/env python3
"""Collate interview/results/*.json into interview/RESULTS.md.

The important output is the first table: 题号 -> 实测数字. Those are the blanks in
ANSWERS_CN.md. Everything after it is the supporting detail, so that when the
interviewer asks "how do you know", the answer is a row in a table with the
measurement conditions attached.

  python interview/merge_report.py
  python interview/merge_report.py --results-dir some/other/dir
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

HERE = Path(__file__).resolve().parent
GiB = 1 << 30
MiB = 1 << 20


def load(results_dir: Path) -> Dict[str, dict]:
    blobs: Dict[str, dict] = {}
    for p in sorted(results_dir.glob("*.json")):
        try:
            blobs[p.stem] = json.loads(p.read_text())
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] {p.name}: {exc}")
    extra = results_dir / "fp8_eval" / "summary.json"
    if extra.is_file():
        try:
            blobs["fp8_eval_summary"] = {"rows": json.loads(extra.read_text())}
        except Exception:
            pass
    return blobs


def dig(blob: Optional[dict], *path, default=None):
    cur: Any = blob
    for key in path:
        if cur is None:
            return default
        if isinstance(key, int):
            if not isinstance(cur, list) or len(cur) <= key:
                return default
            cur = cur[key]
        else:
            if not isinstance(cur, dict) or key not in cur:
                return default
            cur = cur[key]
    return default if cur is None else cur


def row_for(rows: Optional[list], key: str, value) -> Optional[dict]:
    for r in rows or []:
        if r.get(key) == value:
            return r
    return None


def num(x, spec=",.4g", suffix=""):
    if x is None or isinstance(x, str):
        return "—" if x is None else x
    try:
        return format(float(x), spec) + suffix
    except (TypeError, ValueError):
        return str(x)


def pctf(x, digits=2):
    return "—" if x is None else f"{100.0 * float(x):.{digits}f}%"


# --------------------------------------------------------------- the answer table


def answer_table(b: Dict[str, dict]) -> List[tuple]:
    """(题号, 指标, 值, 来源) rows. Every value here is measured, never assumed."""
    env = b.get("00_env_peak")
    r_eager = b.get("01_roofline_eager")
    r_graph = b.get("01_roofline_graph")
    l_eager = b.get("02_launch_overhead_eager")
    l_graph = b.get("02_launch_overhead_graph")
    a_eager = b.get("03_ablation_eager")
    a_graph = b.get("03_ablation_graph")
    stall = b.get("05_prefill_stall_eager")
    pit = b.get("06_graph_capture_pitfalls")
    dist = b.get("07_kv_distribution")
    ctx = b.get("08_fp8_error_vs_ctx")
    mem = b.get("09_mem_accounting_eager")
    memg = b.get("09_mem_accounting_graph")

    dec_e = dig(r_eager, "decode", default=[]) or []
    dec_g = dig(r_graph, "decode", default=[]) or []
    pre_e = dig(r_eager, "prefill", default=[]) or []
    small = dec_e[0] if dec_e else None
    big = dec_e[-1] if dec_e else None
    pre_big = pre_e[-1] if pre_e else None
    l_dec = dig(l_eager, "decode", default=[]) or []
    l_dec_g = dig(l_graph, "decode", default=[]) or []
    l_small = l_dec[0] if l_dec else None
    l_big = l_dec[-1] if l_dec else None

    def bucket_speedup(preset="aios", bs=None):
        blob = b.get(f"04_buckets_{preset}")
        lat = dig(blob, "latency", default=[]) or []
        if not lat:
            return None
        if bs is None:
            return max(lat, key=lambda r: r.get("speedup", 0))
        return row_for(lat, "bs", bs)

    gran = dig(dist, "granularity_table", default=[]) or []

    def g(tensor, fmt, granularity, field):
        for r in gran:
            if (r.get("tensor") == tensor and r.get("format") == fmt
                    and r.get("granularity") == granularity):
                return r.get(field)
        return None

    cross = dig(dist, "cross_domain", default=[]) or []

    def x(domain, tensor, granularity, field):
        for r in cross:
            if (r.get("eval_domain") == domain and r.get("tensor") == tensor
                    and r.get("granularity") == granularity):
                return r.get(field)
        return None

    cfgs = dig(ctx, "configs", default={}) or {}

    def ctx_bucket_delta(name, which=-1):
        buckets = dig(cfgs, name, "buckets", default=[]) or []
        return dig(buckets, which, "delta_nll")

    rows: List[tuple] = [
        ("一 #1", "prefill 峰值 MFU / decode 峰值 MFU",
         f"{pctf(dig(pre_big,'mfu'))} / {pctf(dig(big,'mfu'))}", "01_roofline"),
        ("一 #1", "decode 峰值 MBU（带宽利用率）", pctf(dig(big, "mbu")), "01_roofline"),
        ("一 #3", "decode 算术强度 AI（bs=1 / bs=max）",
         f"{num(dig(small,'arithmetic_intensity'),'.2f')} / "
         f"{num(dig(big,'arithmetic_intensity'),'.2f')} FLOP/byte", "01_roofline"),
        ("一 #3", "prefill 算术强度 AI（最长 chunk）",
         num(dig(pre_big, "arithmetic_intensity"), ".1f") + " FLOP/byte", "01_roofline"),
        ("一 #4", "roofline 拐点（实测 GEMM 上限 / 实测 HBM 带宽）",
         num(dig(env, "ridge_point_flop_per_byte", "bf16"), ".1f") + " FLOP/byte",
         "00_env_peak"),
        ("一 #4", "实测 HBM 带宽",
         num(dig(env, "hbm_bandwidth_bytes_per_s", default=0) / 1e9, ".0f") + " GB/s",
         "00_env_peak"),
        ("一 #4", "实测 bf16 GEMM 上限",
         num(dig(env, "gemm_flops_per_s", "bf16", default=0) / 1e12, ".1f") + " TFLOP/s",
         "00_env_peak"),
        ("一 #5", "KV 每 token 字节数（fp16 / fp8）",
         f"{num(dig(mem,'kv_bytes_per_token','fp16'),',.0f')} / "
         f"{num(dig(mem,'kv_bytes_per_token','fp8'),',.0f')} B", "09_mem"),
        ("一 #9", "单次 kernel launch 的 host 开销",
         num(dig(l_eager, "micro", "eager_host_us_per_launch"), ".2f") + " us",
         "02_launch"),
        ("一 #9", "graph replay 每节点开销",
         num(dig(l_eager, "micro", "graph_us_per_kernel"), ".2f") + " us", "02_launch"),
        ("一 #9", "一个 decode step 的 kernel 数 / host launch 时间",
         f"{num(dig(l_big,'kernels_per_step'),',.0f')} 个 / "
         f"{num(dig(l_big,'cuda_launch_host_us_per_step'),',.0f')} us", "02_launch"),
        ("一 #9", "host launch / device 时间比（decode bs=1 / bs=max）",
         f"{num(dig(l_small,'host_launch_to_device_ratio'),'.2f')} / "
         f"{num(dig(l_big,'host_launch_to_device_ratio'),'.2f')}", "02_launch"),
        ("一 #10", "E4M3 vs E5M2 在 KV 上的 SNR（K，per-head）",
         f"{num(g('k_post','e4m3','per_head','snr_db'),'.2f')} dB vs "
         f"{num(g('k_post','e5m2','per_head','snr_db'),'.2f')} dB", "07_kv_dist"),
        ("二 Q1", "注入 8K prompt 造成的 decode 停顿",
         num(dig(stall, "unlimited_budget", "stall_ms"), ".1f") + " ms",
         "05_prefill_stall"),
        ("二 Q1", "= 相当于丢掉多少个 decode step",
         num(dig(stall, "unlimited_budget", "stall_in_tpot_multiples"), ".1f"),
         "05_prefill_stall"),
        ("二 Q1", "稳态 TPOT / 窗口内 TPOT p99",
         f"{num(dig(stall,'unlimited_budget','steady_tpot_ms'),'.2f')} / "
         f"{num(dig(stall,'unlimited_budget','tpot_p99_over_window'),'.1f')} ms",
         "05_prefill_stall"),
        ("二 Q2", "chunked prefill 投影：TPOT p99 改善",
         num(dig(stall, "chunked_projection", "p99_improvement_x"), ".1f") + "x",
         "05_prefill_stall"),
        ("二 Q2", "chunked prefill 代价：该长请求 TTFT 增加",
         num(dig(stall, "chunked_projection", "ttft_penalty_ms"), "+.1f") + " ms",
         "05_prefill_stall"),
        ("二 Q5", "page/block table 开销 @1000 并发（page_size=1 / 16）",
         f"{num(dig(row_for(dig(mem,'block_table_rows'),'reqs',1000),'block_1_bytes', default=0)/MiB,',.1f')}"
         f" / {num(dig(row_for(dig(mem,'block_table_rows'),'reqs',1000),'block_16_bytes', default=0)/MiB,',.2f')} MiB",
         "09_mem"),
        ("二 Q5", "block_size=16 的 table 占 KV 的比例",
         pctf(dig(row_for(dig(mem, "block_table_rows"), "reqs", 1000),
                  "block16_pct_of_kv", default=0) / 100, 4),
         "09_mem"),
        ("二 Q9", "static batching -> continuous batching",
         num(dig(a_eager, "modes", "cont", "goodput_tok_s", default=0)
             / max(dig(a_eager, "modes", "static", "goodput_tok_s", default=1), 1e-9),
             ".2f") + "x", "03_ablation"),
        ("二 Q9", "单请求串行 -> continuous batching",
         num(dig(a_eager, "modes", "cont", "goodput_tok_s", default=0)
             / max(dig(a_eager, "modes", "seq", "goodput_tok_s", default=1), 1e-9),
             ".2f") + "x", "03_ablation"),
        ("二 Q9", "+ CUDA graph（同一 workload）",
         num(dig(a_graph, "modes", "cont", "goodput_tok_s", default=0)
             / max(dig(a_eager, "modes", "cont", "goodput_tok_s", default=1), 1e-9),
             ".2f") + "x", "03_ablation"),
        ("二 Q9", "paged KV 的容量增益（vs 按 max_seq_len 预留）",
         num(dig(a_eager, "capacity", "gain_vs_model_max"), ".1f") + "x", "03_ablation"),
        ("二 Q9", "static batching 的输出 padding 浪费",
         pctf(dig(a_eager, "modes", "static", "wasted_fraction"), 1), "03_ablation"),
        ("三 Q4", "每 step 3 个 H2D copy 的 host 成本",
         num(dig(pit, "tests", "input_copy_cost", "detail", "host_us_per_step"), ".1f")
         + " us", "06_pitfalls"),
        ("三 Q4", "graph replay 后 decode step 的 launch 调用数",
         f"{num(dig(l_dec_g[-1] if l_dec_g else None,'cuda_launch_calls_per_step'),',.0f')}"
         f" (graph) vs {num(dig(l_big,'cuda_launch_calls_per_step'),',.0f')} (eager)",
         "02_launch"),
        ("三 Q5", "aios 默认桶列表",
         str(dig(b.get("04_buckets_aios"), "buckets")), "04_buckets"),
        ("三 Q6", "bs=17 落到的桶 / FLOP 浪费 / 实际时间损失",
         (lambda r: "—" if not r else
          f"{r.get('bucket')} / {pctf(r.get('pad_compute_waste'),1)} / "
          f"{num(r.get('graph_p50_ms'),'.3f')}ms vs eager {num(r.get('eager_p50_ms'),'.3f')}ms"
          )(bucket_speedup("aios", 17)), "04_buckets"),
        ("三 Q6", "CUDA graph 最大加速（某 bs）",
         (lambda r: "—" if not r else f"{num(r.get('speedup'),'.2f')}x @bs={r.get('bs')}")(
             bucket_speedup("aios")), "04_buckets"),
        ("三 Q7", "捕获显存总量 / 每桶（aios 预设）",
         f"{num(dig(b.get('04_buckets_aios'),'graph_bytes', default=0)/MiB,',.1f')} / "
         f"{num(dig(b.get('04_buckets_aios'),'graph_bytes_per_bucket', default=0)/MiB,',.2f')} MiB",
         "04_buckets"),
        ("三 Q7", "捕获耗时（aios 预设 / dense 预设）",
         f"{num(dig(b.get('04_buckets_aios'),'capture_seconds'),'.1f')} / "
         f"{num(dig(b.get('04_buckets_dense'),'capture_seconds'),'.1f')} s", "04_buckets"),
        ("三 Q7", "捕获显存换算成 KV tokens",
         num(dig(b.get("04_buckets_aios"), "graph_bytes", default=0)
             / max(dig(b.get("04_buckets_aios"), "kv_bytes_per_token", default=1), 1),
             ",.0f") + " tokens", "04_buckets"),
        ("三 Q8", "prefill 的 host launch / device 比（对比 decode）",
         f"{num(dig(l_eager,'prefill','host_launch_to_device_ratio'),'.3f')} vs "
         f"{num(dig(l_big,'host_launch_to_device_ratio'),'.2f')}", "02_launch"),
        ("三 Q9", "采样能否进 graph（softmax+topk+multinomial）",
         dig(pit, "tests", "sampling_in_capture", "observed", default="—"), "06_pitfalls"),
        ("三 Q9", "graph 内 RNG 每次 replay 是否变化",
         str(dig(pit, "tests", "rng_in_capture", "detail",
                 "values_differ_between_replays", default="—")), "06_pitfalls"),
        ("四 Q1", "K per-head E4M3 的 SNR / clip 率 / 相对 L2",
         f"{num(g('k_post','e4m3','per_head','snr_db'),'.2f')} dB / "
         f"{pctf(g('k_post','e4m3','per_head','clip_frac'),3)} / "
         f"{num(g('k_post','e4m3','per_head','rel_l2'),'.4f')}", "07_kv_dist"),
        ("四 Q3", "per-tensor / per-layer / per-head / per-channel 的 SNR（K）",
         " / ".join(num(g("k_post", "e4m3", gr, "snr_db"), ".2f")
                    for gr in ("global", "per_layer", "per_head", "per_channel")) + " dB",
         "07_kv_dist"),
        ("四 Q3", "动态 per-token 的 SNR（上界参照）",
         num(g("k_post", "e4m3", "per_token_dynamic", "snr_db"), ".2f") + " dB",
         "07_kv_dist"),
        ("四 Q4", "|K|max / |V|max（全局，逐层见 07 表）",
         (lambda rows: "—" if not rows else
          f"{max(r.get('k_post_absmax', 0) for r in rows):.2f} / "
          f"{max(r.get('v_absmax', 0) for r in rows):.2f} = "
          f"{max(r.get('k_post_absmax', 0) for r in rows) / max(max(r.get('v_absmax', 0) for r in rows), 1e-9):.2f}x"
          )(dig(dist, "k_v_per_layer", default=[])),
         "07_kv_dist"),
        ("四 Q4", "RoPE 对 K 幅度的放大（首层）",
         num(dig(dist, "k_v_per_layer", 0, "rope_ratio"), ".3f") + "x", "07_kv_dist"),
        ("四 Q4", "V per-head E4M3 SNR（与 K 对比）",
         f"{num(g('v','e4m3','per_head','snr_db'),'.2f')} dB vs K "
         f"{num(g('k_post','e4m3','per_head','snr_db'),'.2f')} dB", "07_kv_dist"),
        ("四 Q2", "EN 标定 -> ZH / code 的 clip 率（per-layer, K）",
         f"{pctf(x('zh','k_post','per_layer','clip_frac'),3)} / "
         f"{pctf(x('code','k_post','per_layer','clip_frac'),3)}"
         f"（EN 自身 {pctf(x('en','k_post','per_layer','clip_frac'),3)}）", "07_kv_dist"),
        ("四 Q2", "absmax(域)/absmax(EN)（K，ZH / code）",
         f"{num(x('zh','k_post','per_layer','absmax_ratio_vs_en'),'.3f')} / "
         f"{num(x('code','k_post','per_layer','absmax_ratio_vs_en'),'.3f')}", "07_kv_dist"),
        ("四 Q5", "静态 scale vs 设备端动态 scale 的开销",
         f"{num(dig(pit,'tests','static_scale_cost','detail','dynamic_overhead_us'),'.1f')} us "
         f"({num(dig(pit,'tests','static_scale_cost','detail','dynamic_overhead_pct'),'.1f')}%)",
         "06_pitfalls"),
        ("四 Q5", "device 端 absmax 能否被捕获 / host 端 .item() 能否",
         f"{dig(pit,'tests','dynamic_scale_gpu','observed', default='—')} / "
         f"{dig(pit,'tests','dynamic_scale_host','observed', default='—')}", "06_pitfalls"),
        ("四 Q6", "absmax / p99.9 （被离群点浪费的量化档位）",
         num(dig(dist, "outliers", 0, "absmax_over_p99_9"), ".2f") + "x", "07_kv_dist"),
        ("四 Q6", "per-head absmax 的 max/median",
         num(dig(dist, "outliers", 0, "head_max_over_median"), ".2f") + "x", "07_kv_dist"),
        ("四 Q7", "fp8 KV 的 PPL 相对上升（真实前向，不是估计）",
         pctf(dig(cfgs, "fp8_kv", "ppl_rel_increase"), 3), "08_fp8_error"),
        ("四 Q7", "fp8 KV 的 top-1 一致率",
         pctf(dig(cfgs, "fp8_kv", "top1_agreement"), 3), "08_fp8_error"),
        ("四 Q7", "needle 检索准确率 fp16 / fp8",
         f"{pctf(dig(b.get('11_needle_auto'),'overall_accuracy'),1)} / "
         f"{pctf(dig(b.get('11_needle_fp8_e4m3'),'overall_accuracy'),1)}", "11_needle"),
        ("四 Q8", "ΔNLL 首个位置桶 -> 最后位置桶（是否累积）",
         f"{num(ctx_bucket_delta('fp8_kv', 0),'+.5f')} -> "
         f"{num(ctx_bucket_delta('fp8_kv', -1),'+.5f')}", "08_fp8_error"),
        ("四 Q8", "只量化 K vs 只量化 V 的 PPL 上升",
         f"{pctf(dig(cfgs,'fp8_k_only','ppl_rel_increase'),3)} vs "
         f"{pctf(dig(cfgs,'fp8_v_only','ppl_rel_increase'),3)}", "08_fp8_error"),
        ("四 Q9", "KV 减半后的容量倍数（精确）",
         num(dig(mem, "concurrency", "capacity_multiplier"), ".2f") + "x", "09_mem"),
        ("四 Q9", "固定开销 / KV 预算（决定 2x 能不能落地）",
         num(dig(mem, "concurrency", "fixed_over_kv"), ".3f"), "09_mem"),
        ("四 Q9", "batch 翻倍带来的吞吐效率（<1 说明容量≠吞吐）",
         (lambda d: "—" if not d else (lambda ks: num(
             (d[ks[-1]]["tok_s"] / d[ks[0]]["tok_s"]) / (int(ks[-1]) / int(ks[0])), ".2f")
          )(sorted(d, key=int)))(dig(mem, "decode_latency_vs_bs")), "09_mem"),
        ("五 Q3", "graph 静态显存 eager vs graph 配置下的引擎占用差",
         f"{num((dig(memg,'engine_consumed_bytes', default=0) - dig(mem,'engine_consumed_bytes', default=0))/MiB,',.1f')} MiB",
         "09_mem"),
        ("五 Q4", "graph 打开后 decode 的 MBU（下一个瓶颈判据）",
         pctf(dig(dec_g[-1] if dec_g else None, "mbu")), "01_roofline"),
    ]
    return rows


# ------------------------------------------------------------------ md rendering


def cell(c) -> str:
    """Markdown table cells cannot contain a bare pipe -- and |K| shows up a lot here."""
    return "" if c is None else str(c).replace("|", "\\|")


def md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(cell(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(cell(c) for c in r) + " |")
    return "\n".join(out)


SECTIONS: List[tuple] = []


def section(title: str, *keys: str):
    def deco(fn: Callable[[Dict[str, dict]], Optional[str]]):
        SECTIONS.append((title, keys, fn))
        return fn
    return deco


@section("00 硬件天花板", "00_env_peak")
def s00(b):
    e = b["00_env_peak"]
    rows = [
        ["实测 HBM 带宽", f"{e['hbm_bandwidth_bytes_per_s'] / 1e9:,.0f} GB/s"],
        *[[f"实测 GEMM 上限 ({k})", f"{v / 1e12:,.1f} TFLOP/s"]
          for k, v in (e.get("gemm_flops_per_s") or {}).items()],
        *[[f"roofline 拐点 ({k})", f"{v:,.1f} FLOP/byte"]
          for k, v in (e.get("ridge_point_flop_per_byte") or {}).items()],
    ]
    return md_table(["量", "值"], rows)


@section("01 Roofline：prefill vs decode", "01_roofline_eager")
def s01(b):
    out = []
    for tag in ("eager", "graph"):
        blob = b.get(f"01_roofline_{tag}")
        if not blob:
            continue
        out.append(f"**decode（{tag}）**\n")
        out.append(md_table(
            ["bs", "ctx", "AI FLOP/byte", "p50 ms", "tok/s", "MFU", "MBU"],
            [[r.get("batch_size"), r.get("ctx_len"),
              f"{r.get('arithmetic_intensity', 0):.2f}", f"{r.get('p50_ms', 0):.3f}",
              f"{r.get('tok_per_s', 0):,.0f}", pctf(r.get("mfu")), pctf(r.get("mbu"))]
             for r in blob.get("decode") or []]))
        out.append(f"\n**prefill（{tag}）**\n")
        out.append(md_table(
            ["tokens", "AI FLOP/byte", "p50 ms", "tok/s", "MFU", "MBU"],
            [[r.get("tokens"), f"{r.get('arithmetic_intensity', 0):.1f}",
              f"{r.get('p50_ms', 0):.3f}", f"{r.get('tok_per_s', 0):,.0f}",
              pctf(r.get("mfu")), pctf(r.get("mbu"))]
             for r in blob.get("prefill") or []]))
    return "\n".join(out)


@section("02 Kernel launch 开销普查", "02_launch_overhead_eager")
def s02(b):
    out = []
    for tag in ("eager", "graph"):
        blob = b.get(f"02_launch_overhead_{tag}")
        if not blob:
            continue
        m = blob.get("micro") or {}
        out.append(f"**微基准（{tag}）**: eager host {m.get('eager_host_us_per_launch', 0):.2f} "
                   f"us/launch，graph {m.get('graph_us_per_kernel', 0):.2f} us/node，"
                   f"可省 {m.get('host_overhead_removed_us', 0):.2f} us/kernel\n")
        out.append(md_table(
            ["phase", "bs", "kernels/step", "cudaLaunchKernel/step",
             "cudaGraphLaunch/step", "host launch us", "device us", "host/device", "ms/step"],
            [["decode", r.get("batch_size"), f"{r.get('kernels_per_step', 0):,.0f}",
              f"{r.get('cuda_launch_calls_per_step', 0):,.0f}",
              f"{r.get('graph_launch_calls_per_step', 0):,.0f}",
              f"{r.get('cuda_launch_host_us_per_step', 0):,.0f}",
              f"{r.get('kernel_device_us_per_step', 0):,.0f}",
              f"{r.get('host_launch_to_device_ratio', 0):.2f}",
              f"{r.get('wall_ms_p50', 0):.3f}"]
             for r in blob.get("decode") or []]
            + ([["prefill", (blob.get("prefill") or {}).get("batch_size"),
                 f"{(blob.get('prefill') or {}).get('kernels_per_step', 0):,.0f}",
                 f"{(blob.get('prefill') or {}).get('cuda_launch_calls_per_step', 0):,.0f}",
                 f"{(blob.get('prefill') or {}).get('graph_launch_calls_per_step', 0):,.0f}",
                 f"{(blob.get('prefill') or {}).get('cuda_launch_host_us_per_step', 0):,.0f}",
                 f"{(blob.get('prefill') or {}).get('kernel_device_us_per_step', 0):,.0f}",
                 f"{(blob.get('prefill') or {}).get('host_launch_to_device_ratio', 0):.3f}",
                 f"{(blob.get('prefill') or {}).get('wall_ms_p50', 0):.3f}"]]
               if blob.get("prefill") else [])))
    return "\n".join(out)


@section("03 “20x” 拆解", "03_ablation_eager")
def s03(b):
    e = b["03_ablation_eager"]
    g = b.get("03_ablation_graph") or {}
    modes = dict(e.get("modes") or {})
    for k, v in (g.get("modes") or {}).items():
        modes[f"{k}+graph"] = v
    order = [k for k in ("seq", "static", "cont", "cont+graph") if k in modes]
    base = modes[order[0]]["goodput_tok_s"] if order else 1.0
    rows, prev = [], None
    for k in order:
        m = modes[k]
        rows.append([k, f"{m['seconds']:.2f}", f"{m['goodput_tok_s']:,.1f}",
                     f"{m['issued_tok_s']:,.1f}", pctf(m["wasted_fraction"], 1),
                     "—" if prev is None else f"{m['goodput_tok_s'] / prev:.2f}x",
                     f"{m['goodput_tok_s'] / base:.2f}x"])
        prev = m["goodput_tok_s"]
    cap = e.get("capacity") or {}
    return (md_table(["配置", "秒", "goodput tok/s", "issued tok/s", "padding 浪费",
                      "相对上一档", "相对基线"], rows)
            + "\n\n**paged KV 的容量贡献**（不是 step 变快，而是 batch 变大）\n\n"
            + md_table(["口径", "并发数"],
                       [["paged（按实际用量）", f"{cap.get('concurrency_paged_exact', 0):,.1f}"],
                        ["按 workload 最长预留", f"{cap.get('concurrency_reserve_workload_max', 0):,.1f}"],
                        ["按 max_seq_len 预留", f"{cap.get('concurrency_reserve_model_max', 0):,.2f}"],
                        ["→ 增益 vs max_seq_len 预留", f"{cap.get('gain_vs_model_max', 0):,.1f}x"]]))


@section("04 CUDA graph 桶策略", "04_buckets_aios")
def s04(b):
    presets = [k for k in b if k.startswith("04_buckets_")]
    rows = []
    for k in sorted(presets):
        blob = b[k]
        rows.append([k.replace("04_buckets_", ""), len(blob.get("buckets") or []),
                     f"{blob.get('capture_seconds', 0):.1f}",
                     f"{blob.get('graph_bytes', 0) / MiB:,.1f}",
                     f"{blob.get('graph_bytes_per_bucket', 0) / MiB:,.2f}",
                     f"{blob.get('graph_bytes', 0) / max(blob.get('kv_bytes_per_token', 1), 1):,.0f}"])
    out = [md_table(["预设", "桶数", "捕获秒", "总显存 MiB", "每桶 MiB", "≈放弃的 KV tokens"], rows)]
    for k in sorted(presets):
        lat = b[k].get("latency") or []
        if not lat:
            continue
        out.append(f"\n**{k.replace('04_buckets_', '')}**\n")
        out.append(md_table(
            ["bs", "落桶", "FLOP 浪费", "graph ms", "eager ms", "加速"],
            [[r["bs"], r["bucket"], pctf(r["pad_compute_waste"], 1),
              f"{r['graph_p50_ms']:.3f}", f"{r['eager_p50_ms']:.3f}",
              f"{r['speedup']:.2f}x"] for r in lat]))
    return "\n".join(out)


@section("05 长 prompt 打断 decode", "05_prefill_stall_eager")
def s05(b):
    blob = b["05_prefill_stall_eager"]
    u, w = blob.get("unlimited_budget") or {}, blob.get("with_budget") or {}
    proj = blob.get("chunked_projection") or {}
    rows = [
        ["稳态 TPOT p50", f"{u.get('steady_tpot_ms', 0):.2f} ms"],
        ["停顿时长", f"{u.get('stall_ms', 0):.1f} ms"],
        ["停顿 = 多少个 decode step", f"{u.get('stall_in_tpot_multiples', 0):.1f}"],
        ["窗口 TPOT p99", f"{u.get('tpot_p99_over_window', 0):.1f} ms"],
        ["加 --prefill-budget 后停顿", f"{w.get('stall_ms', 0):.1f} ms（预期不变）"],
        ["chunked 投影：TPOT p99", f"{proj.get('projected_tpot_p99_ms', 0):.1f} ms"],
        ["chunked 投影：p99 改善", f"{proj.get('p99_improvement_x', 0):.1f}x"],
        ["chunked 投影：TTFT 代价", f"{proj.get('ttft_penalty_ms', 0):+.1f} ms"],
    ]
    curve = blob.get("prefill_curve_ms") or {}
    return (md_table(["量", "值"], rows) + "\n\n**prefill 延迟曲线**\n\n"
            + md_table(["prompt tokens", "p50 ms"],
                       [[k, f"{v:.2f}"] for k, v in sorted(
                           curve.items(), key=lambda kv_: int(kv_[0]))]))


@section("06 什么能进 CUDA graph", "06_graph_capture_pitfalls")
def s06(b):
    tests = (b["06_graph_capture_pitfalls"].get("tests") or {})
    rows = []
    for name, t in tests.items():
        detail = t.get("detail") or {}
        note = detail.get("note") or t.get("error_type") or ""
        rows.append([name, t.get("expected"), t.get("observed"),
                     "✅" if t.get("expected") == t.get("observed") else "⚠️",
                     str(note)[:110]])
    return md_table(["测试", "预期", "实测", "一致", "说明"], rows)


@section("07 KV 分布与 scale 粒度", "07_kv_distribution")
def s07(b):
    blob = b["07_kv_distribution"]
    out = []
    gran = blob.get("granularity_table") or []
    if gran:
        out.append("**粒度 x 格式**\n")
        out.append(md_table(
            ["tensor", "格式", "粒度", "#scales/层", "SNR dB", "clip 率", "rel L2"],
            [[r["tensor"], r["format"], r["granularity"], r["n_scales_per_layer"],
              f"{r['snr_db']:.2f}", pctf(r["clip_frac"], 3), f"{r['rel_l2']:.4f}"]
             for r in gran]))
    cross = blob.get("cross_domain") or []
    if cross:
        out.append("\n**跨域标定（scale 来自 EN）**\n")
        out.append(md_table(
            ["粒度", "tensor", "评测域", "SNR dB", "clip 率", "absmax/EN"],
            [[r["granularity"], r["tensor"], r["eval_domain"], f"{r['snr_db']:.2f}",
              pctf(r["clip_frac"], 3), f"{r['absmax_ratio_vs_en']:.3f}"] for r in cross]))
    o = blob.get("outliers") or []
    if o:
        out.append("\n**离群结构**\n")
        out.append(md_table(
            ["层", "tensor", "absmax", "p99.9", "absmax/p99.9", "head max/median",
             "chan max/median"],
            [[r["layer"], r["tensor"], f"{r['absmax']:.3f}", f"{r['p99_9']:.3f}",
              f"{r['absmax_over_p99_9']:.2f}", f"{r['head_max_over_median']:.2f}",
              f"{r['chan_max_over_median']:.2f}"] for r in o]))
    kvl = blob.get("k_v_per_layer") or []
    if kvl:
        out.append("\n**逐层 K/V 幅度（RoPE 前后）**\n")
        out.append(md_table(
            ["层", "|K|pre", "|K|post", "|V|", "K/V", "RoPE 放大"],
            [[r["layer"], f"{r.get('k_pre_absmax', float('nan')):.3f}",
              f"{r['k_post_absmax']:.3f}", f"{r['v_absmax']:.3f}",
              f"{r['k_over_v']:.2f}",
              "—" if r.get("rope_ratio") is None else f"{r['rope_ratio']:.3f}"]
             for r in kvl]))
    return "\n".join(out)


@section("08 FP8 误差 vs context", "08_fp8_error_vs_ctx")
def s08(b):
    blob = b["08_fp8_error_vs_ctx"]
    out = [f"语料：`{blob.get('corpus')}`，fp16 参照 PPL = "
           f"{blob.get('reference_ppl', float('nan')):.4f}\n"]
    rows = []
    for name, c in (blob.get("configs") or {}).items():
        rows.append([name, c.get("format"), f"{c.get('ppl', 0):.4f}",
                     pctf(c.get("ppl_rel_increase"), 3),
                     pctf(c.get("top1_agreement"), 3),
                     f"{c.get('mean_delta_nll', 0):+.5f}"])
    out.append(md_table(["配置", "格式", "PPL", "PPL 相对上升", "top-1 一致率", "平均 ΔNLL"], rows))
    for name, c in (blob.get("configs") or {}).items():
        out.append(f"\n**{name} 按位置分桶**\n")
        out.append(md_table(
            ["位置区间", "NLL", "ΔNLL", "ΔNLL p99", "top-1 一致率"],
            [[f"{x['pos_lo']}–{x['pos_hi']}", f"{x['mean']:.4f}",
              f"{x['delta_nll']:+.5f}", f"{x['delta_nll_p99']:+.5f}",
              pctf(x["agreement"], 2)] for x in c.get("buckets") or []]))
    return "\n".join(out)


@section("09 显存账本与并发倍数", "09_mem_accounting_eager")
def s09(b):
    out = []
    for tag in ("eager", "graph"):
        blob = b.get(f"09_mem_accounting_{tag}")
        if not blob:
            continue
        consumed = blob.get("engine_consumed_bytes") or 1
        out.append(f"**census（{tag}，引擎共占 {consumed / GiB:.3f} GiB）**\n")
        out.append(md_table(
            ["项", "MiB", "占引擎"],
            [[k, f"{v / MiB:,.1f}", pctf(v / consumed, 1)]
             for k, v in (blob.get("census_bytes") or {}).items()]))
        c = blob.get("concurrency") or {}
        out.append(f"\n并发：fp16 {c.get('fp16', 0):,.1f} → fp8 {c.get('fp8', 0):,.1f}"
                   f"（{c.get('capacity_multiplier', 0):.2f}x），"
                   f"固定开销/KV = {c.get('fixed_over_kv', 0):.3f}\n")
        lat = blob.get("decode_latency_vs_bs") or {}
        if lat:
            out.append(md_table(
                ["bs", "ms/step", "tok/s", "ms/step/req"],
                [[k, f"{v['ms']:.3f}", f"{v['tok_s']:,.1f}", f"{v['ms'] / int(k):.4f}"]
                 for k, v in sorted(lat.items(), key=lambda kv_: int(kv_[0]))]))
        rows = blob.get("block_table_rows") or []
        if rows:
            out.append("\n**block table 开销**\n")
            out.append(md_table(
                ["并发", "page_size=1 MiB", "16 MiB", "32 MiB", "16 占 KV"],
                [[r["reqs"], f"{r['block_1_bytes'] / MiB:,.1f}",
                  f"{r['block_16_bytes'] / MiB:,.2f}",
                  f"{r['block_32_bytes'] / MiB:,.2f}",
                  f"{r['block16_pct_of_kv']:.4f}%"] for r in rows]))
    return "\n".join(out)


@section("10 lm_eval：fp16 vs fp8 KV", "fp8_eval_summary")
def s10(b):
    rows = b["fp8_eval_summary"]["rows"]
    tags = sorted({t for r in rows for t in r["values"]})
    base = "auto" if "auto" in tags else (tags[0] if tags else None)
    body = []
    for r in rows:
        vals = r["values"]
        cells = [f"{vals[t]:.4f}" if t in vals else "—" for t in tags]
        rel = "—"
        if base and vals.get(base):
            rel = " ".join(f"{t}:{100 * (vals[t] / vals[base] - 1):+.2f}%"
                           for t in tags if t != base and t in vals)
        body.append([r["task"], r["metric"], *cells, rel])
    return md_table(["task", "metric", *tags, f"相对 {base}"], body)


@section("11 needle-in-a-haystack", "11_needle_auto")
def s11(b):
    out = []
    for key in sorted(k for k in b if k.startswith("11_needle_")):
        blob = b[key]
        dtype = key.replace("11_needle_", "")
        out.append(f"**kv_cache_dtype={dtype}**，整体 "
                   f"{100 * blob.get('overall_accuracy', 0):.1f}%\n")
        depths = (blob.get("args") or {}).get("depths", "")
        dl = [d for d in str(depths).split(",") if d]
        out.append(md_table(
            ["context", *[f"depth {d}%" for d in dl], "行准确率"],
            [[r["length"],
              *["—" if c is None else f"{100 * c:.0f}%" for c in r["per_depth"]],
              "—" if r["row_accuracy"] is None else f"{100 * r['row_accuracy']:.0f}%"]
             for r in blob.get("grid") or []]))
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    ap.add_argument("--out", default=str(HERE / "RESULTS.md"))
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        raise SystemExit(f"no results dir at {results_dir}")
    b = load(results_dir)
    if not b:
        raise SystemExit(f"no json files in {results_dir} -- run scripts/run_all.sh first")

    env = next((v.get("_env") for v in b.values() if v.get("_env")), {}) or {}
    lines: List[str] = [
        "# 实测结果（AI Infra 面试答卷的数据来源）",
        "",
        "本文件由 `interview/merge_report.py` 自动生成，不要手改。",
        "每个数字都来自 `interview/scripts/` 下某个脚本的一次真实运行；",
        "没跑到的条目显示为 `—`，**不要**用估计值填上去。",
        "",
        "## 运行环境",
        "",
        md_table(["项", "值"], [[k, v] for k, v in env.items()]),
        "",
        "## 题号 → 实测数字",
        "",
        "把这张表里的数字填进 `ANSWERS_CN.md` 的空里。",
        "",
    ]
    lines.append(md_table(["题号", "指标", "实测值", "来源"],
                          [[a, c, d, f"`{e}`"] for a, c, d, e in answer_table(b)]))

    missing = []
    for title, keys, fn in SECTIONS:
        if not any(k in b for k in keys):
            missing.append(title)
            continue
        try:
            body = fn(b)
        except Exception as exc:  # noqa: BLE001
            body = f"渲染失败：`{type(exc).__name__}: {exc}`"
        lines += ["", "---", "", f"## {title}", "", body or "_（无数据）_"]

    if missing:
        lines += ["", "---", "", "## 未运行的部分", "",
                  *[f"- {m}" for m in missing],
                  "",
                  "面试时对这些直接说“没测”，比给一个编出来的数字安全得多。"]

    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"[written] {args.out}  ({len(b)} result files)")
    if missing:
        print("  missing sections: " + ", ".join(missing))


if __name__ == "__main__":
    main()
