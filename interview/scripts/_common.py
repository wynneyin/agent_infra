"""Shared helpers for the interview measurement scripts.

All scripts write a JSON blob into ``interview/results/`` so that
``merge_report.py`` can collate them into ``interview/RESULTS.md``.

Design notes
------------
* Every script is single-process / single-config on purpose. Anything that needs
  a *different* engine configuration (CUDA graph on/off, different bucket lists)
  is re-invoked from ``run_all.sh`` with different flags, because
  ``aios.core.set_global_ctx`` is a process-global singleton and rebuilding an
  engine in-process leaves the allocator fragmented.
* ``step_loop`` reimplements ``LLM.generate``'s inner loop so we can time each
  scheduler step individually. It is kept byte-for-byte equivalent to
  ``python/aios/llm/llm.py:131-145``; if that loop changes, update this too.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from typing import Any, Iterator, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "interview" / "results"

# Make `import aios` work even without `pip install -e .`
_PKG_DIR = REPO_ROOT / "python"
if _PKG_DIR.is_dir() and str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

import torch  # noqa: E402  (import after sys.path fixup)

FP8_E4M3_MAX = 448.0
FP8_E5M2_MAX = 57344.0


# --------------------------------------------------------------------------- io


def save_json(name: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / (name if name.endswith(".json") else f"{name}.json")
    payload = {"_script": name, "_env": env_report(), **payload}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    print(f"\n[saved] {path}")
    return path


def banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def kv(label: str, value: Any, unit: str = "") -> None:
    if isinstance(value, float):
        value = f"{value:,.4g}"
    print(f"  {label:<46} {value} {unit}".rstrip())


# ------------------------------------------------------------------ environment


_ENV_CACHE: Optional[dict] = None


def env_report() -> dict:
    global _ENV_CACHE
    if _ENV_CACHE is not None:
        return _ENV_CACHE
    info: dict = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu=props.name,
            sm_count=props.multi_processor_count,
            capability=f"{props.major}.{props.minor}",
            total_memory_gib=round(props.total_memory / (1 << 30), 2),
            cuda=torch.version.cuda,
        )
        try:
            info["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
            ).strip()
        except Exception:
            pass
    try:
        import flashinfer  # noqa: F401

        info["flashinfer"] = getattr(flashinfer, "__version__", "unknown")
    except Exception:
        info["flashinfer"] = None
    _ENV_CACHE = info
    return info


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        sys.exit("This script must run on a CUDA machine.")
    return torch.device("cuda:0")


# --------------------------------------------------------- hardware roofline anchors


def measure_hbm_bandwidth(mib: int = 512, iters: int = 30) -> float:
    """Achievable HBM bandwidth in bytes/s, measured with a big device-to-device copy.

    A copy touches 2 bytes of traffic per byte copied (one read + one write), which
    is the standard STREAM-copy convention.
    """
    n = (mib << 20) // 2  # fp16 elements
    a = torch.empty(n, dtype=torch.float16, device="cuda")
    b = torch.empty_like(a)
    for _ in range(5):
        b.copy_(a)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        b.copy_(a)
    end.record()
    torch.cuda.synchronize()
    seconds = start.elapsed_time(end) / 1e3
    total_bytes = 2 * n * a.element_size() * iters
    del a, b
    torch.cuda.empty_cache()
    return total_bytes / seconds


def measure_gemm_tflops(n: int = 8192, dtype=torch.bfloat16, iters: int = 20) -> float:
    """Achievable dense GEMM throughput in FLOP/s (the roofline's flat ceiling)."""
    a = torch.randn(n, n, dtype=dtype, device="cuda")
    b = torch.randn(n, n, dtype=dtype, device="cuda")
    c = torch.empty(n, n, dtype=dtype, device="cuda")
    for _ in range(5):
        torch.matmul(a, b, out=c)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        torch.matmul(a, b, out=c)
    end.record()
    torch.cuda.synchronize()
    seconds = start.elapsed_time(end) / 1e3
    flops = 2.0 * n * n * n * iters
    del a, b, c
    torch.cuda.empty_cache()
    return flops / seconds


# ------------------------------------------------------------- analytic model math


def param_counts(cfg) -> dict:
    """Exact parameter counts for a Qwen2/Qwen3-shaped decoder, from ModelConfig."""
    h, i = cfg.hidden_size, cfg.intermediate_size
    qd = cfg.num_qo_heads * cfg.head_dim
    kd = cfg.num_kv_heads * cfg.head_dim
    per_layer = (
        h * qd  # q_proj
        + h * kd  # k_proj
        + h * kd  # v_proj
        + qd * h  # o_proj
        + 2 * h * i  # gate_proj + up_proj
        + i * h  # down_proj
        + 2 * h  # input_layernorm + post_attention_layernorm
        + 2 * cfg.head_dim  # q_norm + k_norm (Qwen3); harmless overcount elsewhere
    )
    embed = cfg.vocab_size * h
    lm_head = 0 if cfg.tie_word_embeddings else cfg.vocab_size * h
    body = per_layer * cfg.num_layers + h  # + final norm
    return {
        "per_layer": per_layer,
        "body": body,
        "embed": embed,
        "lm_head": lm_head,
        "total": body + embed + lm_head,
        # GEMM-carrying weights: what a decode step actually streams from HBM
        "matmul_weights": per_layer * cfg.num_layers + (lm_head or embed),
    }


def kv_bytes_per_token(cfg, itemsize: int) -> int:
    return 2 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * itemsize


def decode_flops_bytes(cfg, bs: int, ctx_len: int, itemsize: int) -> dict:
    """FLOPs / HBM bytes for ONE decode step (bs tokens, each attending to ctx_len)."""
    p = param_counts(cfg)
    gemm_flops = 2.0 * p["matmul_weights"] * bs
    # QK^T and P@V, both 2*S*H*D per layer per token
    attn_flops = 2.0 * 2.0 * ctx_len * cfg.num_qo_heads * cfg.head_dim * cfg.num_layers * bs
    weight_bytes = p["matmul_weights"] * itemsize  # streamed once per step
    kv_bytes = kv_bytes_per_token(cfg, itemsize) * ctx_len * bs
    act_bytes = bs * cfg.hidden_size * itemsize * cfg.num_layers * 8  # rough
    total_flops = gemm_flops + attn_flops
    total_bytes = weight_bytes + kv_bytes + act_bytes
    return {
        "flops": total_flops,
        "gemm_flops": gemm_flops,
        "attn_flops": attn_flops,
        "bytes": total_bytes,
        "weight_bytes": weight_bytes,
        "kv_bytes": kv_bytes,
        "arithmetic_intensity": total_flops / total_bytes,
    }


def prefill_flops_bytes(cfg, tokens: int, itemsize: int) -> dict:
    """FLOPs / HBM bytes for ONE prefill step over `tokens` total prompt tokens."""
    p = param_counts(cfg)
    gemm_flops = 2.0 * p["matmul_weights"] * tokens
    # causal attention: ~T^2/2 pairs
    attn_flops = (
        2.0 * 2.0 * (tokens**2 / 2.0) * cfg.num_qo_heads * cfg.head_dim * cfg.num_layers
    )
    weight_bytes = p["matmul_weights"] * itemsize
    kv_bytes = kv_bytes_per_token(cfg, itemsize) * tokens  # written once
    act_bytes = tokens * cfg.hidden_size * itemsize * cfg.num_layers * 8
    total_flops = gemm_flops + attn_flops
    total_bytes = weight_bytes + kv_bytes + act_bytes
    return {
        "flops": total_flops,
        "gemm_flops": gemm_flops,
        "attn_flops": attn_flops,
        "bytes": total_bytes,
        "weight_bytes": weight_bytes,
        "kv_bytes": kv_bytes,
        "arithmetic_intensity": total_flops / total_bytes,
    }


# ------------------------------------------------------------------- aios harness


def build_llm(
    model: str,
    max_running_reqs: int,
    cuda_graph: bool = False,
    cuda_graph_bs: Optional[str] = None,
    cuda_graph_max_bs: Optional[int] = None,
    memory_ratio: float = 0.9,
    dtype=torch.bfloat16,
):
    from aios.llm import LLM

    t0 = time.perf_counter()
    llm = LLM(
        model,
        dtype=dtype,
        max_running_reqs=max_running_reqs,
        enable_cuda_graph=cuda_graph,
        cuda_graph_bs=cuda_graph_bs,
        cuda_graph_max_bs=cuda_graph_max_bs,
        memory_ratio=memory_ratio,
    )
    print(f"[init] engine ready in {time.perf_counter() - t0:.1f}s  "
          f"num_pages={llm.engine.num_pages:,}  max_seq_len={llm.max_seq_len:,}  "
          f"cuda_graph={cuda_graph}")
    if llm.graph_runner is not None:
        print(f"[init] graph buckets = {llm.graph_runner.graph_bs_list}")
    return llm


def fresh_scheduler(llm, max_running_reqs: int, prefill_token_budget: Optional[int] = None):
    """A clean Scheduler + TableManager + CacheManager triple.

    Recreating the CacheManager matters: scripts that stop a run early would
    otherwise leak KV pages into the next measurement.
    """
    from aios.scheduler import CacheManager
    from aios.scheduler.scheduler import Scheduler
    from aios.scheduler.table import TableManager

    llm.engine.reset_page_table()
    llm.cache_manager = CacheManager(
        llm.engine.num_pages, llm.engine.ctx.page_size, llm.page_table
    )
    table_manager = TableManager(max_running_reqs, llm.page_table)
    scheduler = Scheduler(
        table_manager=table_manager,
        cache_manager=llm.cache_manager,
        eos_token_id=llm.tokenizer.eos_token_id,
        device=llm.device,
        attn_backend=llm.attn_backend,
        sampler=llm.engine.sampler,
        prefill_token_budget=prefill_token_budget,
        graph_runner=llm.graph_runner,
    )
    return scheduler, table_manager


@dataclass
class StepRecord:
    idx: int
    phase: str
    size: int
    padded_size: int
    tokens: int
    padded_tokens: int
    wall_ms: float
    used_graph: bool

    def as_dict(self) -> dict:
        return asdict(self)


def step_loop(
    llm,
    scheduler,
    table_manager,
    max_steps: Optional[int] = None,
) -> Iterator[StepRecord]:
    """Mirror of ``LLM.generate``'s loop, one ``StepRecord`` per scheduler step.

    Timing is wall-clock per step. That is the honest metric here because
    ``Scheduler.process_batch_output`` already does a device->host copy every
    step (``next_tokens.to("cpu")``), so steps are serialized anyway.
    """
    idx = 0
    graph_runner = llm.graph_runner
    with torch.no_grad(), torch.cuda.stream(llm.stream):
        while scheduler.has_work:
            if max_steps is not None and idx >= max_steps:
                return
            forward_input = scheduler.schedule_next_batch()
            if forward_input is None:
                return
            batch = forward_input.batch
            batch.input_ids = table_manager.token_pool[forward_input.input_tuple]
            tokens = sum(r.extend_len for r in batch.reqs)
            padded_tokens = sum(r.extend_len for r in batch.padded_reqs)
            used_graph = bool(
                graph_runner is not None and graph_runner.can_use_cuda_graph(batch)
            )
            t0 = time.perf_counter()
            next_tokens = llm.engine.forward_batch(batch, forward_input.sample_args)
            scheduler.process_batch_output(forward_input, next_tokens)
            wall_ms = (time.perf_counter() - t0) * 1e3
            yield StepRecord(
                idx=idx,
                phase=batch.phase,
                size=batch.size,
                padded_size=batch.padded_size,
                tokens=tokens,
                padded_tokens=padded_tokens,
                wall_ms=wall_ms,
                used_graph=used_graph,
            )
            idx += 1


def make_requests(
    n: int,
    input_len: int | Tuple[int, int],
    output_len: int | Tuple[int, int],
    seed: int = 0,
    vocab_hi: int = 10000,
) -> List[Tuple[torch.Tensor, int]]:
    """Random token-id prompts. Returns [(cpu_int_tensor, output_len), ...]."""
    rng = Random(seed)

    def draw(spec):
        if isinstance(spec, tuple):
            return rng.randint(spec[0], spec[1])
        return spec

    out = []
    for _ in range(n):
        ilen = max(1, draw(input_len))
        olen = max(1, draw(output_len))
        ids = torch.tensor(
            [rng.randint(0, vocab_hi) for _ in range(ilen)], dtype=torch.int32
        )
        out.append((ids, olen))
    return out


def add_requests(scheduler, requests, temperature: float = 0.0, ignore_eos: bool = True):
    from aios.core import SamplingParams

    uids = []
    for ids, olen in requests:
        uids.append(
            scheduler.add_request(
                ids,
                SamplingParams(
                    temperature=temperature, ignore_eos=ignore_eos, max_tokens=olen
                ),
            )
        )
    return uids


# ----------------------------------------------------------------- small numerics


def pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def load_raw_text(text_file: Optional[str] = None, min_chars: int = 0) -> Tuple[str, str]:
    """A real-text corpus for perplexity / long-context tests, with provenance.

    Order of preference: an explicit file, then wikitext-2 via ``datasets``, then
    this repository's own sources. Never fabricates length by repeating text --
    repeated filler makes long-context quantization results look better than they
    are, so the caller is told exactly what it got.
    """
    if text_file:
        return Path(text_file).read_text(errors="ignore"), f"file:{text_file}"
    try:
        from datasets import load_dataset

        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(ds["text"])
        if len(text) >= min_chars:
            return text, "wikitext-2-raw-v1/test"
    except Exception as exc:  # noqa: BLE001
        print(f"  [info] datasets unavailable ({type(exc).__name__}); "
              f"using the repository as the corpus")
    parts: List[str] = []
    for p in sorted((REPO_ROOT / "python").rglob("*.py")):
        parts.append(f"# {p.relative_to(REPO_ROOT)}\n" + p.read_text(errors="ignore"))
    for p in sorted(REPO_ROOT.rglob("*.md"))[:80]:
        parts.append(p.read_text(errors="ignore"))
    return "\n\n".join(parts), "aios repository (python/**/*.py + *.md)"


def percentile(values: List[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(values: List[float]) -> dict:
    if not values:
        return {}
    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p99": percentile(values, 0.99),
        "min": min(values),
        "max": max(values),
    }


def fake_quant(x: torch.Tensor, scale: torch.Tensor | float, fmt: str = "e4m3"):
    """Quantize -> dequantize through FP8, returning (dequantized, clipped_fraction).

    ``scale`` is the *dequantization* scale: stored = clamp(x / scale), x' = stored * scale.
    """
    fp8_max = FP8_E4M3_MAX if fmt == "e4m3" else FP8_E5M2_MAX
    dtype = torch.float8_e4m3fn if fmt == "e4m3" else torch.float8_e5m2
    xf = x.float()
    scaled = xf / scale
    clipped = (scaled.abs() > fp8_max).float().mean().item()
    scaled = scaled.clamp(-fp8_max, fp8_max)
    try:
        stored = scaled.to(dtype)
        deq = stored.float() * scale
    except (RuntimeError, TypeError):
        deq = _emulate_fp8(scaled, fmt) * scale
    return deq, clipped


def _emulate_fp8(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """CPU/older-GPU fallback: round-to-nearest onto the FP8 grid."""
    mant_bits = 3 if fmt == "e4m3" else 2
    min_exp = -6 if fmt == "e4m3" else -14
    exp = torch.floor(torch.log2(x.abs().clamp_min(1e-30))).clamp_min(min_exp)
    step = torch.pow(2.0, exp - mant_bits)
    return torch.round(x / step) * step


def snr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    ref = ref.float()
    err = (approx.float() - ref)
    p_sig = ref.pow(2).mean().item()
    p_err = err.pow(2).mean().item()
    if p_err == 0:
        return float("inf")
    return 10.0 * torch.log10(torch.tensor(p_sig / p_err)).item()


def rel_l2(ref: torch.Tensor, approx: torch.Tensor) -> float:
    ref = ref.float()
    return ((approx.float() - ref).norm() / ref.norm().clamp_min(1e-30)).item()
