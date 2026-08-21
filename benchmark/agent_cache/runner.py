"""Fair single-model replay for cache-off, LRU, and Agent-aware policies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch

from aios import LLM, SamplingParams

from .workload import Workload


@dataclass(frozen=True)
class RunnerConfig:
    repetitions: int = 5
    output_tokens: int = 1
    policies: tuple[str, ...] = ("lru", "agent_aware")
    max_running_reqs: int = 1
    prefill_token_budget: int | None = None
    warmup_repetitions: int = 2

    def __post_init__(self) -> None:
        if self.repetitions <= 0:
            raise ValueError("repetitions must be positive")
        if self.output_tokens <= 0:
            raise ValueError("output_tokens must be positive")
        if not self.policies or any(
            policy not in {"lru", "agent_aware"} for policy in self.policies
        ):
            raise ValueError("policies must contain lru and/or agent_aware")
        if len(set(self.policies)) != len(self.policies):
            raise ValueError("policies must not contain duplicates")
        if self.max_running_reqs != 1:
            raise ValueError("Agent benchmark v1 requires serial max_running_reqs=1")


def _sync(device: torch.device) -> None:
    torch.cuda.synchronize(device)


def _delta(
    before: dict[str, int | float], after: dict[str, int | float]
) -> dict[str, int | float]:
    return {name: after[name] - before[name] for name in before}


def _nearest_rank(values: list[float], percentile: float) -> float:
    if not values:
        raise ValueError("percentile requires samples")
    ordered = sorted(values)
    return ordered[max(1, math.ceil(percentile * len(ordered))) - 1]


def _run_variant(
    llm: LLM,
    workload: Workload,
    config: RunnerConfig,
    variant: str,
) -> dict[str, Any]:
    cache_on = variant != "cache_off"
    if cache_on:
        llm.set_prefix_cache_policy(variant.removeprefix("cache_on_"))
    else:
        llm.reset_prefix_cache()

    metrics_before = llm.prefix_cache_metrics()
    eviction_count_before = llm.prefix_cache_eviction_event_count()
    params = SamplingParams(
        temperature=0.0,
        ignore_eos=True,
        max_tokens=config.output_tokens,
    )
    request_samples: list[dict[str, Any]] = []
    outputs: list[list[int]] = []
    _sync(llm.device)
    variant_started = time.perf_counter()
    for request in workload.requests:
        prompt_input = [request.prompt] if cache_on else [list(request.prompt.token_ids)]
        _sync(llm.device)
        started = time.perf_counter()
        result = llm.generate(
            prompt_input,
            params,
            max_running_reqs=1,
            prefill_token_budget=config.prefill_token_budget,
            collect_runtime_metrics=True,
        )
        _sync(llm.device)
        wall_seconds = time.perf_counter() - started
        if len(result) != 1:
            raise RuntimeError(
                f"variant {variant} produced {len(result)} results for one request"
            )
        output_ids = [int(token_id) for token_id in result[0]["token_ids"]]
        runtime = llm.last_generate_metrics()
        outputs.append(output_ids)
        request_samples.append(
            {
                "request_id": request.request_id,
                "task_id": request.task_id,
                "agent_id": request.agent_id,
                "session_id": request.session_id,
                "step_id": request.step_id,
                "prompt_tokens": len(request.prompt.token_ids),
                "generated_tokens": len(output_ids),
                "output_token_ids": output_ids,
                "wall_seconds": wall_seconds,
                **runtime,
            }
        )
    _sync(llm.device)
    total_seconds = time.perf_counter() - variant_started
    metrics_after = llm.prefix_cache_metrics()
    state = llm.prefix_cache_state()
    eviction_count_after = llm.prefix_cache_eviction_event_count()
    eviction_event_count = eviction_count_after - eviction_count_before
    eviction_samples = (
        list(llm.prefix_cache_eviction_events())[-min(eviction_event_count, 64) :]
        if eviction_event_count
        else []
    )
    return {
        "variant": variant,
        "total_seconds": total_seconds,
        "request_samples": request_samples,
        "outputs": outputs,
        "cache_metrics": _delta(metrics_before, metrics_after),
        "cache_state": state,
        "eviction_event_count": eviction_event_count,
        "eviction_event_samples": eviction_samples,
    }


def _aggregate(rounds: list[dict[str, Any]], variants: tuple[str, ...]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    by_variant = {
        variant: [round_["variants"][variant] for round_ in rounds]
        for variant in variants
    }
    off_prompt_tokens = sum(
        sample["prompt_tokens"]
        for round_record in by_variant["cache_off"]
        for sample in round_record["request_samples"]
    )
    for variant, records in by_variant.items():
        samples = [sample for record in records for sample in record["request_samples"]]
        wall_values = [float(sample["wall_seconds"]) for sample in samples]
        total_values = [float(record["total_seconds"]) for record in records]
        prefill_gpu_values = [
            float(sample["prefill_gpu_seconds"]) for sample in samples
        ]
        metrics = {
            name: sum(record["cache_metrics"][name] for record in records)
            for name in records[0]["cache_metrics"]
        }
        recomputed_tokens = sum(int(sample["prefill_tokens"]) for sample in samples)
        generated_tokens = sum(int(sample["generated_tokens"]) for sample in samples)
        total_seconds_sum = sum(total_values)
        lookup_policy_seconds = float(metrics["prefix_cache_lookup_seconds"]) + float(
            metrics["prefix_cache_policy_seconds"]
        )
        query_tokens = int(metrics["prefix_cache_query_tokens"])
        hit_tokens = int(metrics["prefix_cache_hit_tokens"])
        result[variant] = {
            "request_latency_seconds": {
                "mean": statistics.fmean(wall_values),
                "p50": statistics.median(wall_values),
                "p95": _nearest_rank(wall_values, 0.95),
            },
            "prefill_gpu_seconds": {
                "mean": statistics.fmean(prefill_gpu_values),
                "p50": statistics.median(prefill_gpu_values),
                "p95": _nearest_rank(prefill_gpu_values, 0.95),
                "total": sum(prefill_gpu_values),
            },
            "agent_task_completion_seconds": {
                "p50": statistics.median(total_values),
                "rounds": total_values,
            },
            "requests_per_second": len(samples) / total_seconds_sum,
            "generated_tokens_per_second": generated_tokens / total_seconds_sum,
            "recomputed_prefill_tokens": recomputed_tokens,
            "prefix_cache_hit_ratio": (
                hit_tokens / query_tokens if query_tokens else 0.0
            ),
            "effective_prefill_reduction": (
                1.0 - recomputed_tokens / off_prompt_tokens
                if variant != "cache_off"
                else 0.0
            ),
            "cache_metrics": metrics,
            "lookup_policy_overhead_ratio": (
                lookup_policy_seconds / total_seconds_sum if total_seconds_sum else 0.0
            ),
            "gpu_kv_utilization_max": max(
                float(record["cache_state"]["prefix_cache_gpu_utilization"])
                for record in records
            ),
            "cpu_metadata_bytes_max": max(
                int(record["cache_state"]["prefix_cache_cpu_metadata_bytes"])
                for record in records
            ),
            "eviction_event_count": sum(
                int(record["eviction_event_count"]) for record in records
            ),
        }

    off_total = result["cache_off"]["agent_task_completion_seconds"]["p50"]
    off_request_p50 = result["cache_off"]["request_latency_seconds"]["p50"]
    for variant in variants:
        result[variant]["end_to_end_speedup_vs_off"] = (
            off_total / result[variant]["agent_task_completion_seconds"]["p50"]
        )
        result[variant]["request_p50_speedup_vs_off"] = (
            off_request_p50 / result[variant]["request_latency_seconds"]["p50"]
        )
    if "cache_on_lru" in result and "cache_on_agent_aware" in result:
        lru_tokens = result["cache_on_lru"]["recomputed_prefill_tokens"]
        aware_tokens = result["cache_on_agent_aware"]["recomputed_prefill_tokens"]
        result["agent_aware_vs_lru"] = {
            "recomputed_prefill_token_delta": aware_tokens - lru_tokens,
            "recomputed_prefill_token_ratio": (
                aware_tokens / lru_tokens if lru_tokens else 1.0
            ),
        }
    return result


def run_workload(llm: LLM, workload: Workload, config: RunnerConfig) -> dict[str, Any]:
    if not llm.enable_agent_prefix_cache:
        raise ValueError("runner requires LLM(enable_agent_prefix_cache=True)")
    variants = ("cache_off",) + tuple(
        f"cache_on_{policy}" for policy in config.policies
    )
    warmup_ids = list(workload.requests[0].prompt.token_ids[:64])
    warmup_params = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=1)
    for _ in range(config.warmup_repetitions):
        llm.generate([warmup_ids], warmup_params, max_running_reqs=1)
        _sync(llm.device)

    rounds: list[dict[str, Any]] = []
    all_correct = True
    mismatch_samples: list[dict[str, Any]] = []
    for repetition in range(config.repetitions):
        offset = repetition % len(variants)
        order = variants[offset:] + variants[:offset]
        variant_records = {
            variant: _run_variant(llm, workload, config, variant) for variant in order
        }
        baseline = variant_records["cache_off"]["outputs"]
        round_correct = True
        for variant in variants[1:]:
            for request_index, (off_output, on_output) in enumerate(
                zip(baseline, variant_records[variant]["outputs"], strict=True)
            ):
                if off_output == on_output:
                    continue
                round_correct = False
                all_correct = False
                if len(mismatch_samples) < 32:
                    mismatch_samples.append(
                        {
                            "repetition": repetition,
                            "variant": variant,
                            "request_index": request_index,
                            "request_id": workload.requests[request_index].request_id,
                            "cache_off_token_ids": off_output,
                            "cache_on_token_ids": on_output,
                        }
                    )
        rounds.append(
            {
                "repetition": repetition,
                "execution_order": list(order),
                "correct": round_correct,
                "variants": variant_records,
            }
        )

    llm.reset_prefix_cache()
    return {
        "schema_version": 1,
        "measurement_mode": "ttft" if config.output_tokens == 1 else "short_decode",
        "runner_config": asdict(config),
        "workload": {
            "profile": workload.profile,
            "request_count": len(workload.requests),
            "workload_hash": workload.workload_hash,
            "metadata": workload.metadata,
        },
        "correctness": {
            "outputs_identical": all_correct,
            "mismatch_count": len(mismatch_samples),
            "mismatch_samples": mismatch_samples,
        },
        "aggregate": _aggregate(rounds, variants),
        "rounds": rounds,
    }


def collect_environment(llm: LLM, model_path: str) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", None
    package_versions = {}
    for package in ("flashinfer-python", "huggingface-hub", "transformers"):
        try:
            package_versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            package_versions[package] = "unknown"
    properties = torch.cuda.get_device_properties(llm.device)
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "model": str(Path(model_path).resolve()),
        "tokenizer": getattr(llm.tokenizer, "name_or_path", type(llm.tokenizer).__name__),
        "tokenizer_class": type(llm.tokenizer).__name__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(llm.device),
        "gpu_compute_capability": list(torch.cuda.get_device_capability(llm.device)),
        "gpu_total_memory_bytes": properties.total_memory,
        "packages": package_versions,
        "kv_dtype": str(llm.kv_cache_dtype),
        "cache_state": llm.prefix_cache_state(),
    }


def write_result(
    result: dict[str, Any],
    results_dir: Path,
    *,
    profile: str,
    workload_hash: str,
) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    base = f"agent-cache-{profile}-{timestamp}-{workload_hash[:12]}"
    destination = results_dir / f"{base}.json"
    suffix = 1
    while destination.exists():
        destination = results_dir / f"{base}-{suffix}.json"
        suffix += 1
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{base}.",
            suffix=".tmp",
            dir=results_dir,
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.replace(destination)
        return destination
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
