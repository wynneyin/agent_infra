"""Command-line entry point for the real Coding Agent cache benchmark."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch
from transformers import AutoConfig, AutoTokenizer

from aios import LLM

from .runner import RunnerConfig, collect_environment, run_workload, write_result
from .sources import SOURCE_SPECS, ensure_source
from .workload import (
    Workload,
    build_amplified_workload,
    build_real_workload,
    load_swebench_rows,
    save_workload,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_ROOT = ROOT / ".cache" / "agent-cache-benchmark"
DEFAULT_RESULTS_DIR = ROOT / "benchmark" / "results"


def _csv_choices(value: str, allowed: set[str], label: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in value.split(",") if item.strip())
    invalid = sorted(set(values) - allowed)
    if not values or invalid:
        raise argparse.ArgumentTypeError(
            f"{label} must be a comma-separated subset of {sorted(allowed)}; "
            f"invalid={invalid}"
        )
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"{label} must not contain duplicates")
    return values


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL_PATH", "Qwen/Qwen3-0.6B"),
        help="Local model directory or Hugging Face model ID",
    )
    parser.add_argument(
        "--profile",
        choices=("real", "amplified", "tool_order_negative", "all"),
        default=os.environ.get("PROFILE", "all"),
    )
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda:0"))
    parser.add_argument(
        "--num-tasks", type=int, default=int(os.environ.get("NUM_TASKS", "8"))
    )
    parser.add_argument("--steps", type=int, default=int(os.environ.get("STEPS", "2")))
    parser.add_argument(
        "--real-steps", type=int, default=int(os.environ.get("REAL_STEPS", "16"))
    )
    parser.add_argument(
        "--target-prefix-tokens",
        type=int,
        default=int(os.environ.get("TARGET_PREFIX_TOKENS", "2048")),
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=int(os.environ.get("MAX_INPUT_TOKENS", "8192")),
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=int(os.environ.get("REPETITIONS", "5")),
    )
    parser.add_argument(
        "--modes",
        type=lambda value: _csv_choices(
            value, {"ttft", "short_decode"}, "modes"
        ),
        default=_csv_choices(
            os.environ.get("MODES", "ttft,short_decode"),
            {"ttft", "short_decode"},
            "modes",
        ),
    )
    parser.add_argument(
        "--policies",
        type=lambda value: _csv_choices(
            value, {"lru", "agent_aware"}, "policies"
        ),
        default=_csv_choices(
            os.environ.get("POLICIES", "lru,agent_aware"),
            {"lru", "agent_aware"},
            "policies",
        ),
    )
    parser.add_argument(
        "--memory-ratio",
        type=float,
        default=float(os.environ.get("MEMORY_RATIO", "0.5")),
    )
    parser.add_argument(
        "--agent-cache-max-tokens",
        type=int,
        default=int(os.environ.get("AGENT_CACHE_MAX_TOKENS", "16384")),
        help="Logical cache capacity used for reproducible eviction pressure",
    )
    parser.add_argument(
        "--prefill-token-budget",
        type=int,
        default=(
            int(os.environ["PREFILL_TOKEN_BUDGET"])
            if "PREFILL_TOKEN_BUDGET" in os.environ
            else None
        ),
    )
    parser.add_argument(
        "--warmup-repetitions",
        type=int,
        default=int(os.environ.get("WARMUP_REPETITIONS", "2")),
    )
    parser.add_argument(
        "--enable-cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("ENABLE_CUDA_GRAPH", "0") == "1",
    )
    args = parser.parse_args(argv)
    for name in (
        "num_tasks",
        "steps",
        "real_steps",
        "target_prefix_tokens",
        "max_input_tokens",
        "repetitions",
        "agent_cache_max_tokens",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 0.0 < args.memory_ratio < 1.0:
        parser.error("--memory-ratio must be between 0 and 1")
    if args.warmup_repetitions < 0:
        parser.error("--warmup-repetitions must be non-negative")
    return args


def _profiles(selection: str) -> tuple[str, ...]:
    if selection == "all":
        return ("real", "amplified", "tool_order_negative")
    return (selection,)


def validate_runtime(device: str) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. This benchmark requires a real NVIDIA GPU and "
            "will not fall back to CPU."
        )
    parsed_device = torch.device(device)
    if parsed_device.type != "cuda":
        raise RuntimeError(f"--device must select CUDA, got {device!r}")
    device_index = parsed_device.index if parsed_device.index is not None else 0
    if device_index >= torch.cuda.device_count():
        raise RuntimeError(
            f"CUDA device index {device_index} is unavailable; "
            f"device_count={torch.cuda.device_count()}"
        )
    if importlib.util.find_spec("flashinfer") is None:
        raise RuntimeError(
            "FlashInfer is unavailable. Install the project's inference "
            "dependencies before running the GPU benchmark."
        )


def _build_workloads(
    args: argparse.Namespace, tokenizer, max_input_tokens: int
) -> list[tuple[Workload, Path]]:
    raw_dir = args.cache_root / "raw"
    derived_dir = args.cache_root / "derived"
    selected = _profiles(args.profile)
    sources: dict[str, tuple[Path, dict[str, str | int]]] = {}
    if "real" in selected:
        sources["swe_agent_trajectory"] = ensure_source(
            SOURCE_SPECS["swe_agent_trajectory"],
            raw_dir,
            refresh=args.refresh,
        )
    if any(profile != "real" for profile in selected):
        sources["swebench_verified"] = ensure_source(
            SOURCE_SPECS["swebench_verified"],
            raw_dir,
            refresh=args.refresh,
        )

    swebench_rows = None
    if "swebench_verified" in sources:
        swebench_rows = load_swebench_rows(sources["swebench_verified"][0])

    workloads: list[tuple[Workload, Path]] = []
    for profile in selected:
        if profile == "real":
            source_path, provenance = sources["swe_agent_trajectory"]
            workload = build_real_workload(
                source_path,
                tokenizer,
                max_steps=args.real_steps,
                max_input_tokens=max_input_tokens,
                source_provenance=provenance,
            )
        else:
            assert swebench_rows is not None
            provenance = sources["swebench_verified"][1]
            workload = build_amplified_workload(
                swebench_rows,
                tokenizer,
                profile=profile,
                num_tasks=args.num_tasks,
                steps=args.steps,
                target_prefix_tokens=args.target_prefix_tokens,
                max_input_tokens=max_input_tokens,
                source_provenance=provenance,
            )
        workloads.append((workload, save_workload(workload, derived_dir)))
    return workloads


def _summary_rows(report: dict[str, Any]) -> list[tuple[str, ...]]:
    rows = []
    for mode, run in report["runs"].items():
        for variant, aggregate in run["aggregate"].items():
            if not variant.startswith("cache_"):
                continue
            metrics = aggregate["cache_metrics"]
            query = int(metrics["prefix_cache_query_tokens"])
            hits = int(metrics["prefix_cache_hit_tokens"])
            rows.append(
                (
                    mode,
                    variant,
                    f"{aggregate['request_latency_seconds']['p50'] * 1000:.2f}",
                    f"{aggregate['end_to_end_speedup_vs_off']:.3f}",
                    f"{hits / query:.2%}" if query else "-",
                    str(aggregate["recomputed_prefill_tokens"]),
                    "yes" if run["correctness"]["outputs_identical"] else "NO",
                )
            )
    return rows


def _print_report(path: Path, report: dict[str, Any]) -> None:
    headers = ("mode", "variant", "P50 ms", "speedup", "hit ratio", "prefill", "exact")
    rows = _summary_rows(report)
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    print(f"\nprofile={report['profile']} requests={report['workload']['request_count']}")
    print("  ".join(value.ljust(width) for value, width in zip(headers, widths)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)))
    print(f"result={path}")


def run(args: argparse.Namespace) -> tuple[list[Path], bool]:
    if not args.data_only:
        validate_runtime(args.device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    hf_config = AutoConfig.from_pretrained(args.model)
    model_limit = int(getattr(hf_config, "max_position_embeddings", 8192))
    largest_output = 16 if "short_decode" in args.modes else 1
    max_input_tokens = min(args.max_input_tokens, model_limit - largest_output)
    if max_input_tokens <= 0:
        raise ValueError(
            f"model max_position_embeddings={model_limit} is too small for "
            f"output_tokens={largest_output}"
        )
    workloads = _build_workloads(args, tokenizer, max_input_tokens)
    if args.data_only:
        for workload, derived_path in workloads:
            print(
                f"profile={workload.profile} requests={len(workload.requests)} "
                f"hash={workload.workload_hash} derived={derived_path}"
            )
        return [], True

    llm = LLM(
        args.model,
        device=args.device,
        enable_agent_prefix_cache=True,
        agent_cache_policy="lru",
        agent_cache_max_tokens=args.agent_cache_max_tokens,
        max_running_reqs=1,
        memory_ratio=args.memory_ratio,
        enable_cuda_graph=args.enable_cuda_graph,
        cuda_graph_bs=[1],
        cuda_graph_max_bs=1,
    )
    result_paths: list[Path] = []
    all_correct = True
    try:
        environment = collect_environment(llm, llm.model_path)
        environment["requested_model"] = args.model
        environment["model_max_position_embeddings"] = model_limit
        for workload, derived_path in workloads:
            runs: dict[str, Any] = {}
            for mode in args.modes:
                output_tokens = 1 if mode == "ttft" else 16
                config = RunnerConfig(
                    repetitions=args.repetitions,
                    output_tokens=output_tokens,
                    policies=args.policies,
                    max_running_reqs=1,
                    prefill_token_budget=args.prefill_token_budget,
                    warmup_repetitions=args.warmup_repetitions,
                )
                runs[mode] = run_workload(llm, workload, config)
                all_correct &= runs[mode]["correctness"]["outputs_identical"]
            provenance = json.loads(
                (derived_path / "provenance.json").read_text(encoding="utf-8")
            )
            report = {
                "schema_version": 1,
                "created_at_utc": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                ),
                "profile": workload.profile,
                "environment": environment,
                "benchmark_config": {
                    "memory_ratio": args.memory_ratio,
                    "agent_cache_max_tokens": args.agent_cache_max_tokens,
                    "enable_cuda_graph": args.enable_cuda_graph,
                    "max_input_tokens": max_input_tokens,
                },
                "workload": provenance,
                "derived_workload_path": str(derived_path.resolve()),
                "runs": runs,
            }
            path = write_result(
                report,
                args.results_dir,
                profile=workload.profile,
                workload_hash=workload.workload_hash,
            )
            result_paths.append(path)
            _print_report(path, report)
    finally:
        llm.close()
    return result_paths, all_correct


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parse_args(argv)
        _, all_correct = run(args)
        return 0 if all_correct else 2
    except KeyboardInterrupt:
        print("benchmark interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"agent cache benchmark failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
