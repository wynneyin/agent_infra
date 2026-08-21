#!/usr/bin/env python3
"""Render compact data and charts from the TP FP8/Prefix ablation profile."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np


ORDER = (
    "bf16_off",
    "bf16_lru",
    "bf16_agent_aware",
    "fp8_off",
    "fp8_lru",
    "fp8_agent_aware",
)
LABELS = {
    "bf16_off": "BF16 / Off",
    "bf16_lru": "BF16 / LRU",
    "bf16_agent_aware": "BF16 / Hierarchical",
    "fp8_off": "FP8 / Off",
    "fp8_lru": "FP8 / LRU",
    "fp8_agent_aware": "FP8 / Hierarchical",
}
COLORS = {
    "wall": "#4c78a8",
    "compute": "#4c78a8",
    "communication": "#e45756",
    "host": "#b9b9b9",
    "bf16": "#72b7b2",
    "fp8": "#f58518",
    "hit": "#54a24b",
    "miss": "#e45756",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--pressure-raw")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _stats(values: Sequence[float]) -> dict[str, Any]:
    ordered = sorted(float(value) for value in values)
    p95_index = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return {
        "p50": statistics.median(ordered),
        "p95": ordered[p95_index],
        "mean": statistics.mean(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "samples": list(values),
    }


def _save(figure, path: Path) -> None:
    figure.savefig(path, format="svg", bbox_inches="tight", facecolor="white")
    figure.savefig(
        path.with_suffix(".png"),
        format="png",
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def _runtime(record: dict[str, Any]) -> float:
    metrics = record["runtime_metrics"]
    return (
        float(metrics["prefill_gpu_seconds"])
        + float(metrics["decode_gpu_seconds"])
        + float(metrics.get("control_gpu_seconds", 0.0))
    )


def _profile_sequence_samples(configuration: dict[str, Any]) -> dict[str, list[float]]:
    result = {
        "wall_seconds": [],
        "compute_seconds": [],
        "communication_seconds": [],
        "host_gap_seconds": [],
        "collective_input_bytes": [],
        "collective_calls": [],
        "prefill_tokens": [],
        "decode_tokens": [],
        "control_gpu_seconds": [],
        "prefill_communication_seconds": [],
        "decode_communication_seconds": [],
    }
    for repetition in configuration["profiled_repetitions"]:
        wall = compute = communication = host_gap = 0.0
        input_bytes = calls = prefill_tokens = decode_tokens = 0
        control_gpu = 0.0
        prefill_comm = decode_comm = 0.0
        ranks = repetition["ranks"]
        for request_index in range(len(ranks[0]["requests"])):
            rank_records = [rank["requests"][request_index] for rank in ranks]
            critical = max(rank_records, key=lambda item: float(item["wall_seconds"]))
            request_runtime = _runtime(critical)
            request_communication = float(
                critical["communication_profile"]["total_gpu_seconds"]
            )
            wall += float(critical["wall_seconds"])
            communication += request_communication
            compute += max(0.0, request_runtime - request_communication)
            host_gap += max(0.0, float(critical["wall_seconds"]) - request_runtime)
            input_bytes += int(
                critical["communication_profile"]["total_input_bytes"]
            )
            calls += int(critical["communication_profile"]["total_calls"])
            prefill_tokens += int(critical["runtime_metrics"]["prefill_tokens"])
            decode_tokens += int(critical["runtime_metrics"]["decode_tokens"])
            control_gpu += float(
                critical["runtime_metrics"].get("control_gpu_seconds", 0.0)
            )
            prefill_comm += float(
                critical["communication_profile"]["by_phase"]
                .get("prefill", {})
                .get("gpu_seconds", 0.0)
            )
            decode_comm += float(
                critical["communication_profile"]["by_phase"]
                .get("decode", {})
                .get("gpu_seconds", 0.0)
            )
        result["wall_seconds"].append(wall)
        result["compute_seconds"].append(compute)
        result["communication_seconds"].append(communication)
        result["host_gap_seconds"].append(host_gap)
        result["collective_input_bytes"].append(float(input_bytes))
        result["collective_calls"].append(float(calls))
        result["prefill_tokens"].append(float(prefill_tokens))
        result["decode_tokens"].append(float(decode_tokens))
        result["control_gpu_seconds"].append(control_gpu)
        result["prefill_communication_seconds"].append(prefill_comm)
        result["decode_communication_seconds"].append(decode_comm)
    return result


def _component(name: str) -> str:
    if name.startswith("attention_o."):
        return "Attention O all-reduce"
    if name.startswith("mlp_down."):
        return "MLP Down all-reduce"
    if name == "embedding":
        return "Embedding all-reduce"
    if name == "lm_head_logits":
        return "LM Head all-gather"
    if name == "sampled_token":
        return "Token broadcast"
    if name.startswith("prefix_"):
        return "TP Prefix guard"
    return "Other"


def _component_samples(configuration: dict[str, Any]) -> dict[str, list[float]]:
    samples: dict[str, list[float]] = {}
    for repetition in configuration["profiled_repetitions"]:
        totals: dict[str, float] = {}
        ranks = repetition["ranks"]
        for request_index in range(len(ranks[0]["requests"])):
            rank_records = [rank["requests"][request_index] for rank in ranks]
            critical = max(rank_records, key=lambda item: float(item["wall_seconds"]))
            for name, values in critical["communication_profile"]["by_name"].items():
                component = _component(name)
                totals[component] = totals.get(component, 0.0) + float(
                    values["gpu_seconds"]
                )
        for component in set(samples) | set(totals):
            samples.setdefault(component, []).append(totals.get(component, 0.0))
    return samples


def _build_summary(raw: dict[str, Any], calibration: dict[str, Any]) -> dict[str, Any]:
    baseline = float(
        raw["configurations"]["bf16_off"]["summary"][
            "baseline_sequence_wall_seconds"
        ]["p50"]
    )
    configurations = {}
    for name in ORDER:
        configuration = raw["configurations"][name]
        profile_samples = _profile_sequence_samples(configuration)
        profile = {key: _stats(values) for key, values in profile_samples.items()}
        wall = float(
            configuration["summary"]["baseline_sequence_wall_seconds"]["p50"]
        )
        communication = profile["communication_seconds"]["p50"]
        runtime = communication + profile["compute_seconds"]["p50"]
        configurations[name] = {
            "label": LABELS[name],
            "observed_wall_seconds": configuration["summary"][
                "baseline_sequence_wall_seconds"
            ],
            "profiled_breakdown": profile,
            "speedup_vs_bf16_off": baseline / wall,
            "communication_fraction_of_engine_gpu": (
                communication / runtime if runtime else 0.0
            ),
            "instrumentation_wall_overhead_fraction": configuration["summary"][
                "instrumentation_wall_overhead_fraction"
            ],
            "cache": configuration["summary"]["cache"],
            "kv": configuration["summary"]["kv"],
            "manual_communication_model": configuration["summary"][
                "manual_communication_model"
            ],
            "correctness": raw["correctness"][name],
        }
    best_name = min(
        ORDER,
        key=lambda name: configurations[name]["observed_wall_seconds"]["p50"],
    )
    bf16_kv = configurations["bf16_off"]["kv"]
    fp8_kv = configurations["fp8_off"]["kv"]
    methodology = dict(raw["methodology"])
    methodology.update(
        {
            "runtime_timer": "CUDA events around each TP schedule guard plus Engine.forward_batch, and a separate final state-guard control span",
            "compute_definition": "guarded batch/control CUDA span minus every profiled collective; CPU fingerprint/hash time remains in host_gap",
        }
    )
    return {
        "schema_version": 1,
        "source_raw": "qwen3_14b_tp2_fp8_prefix_ablation_raw.json",
        "model": raw["model"],
        "tensor_parallel_size": raw["tensor_parallel_size"],
        "devices": raw["devices"],
        "workload": raw["workload"],
        "best_configuration": best_name,
        "best_speedup_vs_bf16_off": configurations[best_name][
            "speedup_vs_bf16_off"
        ],
        "configurations": configurations,
        "fp8": {
            "calibration": calibration["calibration"],
            "scale_scheme": calibration["scale_scheme"],
            "k_scales": calibration["k_scales"],
            "v_scales": calibration["v_scales"],
            "physical_byte_reduction": 1.0
            - float(fp8_kv["kv_bytes_per_token"])
            / float(bf16_kv["kv_bytes_per_token"]),
            "theoretical_capacity_multiplier": fp8_kv["kv_capacity_multiplier"],
            "measured_page_capacity_multiplier": float(fp8_kv["kv_num_pages"])
            / float(bf16_kv["kv_num_pages"]),
        },
        "methodology": methodology,
    }


def _plot_overview(summary: dict[str, Any], output: Path) -> None:
    configs = summary["configurations"]
    labels = [LABELS[name] for name in ORDER]
    wall_ms = [configs[name]["observed_wall_seconds"]["p50"] * 1000 for name in ORDER]
    compute_ms = [
        configs[name]["profiled_breakdown"]["compute_seconds"]["p50"] * 1000
        for name in ORDER
    ]
    communication_ms = [
        configs[name]["profiled_breakdown"]["communication_seconds"]["p50"] * 1000
        for name in ORDER
    ]
    host_ms = [
        configs[name]["profiled_breakdown"]["host_gap_seconds"]["p50"] * 1000
        for name in ORDER
    ]
    hit_percent = [configs[name]["cache"]["hit_ratio"] * 100 for name in ORDER]
    x = np.arange(len(ORDER))

    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    figure.suptitle("Qwen3-14B TP=2: FP8 KV + Hierarchical Prefix Cache", fontsize=17, weight="bold")
    bars = axes[0, 0].bar(x, wall_ms, color=[COLORS["bf16"]] * 3 + [COLORS["fp8"]] * 3)
    axes[0, 0].set_xticks(x, labels, rotation=20, ha="right")
    axes[0, 0].set_ylabel("unprofiled sequence wall / ms")
    axes[0, 0].set_title("Observed end-to-end latency (lower is better)")
    baseline = wall_ms[0]
    for bar, value in zip(bars, wall_ms):
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, value + 35, f"{value:.0f}\n{baseline/value:.2f}×", ha="center", fontsize=8)

    axes[0, 1].bar(x, compute_ms, color=COLORS["compute"], label="non-communication GPU")
    axes[0, 1].bar(x, communication_ms, bottom=compute_ms, color=COLORS["communication"], label="collective span")
    bottom = np.array(compute_ms) + np.array(communication_ms)
    axes[0, 1].bar(x, host_ms, bottom=bottom, color=COLORS["host"], label="host / unattributed")
    axes[0, 1].set_xticks(x, labels, rotation=20, ha="right")
    axes[0, 1].set_ylabel("profiled sequence critical path / ms")
    axes[0, 1].set_title("Full timing decomposition")
    axes[0, 1].legend(fontsize=8)

    hit_bars = axes[1, 0].bar(x, hit_percent, color=[COLORS["miss"] if value == 0 else COLORS["hit"] for value in hit_percent])
    axes[1, 0].set_xticks(x, labels, rotation=20, ha="right")
    axes[1, 0].set_ylim(0, 100)
    axes[1, 0].set_ylabel("prefix hit tokens / query tokens (%)")
    axes[1, 0].set_title("Hierarchical Prefix reuse")
    for bar, value in zip(hit_bars, hit_percent):
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, value + 2, f"{value:.1f}%", ha="center", fontsize=8)

    bf16 = configs["bf16_off"]["kv"]
    fp8 = configs["fp8_off"]["kv"]
    memory_labels = ["BF16", "FP8 E4M3"]
    bytes_token = [bf16["kv_bytes_per_token"] / 1024, fp8["kv_bytes_per_token"] / 1024]
    mem_x = np.arange(2)
    memory_bars = axes[1, 1].bar(mem_x - 0.18, bytes_token, 0.36, color=[COLORS["bf16"], COLORS["fp8"]], label="KiB/token/rank")
    axes[1, 1].set_xticks(mem_x, memory_labels)
    axes[1, 1].set_ylabel("physical KV KiB / token / rank")
    page_axis = axes[1, 1].twinx()
    page_values = [bf16["kv_num_pages"], fp8["kv_num_pages"]]
    page_bars = page_axis.bar(mem_x + 0.18, page_values, 0.36, color=["#9ecae1", "#fdd0a2"], label="measured pages")
    page_axis.set_ylabel("allocated KV page capacity / rank")
    axes[1, 1].set_title("FP8 storage and capacity")
    for bar, value in zip(memory_bars, bytes_token):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.0f}", ha="center", fontsize=8)
    for bar, value in zip(page_bars, page_values):
        page_axis.text(bar.get_x() + bar.get_width() / 2, value + 1000, f"{value:,}", ha="center", fontsize=8)
    axes[1, 1].legend(loc="upper left", fontsize=8)
    page_axis.legend(loc="upper right", fontsize=8)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    _save(figure, output)


def _plot_prefix_requests(raw: dict[str, Any], output: Path) -> None:
    order = [item["label"] for item in raw["workload"]["hierarchy"]]
    off = raw["configurations"]["bf16_off"]["summary"]["per_request"]
    best = raw["configurations"]["bf16_agent_aware"]["summary"]["per_request"]
    short_labels = [
        "cold",
        "same-session",
        "cross-agent\nsame stack",
        "cross-toolset\nsystem only",
        "return hot\nstack",
        "same-session\nagain",
    ]
    off_wall = [off[label]["baseline_critical_wall_seconds"]["p50"] * 1000 for label in order]
    best_wall = [best[label]["baseline_critical_wall_seconds"]["p50"] * 1000 for label in order]
    prefill = [best[label]["ranks"]["0"]["prefill_tokens"] for label in order]
    prompt_tokens = [item["prompt_tokens"] for item in raw["workload"]["hierarchy"]]
    hits = [prompt - miss for prompt, miss in zip(prompt_tokens, prefill)]
    x = np.arange(len(order))
    width = 0.36
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(x - width / 2, off_wall, width, color=COLORS["miss"], label="Prefix off")
    axes[0].bar(x + width / 2, best_wall, width, color=COLORS["hit"], label="Hierarchical Prefix")
    axes[0].set_xticks(x, short_labels)
    axes[0].set_ylabel("unprofiled request wall / ms")
    axes[0].set_title("Latency by sharing level")
    axes[0].legend()
    for index, (left, right) in enumerate(zip(off_wall, best_wall)):
        axes[0].text(index, max(left, right) + 10, f"{left/right:.2f}×", ha="center", fontsize=8)
    axes[1].bar(x, hits, color=COLORS["hit"], label="reused KV tokens")
    axes[1].bar(x, prefill, bottom=hits, color=COLORS["miss"], label="recomputed prefill tokens")
    axes[1].set_xticks(x, short_labels)
    axes[1].set_ylabel("prompt tokens")
    axes[1].set_title("Exact Prefix work removed")
    axes[1].legend()
    figure.tight_layout()
    _save(figure, output)


def _plot_sensitivity(summary: dict[str, Any], output: Path) -> None:
    figure, axis = plt.subplots(figsize=(9.5, 5.5))
    multipliers = [0.0, 0.25, 0.5, 0.75, 1.0]
    for name in ("bf16_off", "bf16_agent_aware", "fp8_off", "fp8_agent_aware"):
        model = summary["configurations"][name]["manual_communication_model"]
        values = [model[f"communication_multiplier_{value:.2f}"]["p50"] * 1000 for value in multipliers]
        axis.plot(multipliers, values, marker="o", linewidth=2, label=LABELS[name])
    axis.set_xticks(multipliers, ["0×\nideal", "0.25×", "0.5×", "0.75×", "1×\nmeasured PHB"])
    axis.set_ylabel("profiled-model sequence wall / ms")
    axis.set_xlabel("replacement communication time / measured communication time")
    axis.set_title("Manual faster-interconnect sensitivity model")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    _save(figure, output)


def _plot_communication(summary: dict[str, Any], raw: dict[str, Any], output: Path) -> None:
    best_name = summary["best_configuration"]
    component_samples = _component_samples(raw["configurations"][best_name])
    component_order = [
        "Attention O all-reduce",
        "MLP Down all-reduce",
        "Embedding all-reduce",
        "LM Head all-gather",
        "Token broadcast",
        "TP Prefix guard",
        "Other",
    ]
    component_order = [name for name in component_order if name in component_samples]
    component_ms = [statistics.median(component_samples[name]) * 1000 for name in component_order]
    profile = summary["configurations"][best_name]["profiled_breakdown"]
    phase_labels = ["Prefill", "Decode"]
    phase_ms = [
        profile["prefill_communication_seconds"]["p50"] * 1000,
        profile["decode_communication_seconds"]["p50"] * 1000,
    ]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    y = np.arange(len(component_order))
    axes[0].barh(y, component_ms, color=["#f58518", "#54a24b", "#b279a2", "#72b7b2", "#ffbf79", "#bab0ac", "#999999"][: len(y)])
    axes[0].set_yticks(y, component_order)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("critical-rank collective span / ms per sequence")
    axes[0].set_title(f"Communication components: {LABELS[best_name]}")
    for index, value in enumerate(component_ms):
        axes[0].text(value + 3, index, f"{value:.1f}", va="center", fontsize=8)
    bars = axes[1].bar(phase_labels, phase_ms, color=["#f58518", "#e45756"])
    axes[1].set_ylabel("critical-rank collective span / ms per sequence")
    axes[1].set_title("Communication by inference phase")
    for bar, value in zip(bars, phase_ms):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + 5, f"{value:.1f}", ha="center")
    figure.tight_layout()
    _save(figure, output)


def _build_pressure_summary(raw: dict[str, Any]) -> dict[str, Any]:
    configurations = {}
    for name in ("bf16_lru", "bf16_agent_aware", "fp8_lru", "fp8_agent_aware"):
        configuration = raw["configurations"][name]
        rank_runs = [item["ranks"][0] for item in configuration["profiled_repetitions"]]
        metrics = [item["cache_metrics"] for item in rank_runs]
        configurations[name] = {
            "observed_wall_seconds": configuration["summary"][
                "baseline_sequence_wall_seconds"
            ],
            "hit_ratio": configuration["summary"]["cache"]["hit_ratio"],
            "hit_tokens": configuration["summary"]["cache"]["hit_tokens"],
            "miss_tokens": configuration["summary"]["cache"]["miss_tokens"],
            "resident_tokens": configuration["summary"]["cache"]["state"][
                "prefix_cache_resident_tokens"
            ],
            "evicted_tokens": int(metrics[0]["prefix_cache_evict_tokens"]),
            "lookup_seconds": _stats(
                [float(item["prefix_cache_lookup_seconds"]) for item in metrics]
            ),
            "policy_seconds": _stats(
                [float(item["prefix_cache_policy_seconds"]) for item in metrics]
            ),
            "correctness": raw["correctness"][name],
        }
    return {
        "source_raw": "qwen3_14b_tp2_prefix_pressure_raw.json",
        "model": raw["model"],
        "tensor_parallel_size": raw["tensor_parallel_size"],
        "cache_max_tokens": raw["workload"]["cache_max_tokens"],
        "configurations": configurations,
        "conclusion": (
            "LRU and Agent-aware selected an equivalent retained set for this trace; "
            "no Agent-aware hit-rate advantage was observed."
        ),
    }


def _plot_pressure(summary: dict[str, Any], output: Path) -> None:
    order = ("bf16_lru", "bf16_agent_aware", "fp8_lru", "fp8_agent_aware")
    labels = [LABELS[name] for name in order]
    wall_ms = [
        summary["configurations"][name]["observed_wall_seconds"]["p50"] * 1000
        for name in order
    ]
    policy_ms = [
        summary["configurations"][name]["policy_seconds"]["p50"] * 1000
        for name in order
    ]
    lookup_ms = [
        summary["configurations"][name]["lookup_seconds"]["p50"] * 1000
        for name in order
    ]
    x = np.arange(len(order))
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    bars = axes[0].bar(x, wall_ms, color=[COLORS["bf16"]] * 2 + [COLORS["fp8"]] * 2)
    axes[0].set_xticks(x, labels, rotation=18, ha="right")
    axes[0].set_ylabel("unprofiled sequence wall / ms")
    axes[0].set_title("2600-token capacity pressure")
    for bar, value in zip(bars, wall_ms):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 20, f"{value:.0f}", ha="center", fontsize=8)
    axes[1].bar(x, lookup_ms, color=COLORS["compute"], label="hash lookup")
    axes[1].bar(x, policy_ms, bottom=lookup_ms, color=COLORS["communication"], label="eviction policy")
    axes[1].set_xticks(x, labels, rotation=18, ha="right")
    axes[1].set_ylabel("CPU cache-control time / ms per sequence")
    axes[1].set_title("Same 69.50% hit rate and 1250 evictions")
    axes[1].legend()
    figure.tight_layout()
    _save(figure, output)


def main() -> None:
    args = _parse_args()
    raw = json.loads(Path(args.raw).read_text())
    calibration = json.loads(Path(args.calibration).read_text())
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = _build_summary(raw, calibration)
    (output / "qwen3_14b_tp2_fp8_prefix_ablation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    (output / "qwen3_14b_tp2_fp8_kv_scales.json").write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    _plot_overview(summary, output / "optimization_overview.svg")
    _plot_prefix_requests(raw, output / "prefix_hierarchy.svg")
    _plot_sensitivity(summary, output / "communication_sensitivity.svg")
    _plot_communication(summary, raw, output / "communication_breakdown.svg")
    if args.pressure_raw:
        pressure_raw = json.loads(Path(args.pressure_raw).read_text())
        pressure_summary = _build_pressure_summary(pressure_raw)
        (output / "qwen3_14b_tp2_prefix_pressure_summary.json").write_text(
            json.dumps(pressure_summary, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        )
        _plot_pressure(pressure_summary, output / "prefix_pressure.svg")
    print(
        json.dumps(
            {
                "summary": str(
                    (output / "qwen3_14b_tp2_fp8_prefix_ablation_summary.json").resolve()
                ),
                "best_configuration": summary["best_configuration"],
                "best_speedup": summary["best_speedup_vs_bf16_off"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
