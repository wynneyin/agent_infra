#!/usr/bin/env python3
"""Render committed TP communication data and SVG charts from raw profiles."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


NSYS = "/opt/nvidia/nsight-systems/2025.1.1/bin/nsys"
COLORS = {
    "communication": "#e45756",
    "compute": "#4c78a8",
    "attention": "#f58518",
    "mlp": "#54a24b",
    "embedding": "#b279a2",
    "lm_head": "#72b7b2",
    "broadcast": "#ffbf79",
}


def _load(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _nsys_kernel_rows(path: str) -> list[dict[str, Any]]:
    completed = subprocess.run(
        [
            NSYS,
            "stats",
            "--filter-nvtx",
            "tp_nsys_generation",
            "--report",
            "cuda_gpu_kern_sum",
            "--format",
            "csv",
            path,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = completed.stdout.splitlines()
    header = next(index for index, line in enumerate(lines) if line.startswith("Time"))
    rows = []
    for row in csv.DictReader(lines[header:]):
        rows.append(
            {
                "name": row["Name"],
                "time_fraction": float(row["Time (%)"]) / 100.0,
                "total_gpu_seconds": int(row["Total Time (ns)"]) / 1e9,
                "instances": int(row["Instances"]),
                "mean_gpu_seconds": float(row["Avg (ns)"]) / 1e9,
                "p50_gpu_seconds": float(row["Med (ns)"]) / 1e9,
                "min_gpu_seconds": int(row["Min (ns)"]) / 1e9,
                "max_gpu_seconds": int(row["Max (ns)"]) / 1e9,
            }
        )
    return rows


def _event_dataset(raw: dict[str, Any], raw_name: str) -> dict[str, Any]:
    return {
        "raw_profile": raw_name,
        "model": raw["model"],
        "workload": raw["workload"],
        "outputs": raw["outputs"],
        "baseline": raw["baseline"]["critical_wall_seconds"],
        "profiled_summary": raw["profiled"]["summary"],
        "instrumentation_wall_overhead_fraction": raw["profiled"][
            "instrumentation_wall_overhead_fraction"
        ],
        "methodology": raw["methodology"],
    }


def _rank(summary: dict[str, Any], rank: int) -> dict[str, Any]:
    return summary["ranks"][str(rank)]


def _save_figure(figure, path: Path) -> None:
    figure.savefig(path, format="svg", bbox_inches="tight", facecolor="white")
    figure.savefig(
        path.with_suffix(".png"),
        format="png",
        dpi=160,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def _plot_overview(small: dict[str, Any], large: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.suptitle("AIOS Qwen3 TP=2 Communication Profile", fontsize=18, weight="bold")

    labels = ["0.6B r0", "0.6B r1", "14B r0", "14B r1"]
    ranks = [
        _rank(small, 0),
        _rank(small, 1),
        _rank(large, 0),
        _rank(large, 1),
    ]
    communication = [rank["communication_gpu_seconds"]["p50"] * 1000 for rank in ranks]
    runtime = [rank["runtime_gpu_seconds"]["p50"] * 1000 for rank in ranks]
    residual = [total - comm for total, comm in zip(runtime, communication)]
    y = np.arange(len(labels))
    axes[0, 0].barh(y, residual, color=COLORS["compute"], label="non-communication")
    axes[0, 0].barh(
        y,
        communication,
        left=residual,
        color=COLORS["communication"],
        label="collective span",
    )
    exact_fractions = [rank["communication_fraction"]["p50"] for rank in ranks]
    for index, (total, fraction) in enumerate(zip(runtime, exact_fractions)):
        axes[0, 0].text(total + 3, index, f"{fraction:.1%}", va="center")
    axes[0, 0].set_yticks(y, labels)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel("profiled Engine GPU time / ms")
    axes[0, 0].set_title("Collective span inside GPU critical path")
    axes[0, 0].legend(loc="lower right", fontsize=8)

    phase_labels = []
    fractions = []
    phase_colors = []
    for model, summary in (("0.6B", small), ("14B", large)):
        for phase in ("prefill", "decode"):
            for rank_index in (0, 1):
                phase_labels.append(f"{model} {phase} r{rank_index}")
                fractions.append(
                    _rank(summary, rank_index)["phases"][phase][
                        "communication_fraction"
                    ]["p50"]
                    * 100
                )
                phase_colors.append(
                    COLORS["attention"]
                    if phase == "prefill"
                    else COLORS["communication"]
                )
    phase_y = np.arange(len(phase_labels))
    axes[0, 1].barh(phase_y, fractions, color=phase_colors)
    axes[0, 1].set_yticks(phase_y, phase_labels, fontsize=8)
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_xlim(0, 70)
    axes[0, 1].set_xlabel("communication fraction / %")
    axes[0, 1].set_title("Prefill vs decode")
    for index, value in enumerate(fractions):
        axes[0, 1].text(value + 1, index, f"{value:.1f}%", va="center", fontsize=8)

    component_order = [
        "attention_o_all_reduce",
        "mlp_down_all_reduce",
        "embedding_all_reduce",
        "lm_head_all_gather",
        "token_broadcast",
    ]
    component_labels = ["Attention O", "MLP Down", "Embedding", "LM Head", "Token"]
    component_colors = [
        COLORS["attention"],
        COLORS["mlp"],
        COLORS["embedding"],
        COLORS["lm_head"],
        COLORS["broadcast"],
    ]
    left = np.zeros(2)
    for component, label, color in zip(
        component_order, component_labels, component_colors
    ):
        values = [
            _rank(large, rank_index)["components"][component]["share_of_communication"][
                "p50"
            ]
            * 100
            for rank_index in (0, 1)
        ]
        axes[1, 0].barh([0, 1], values, left=left, label=label, color=color)
        left += values
    axes[1, 0].set_yticks([0, 1], ["14B rank 0", "14B rank 1"])
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlim(0, 100)
    axes[1, 0].set_xlabel("share of collective span / %")
    axes[1, 0].set_title("Where communication time goes")
    axes[1, 0].legend(ncols=3, fontsize=8, loc="lower center")

    operations = _rank(large, 0)["operations"]
    operation_order = ["all_reduce", "all_gather", "broadcast"]
    calls = [operations[name]["calls_per_generation"] for name in operation_order]
    payload_mb = [
        operations[name]["input_bytes_per_generation"] / 1e6 for name in operation_order
    ]
    x = np.arange(3)
    bars = axes[1, 1].bar(x - 0.18, calls, 0.36, color=COLORS["compute"], label="calls")
    axes[1, 1].set_ylabel("calls / generation")
    axes[1, 1].set_xticks(x, ["All-Reduce", "All-Gather", "Broadcast"])
    payload_axis = axes[1, 1].twinx()
    payload_bars = payload_axis.bar(
        x + 0.18,
        payload_mb,
        0.36,
        color=COLORS["communication"],
        label="logical payload",
    )
    payload_axis.set_yscale("symlog", linthresh=0.001)
    payload_axis.set_ylabel("logical input payload / MB (symlog)")
    axes[1, 1].set_title("14B collective count and payload")
    for bar, call_count in zip(bars, calls):
        axes[1, 1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            str(call_count),
            ha="center",
            fontsize=8,
        )
    for bar, payload in zip(payload_bars, payload_mb):
        payload_axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.15 if payload > 0 else 0.001,
            f"{payload:.3g} MB",
            ha="center",
            fontsize=8,
        )
    axes[1, 1].legend(loc="upper center", fontsize=8)
    payload_axis.legend(loc="upper right", fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_figure(fig, output)


def _plot_layers(large: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    fig.suptitle(
        "Qwen3-14B TP=2 per-layer collective span (p50)", fontsize=17, weight="bold"
    )
    layers = np.arange(40)
    for axis, prefix, title in (
        (axes[0], "attention_o", "Attention O All-Reduce"),
        (axes[1], "mlp_down", "MLP Down All-Reduce"),
    ):
        for rank_index, color in ((0, COLORS["communication"]), (1, COLORS["compute"])):
            values = [
                _rank(large, rank_index)["layers"][f"{prefix}.layer_{layer:02d}"][
                    "gpu_seconds"
                ]["p50"]
                * 1000
                for layer in layers
            ]
            axis.plot(
                layers,
                values,
                marker="o",
                markersize=3,
                label=f"rank {rank_index}",
                color=color,
            )
        axis.set_ylabel("aggregate span / ms")
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend()
    axes[1].set_xlabel("decoder layer")
    axes[1].set_xticks(np.arange(0, 40, 2))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save_figure(fig, output)


def _plot_nsys(large: dict[str, Any], nsys: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle("Qwen3-14B Nsight Systems validation", fontsize=17, weight="bold")
    operation_names = ["All-Reduce", "All-Gather", "Broadcast"]
    kernel_prefixes = [
        "ncclDevKernel_AllReduce",
        "ncclDevKernel_AllGather",
        "ncclDevKernel_Broadcast",
    ]
    x = np.arange(3)
    width = 0.35
    for rank_index, offset, color in (
        (0, -width / 2, COLORS["communication"]),
        (1, width / 2, COLORS["compute"]),
    ):
        rows = nsys["ranks"][str(rank_index)]["kernel_rows"]
        values = [
            sum(
                row["total_gpu_seconds"]
                for row in rows
                if row["name"].startswith(prefix)
            )
            * 1000
            for prefix in kernel_prefixes
        ]
        axes[0].bar(x + offset, values, width, label=f"rank {rank_index}", color=color)
    axes[0].set_xticks(x, operation_names)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("NCCL kernel time / ms (log)")
    axes[0].set_title("648 / 8 / 8 collective kernels")
    axes[0].legend()

    labels = ["Event r0", "Event r1", "Nsight r0", "Nsight r1"]
    event_values = [
        _rank(large, rank)["communication_fraction"]["p50"] * 100 for rank in (0, 1)
    ]
    nsys_values = [
        nsys["ranks"][str(rank)]["nccl_fraction_of_engine_gpu_time"] * 100
        for rank in (0, 1)
    ]
    values = event_values + nsys_values
    bars = axes[1].bar(
        np.arange(4),
        values,
        color=[COLORS["communication"], COLORS["compute"]] * 2,
    )
    axes[1].set_xticks(np.arange(4), labels)
    axes[1].set_ylim(0, 60)
    axes[1].set_ylabel("communication fraction / %")
    axes[1].set_title("Method sensitivity and rank arrival skew")
    for bar, value in zip(bars, values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value + 1,
            f"{value:.1f}%",
            ha="center",
        )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save_figure(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", required=True)
    parser.add_argument("--large", required=True)
    parser.add_argument("--nsys-summary", required=True)
    parser.add_argument("--nsys-rank0", required=True)
    parser.add_argument("--nsys-rank1", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    small_raw = _load(args.small)
    large_raw = _load(args.large)
    nsys_capture = _load(args.nsys_summary)
    small_raw_name = "qwen3_0.6b_tp2_communication_profile.raw.json"
    large_raw_name = "qwen3_14b_tp2_communication_profile.raw.json"
    shutil.copyfile(args.small, output / small_raw_name)
    shutil.copyfile(args.large, output / large_raw_name)

    nsys_ranks = {}
    for rank, path in ((0, args.nsys_rank0), (1, args.nsys_rank1)):
        rows = _nsys_kernel_rows(path)
        runtime = nsys_capture["captured_ranks"][rank]["runtime_metrics"]
        runtime_seconds = float(runtime["prefill_gpu_seconds"]) + float(
            runtime["decode_gpu_seconds"]
        )
        nccl_seconds = sum(
            row["total_gpu_seconds"]
            for row in rows
            if row["name"].startswith("ncclDevKernel")
        )
        nsys_ranks[str(rank)] = {
            "engine_gpu_seconds": runtime_seconds,
            "nccl_kernel_seconds": nccl_seconds,
            "nccl_fraction_of_engine_gpu_time": nccl_seconds / runtime_seconds,
            "kernel_rows": rows,
        }
    nsys_data = {
        "capture_summary": nsys_capture,
        "ranks": nsys_ranks,
        "trace_files_committed": False,
        "trace_note": "Binary .nsys-rep files are reproducible with tp_nsys_capture.py and are not committed.",
    }
    small = _event_dataset(small_raw, small_raw_name)
    large = _event_dataset(large_raw, large_raw_name)
    summary = {
        "schema_version": 1,
        "measured_at_utc": "2026-08-20",
        "hardware": "2x NVIDIA GeForce RTX 4090",
        "topology": {
            "gpu_pair": "GPU0-GPU1",
            "nvidia_smi_path": "PHB",
            "cuda_peer_access": False,
            "nvlink": False,
        },
        "event_profiles": {"qwen3_0.6b": small, "qwen3_14b": large},
        "nsight_systems_validation": nsys_data,
    }
    (output / "communication_profile_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    _plot_overview(
        small["profiled_summary"],
        large["profiled_summary"],
        output / "communication_overview.svg",
    )
    _plot_layers(large["profiled_summary"], output / "communication_by_layer.svg")
    _plot_nsys(
        large["profiled_summary"],
        nsys_data,
        output / "communication_nsys_validation.svg",
    )


if __name__ == "__main__":
    main()
