from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch


@dataclass(frozen=True)
class _PendingCollective:
    phase: str
    operation: str
    name: str
    input_bytes: int
    output_bytes: int
    started: torch.cuda.Event
    finished: torch.cuda.Event


class CommunicationProfiler:
    """CUDA-event timing for synchronous collectives on the execution stream."""

    def __init__(self) -> None:
        self._enabled = False
        self._phase = "unscoped"
        self._pending: list[_PendingCollective] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    def start(self) -> None:
        if self._enabled:
            raise RuntimeError("Communication profiler is already active")
        self._pending.clear()
        self._phase = "unscoped"
        self._enabled = True

    def stop(self) -> None:
        self._enabled = False
        self._phase = "unscoped"

    @contextmanager
    def phase(self, phase: str) -> Iterator[None]:
        previous = self._phase
        self._phase = phase
        try:
            yield
        finally:
            self._phase = previous

    @contextmanager
    def collective(
        self,
        *,
        operation: str,
        name: str,
        input_bytes: int,
        output_bytes: int,
    ) -> Iterator[None]:
        if not self._enabled:
            yield
            return
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        started.record(torch.cuda.current_stream())
        try:
            with torch.cuda.nvtx.range(f"tp::{self._phase}::{operation}::{name}"):
                yield
        finally:
            finished.record(torch.cuda.current_stream())
            self._pending.append(
                _PendingCollective(
                    phase=self._phase,
                    operation=operation,
                    name=name,
                    input_bytes=input_bytes,
                    output_bytes=output_bytes,
                    started=started,
                    finished=finished,
                )
            )

    def snapshot(self, *, include_calls: bool = False) -> dict[str, object]:
        if self._enabled:
            raise RuntimeError("Stop the communication profiler before snapshotting")
        calls = [
            {
                "phase": item.phase,
                "operation": item.operation,
                "name": item.name,
                "input_bytes": item.input_bytes,
                "output_bytes": item.output_bytes,
                "gpu_seconds": item.started.elapsed_time(item.finished) / 1000.0,
            }
            for item in self._pending
        ]
        result: dict[str, object] = {
            "total_calls": len(calls),
            "total_gpu_seconds": sum(float(call["gpu_seconds"]) for call in calls),
            "total_input_bytes": sum(int(call["input_bytes"]) for call in calls),
            "total_output_bytes": sum(int(call["output_bytes"]) for call in calls),
            "by_phase": _aggregate_calls(calls, "phase"),
            "by_operation": _aggregate_calls(calls, "operation"),
            "by_name": _aggregate_calls(calls, "name"),
            "by_phase_and_operation": _aggregate_nested(
                calls, outer_key="phase", inner_key="operation"
            ),
            "by_phase_and_name": _aggregate_nested(
                calls, outer_key="phase", inner_key="name"
            ),
        }
        if include_calls:
            result["calls"] = calls
        return result


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * quantile))]


def _aggregate_calls(
    calls: list[dict[str, object]], key: str
) -> dict[str, dict[str, int | float]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for call in calls:
        grouped.setdefault(str(call[key]), []).append(call)
    result: dict[str, dict[str, int | float]] = {}
    for value, items in sorted(grouped.items()):
        timings = [float(item["gpu_seconds"]) for item in items]
        total_seconds = sum(timings)
        input_bytes = sum(int(item["input_bytes"]) for item in items)
        output_bytes = sum(int(item["output_bytes"]) for item in items)
        result[value] = {
            "calls": len(items),
            "gpu_seconds": total_seconds,
            "mean_gpu_seconds": total_seconds / len(items),
            "p50_gpu_seconds": _percentile(timings, 0.50),
            "p95_gpu_seconds": _percentile(timings, 0.95),
            "min_gpu_seconds": min(timings),
            "max_gpu_seconds": max(timings),
            "input_bytes": input_bytes,
            "output_bytes": output_bytes,
            "logical_input_gb_per_second": (
                input_bytes / total_seconds / 1e9 if total_seconds > 0.0 else 0.0
            ),
        }
    return result


def _aggregate_nested(
    calls: list[dict[str, object]], *, outer_key: str, inner_key: str
) -> dict[str, dict[str, dict[str, int | float]]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for call in calls:
        grouped.setdefault(str(call[outer_key]), []).append(call)
    return {
        outer_value: _aggregate_calls(items, inner_key)
        for outer_value, items in sorted(grouped.items())
    }


_COMMUNICATION_PROFILER = CommunicationProfiler()


def start_communication_profiling() -> None:
    _COMMUNICATION_PROFILER.start()


def stop_communication_profiling() -> None:
    _COMMUNICATION_PROFILER.stop()


def communication_profile_snapshot(*, include_calls: bool = False) -> dict[str, object]:
    return _COMMUNICATION_PROFILER.snapshot(include_calls=include_calls)


def communication_profile_active() -> bool:
    return _COMMUNICATION_PROFILER.enabled


def profile_phase(phase: str):
    return _COMMUNICATION_PROFILER.phase(phase)


def profile_collective(
    *, operation: str, name: str, input_bytes: int, output_bytes: int
):
    return _COMMUNICATION_PROFILER.collective(
        operation=operation,
        name=name,
        input_bytes=input_bytes,
        output_bytes=output_bytes,
    )
