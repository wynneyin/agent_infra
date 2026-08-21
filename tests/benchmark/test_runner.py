from __future__ import annotations

import json
from pathlib import Path

import torch

from agent_infra import (
    AgentMetadata,
    AgentPrompt,
    CacheMetrics,
    ContextSpan,
    ContextType,
    SharingScope,
)
from benchmark.agent_cache.runner import RunnerConfig, run_workload, write_result
from benchmark.agent_cache.workload import BenchmarkRequest, Workload


def _workload() -> Workload:
    requests = []
    for index, tail in enumerate((20, 21)):
        prompt = AgentPrompt(
            token_ids=(10, 11, 12, tail),
            spans=(
                ContextSpan(
                    0,
                    3,
                    ContextType.SYSTEM,
                    SharingScope.GLOBAL,
                    "system:v1",
                ),
                ContextSpan(
                    3,
                    4,
                    ContextType.USER,
                    SharingScope.SESSION,
                    f"session:{index}",
                ),
            ),
            metadata=AgentMetadata(f"agent-{index}", f"session-{index}", 0, "act"),
        )
        requests.append(
            BenchmarkRequest(
                request_id=f"request-{index}",
                task_id=f"task-{index}",
                agent_id=f"agent-{index}",
                session_id=f"session-{index}",
                step_id=0,
                prompt=prompt,
            )
        )
    return Workload("fixture", tuple(requests), {}, "a" * 64)


class _FakeLLM:
    enable_agent_prefix_cache = True
    device = torch.device("cpu")

    def __init__(self) -> None:
        self._metrics = CacheMetrics()
        self._seen_public_prefix = False
        self._runtime = {}
        self.calls = []

    def reset_prefix_cache(self) -> None:
        self._seen_public_prefix = False

    def set_prefix_cache_policy(self, policy: str) -> None:
        assert policy in {"lru", "agent_aware"}
        self.reset_prefix_cache()

    def prefix_cache_metrics(self):
        return self._metrics.snapshot()

    def prefix_cache_state(self):
        return {
            "prefix_cache_allocated_tokens": 3 if self._seen_public_prefix else 0,
            "prefix_cache_capacity_tokens": 16,
            "prefix_cache_cpu_metadata_bytes": 128,
            "prefix_cache_free_tokens": 13 if self._seen_public_prefix else 16,
            "prefix_cache_gpu_utilization": 3 / 16 if self._seen_public_prefix else 0.0,
            "prefix_cache_protected_tokens": 0,
            "prefix_cache_resident_tokens": 3 if self._seen_public_prefix else 0,
        }

    def prefix_cache_eviction_event_count(self):
        return 0

    def prefix_cache_eviction_events(self):
        return ()

    def generate(self, prompts, params, **kwargs):
        prompt = prompts[0]
        cache_on = isinstance(prompt, AgentPrompt)
        token_ids = prompt.token_ids if cache_on else tuple(prompt)
        hit_tokens = 3 if cache_on and self._seen_public_prefix else 0
        if cache_on:
            self._metrics.record_query(
                query_tokens=len(token_ids),
                hit_tokens=hit_tokens,
                cross_agent_hit_tokens=hit_tokens,
            )
            self._metrics.record_insert(len(token_ids) - hit_tokens)
            self._seen_public_prefix = True
        self.calls.append(
            {
                "cache_on": cache_on,
                "token_ids": tuple(token_ids),
                "temperature": params.temperature,
                "ignore_eos": params.ignore_eos,
                "max_tokens": params.max_tokens,
                "collect_runtime_metrics": kwargs.get("collect_runtime_metrics", False),
            }
        )
        self._runtime = {
            "decode_batches": max(0, params.max_tokens - 1),
            "decode_gpu_seconds": 0.001 * max(0, params.max_tokens - 1),
            "decode_tokens": max(0, params.max_tokens - 1),
            "prefill_batches": 1,
            "prefill_gpu_seconds": 0.001 * (len(token_ids) - hit_tokens),
            "prefill_tokens": len(token_ids) - hit_tokens,
        }
        return [{"token_ids": [99] * params.max_tokens}]

    def last_generate_metrics(self):
        return dict(self._runtime)


def test_runner_uses_identical_inputs_and_snapshot_deltas(monkeypatch) -> None:
    from benchmark.agent_cache import runner

    monkeypatch.setattr(runner, "_sync", lambda _device: None)
    llm = _FakeLLM()

    result = run_workload(
        llm,
        _workload(),
        RunnerConfig(repetitions=2, output_tokens=2, warmup_repetitions=0),
    )

    assert result["correctness"]["outputs_identical"] is True
    assert result["aggregate"]["cache_on_lru"]["effective_prefill_reduction"] > 0
    assert result["aggregate"]["cache_on_agent_aware"][
        "cache_metrics"
    ]["prefix_cache_cross_agent_hit_tokens"] == 6
    measured = [call for call in llm.calls if call["collect_runtime_metrics"]]
    grouped = {}
    for call in measured:
        grouped.setdefault(call["token_ids"], set()).add(
            (call["temperature"], call["ignore_eos"], call["max_tokens"])
        )
    assert set(grouped) == {(10, 11, 12, 20), (10, 11, 12, 21)}
    assert all(values == {(0.0, True, 2)} for values in grouped.values())
    assert {call["cache_on"] for call in measured} == {False, True}


def test_result_writer_never_overwrites(tmp_path: Path) -> None:
    first = write_result(
        {"value": 1}, tmp_path, profile="fixture", workload_hash="b" * 64
    )
    second = write_result(
        {"value": 2}, tmp_path, profile="fixture", workload_hash="b" * 64
    )

    assert first != second
    assert json.loads(first.read_text(encoding="utf-8")) == {"value": 1}
    assert json.loads(second.read_text(encoding="utf-8")) == {"value": 2}
