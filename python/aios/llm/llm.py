from __future__ import annotations

import os
import hashlib
import json
from typing import List

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

from agent_infra import AgentPrompt, CacheNamespace

from ..core import SamplingParams, clear_global_ctx
from ..distributed import (
    communication_profile_active,
    communication_profile_snapshot,
    divide,
    finalize_parallel_context,
    initialize_parallel_context,
    profile_phase,
    start_communication_profiling,
    stop_communication_profiling,
)
from ..engine.engine import Engine
from ..kvcache import resolve_kv_cache_config
from ..models import ModelConfig
from ..scheduler import CacheManager
from ..scheduler.scheduler import Scheduler
from ..scheduler.table import TableManager
from .input import (
    create_cache_policy,
    normalize_generate_inputs,
    normalize_sampling_params,
)


def _resolve_model_path(model_path: str) -> str:
    if os.path.isdir(model_path):
        return model_path
    return snapshot_download(model_path)


class LLM:
    def __init__(self, model_path: str, dtype: torch.dtype = torch.bfloat16, **kwargs):
        self.tensor_parallel_size = int(kwargs.get("tensor_parallel_size", 1))
        requested_device = kwargs.get("device")
        if requested_device is None:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            requested_device = f"cuda:{local_rank}"
        self.device = _normalize_cuda_device(requested_device)
        assert self.device.type == "cuda", "AIOS only supports CUDA execution"
        self._closed = False
        self.parallel_context = None
        self.dtype = dtype
        self.max_running_reqs = int(kwargs.get("max_running_reqs", 16))
        self.enable_cuda_graph = bool(
            kwargs.get("enable_cuda_graph", kwargs.get("cuda_graph", False))
        )
        self.enable_agent_prefix_cache = bool(
            kwargs.get("enable_agent_prefix_cache", False)
        )
        self.agent_cache_policy = str(kwargs.get("agent_cache_policy", "lru"))
        session_tau_seconds = float(
            kwargs.get("agent_cache_session_tau_seconds", 300.0)
        )
        eviction_policy, session_tracker = create_cache_policy(
            self.agent_cache_policy,
            session_tau_seconds=session_tau_seconds,
        )

        model_path = _resolve_model_path(model_path)
        self.model_path = model_path
        hf_config = AutoConfig.from_pretrained(model_path)
        config = ModelConfig.from_hf(hf_config)
        _validate_tensor_parallel_config(config, self.tensor_parallel_size)
        if self.tensor_parallel_size > 1 and self.enable_cuda_graph:
            raise ValueError(
                "Tensor Parallel V1 requires enable_cuda_graph=False; distributed "
                "graph capture is not part of the first-version compatibility matrix"
            )
        self.verify_tensor_parallel_prefix_cache = bool(
            kwargs.get("verify_tensor_parallel_prefix_cache", True)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.kv_cache_config = resolve_kv_cache_config(
            model_dtype=dtype,
            num_layers=config.num_layers,
            kv_cache_dtype=kwargs.get("kv_cache_dtype", "auto"),
            kv_scale_path=kwargs.get("kv_scale_path"),
            model_path=model_path,
        )
        self.kv_cache_dtype = self.kv_cache_config.dtype
        if self.kv_cache_config.is_fp8 and self.enable_cuda_graph:
            raise ValueError(
                "FP8 KV V1 requires enable_cuda_graph=False; graph capture is not "
                "part of the validated first-version compatibility matrix"
            )

        cuda_graph_bs = kwargs.get("cuda_graph_bs")
        if isinstance(cuda_graph_bs, str):
            cuda_graph_bs = [int(item) for item in cuda_graph_bs.split(",") if item]
        if cuda_graph_bs is not None:
            cuda_graph_bs = [bs for bs in cuda_graph_bs if bs <= self.max_running_reqs]
        cuda_graph_max_bs = kwargs.get("cuda_graph_max_bs", self.max_running_reqs)
        if cuda_graph_max_bs is not None:
            cuda_graph_max_bs = min(int(cuda_graph_max_bs), self.max_running_reqs)
        agent_cache_max_tokens = kwargs.get("agent_cache_max_tokens")
        if agent_cache_max_tokens is not None:
            agent_cache_max_tokens = int(agent_cache_max_tokens)
            if agent_cache_max_tokens <= 1:
                raise ValueError("agent_cache_max_tokens must be greater than 1")

        self.parallel_context = initialize_parallel_context(
            self.tensor_parallel_size, self.device
        )
        self.tensor_parallel_rank = self.parallel_context.tensor_parallel_rank
        try:
            self.engine = Engine(
                model_path=model_path,
                model_config=config,
                dtype=dtype,
                kv_cache_config=self.kv_cache_config,
                device=self.device,
                max_running_reqs=self.max_running_reqs,
                memory_ratio=float(kwargs.get("memory_ratio", 0.9)),
                enable_cuda_graph=self.enable_cuda_graph,
                cuda_graph_bs=cuda_graph_bs,
                cuda_graph_max_bs=cuda_graph_max_bs,
            )
        except Exception:
            clear_global_ctx()
            finalize_parallel_context()
            self.parallel_context = None
            raise
        self.stream = self.engine.stream
        self.model = self.engine.model
        self.attn_backend = self.engine.attn_backend
        self.page_table = self.engine.page_table
        self.max_seq_len = self.engine.max_seq_len
        self.graph_runner = self.engine.graph_runner
        cache_num_pages = self.engine.num_pages
        if agent_cache_max_tokens is not None:
            cache_num_pages = min(cache_num_pages, agent_cache_max_tokens)
        self.cache_manager = CacheManager(
            cache_num_pages,
            self.engine.ctx.page_size,
            self.page_table,
            enable_prefix_cache=self.enable_agent_prefix_cache,
            cache_namespace=CacheNamespace(
                model_fingerprint=os.path.realpath(model_path),
                adapter_id=None,
                kv_dtype=self.kv_cache_config.namespace_identity,
                rope_fingerprint=(
                    f"theta={config.rope_theta};max={config.max_position_embeddings}"
                ),
            )
            if self.enable_agent_prefix_cache
            else None,
            eviction_policy=eviction_policy,
            session_tracker=session_tracker,
            deterministic_clock=(
                self.tensor_parallel_size > 1 and self.enable_agent_prefix_cache
            ),
        )
        self._last_generate_metrics: dict[str, int | float] = {
            "decode_batches": 0,
            "decode_gpu_seconds": 0.0,
            "decode_tokens": 0,
            "prefill_batches": 0,
            "prefill_gpu_seconds": 0.0,
            "prefill_tokens": 0,
            "control_batches": 0,
            "control_gpu_seconds": 0.0,
            "control_tokens": 0,
        }
        self._last_communication_profile: dict[str, object] = {
            "total_calls": 0,
            "total_gpu_seconds": 0.0,
            "total_input_bytes": 0,
            "total_output_bytes": 0,
            "by_phase": {},
            "by_operation": {},
            "by_name": {},
            "by_phase_and_operation": {},
            "by_phase_and_name": {},
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.engine.shutdown()
            self.graph_runner = None
        finally:
            finalize_parallel_context()
            self.parallel_context = None

    def reset_prefix_cache(self) -> None:
        self.cache_manager.reset_prefix_cache()
        self._verify_prefix_cache_state("prefix_state_after_reset")

    def prefix_cache_metrics(self) -> dict[str, int | float]:
        return self.cache_manager.metrics_snapshot()

    def prefix_cache_state(self) -> dict[str, int | float]:
        return self.cache_manager.state_snapshot()

    def prefix_cache_eviction_events(self) -> tuple[dict[str, object], ...]:
        return self.cache_manager.eviction_events_snapshot()

    def prefix_cache_eviction_event_count(self) -> int:
        return self.cache_manager.eviction_event_count()

    def kv_cache_metrics(self) -> dict[str, int | float | str | bool]:
        return self.engine.kv_cache_metrics()

    def set_prefix_cache_policy(self, policy_name: str) -> None:
        if not self.enable_agent_prefix_cache:
            raise RuntimeError("Agent prefix cache is disabled")
        self.reset_prefix_cache()
        assert self.cache_manager.prefix_index is not None
        eviction_policy, session_tracker = create_cache_policy(
            policy_name,
            session_tau_seconds=self.cache_manager.prefix_index.session_tracker.tau_seconds,
        )
        self.cache_manager.set_prefix_cache_policy(eviction_policy, session_tracker)
        self.agent_cache_policy = policy_name
        self._verify_prefix_cache_state("prefix_state_after_policy_change")

    def start_kv_calibration(self) -> None:
        """Observe model-dtype K/V ranges during subsequent generate calls."""

        if self.kv_cache_config.is_fp8:
            raise RuntimeError("KV calibration must run with a non-quantized KV cache")
        self.engine.kv_cache.start_calibration()

    def finish_kv_calibration(self) -> dict[str, list[float]]:
        """Return globally reduced per-layer K/V maxima on every TP rank."""

        with torch.cuda.stream(self.stream):
            k_absmax, v_absmax = self.engine.kv_cache.stop_calibration()
            if self.parallel_context.enabled:
                torch.distributed.all_reduce(
                    k_absmax, op=torch.distributed.ReduceOp.MAX
                )
                torch.distributed.all_reduce(
                    v_absmax, op=torch.distributed.ReduceOp.MAX
                )
        torch.cuda.synchronize(self.device)
        return {
            "k_absmax": [float(value) for value in k_absmax.cpu().tolist()],
            "v_absmax": [float(value) for value in v_absmax.cpu().tolist()],
        }

    def last_generate_metrics(self) -> dict[str, int | float]:
        return dict(self._last_generate_metrics)

    def last_communication_profile(self) -> dict[str, object]:
        return dict(self._last_communication_profile)

    @torch.no_grad()
    def generate(
        self,
        prompts: List[str] | List[List[int]] | List[AgentPrompt],
        sampling_params: SamplingParams | List[SamplingParams] | None = None,
        max_running_reqs: int | None = None,
        prefill_token_budget: int | None = None,
        debug_scheduler: bool = False,
        collect_runtime_metrics: bool = False,
        collect_communication_metrics: bool = False,
        include_communication_calls: bool = False,
    ) -> List[dict]:
        """Continuous-batching generation with flat varlen prefill (lesson 8)."""
        normalized = normalize_generate_inputs(prompts, self.tokenizer)
        all_input_ids = normalized.input_ids
        params_list = normalize_sampling_params(len(prompts), sampling_params)

        if max_running_reqs is None:
            max_running_reqs = min(len(prompts), self.max_running_reqs)
        max_running_reqs = max(
            1, min(max_running_reqs, len(prompts), self.max_running_reqs)
        )

        max_total_len = max(
            len(ids) + sp.max_tokens for ids, sp in zip(all_input_ids, params_list)
        )
        if max_total_len > self.max_seq_len:
            raise ValueError(
                f"Requested sequence length {max_total_len} exceeds max_seq_len={self.max_seq_len}"
            )
        self.engine.reset_page_table()
        table_manager = TableManager(max_running_reqs, self.page_table)

        scheduler = Scheduler(
            table_manager=table_manager,
            cache_manager=self.cache_manager,
            eos_token_id=self.tokenizer.eos_token_id,
            device=self.device,
            attn_backend=self.attn_backend,
            sampler=self.engine.sampler,
            prefill_token_budget=prefill_token_budget,
            graph_runner=self.graph_runner,
        )
        for ids, sp, agent_prompt in zip(
            all_input_ids, params_list, normalized.agent_prompts
        ):
            scheduler.add_request(ids, sp, agent_prompt=agent_prompt)

        iter_idx = 0
        runtime_events: list[tuple[str, int, torch.cuda.Event, torch.cuda.Event]] = []
        if collect_communication_metrics:
            start_communication_profiling()
        try:
            with torch.cuda.stream(self.stream):
                while scheduler.has_work:
                    forward_input = scheduler.schedule_next_batch()
                    if forward_input is None:
                        break
                    batch = forward_input.batch
                    token_count = sum(req.extend_len for req in batch.reqs)
                    schedule_fingerprint = (
                        self._schedule_fingerprint(forward_input)
                        if self._should_verify_prefix_cache()
                        else None
                    )
                    if collect_runtime_metrics:
                        started = torch.cuda.Event(enable_timing=True)
                        finished = torch.cuda.Event(enable_timing=True)
                        started.record(self.stream)
                    with profile_phase(batch.phase):
                        if schedule_fingerprint is not None:
                            self.parallel_context.assert_equal_int(
                                schedule_fingerprint, name="prefix_schedule_guard"
                            )
                    batch.input_ids = table_manager.token_pool[
                        forward_input.input_tuple
                    ]
                    next_tokens = self.engine.forward_batch(
                        batch, forward_input.sample_args
                    )
                    if collect_runtime_metrics:
                        finished.record(self.stream)
                        runtime_events.append(
                            (batch.phase, token_count, started, finished)
                        )
                    scheduler.process_batch_output(forward_input, next_tokens)
                    if debug_scheduler:
                        print(f"[{iter_idx}] {scheduler.debug_state(batch)}")
                    iter_idx += 1
                if self._should_verify_prefix_cache():
                    prefix_fingerprint = (
                        self.cache_manager.control_plane_fingerprint()
                    )
                    if collect_runtime_metrics:
                        started = torch.cuda.Event(enable_timing=True)
                        finished = torch.cuda.Event(enable_timing=True)
                        started.record(self.stream)
                    with profile_phase("control"):
                        self.parallel_context.assert_equal_int(
                            prefix_fingerprint, name="prefix_state_after_generate"
                        )
                    if collect_runtime_metrics:
                        finished.record(self.stream)
                        runtime_events.append(("control", 0, started, finished))
        except Exception:
            if communication_profile_active():
                stop_communication_profiling()
            scheduler.abort_all()
            raise
        if collect_communication_metrics:
            stop_communication_profiling()

        runtime_metrics: dict[str, int | float] = {
            "decode_batches": 0,
            "decode_gpu_seconds": 0.0,
            "decode_tokens": 0,
            "prefill_batches": 0,
            "prefill_gpu_seconds": 0.0,
            "prefill_tokens": 0,
            "control_batches": 0,
            "control_gpu_seconds": 0.0,
            "control_tokens": 0,
        }
        if collect_runtime_metrics or collect_communication_metrics:
            torch.cuda.synchronize(self.device)
        if collect_runtime_metrics:
            for phase, token_count, started, finished in runtime_events:
                runtime_metrics[f"{phase}_batches"] += 1
                runtime_metrics[f"{phase}_tokens"] += token_count
                runtime_metrics[f"{phase}_gpu_seconds"] += (
                    started.elapsed_time(finished) / 1000.0
                )
        self._last_generate_metrics = runtime_metrics
        if collect_communication_metrics:
            self._last_communication_profile = communication_profile_snapshot(
                include_calls=include_communication_calls
            )
        else:
            self._last_communication_profile = {
                "total_calls": 0,
                "total_gpu_seconds": 0.0,
                "total_input_bytes": 0,
                "total_output_bytes": 0,
                "by_phase": {},
                "by_operation": {},
                "by_name": {},
                "by_phase_and_operation": {},
                "by_phase_and_name": {},
            }

        return scheduler.collect_results(self.tokenizer)

    def _schedule_fingerprint(self, forward_input) -> int:
        batch = forward_input.batch
        payload = json.dumps(
            {
                "phase": batch.phase,
                "requests": [
                    {
                        "uid": req.uid,
                        "cached_len": req.cached_len,
                        "extend_len": req.extend_len,
                        "device_len": req.device_len,
                        "can_decode": req.can_decode,
                    }
                    for req in batch.reqs
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return int.from_bytes(
            hashlib.sha256(payload).digest()[:8], "big", signed=True
        )

    def _verify_prefix_cache_state(self, name: str) -> None:
        if not self._should_verify_prefix_cache():
            return
        self.parallel_context.assert_equal_int(
            self.cache_manager.control_plane_fingerprint(), name=name
        )

    def _should_verify_prefix_cache(self) -> bool:
        return (
            self.tensor_parallel_size > 1
            and self.enable_agent_prefix_cache
            and self.verify_tensor_parallel_prefix_cache
        )


def _normalize_cuda_device(device: str | torch.device) -> torch.device:
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda:0")
    return device


def _validate_tensor_parallel_config(
    config: ModelConfig, tensor_parallel_size: int
) -> None:
    if tensor_parallel_size < 1:
        raise ValueError("tensor_parallel_size must be at least 1")
    divide(config.num_qo_heads, tensor_parallel_size, "query head count")
    divide(config.num_kv_heads, tensor_parallel_size, "KV head count")
    divide(config.intermediate_size, tensor_parallel_size, "intermediate size")
    divide(config.vocab_size, tensor_parallel_size, "vocabulary size")
