from __future__ import annotations

import os
from typing import List

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

from agent_infra import AgentPrompt, CacheNamespace

from ..core import SamplingParams
from ..engine.engine import Engine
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
        self.device = _normalize_cuda_device(kwargs.get("device", "cuda"))
        assert self.device.type == "cuda", "AIOS only supports CUDA execution"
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
        hf_config = AutoConfig.from_pretrained(model_path)
        config = ModelConfig.from_hf(hf_config)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        cuda_graph_bs = kwargs.get("cuda_graph_bs")
        if isinstance(cuda_graph_bs, str):
            cuda_graph_bs = [int(item) for item in cuda_graph_bs.split(",") if item]
        if cuda_graph_bs is not None:
            cuda_graph_bs = [bs for bs in cuda_graph_bs if bs <= self.max_running_reqs]
        cuda_graph_max_bs = kwargs.get("cuda_graph_max_bs", self.max_running_reqs)
        if cuda_graph_max_bs is not None:
            cuda_graph_max_bs = min(int(cuda_graph_max_bs), self.max_running_reqs)

        self.engine = Engine(
            model_path=model_path,
            model_config=config,
            dtype=dtype,
            device=self.device,
            max_running_reqs=self.max_running_reqs,
            memory_ratio=float(kwargs.get("memory_ratio", 0.9)),
            enable_cuda_graph=self.enable_cuda_graph,
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=cuda_graph_max_bs,
        )
        self.stream = self.engine.stream
        self.model = self.engine.model
        self.attn_backend = self.engine.attn_backend
        self.page_table = self.engine.page_table
        self.max_seq_len = self.engine.max_seq_len
        self.graph_runner = self.engine.graph_runner
        self.cache_manager = CacheManager(
            self.engine.num_pages,
            self.engine.ctx.page_size,
            self.page_table,
            enable_prefix_cache=self.enable_agent_prefix_cache,
            cache_namespace=CacheNamespace(
                model_fingerprint=os.path.realpath(model_path),
                adapter_id=None,
                kv_dtype=str(dtype),
                rope_fingerprint=(
                    f"theta={config.rope_theta};max={config.max_position_embeddings}"
                ),
            )
            if self.enable_agent_prefix_cache
            else None,
            eviction_policy=eviction_policy,
            session_tracker=session_tracker,
        )

    def close(self) -> None:
        self.engine.shutdown()
        self.graph_runner = None

    def reset_prefix_cache(self) -> None:
        self.cache_manager.reset_prefix_cache()

    def prefix_cache_metrics(self) -> dict[str, int | float]:
        return self.cache_manager.metrics_snapshot()

    @torch.no_grad()
    def generate(
        self,
        prompts: List[str] | List[List[int]] | List[AgentPrompt],
        sampling_params: SamplingParams | List[SamplingParams] | None = None,
        max_running_reqs: int | None = None,
        prefill_token_budget: int | None = None,
        debug_scheduler: bool = False,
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
        try:
            with torch.cuda.stream(self.stream):
                while scheduler.has_work:
                    forward_input = scheduler.schedule_next_batch()
                    if forward_input is None:
                        break
                    batch = forward_input.batch
                    batch.input_ids = table_manager.token_pool[forward_input.input_tuple]
                    next_tokens = self.engine.forward_batch(
                        batch, forward_input.sample_args
                    )
                    scheduler.process_batch_output(forward_input, next_tokens)
                    if debug_scheduler:
                        print(f"[{iter_idx}] {scheduler.debug_state(batch)}")
                    iter_idx += 1
        except Exception:
            scheduler.abort_all()
            raise

        return scheduler.collect_results(self.tokenizer)


def _normalize_cuda_device(device: str | torch.device) -> torch.device:
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda:0")
    return device
