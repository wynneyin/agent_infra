from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..attention import FlashInferBackend
from ..core import Context, Req, SamplingParams, clear_global_ctx, set_global_ctx
from ..distributed import divide, get_parallel_context, profile_phase
from ..kvcache import KVCacheConfig, MHAKVCache
from ..models import ModelConfig, create_model, load_weights
from .graph import GraphRunner, get_free_memory
from .sample import BatchSamplingArgs, Sampler

if TYPE_CHECKING:
    from ..core import Batch


class Engine:
    """Own GPU execution resources, matching mini-sglang's Engine boundary."""

    def __init__(
        self,
        *,
        model_path: str,
        model_config: ModelConfig,
        dtype: torch.dtype,
        kv_cache_config: KVCacheConfig,
        device: torch.device,
        max_running_reqs: int,
        memory_ratio: float,
        enable_cuda_graph: bool,
        cuda_graph_bs: list[int] | None,
        cuda_graph_max_bs: int | None,
    ) -> None:
        self.device = device
        torch.cuda.set_device(device)
        self.stream = torch.cuda.Stream(device=device)
        torch.cuda.set_stream(self.stream)
        self.dtype = dtype
        self.kv_cache_config = kv_cache_config
        self.kv_dtype = kv_cache_config.dtype
        self.model_config = model_config
        self.max_running_reqs = max_running_reqs
        self.parallel = get_parallel_context()
        self.local_num_qo_heads = divide(
            model_config.num_qo_heads,
            self.parallel.tensor_parallel_size,
            "query head count",
        )
        self.local_num_kv_heads = divide(
            model_config.num_kv_heads,
            self.parallel.tensor_parallel_size,
            "KV head count",
        )

        initial_free_memory = self._sync_get_free_memory()
        with torch.device("meta"):
            self.model = create_model(model_path, model_config)
        load_weights(self.model, model_path, device, dtype)
        self.model.model._rotary_emb.set_device(device)

        local_num_pages = self._determine_num_pages(
            initial_free_memory, model_config, memory_ratio
        )
        self.num_pages = self.parallel.minimum_int(local_num_pages)
        self.max_seq_len = min(model_config.max_position_embeddings, self.num_pages)
        self.aligned_max_seq_len = _align_up_32(self.max_seq_len)

        self.ctx = Context(page_size=1)
        self.ctx.kv_cache = self.kv_cache = MHAKVCache(
            num_kv_heads=self.local_num_kv_heads,
            num_layers=model_config.num_layers,
            head_dim=model_config.head_dim,
            num_pages=self.num_pages + 1,
            page_size=self.ctx.page_size,
            config=kv_cache_config,
            device=device,
        )
        self.ctx.page_table = self.page_table = torch.zeros(
            (max_running_reqs + 1, self.aligned_max_seq_len),
            dtype=torch.int32,
            device=device,
        )
        set_global_ctx(self.ctx)
        self.ctx.attn_backend = self.attn_backend = FlashInferBackend(
            model_config,
            q_dtype=dtype,
            num_qo_heads=self.local_num_qo_heads,
            num_kv_heads=self.local_num_kv_heads,
        )

        self.sampler = Sampler(device, model_config.vocab_size)

        self.dummy_req = Req(
            input_ids=torch.tensor([0], dtype=torch.int32),
            table_idx=max_running_reqs,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=SamplingParams(ignore_eos=True, max_tokens=1),
        )
        self.dummy_page = self.num_pages
        self.reset_page_table()

        self.graph_runner: GraphRunner | None = None
        if enable_cuda_graph:
            self.graph_runner = GraphRunner(
                stream=self.stream,
                device=device,
                model=self.model,
                attn_backend=self.attn_backend,
                cuda_graph_bs=cuda_graph_bs,
                cuda_graph_max_bs=cuda_graph_max_bs,
                free_memory=get_free_memory(device),
                max_seq_len=self.aligned_max_seq_len,
                vocab_size=model_config.vocab_size,
                dummy_req=self.dummy_req,
            )

    def reset_page_table(self) -> None:
        self.page_table[: self.max_running_reqs].zero_()
        self.page_table[self.dummy_req.table_idx].fill_(self.dummy_page)

    def _sync_get_free_memory(self) -> int:
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        return get_free_memory(self.device)

    def _determine_num_pages(
        self,
        initial_free_memory: int,
        config: ModelConfig,
        memory_ratio: float,
    ) -> int:
        free_after_model = self._sync_get_free_memory()
        model_memory = initial_free_memory - free_after_model
        self.model_memory_bytes = model_memory
        cache_per_page = (
            2
            * config.head_dim
            * self.local_num_kv_heads
            * self.kv_dtype.itemsize
            * config.num_layers
        )
        available_memory = int(memory_ratio * initial_free_memory) - model_memory
        num_pages = available_memory // cache_per_page
        assert num_pages > 1, (
            "Not enough GPU memory for KV cache: "
            f"available={available_memory}, bytes_per_page={cache_per_page}"
        )
        return num_pages

    def kv_cache_metrics(self) -> dict[str, int | float | str | bool]:
        config = self.model_config
        elements_per_token = (
            2 * config.num_layers * self.local_num_kv_heads * config.head_dim
        )
        bytes_per_token = elements_per_token * self.kv_dtype.itemsize
        model_dtype_bytes = elements_per_token * self.dtype.itemsize
        global_bytes_per_token = bytes_per_token * self.parallel.tensor_parallel_size
        global_reference_bytes_per_token = (
            model_dtype_bytes * self.parallel.tensor_parallel_size
        )
        return {
            "tensor_parallel_size": self.parallel.tensor_parallel_size,
            "tensor_parallel_rank": self.parallel.tensor_parallel_rank,
            "model_memory_bytes_per_rank": self.model_memory_bytes,
            "model_memory_bytes_global_estimate": (
                self.model_memory_bytes * self.parallel.tensor_parallel_size
            ),
            "model_dtype": str(self.dtype),
            "kv_cache_dtype": self.kv_cache_config.dtype_name,
            "kv_quantized": self.kv_cache_config.is_fp8,
            "kv_scale_scheme": (
                "static_per_layer_kv"
                if self.kv_cache_config.is_fp8
                else "not_applicable"
            ),
            "kv_scale_source": self.kv_cache_config.scale_source,
            "kv_scale_fingerprint": self.kv_cache_config.scale_fingerprint,
            "kv_k_scale_min": min(self.kv_cache_config.k_scales),
            "kv_k_scale_max": max(self.kv_cache_config.k_scales),
            "kv_v_scale_min": min(self.kv_cache_config.v_scales),
            "kv_v_scale_max": max(self.kv_cache_config.v_scales),
            "kv_num_pages": self.num_pages,
            "kv_bytes_per_token": bytes_per_token,
            "kv_reference_bytes_per_token": model_dtype_bytes,
            "kv_global_bytes_per_token": global_bytes_per_token,
            "kv_global_reference_bytes_per_token": global_reference_bytes_per_token,
            "kv_allocated_bytes": self.kv_cache.allocated_bytes,
            "kv_storage_reduction_ratio": 1.0 - bytes_per_token / model_dtype_bytes,
            "kv_capacity_multiplier": model_dtype_bytes / bytes_per_token,
        }

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> torch.Tensor:
        assert torch.cuda.current_stream() == self.stream
        with profile_phase(batch.phase):
            with self.ctx.forward_batch(batch):
                if (
                    self.graph_runner is not None
                    and self.graph_runner.can_use_cuda_graph(batch)
                ):
                    logits = self.graph_runner.replay(batch)
                else:
                    logits = self.model.forward()

            for req in batch.reqs:
                req.complete_one()

            if self.parallel.is_rank_zero:
                next_tokens = self.sampler.sample(logits[: batch.size], args).to(
                    torch.int32
                )
            else:
                next_tokens = torch.empty(
                    batch.size, dtype=torch.int32, device=self.device
                )
            return self.parallel.broadcast(next_tokens, src=0, name="sampled_token")

    def shutdown(self) -> None:
        if self.graph_runner is not None:
            self.graph_runner.destroy_cuda_graphs()
            self.graph_runner = None
        clear_global_ctx()


def _align_up_32(num: int) -> int:
    return (num + 31) // 32 * 32
