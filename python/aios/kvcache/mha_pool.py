from __future__ import annotations

import torch

from .base import BaseKVCache
from .quantization import KVCacheConfig


class MHAKVCache(BaseKVCache):
    """
    Base class for key-value caches.
    This class defines the interface for key-value caches used in LLMs.
    """

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        config: KVCacheConfig,
        device: torch.device,
    ) -> None:
        assert device.type == "cuda", "AIOS only supports CUDA execution"
        assert page_size == 1, "AIOS FlashInfer backend only supports page_size=1"

        local_kv_heads = num_kv_heads  # Tensor parallelism is introduced later.
        self._kv_buffer = torch.empty(
            (2, num_layers, num_pages, page_size, local_kv_heads, head_dim),
            device=device,
            dtype=config.dtype,
        )
        self.config = config
        self._num_layers = num_layers
        self._k_buffer = self._kv_buffer[0]
        self._v_buffer = self._kv_buffer[1]
        self._device = device
        self._storage_shape = (num_pages * page_size, local_kv_heads, head_dim)
        self._calibration_enabled = False
        self._calibration_k_absmax = torch.zeros(
            num_layers, device=device, dtype=torch.float32
        )
        self._calibration_v_absmax = torch.zeros_like(self._calibration_k_absmax)

    def k_cache(self, index: int) -> torch.Tensor:
        return self._k_buffer[index]

    def v_cache(self, index: int) -> torch.Tensor:
        return self._v_buffer[index]

    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        from aios.kernel import store_cache

        if self._calibration_enabled:
            # K/V are model-dtype tensors here.  Reducing before the cache store
            # observes the exact values that will be quantized without retaining
            # activations from every layer or prompt.
            k_max = k.abs().amax().float()
            v_max = v.abs().amax().float()
            self._calibration_k_absmax[layer_id].copy_(
                torch.maximum(self._calibration_k_absmax[layer_id], k_max)
            )
            self._calibration_v_absmax[layer_id].copy_(
                torch.maximum(self._calibration_v_absmax[layer_id], v_max)
            )

        store_cache(
            k_cache=self._k_buffer[layer_id].view(self._storage_shape),
            v_cache=self._v_buffer[layer_id].view(self._storage_shape),
            indices=out_loc,
            k=k,
            v=v,
            k_scale=self.k_scale(layer_id),
            v_scale=self.v_scale(layer_id),
            fp8_max=self.config.fp8_max or 448.0,
        )

    def start_calibration(self) -> None:
        """Start streaming per-layer K/V absolute-maximum observation."""

        self._calibration_k_absmax.zero_()
        self._calibration_v_absmax.zero_()
        self._calibration_enabled = True

    def stop_calibration(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Stop observation and return device-resident per-layer maxima."""

        if not self._calibration_enabled:
            raise RuntimeError("KV calibration is not active")
        self._calibration_enabled = False
        return self._calibration_k_absmax.clone(), self._calibration_v_absmax.clone()

    def k_scale(self, layer_id: int) -> float | None:
        return self.config.k_scale(layer_id)

    def v_scale(self, layer_id: int) -> float | None:
        return self.config.v_scale(layer_id)

    @property
    def allocated_bytes(self) -> int:
        return self._kv_buffer.numel() * self._kv_buffer.element_size()

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._kv_buffer.dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers
