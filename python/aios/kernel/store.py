from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _store_cache_kernel(
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    k_ptr,
    v_ptr,
    k_token_stride,
    v_token_stride,
    cache_token_stride,
    k_scale,
    v_scale,
    width: tl.constexpr,
    block_size: tl.constexpr,
    quantize_fp8: tl.constexpr,
    fp8_max: tl.constexpr,
):
    token_idx = tl.program_id(axis=0)
    offsets = tl.arange(0, block_size)
    index = tl.load(indices_ptr + token_idx).to(tl.int64)
    mask = offsets < width
    k_values = tl.load(k_ptr + token_idx * k_token_stride + offsets, mask=mask)
    v_values = tl.load(v_ptr + token_idx * v_token_stride + offsets, mask=mask)
    if quantize_fp8:
        k_values = tl.maximum(tl.minimum(k_values / k_scale, fp8_max), -fp8_max)
        v_values = tl.maximum(tl.minimum(v_values / v_scale, fp8_max), -fp8_max)
    cache_offsets = index * cache_token_stride + offsets
    tl.store(k_cache_ptr + cache_offsets, k_values, mask=mask)
    tl.store(v_cache_ptr + cache_offsets, v_values, mask=mask)


def store_cache(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_scale: float | None = None,
    v_scale: float | None = None,
    fp8_max: float = 448.0,
) -> None:
    """Scatter K/V into CUDA cache, fusing scale, clamp and FP8 cast."""
    if k_cache.ndim != 3 or v_cache.ndim != 3:
        raise ValueError("KV cache must have shape (num_slots, num_heads, head_dim)")
    if k.shape[1:] != k_cache.shape[1:] or v.shape[1:] != v_cache.shape[1:]:
        raise ValueError("K/V input shape does not match the cache layout")
    if indices.numel() != k.shape[0] or k.shape != v.shape:
        raise ValueError("KV write indices and K/V tensors must have matching token counts")
    assert all(tensor.is_cuda for tensor in (k_cache, v_cache, indices, k, v))

    quantize_fp8 = k_cache.dtype == torch.float8_e4m3fn
    if v_cache.dtype != k_cache.dtype:
        raise ValueError("K/V cache tensors must have the same dtype")
    if quantize_fp8:
        if k_scale is None or v_scale is None:
            raise ValueError("FP8 KV writes require K and V scales")
        if k_scale <= 0.0 or v_scale <= 0.0:
            raise ValueError("FP8 KV scales must be greater than zero")
    elif k_scale is not None or v_scale is not None:
        raise ValueError("K/V scales are only valid for an FP8 cache")

    width = k_cache.shape[1] * k_cache.shape[2]
    block_size = triton.next_power_of_2(width)
    _store_cache_kernel[(k.shape[0],)](
        k_cache,
        v_cache,
        indices.contiguous(),
        k,
        v,
        k.stride(0),
        v.stride(0),
        k_cache.stride(0),
        1.0 if k_scale is None else k_scale,
        1.0 if v_scale is None else v_scale,
        width=width,
        block_size=block_size,
        quantize_fp8=quantize_fp8,
        fp8_max=fp8_max,
    )
