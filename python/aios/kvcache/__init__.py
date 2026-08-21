from __future__ import annotations

import torch
from .base import BaseKVCache, BaseCacheHandle, BaseCacheManager, SizeInfo
from .mha_pool import MHAKVCache
from .naive_manager import NaiveCacheManager
from .quantization import (
    FP8_E4M3_MAX,
    KVCacheConfig,
    build_scale_artifact,
    resolve_kv_cache_config,
)

def create_naive_cache_manager(device: torch.device) -> BaseCacheManager:
    return NaiveCacheManager(device=device)

__all__ = [
    "BaseKVCache",
    "BaseCacheHandle",
    "BaseCacheManager",
    "SizeInfo",
    "MHAKVCache",
    "NaiveCacheManager",
    "FP8_E4M3_MAX",
    "KVCacheConfig",
    "build_scale_artifact",
    "resolve_kv_cache_config",
    "create_naive_cache_manager",
]
