from __future__ import annotations

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_fused_store_uses_physical_fp8_and_expected_scales() -> None:
    from aios.kernel import store_cache

    torch.manual_seed(0)
    slots, tokens, heads, head_dim = 16, 8, 2, 32
    k = torch.randn(tokens, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    indices = torch.arange(tokens, device="cuda", dtype=torch.int32)
    k_cache = torch.empty(
        slots, heads, head_dim, device="cuda", dtype=torch.float8_e4m3fn
    )
    v_cache = torch.empty_like(k_cache)
    k_scale, v_scale = 0.02, 0.03

    store_cache(k_cache, v_cache, indices, k, v, k_scale, v_scale)
    torch.cuda.synchronize()

    assert k_cache.dtype == torch.float8_e4m3fn
    restored_k = k_cache[:tokens].float() * k_scale
    restored_v = v_cache[:tokens].float() * v_scale
    k_relative_mae = (restored_k - k.float()).abs().mean() / k.float().abs().mean()
    v_relative_mae = (restored_v - v.float()).abs().mean() / v.float().abs().mean()
    assert k_relative_mae.item() < 0.04
    assert v_relative_mae.item() < 0.04
    assert torch.isfinite(restored_k).all()
    assert torch.isfinite(restored_v).all()


def test_fp8_store_requires_scales() -> None:
    from aios.kernel import store_cache

    source = torch.zeros(1, 1, 16, device="cuda", dtype=torch.bfloat16)
    cache = torch.empty(1, 1, 16, device="cuda", dtype=torch.float8_e4m3fn)
    indices = torch.zeros(1, device="cuda", dtype=torch.int32)

    with pytest.raises(ValueError, match="require K and V scales"):
        store_cache(cache, cache, indices, source, source)
