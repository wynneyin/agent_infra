from __future__ import annotations

import json

import pytest
import torch

from aios.kvcache.quantization import (
    build_scale_artifact,
    resolve_kv_cache_config,
)


def test_auto_kv_dtype_tracks_model_dtype() -> None:
    config = resolve_kv_cache_config(
        model_dtype=torch.bfloat16,
        num_layers=2,
    )

    assert config.dtype == torch.bfloat16
    assert not config.is_fp8
    assert config.namespace_identity == "bf16"


def test_fp8_unit_scales_have_stable_namespace() -> None:
    first = resolve_kv_cache_config(
        model_dtype=torch.bfloat16,
        num_layers=3,
        kv_cache_dtype="fp8_e4m3",
    )
    second = resolve_kv_cache_config(
        model_dtype=torch.bfloat16,
        num_layers=3,
        kv_cache_dtype=torch.float8_e4m3fn,
    )

    assert first.is_fp8
    assert first.k_scales == (1.0, 1.0, 1.0)
    assert first.namespace_identity == second.namespace_identity
    assert first.namespace_identity.startswith("fp8_e4m3:static-layer-kv:")


def test_scale_artifact_round_trip_and_fingerprint(tmp_path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    payload = build_scale_artifact(
        model_path=str(model_path),
        k_scales=[0.01, 0.02],
        v_scales=[0.03, 0.04],
    )
    scale_path = tmp_path / "kv_scales.json"
    scale_path.write_text(json.dumps(payload, sort_keys=True))

    config = resolve_kv_cache_config(
        model_dtype=torch.bfloat16,
        num_layers=2,
        kv_cache_dtype="fp8",
        kv_scale_path=scale_path,
        model_path=str(model_path),
    )

    assert config.k_scales == (0.01, 0.02)
    assert config.v_scales == (0.03, 0.04)
    assert config.scale_source == str(scale_path.resolve())
    assert len(config.scale_fingerprint) == 16


@pytest.mark.parametrize(
    ("payload_change", "message"),
    [
        ({"format_version": 2}, "format_version"),
        ({"scale_scheme": "per_token"}, "scale_scheme"),
        ({"k_scales": [0.01]}, "exactly 2"),
        ({"v_scales": [0.0, 0.02]}, "greater than zero"),
    ],
)
def test_invalid_scale_artifacts_are_rejected(
    tmp_path, payload_change, message
) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    payload = build_scale_artifact(
        model_path=str(model_path),
        k_scales=[0.01, 0.02],
        v_scales=[0.01, 0.02],
    )
    payload.update(payload_change)
    scale_path = tmp_path / "bad.json"
    scale_path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match=message):
        resolve_kv_cache_config(
            model_dtype=torch.bfloat16,
            num_layers=2,
            kv_cache_dtype="fp8_e4m3",
            kv_scale_path=scale_path,
            model_path=str(model_path),
        )


def test_scale_path_is_rejected_for_non_fp8_cache(tmp_path) -> None:
    scale_path = tmp_path / "unused.json"
    scale_path.write_text("{}")

    with pytest.raises(ValueError, match="only valid"):
        resolve_kv_cache_config(
            model_dtype=torch.bfloat16,
            num_layers=1,
            kv_cache_dtype="bf16",
            kv_scale_path=scale_path,
        )


def test_unsupported_kv_dtype_is_rejected() -> None:
    with pytest.raises(ValueError, match="must be"):
        resolve_kv_cache_config(
            model_dtype=torch.bfloat16,
            num_layers=1,
            kv_cache_dtype="int8",
        )
