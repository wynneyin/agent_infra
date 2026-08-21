from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch


FP8_E4M3_MAX = 448.0
_FORMAT_VERSION = 1


@dataclass(frozen=True)
class KVCacheConfig:
    """Resolved KV storage and calibration configuration.

    Scales follow ``dequantized = fp8_value * scale``. AIOS keeps one
    independent K and V scale per transformer layer because FlashInfer accepts
    scalar K/V scales for each attention invocation without extra scale HBM
    traffic.
    """

    dtype: torch.dtype
    dtype_name: str
    k_scales: tuple[float, ...]
    v_scales: tuple[float, ...]
    scale_source: str
    scale_fingerprint: str
    fp8_max: float | None

    @property
    def is_fp8(self) -> bool:
        return self.dtype == torch.float8_e4m3fn

    def k_scale(self, layer_id: int) -> float | None:
        return self.k_scales[layer_id] if self.is_fp8 else None

    def v_scale(self, layer_id: int) -> float | None:
        return self.v_scales[layer_id] if self.is_fp8 else None

    @property
    def namespace_identity(self) -> str:
        if not self.is_fp8:
            return self.dtype_name
        return f"{self.dtype_name}:static-layer-kv:{self.scale_fingerprint}"


def resolve_kv_cache_config(
    *,
    model_dtype: torch.dtype,
    num_layers: int,
    kv_cache_dtype: str | torch.dtype | None = None,
    kv_scale_path: str | os.PathLike[str] | None = None,
    model_path: str | None = None,
) -> KVCacheConfig:
    """Normalize the public KV options and validate a scale artifact."""

    dtype, dtype_name = _resolve_dtype(model_dtype, kv_cache_dtype)
    if dtype != torch.float8_e4m3fn:
        if kv_scale_path is not None:
            raise ValueError("kv_scale_path is only valid with kv_cache_dtype='fp8_e4m3'")
        unit = (1.0,) * num_layers
        return KVCacheConfig(
            dtype=dtype,
            dtype_name=dtype_name,
            k_scales=unit,
            v_scales=unit,
            scale_source="not_applicable",
            scale_fingerprint="none",
            fp8_max=None,
        )

    if kv_scale_path is None:
        unit = (1.0,) * num_layers
        return KVCacheConfig(
            dtype=dtype,
            dtype_name=dtype_name,
            k_scales=unit,
            v_scales=unit,
            scale_source="unit",
            scale_fingerprint=_fingerprint_payload(
                {
                    "format_version": _FORMAT_VERSION,
                    "kv_cache_dtype": dtype_name,
                    "k_scales": unit,
                    "v_scales": unit,
                }
            ),
            fp8_max=FP8_E4M3_MAX,
        )

    path = Path(kv_scale_path)
    try:
        raw = path.read_bytes()
        payload = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to load KV scale artifact {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("KV scale artifact must contain a JSON object")
    _validate_scale_header(payload, model_path=model_path)
    k_scales = _scale_vector(payload, "k_scales", num_layers)
    v_scales = _scale_vector(payload, "v_scales", num_layers)
    fingerprint = hashlib.sha256(raw).hexdigest()[:16]
    return KVCacheConfig(
        dtype=dtype,
        dtype_name=dtype_name,
        k_scales=k_scales,
        v_scales=v_scales,
        scale_source=str(path.resolve()),
        scale_fingerprint=fingerprint,
        fp8_max=FP8_E4M3_MAX,
    )


def build_scale_artifact(
    *,
    model_path: str,
    k_scales: Iterable[float],
    v_scales: Iterable[float],
) -> dict[str, Any]:
    """Build the stable JSON schema consumed by :func:`resolve_kv_cache_config`."""

    k_values = _validated_scales(k_scales, "k_scales")
    v_values = _validated_scales(v_scales, "v_scales")
    if len(k_values) != len(v_values) or not k_values:
        raise ValueError("K/V scales must be non-empty vectors with equal lengths")
    return {
        "format_version": _FORMAT_VERSION,
        "kv_cache_dtype": "fp8_e4m3",
        "model_fingerprint": os.path.realpath(model_path),
        "scale_scheme": "static_per_layer_kv",
        "k_scales": list(k_values),
        "v_scales": list(v_values),
    }


def _resolve_dtype(
    model_dtype: torch.dtype, value: str | torch.dtype | None
) -> tuple[torch.dtype, str]:
    if value is None or value == "auto":
        return model_dtype, _canonical_dtype_name(model_dtype)
    if isinstance(value, torch.dtype):
        dtype = value
    else:
        normalized = str(value).lower().replace("torch.", "")
        aliases = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "fp8": torch.float8_e4m3fn,
            "fp8_e4m3": torch.float8_e4m3fn,
            "float8_e4m3fn": torch.float8_e4m3fn,
        }
        try:
            dtype = aliases[normalized]
        except KeyError as exc:
            raise ValueError(
                "kv_cache_dtype must be auto, bf16, fp16, or fp8_e4m3"
            ) from exc
    if dtype not in (torch.bfloat16, torch.float16, torch.float8_e4m3fn):
        raise ValueError("AIOS KV cache supports bf16, fp16, and fp8_e4m3")
    return dtype, _canonical_dtype_name(dtype)


def _canonical_dtype_name(dtype: torch.dtype) -> str:
    names = {
        torch.bfloat16: "bf16",
        torch.float16: "fp16",
        torch.float8_e4m3fn: "fp8_e4m3",
    }
    try:
        return names[dtype]
    except KeyError as exc:
        raise ValueError(f"Unsupported model/KV dtype: {dtype}") from exc


def _validate_scale_header(payload: dict[str, Any], *, model_path: str | None) -> None:
    if payload.get("format_version") != _FORMAT_VERSION:
        raise ValueError(f"KV scale artifact format_version must be {_FORMAT_VERSION}")
    if payload.get("kv_cache_dtype") not in ("fp8", "fp8_e4m3"):
        raise ValueError("KV scale artifact kv_cache_dtype must be fp8_e4m3")
    if payload.get("scale_scheme") != "static_per_layer_kv":
        raise ValueError("KV scale artifact scale_scheme must be static_per_layer_kv")
    artifact_model = payload.get("model_fingerprint")
    if artifact_model is not None and model_path is not None:
        if os.path.realpath(str(artifact_model)) != os.path.realpath(model_path):
            raise ValueError(
                "KV scale artifact model_fingerprint does not match the loaded model"
            )


def _scale_vector(
    payload: dict[str, Any], name: str, num_layers: int
) -> tuple[float, ...]:
    values = payload.get(name)
    if not isinstance(values, list) or len(values) != num_layers:
        raise ValueError(f"{name} must contain exactly {num_layers} values")
    return _validated_scales(values, name)


def _validated_scales(values: Iterable[float], name: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if any(not math.isfinite(value) or value <= 0.0 for value in result):
        raise ValueError(f"{name} values must be finite and greater than zero")
    return result


def _fingerprint_payload(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]
