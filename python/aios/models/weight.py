from __future__ import annotations

import glob
import os
from collections.abc import Iterable

import safetensors
import torch

from aios.distributed import get_parallel_context
from aios.layers import BaseOP

# HF checkpoints keep these projections separate.  Fused inference operators
# consume the same tensors packed along their output dimension.
packed_modules_mapping: dict[str, tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}


def _checkpoint_index(files: Iterable[str]) -> dict[str, str]:
    index: dict[str, str] = {}
    for path in files:
        with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in index:
                    raise RuntimeError(f"Duplicate safetensors key: {name}")
                index[name] = path
    return index


def _read_tensor(
    index: dict[str, str],
    name: str,
    *,
    shard_dim: int | None = None,
    rank: int = 0,
    world_size: int = 1,
) -> torch.Tensor:
    try:
        path = index[name]
    except KeyError as exc:
        raise KeyError(f"Checkpoint is missing required tensor: {name}") from exc
    with safetensors.safe_open(path, framework="pt", device="cpu") as handle:
        if shard_dim is None or world_size == 1:
            return handle.get_tensor(name)
        tensor_slice = handle.get_slice(name)
        shape = tensor_slice.get_shape()
        if shape[shard_dim] % world_size != 0:
            raise ValueError(
                f"Checkpoint tensor {name} dimension {shard_dim}={shape[shard_dim]} "
                f"is not divisible by TP size {world_size}"
            )
        shard_size = shape[shard_dim] // world_size
        selection = [slice(None)] * len(shape)
        selection[shard_dim] = slice(rank * shard_size, (rank + 1) * shard_size)
        return tensor_slice[tuple(selection)]


def _packed_source_names(target_name: str) -> tuple[str, ...] | None:
    for packed_name, source_names in packed_modules_mapping.items():
        marker = f".{packed_name}."
        if marker in target_name:
            return tuple(
                target_name.replace(marker, f".{source_name}.")
                for source_name in source_names
            )
    return None


def _direct_shard_dim(target_name: str) -> int | None:
    if target_name.endswith("embed_tokens.weight") or target_name == "lm_head.weight":
        return 0
    if target_name.endswith("self_attn.o_proj.weight"):
        return 1
    if target_name.endswith("mlp.down_proj.weight"):
        return 1
    return None


def load_weights(
    model: BaseOP, model_path: str, device: torch.device, dtype: torch.dtype
) -> None:
    """Load an HF safetensors checkpoint and pack fused inference weights.

    Directly matching tensors retain their HF names.  QKV and gate/up tensors
    are concatenated on dim 0 before ``BaseOP.load_state_dict`` assigns them to
    the fused modules.  This keeps packing at the loader boundary rather than
    leaking checkpoint-format knowledge into model layers.
    """
    files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")

    index = _checkpoint_index(files)
    parallel = get_parallel_context()
    fused_state_dict: dict[str, torch.Tensor] = {}
    targets = model.state_dict()
    for target_name, target in targets.items():
        source_names = _packed_source_names(target_name)
        if source_names is None:
            tensor = _read_tensor(
                index,
                target_name,
                shard_dim=_direct_shard_dim(target_name),
                rank=parallel.tensor_parallel_rank,
                world_size=parallel.tensor_parallel_size,
            )
        else:
            tensor = torch.cat(
                [
                    _read_tensor(
                        index,
                        name,
                        shard_dim=0,
                        rank=parallel.tensor_parallel_rank,
                        world_size=parallel.tensor_parallel_size,
                    )
                    for name in source_names
                ],
                dim=0,
            )
        if tuple(tensor.shape) != tuple(target.shape):
            raise RuntimeError(
                f"Sharded checkpoint shape mismatch for {target_name}: "
                f"expected {tuple(target.shape)}, got {tuple(tensor.shape)}"
            )
        fused_state_dict[target_name] = tensor.to(device=device, dtype=dtype)

    model.load_state_dict(fused_state_dict)
