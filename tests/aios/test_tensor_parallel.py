from __future__ import annotations

import torch
from safetensors.torch import save_file

from aios.distributed import divide
from aios.distributed.profiler import _aggregate_calls
from aios.models.weight import _direct_shard_dim, _read_tensor


def test_divide_rejects_incompatible_tensor_parallel_shape() -> None:
    assert divide(16, 2, "heads") == 8

    try:
        divide(7, 2, "heads")
    except ValueError as exc:
        assert "heads=7" in str(exc)
    else:
        raise AssertionError("incompatible TP shape was accepted")


def test_safetensors_loader_reads_only_requested_shard(tmp_path) -> None:
    path = tmp_path / "model.safetensors"
    tensor = torch.arange(24, dtype=torch.float32).view(4, 6)
    save_file({"weight": tensor}, path)
    index = {"weight": str(path)}

    assert torch.equal(
        _read_tensor(index, "weight", shard_dim=0, rank=1, world_size=2),
        tensor[2:4],
    )
    assert torch.equal(
        _read_tensor(index, "weight", shard_dim=1, rank=0, world_size=2),
        tensor[:, :3],
    )


def test_qwen_weight_sharding_layout() -> None:
    assert _direct_shard_dim("model.embed_tokens.weight") == 0
    assert _direct_shard_dim("lm_head.weight") == 0
    assert _direct_shard_dim("model.layers.0.self_attn.o_proj.weight") == 1
    assert _direct_shard_dim("model.layers.0.mlp.down_proj.weight") == 1
    assert _direct_shard_dim("model.layers.0.input_layernorm.weight") is None


def test_communication_profile_aggregation() -> None:
    calls = [
        {
            "phase": "decode",
            "operation": "all_reduce",
            "name": "attention_o.layer_00",
            "input_bytes": 1024,
            "output_bytes": 1024,
            "gpu_seconds": 0.001,
        },
        {
            "phase": "decode",
            "operation": "all_reduce",
            "name": "attention_o.layer_01",
            "input_bytes": 1024,
            "output_bytes": 1024,
            "gpu_seconds": 0.003,
        },
    ]

    aggregate = _aggregate_calls(calls, "operation")["all_reduce"]

    assert aggregate["calls"] == 2
    assert aggregate["gpu_seconds"] == 0.004
    assert aggregate["input_bytes"] == 2048
    assert aggregate["output_bytes"] == 2048
    assert aggregate["logical_input_gb_per_second"] == 2048 / 0.004 / 1e9
