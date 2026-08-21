from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from .profiler import profile_collective


@dataclass(frozen=True)
class ParallelContext:
    tensor_parallel_size: int
    tensor_parallel_rank: int
    global_rank: int
    local_rank: int
    world_size: int
    device: torch.device
    owns_process_group: bool = False

    @property
    def enabled(self) -> bool:
        return self.tensor_parallel_size > 1

    @property
    def is_rank_zero(self) -> bool:
        return self.global_rank == 0

    def all_reduce(
        self, tensor: torch.Tensor, *, name: str = "all_reduce"
    ) -> torch.Tensor:
        if self.enabled:
            tensor_bytes = tensor.numel() * tensor.element_size()
            with profile_collective(
                operation="all_reduce",
                name=name,
                input_bytes=tensor_bytes,
                output_bytes=tensor_bytes,
            ):
                torch.distributed.all_reduce(tensor)
        return tensor

    def broadcast(
        self,
        tensor: torch.Tensor,
        src: int = 0,
        *,
        name: str = "broadcast",
    ) -> torch.Tensor:
        if self.enabled:
            tensor_bytes = tensor.numel() * tensor.element_size()
            with profile_collective(
                operation="broadcast",
                name=name,
                input_bytes=tensor_bytes,
                output_bytes=tensor_bytes,
            ):
                torch.distributed.broadcast(tensor, src=src)
        return tensor

    def all_gather_last_dim(
        self, tensor: torch.Tensor, *, name: str = "all_gather"
    ) -> torch.Tensor:
        if not self.enabled:
            return tensor
        shards = [torch.empty_like(tensor) for _ in range(self.tensor_parallel_size)]
        input_bytes = tensor.numel() * tensor.element_size()
        with profile_collective(
            operation="all_gather",
            name=name,
            input_bytes=input_bytes,
            output_bytes=input_bytes * self.tensor_parallel_size,
        ):
            torch.distributed.all_gather(shards, tensor)
        return torch.cat(shards, dim=-1)

    def minimum_int(self, value: int) -> int:
        if not self.enabled:
            return value
        tensor = torch.tensor(value, dtype=torch.int64, device=self.device)
        torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MIN)
        return int(tensor.item())

    def assert_equal_int(self, value: int, *, name: str) -> None:
        """Fail all ranks together when replicated control-plane state diverges."""

        if not self.enabled:
            return
        tensor = torch.tensor([value], dtype=torch.int64, device=self.device)
        gathered = [torch.empty_like(tensor) for _ in range(self.tensor_parallel_size)]
        tensor_bytes = tensor.numel() * tensor.element_size()
        with profile_collective(
            operation="all_gather",
            name=name,
            input_bytes=tensor_bytes,
            output_bytes=tensor_bytes * self.tensor_parallel_size,
        ):
            torch.distributed.all_gather(gathered, tensor)
        values = [int(item.item()) for item in gathered]
        if len(set(values)) != 1:
            raise RuntimeError(
                f"Tensor-parallel replicated state diverged at {name}: {values}"
            )


_PARALLEL_CONTEXT: ParallelContext | None = None


def initialize_parallel_context(
    tensor_parallel_size: int, device: torch.device
) -> ParallelContext:
    global _PARALLEL_CONTEXT
    if _PARALLEL_CONTEXT is not None:
        raise RuntimeError("Parallel context is already initialized")
    if tensor_parallel_size < 1:
        raise ValueError("tensor_parallel_size must be at least 1")
    if device.type != "cuda" or device.index is None:
        raise ValueError("Tensor parallel execution requires an indexed CUDA device")

    torch.cuda.set_device(device)
    if tensor_parallel_size == 1:
        context = ParallelContext(1, 0, 0, device.index, 1, device)
        _PARALLEL_CONTEXT = context
        return context

    if not torch.distributed.is_available():
        raise RuntimeError(
            "torch.distributed is required for tensor parallel execution"
        )
    owns_process_group = False
    if not torch.distributed.is_initialized():
        required = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")
        missing = [name for name in required if name not in os.environ]
        if missing:
            raise RuntimeError(
                "tensor_parallel_size > 1 must be launched with torchrun; missing "
                + ", ".join(missing)
            )
        torch.distributed.init_process_group(backend="nccl")
        owns_process_group = True

    world_size = torch.distributed.get_world_size()
    global_rank = torch.distributed.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", global_rank))
    if world_size != tensor_parallel_size:
        if owns_process_group:
            torch.distributed.destroy_process_group()
        raise ValueError(
            "Tensor Parallel V1 requires WORLD_SIZE == tensor_parallel_size; "
            f"got {world_size} and {tensor_parallel_size}"
        )
    if local_rank != device.index:
        if owns_process_group:
            torch.distributed.destroy_process_group()
        raise ValueError(
            f"device index {device.index} does not match LOCAL_RANK={local_rank}"
        )
    context = ParallelContext(
        tensor_parallel_size=tensor_parallel_size,
        tensor_parallel_rank=global_rank,
        global_rank=global_rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        owns_process_group=owns_process_group,
    )
    _PARALLEL_CONTEXT = context
    return context


def get_parallel_context() -> ParallelContext:
    if _PARALLEL_CONTEXT is None:
        return ParallelContext(1, 0, 0, 0, 1, torch.device("cuda:0"))
    return _PARALLEL_CONTEXT


def finalize_parallel_context() -> None:
    global _PARALLEL_CONTEXT
    context = _PARALLEL_CONTEXT
    _PARALLEL_CONTEXT = None
    if (
        context is not None
        and context.owns_process_group
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        torch.distributed.destroy_process_group()


def divide(value: int, divisor: int, name: str) -> int:
    if value % divisor != 0:
        raise ValueError(f"{name}={value} must be divisible by TP size {divisor}")
    return value // divisor
